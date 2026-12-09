#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 4 — 曲面残差相对价值回测（协议见 configs/protocol.yaml application/frictions）。

设定
----
signal   : IV_market - IV_SVI(k)，单位 bp，仅用报价窗口内、|k|<=0.5、20 日成交量中位 >=100 的合约
formation: 收盘 d 排序，按当日横截面分 5 组；做多 Q1（相对便宜），做空 Q5（相对贵）
execution: ``--entry close`` 为 d+1 收盘进场（首版，数据只有收盘价时的退让）；
           ``--entry open``  为 d+1 开盘进场（协议原定，用 cache/open_snapshot 的开盘价与开盘 IV）
holding  : 1 / 5 / 10 个交易日，逐日滚动建仓（h 个 tranche 重叠）
hedge    : ``--hedge fwd``  以期权的远期 F 做 Δ 对冲（与首版口径一致）；
           ``--hedge spot`` 直接买卖 50ETF 现货对冲（可执行口径，不依赖远期估计）
frictions: L0 无摩擦 / L1 手续费 / L2 买卖价差 / L3 整数张 / L4 容量(10% ADV) / L5 资金与保证金

输出（``--tag`` 为空时沿用 stage4_*.csv，非空时写 stage4_<tag>_*.csv，两者互不覆盖）
----
results/tables/stage4[_tag]_daily_returns.csv    日收益（h × 摩擦层）
results/tables/stage4[_tag]_summary.csv          年化收益/Sharpe/NW-t/命中率/回撤
results/tables/stage4[_tag]_quintiles.csv        各分位多头组合的收益（单调性检验）
results/tables/stage4[_tag]_cost_attribution.csv 摩擦归因（L0→L5）
results/tables/stage4[_tag]_diagnostics.csv      覆盖、持仓数、名义额、容量/资金约束触发
results/tables/stage4[_tag]_cohorts.csv          逐 cohort 明细
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
CACHE = ROOT / "cache"
FIG.mkdir(parents=True, exist_ok=True)

MULT = 10_000.0          # 合约乘数（configs/protocol.yaml asset.contract_multiplier）
CAPITAL = 1_000_000.0    # 初始资金
HOLDINGS = (1, 5, 10)
LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5")
FEE_PER_CONTRACT = 1.6 + 0.3 + 2.0   # 交易所经手费 + 结算费 + 佣金
HALF_SPREAD_BPS = 25.0               # 有效半价差：25bp of premium
TICK = 0.0001
MARGIN_RATE = 0.12                   # 卖空期权保证金近似（12% 名义额）
PARTICIPATION = 0.10
MIN_ADV = 100.0


def _ndtr(x):
    from math import erf
    return 0.5 * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


try:  # scipy 在环境里，用它做向量化正态 CDF（快 100 倍）
    from scipy.special import ndtr as _ndtr  # type: ignore  # noqa: F811
except Exception:  # pragma: no cover
    pass


def fwd_delta(iv, F, K, tau, is_call):
    iv = np.asarray(iv, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    tau = np.asarray(tau, dtype=float)
    out = np.full(np.broadcast(iv, F, K, tau).shape, np.nan)
    ok = (iv > 1e-6) & (tau > 0) & (F > 0) & (K > 0)
    d1 = np.zeros_like(out)
    d1[ok] = (np.log(F[ok] / K[ok]) + 0.5 * iv[ok] ** 2 * tau[ok]) / (iv[ok] * np.sqrt(tau[ok]))
    out[ok] = _ndtr(d1[ok]) if is_call else _ndtr(d1[ok]) - 1.0
    return out


def bs_vega(F, K, iv, tau):
    """Black-76 价格 vega（未折现，按 1.0 波动率单位）。"""
    F = np.asarray(F, float)
    K = np.asarray(K, float)
    iv = np.asarray(iv, float)
    tau = np.asarray(tau, float)
    out = np.zeros(np.broadcast(F, K, iv, tau).shape)
    ok = (iv > 1e-6) & (tau > 0) & (F > 0) & (K > 0)
    d1 = np.zeros_like(out)
    d1[ok] = (np.log(F[ok] / K[ok]) + 0.5 * iv[ok] ** 2 * tau[ok]) / (iv[ok] * np.sqrt(tau[ok]))
    out[ok] = F[ok] * np.exp(-0.5 * d1[ok] ** 2) / np.sqrt(2 * np.pi) * np.sqrt(tau[ok])
    return out


# ----------------------------------------------------------------------------- 数据
def load_inputs(entry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = pd.read_csv(TAB / "cleaned_option_surface_data.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    q["contract"] = (q["expiry"].dt.strftime("%Y%m%d") + "_" +
                     q["strike"].map(lambda x: f"{x:.4f}") + "_" + q["option_type"])
    p = pd.read_csv(TAB / "svi_calibrated_params.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    p = p[p["status"].eq("ok")][["trade_date", "expiry", "t", "t_days", "a", "b", "rho",
                                 "m", "sigma", "k_min", "k_max", "n_points", "rmse_vol"]]
    q = q.merge(p, on=["trade_date", "expiry"], how="inner", suffixes=("", "_p"))
    km = q["k"] - q["m"]
    w = q["a"] + q["b"] * (q["rho"] * km + np.sqrt(km ** 2 + q["sigma"] ** 2))
    q["iv_svi"] = np.sqrt(np.maximum(w, 1e-12) / q["t"])
    q["resid_bp"] = (q["iv"] - q["iv_svi"]) * 1e4
    q["F"] = q["strike"] / np.exp(q["k"])

    if entry == "open":
        o = pd.read_parquet(CACHE / "open_snapshot.parquet")
        o["contract"] = (o["expiry"].dt.strftime("%Y%m%d") + "_" +
                         o["strike"].map(lambda x: f"{x:.4f}") + "_" + o["option_type"])
        o = o[["trade_date", "contract", "open", "iv_open", "F_open"]]
        n0 = len(q)
        q = q.merge(o, on=["trade_date", "contract"], how="left")
        if len(q) != n0:
            raise RuntimeError("open snapshot merge fanned out")
    else:
        q["open"] = np.nan
        q["iv_open"] = np.nan
        q["F_open"] = np.nan
    return q, p


def build_panels(q: pd.DataFrame, entry: str, exit_mode: str) -> dict:
    D = {}
    D["px"] = q.pivot_table(index="trade_date", columns="contract", values="close",
                            aggfunc="last")
    D["adv"] = q.pivot_table(index="trade_date", columns="contract", values="volume",
                             aggfunc="last").rolling(20, min_periods=5).median()
    D["iv"] = q.pivot_table(index="trade_date", columns="contract", values="iv",
                            aggfunc="last")
    D["vega"] = q.pivot_table(index="trade_date", columns="contract", values="vega",
                              aggfunc="last")
    D["f"] = q.groupby(["trade_date", "expiry"])["F"].median().unstack()
    D["opx"] = q.pivot_table(index="trade_date", columns="contract", values="open",
                             aggfunc="last") if entry == "open" or exit_mode == "open" \
        else pd.DataFrame(index=D["px"].index, columns=D["px"].columns)
    D["ivopen"] = q.pivot_table(index="trade_date", columns="contract", values="iv_open",
                                aggfunc="last") if entry == "open" or exit_mode == "open" \
        else pd.DataFrame(index=D["px"].index, columns=D["px"].columns)
    D["fopen"] = q.groupby(["trade_date", "expiry"])["F_open"].median().unstack()
    etf = pd.read_parquet(CACHE / "underlying_510050.parquet")
    etf["date"] = pd.to_datetime(etf["date"])
    etf = etf.drop_duplicates("date").set_index("date")
    D["s_close"] = etf["close"]
    D["s_open"] = etf["open"]
    return D


# ----------------------------------------------------------------------------- 回测
def run_backtest(q, D, entry="close", exit_mode="close", hedge="fwd",
                 start=None, end=None, max_open_move=None, verbose=True):
    cal = pd.DatetimeIndex(np.sort(q["trade_date"].unique()))
    exp_of = q.drop_duplicates("contract").set_index("contract")["expiry"]
    typ_of = q.drop_duplicates("contract").set_index("contract")["option_type"]
    by_day = {d: g for d, g in q.groupby("trade_date")}
    px_in = D["opx"] if entry == "open" else D["px"]
    iv_in = D["ivopen"] if entry == "open" else D["iv"]
    px_out = D["opx"] if exit_mode == "open" else D["px"]
    f_in = D["fopen"] if entry == "open" else D["f"]
    f_out = D["fopen"] if exit_mode == "open" else D["f"]
    s_in = D["s_open"] if entry == "open" else D["s_close"]
    s_out = D["s_open"] if exit_mode == "open" else D["s_close"]

    recs, diag = [], []
    for i, d in enumerate(cal[:-max(HOLDINGS) - 1]):
        if start is not None and d < start:
            continue
        if end is not None and d > end:
            continue
        g = by_day.get(d)
        if g is None or len(g) < 25:
            continue
        e = cal[i + 1]
        ent_all = by_day.get(e)
        if ent_all is None:
            continue
        ent = ent_all.set_index("contract")
        if len(ent) < 20:
            continue
        g = g.assign(rank=g["resid_bp"].rank(method="first"))
        g["q"] = pd.qcut(g["rank"], 5, labels=False)
        adv_e_all = D["adv"].loc[e]
        pe_e_all = px_in.loc[e]
        iv_e_all = iv_in.loc[e]

        legs = {}
        for k in range(5):
            names = g.loc[g["q"] == k, "contract"].to_numpy()
            names = np.array([c for c in names if c in ent.index], dtype=object)
            if len(names) == 0:
                legs[k] = None
                continue
            E = ent.loc[names]
            a_e = adv_e_all.reindex(names).to_numpy(float)
            p_e = pe_e_all.reindex(names).to_numpy(float)
            iv_e = iv_e_all.reindex(names).to_numpy(float)
            ok = (a_e >= MIN_ADV) & np.isfinite(E["vega"].to_numpy(float)) \
                & (E["vega"].to_numpy(float) > 1e-6) & np.isfinite(p_e) & (p_e > 0) \
                & np.isfinite(iv_e)
            if max_open_move is not None and entry == "open":
                # 开盘价是当日第一笔成交，稀薄合约可能"跳"到明显失真的价位；把这类进场去掉
                # 做稳健性检查（不是主口径），看结论是否依赖开盘噪声。
                prev_px = D["px"].shift(1).loc[e].reindex(names).to_numpy(float)
                jump = np.abs(p_e / prev_px - 1.0)
                ok &= np.isfinite(jump) & (jump <= max_open_move)
            names, E, a_e, p_e, iv_e = names[ok], E[ok], a_e[ok], p_e[ok], iv_e[ok]
            if len(names) == 0:
                legs[k] = None
                continue
            legs[k] = {
                "names": names,
                "P_e": p_e,
                "iv_e": iv_e,
                "vega": E["vega"].to_numpy(float),
                "K": E["strike"].to_numpy(float),
                "expiry": E["expiry"].to_numpy(),
                "adv": a_e,
            }
        for h in HOLDINGS:
            j = i + 1 + h
            if j >= len(cal):
                continue
            x = cal[j]
            pnl = {lv: 0.0 for lv in LEVELS}
            qpnl = np.full(5, np.nan)
            n_names = 0
            notional = 0.0
            contracts_tot = 0.0
            pnl_iv = 0.0
            cost_tot = 0.0
            vega_tot = 0.0
            prem_tot = 0.0
            for k in range(5):
                L = legs.get(k)
                if L is None:
                    continue
                names = L["names"]
                P_e, iv_e, vega, K = L["P_e"], L["iv_e"], L["vega"], L["K"]
                P_x = px_out.loc[x].reindex(names).to_numpy(float)
                iv_x = D["iv"].loc[x].reindex(names).to_numpy(float)
                ex_idx = pd.DatetimeIndex(L["expiry"])
                F_e = f_in.loc[e].reindex(ex_idx).to_numpy(float)
                F_x = f_out.loc[x].reindex(ex_idx).to_numpy(float)
                S_e = float(s_in.get(e, np.nan))
                S_x = float(s_out.get(x, np.nan))
                tau_e = np.maximum((ex_idx - e).days / 365.0, 1e-6)
                call = np.array([typ_of[c] == "C" for c in names])
                delta = np.where(call,
                                 fwd_delta(iv_e, F_e, K, tau_e, True),
                                 fwd_delta(iv_e, F_e, K, tau_e, False))
                ok = np.isfinite(P_x) & np.isfinite(P_e) & np.isfinite(F_e) & np.isfinite(F_x) \
                    & np.isfinite(delta) & (P_x > 0)
                ok &= np.array([exp_of[c] > x for c in names])
                if hedge == "spot":
                    ok &= np.isfinite(S_e) & np.isfinite(S_x)
                if not ok.any():
                    continue
                names, P_e, P_x, vega, K, adv_i, iv_e, tau_e, F_e, F_x, delta, iv_x = (
                    names[ok], P_e[ok], P_x[ok], vega[ok], K[ok], L["adv"][ok],
                    iv_e[ok], tau_e[ok], F_e[ok], F_x[ok], delta[ok], iv_x[ok])
                if hedge == "spot":
                    unit_pnl = MULT * ((P_x - P_e) - delta * (S_x - S_e))
                else:
                    unit_pnl = MULT * ((P_x - P_e) - delta * (F_x - F_e))
                unit_fee = 2.0 * FEE_PER_CONTRACT
                hs_e = np.maximum(HALF_SPREAD_BPS * 1e-4 * P_e, TICK)
                hs_x = np.maximum(HALF_SPREAD_BPS * 1e-4 * P_x, TICK)
                unit_spread = MULT * (hs_e + hs_x)
                vega_px = bs_vega(F_e, K, iv_e, tau_e)
                okv = np.isfinite(vega_px) & (vega_px > 1e-5)
                if not okv.all():
                    names, P_e, P_x, K, adv_i, iv_e, iv_x = (
                        names[okv], P_e[okv], P_x[okv], K[okv], adv_i[okv],
                        iv_e[okv], iv_x[okv])
                    unit_pnl, unit_fee, unit_spread = (unit_pnl[okv], unit_fee[okv],
                                                       unit_spread[okv])
                    vega_px = vega_px[okv]
                N_leg = 0.5 * CAPITAL / h
                c = N_leg / (MULT * vega_px * np.sum(K / vega_px))
                # 单组权利金上限 50% 组合资金
                prem = float(np.sum(c * P_e * MULT))
                if prem > 0.5 * (CAPITAL / h):
                    c *= 0.5 * (CAPITAL / h) / prem
                c_int = np.maximum(np.round(c), 0.0)
                c_cap = np.maximum(np.minimum(c_int, PARTICIPATION * adv_i), 0.0)
                req = np.sum(c_cap * P_e * MULT) + MARGIN_RATE * np.sum(c_cap * K * MULT)
                scale = min(1.0, (CAPITAL / h) / req) if req > 0 else 1.0
                gross = float(np.sum(c * unit_pnl))
                fees = float(np.sum(c * unit_fee))
                spr = float(np.sum(c * unit_spread))
                g_int = float(np.sum(c_int * unit_pnl))
                f_int = float(np.sum(c_int * unit_fee))
                s_int = float(np.sum(c_int * unit_spread))
                g_cap = float(np.sum(c_cap * unit_pnl))
                f_cap = float(np.sum(c_cap * unit_fee))
                s_cap = float(np.sum(c_cap * unit_spread))
                qpnl[k] = gross
                pnl_iv_leg = float(np.sum(c * MULT * vega_px * (iv_x - iv_e)))
                if k in (0, 4):
                    sign = 1.0 if k == 0 else -1.0
                    pnl["L0"] += sign * gross
                    pnl["L1"] += sign * gross - fees
                    pnl["L2"] += sign * gross - fees - spr
                    pnl["L3"] += sign * g_int - f_int - s_int
                    pnl["L4"] += sign * g_cap - f_cap - s_cap
                    pnl["L5"] += scale * (sign * g_cap - f_cap - s_cap)
                    pnl_iv += sign * pnl_iv_leg
                    n_names += len(names)
                    notional += float(np.sum(c_cap * K * MULT))
                    contracts_tot += float(np.sum(c_cap))
                    cost_tot += f_cap + s_cap
                    vega_tot += float(np.sum(c_cap * vega_px * MULT))
                    prem_tot += float(np.sum(c_cap * P_e * MULT))
            if n_names < 6:      # 两边合计不足 6 个合约的退化 cohort 不计入
                continue
            recs.append({"trade_date": d, "entry_date": e, "exit_date": x, "h": h,
                         **{lv: pnl[lv] for lv in LEVELS},
                         **{f"q{k}": qpnl[k] for k in range(5)},
                         "n_names": n_names, "notional": notional,
                         "contracts": contracts_tot, "pnl_iv": pnl_iv,
                         "fees": cost_tot, "vega": vega_tot, "premium": prem_tot})
            diag.append({"trade_date": d, "h": h, "n_names": n_names,
                         "notional": notional, "contracts": contracts_tot})
    return pd.DataFrame(recs), pd.DataFrame(diag)


# ----------------------------------------------------------------------------- 统计
def nw_t(x, lags=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    mu = x.mean()
    d = x - mu
    g0 = np.dot(d, d) / n
    s = g0
    for l in range(1, lags + 1):
        if l >= n:
            break
        gl = np.dot(d[l:], d[:-l]) / n
        s += 2 * (1 - l / (lags + 1)) * gl
    return mu / np.sqrt(max(s, 1e-18) / n)


def max_dd(cum):
    peak = np.maximum.accumulate(cum)
    return float(np.min(cum - peak))


def summarise(daily, trade):
    rows = []
    for h in HOLDINGS:
        for lv in LEVELS:
            r = daily[(h, lv)]
            r = r[np.isfinite(r)]
            if len(r) < 20:
                continue
            mu, sd = r.mean(), r.std(ddof=1)
            sharpe = mu / sd * np.sqrt(252) if sd > 0 else np.nan
            cum = np.cumsum(r)
            rows.append({"h": h, "level": lv, "n_days": len(r),
                         "mean_bp": mu * 1e4, "ann_return_pct": mu * 252 * 100,
                         "ann_vol_pct": sd * np.sqrt(252) * 100,
                         "sharpe": sharpe, "nw_t": nw_t(r),
                         "hit_rate": float((r > 0).mean()),
                         "max_dd_pct": max_dd(cum) * 100,
                         "total_pct": cum[-1] * 100})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--entry", choices=["close", "open"], default="close")
    ap.add_argument("--exit", choices=["close", "open"], default="close")
    ap.add_argument("--hedge", choices=["fwd", "spot"], default="fwd")
    ap.add_argument("--max-open-move", type=float, default=None,
                    help="仅 entry=open：剔除开盘价相对前收盘变动超过该比例的进场（稳健性）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    t0 = time.time()
    q, par = load_inputs(args.entry)
    D = build_panels(q, args.entry, args.exit)
    print(f"[data] quotes={len(q):,} days={q.trade_date.nunique()} contracts={D['px'].shape[1]}")
    print(f"[spec] entry={args.entry} exit={args.exit} hedge={args.hedge} tag={args.tag!r}")

    start = pd.Timestamp(args.start) if args.start else None
    end = pd.Timestamp(args.end) if args.end else None
    trades, diag = run_backtest(q, D, args.entry, args.exit, args.hedge, start, end,
                               args.max_open_move)
    print(f"[bt] cohorts={len(trades):,} runtime={time.time()-t0:.1f}s")
    trades.to_csv(TAB / f"stage4{tag}_cohorts.csv", index=False, encoding="utf-8-sig")
    for h in HOLDINGS:
        s = trades[trades["h"] == h]
        if len(s) == 0:
            continue
        be = (s["fees"] / s["vega"].replace(0, np.nan)).median() * 1e4
        print(f"[diag] h={h:2d} names={s.n_names.mean():5.1f} notional={s.notional.mean():10,.0f} "
              f"fees/cohort={s.fees.mean():7,.0f} vega/cohort={s.vega.mean():8,.0f} "
              f"breakeven={be:7.0f}bp pnl_iv={s.pnl_iv.mean():7.1f}")

    cal = pd.DatetimeIndex(np.sort(q["trade_date"].unique()))
    if len(trades) == 0:
        raise SystemExit("no trades generated")
    lo = cal.get_loc(trades["trade_date"].min())
    hi = cal.get_loc(trades["exit_date"].max())
    dates = cal[lo:hi + 1]
    daily = {}
    for h in HOLDINGS:
        arr = {lv: np.zeros(len(cal)) for lv in LEVELS}
        sub = trades[trades["h"] == h]
        for _, r in sub.iterrows():
            i = cal.get_loc(r["exit_date"])
            # 收益线性摊到持有期 (entry, exit]
            a = cal.get_loc(r["entry_date"]) + 1
            for lv in LEVELS:
                arr[lv][a:i + 1] += r[lv] / h / CAPITAL
        for lv in LEVELS:
            daily[(h, lv)] = arr[lv][lo:hi + 1]
    daily_df = pd.DataFrame({"trade_date": dates})
    for (h, lv), arr in daily.items():
        daily_df[f"h{h}_{lv}"] = arr
    daily_df.to_csv(TAB / f"stage4{tag}_daily_returns.csv", index=False, encoding="utf-8-sig")

    summ = summarise(daily, trades)
    summ.to_csv(TAB / f"stage4{tag}_summary.csv", index=False, encoding="utf-8-sig")

    # 分位收益
    qrows = []
    for h in HOLDINGS:
        sub = trades[trades["h"] == h]
        for k in range(5):
            s = sub[f"q{k}"].dropna()
            qrows.append({"h": h, "quintile": k + 1, "mean_pnl_yuan": s.mean(),
                          "ann_pct_of_capital": s.mean() * 252 / h / CAPITAL * 100,
                          "n": len(s)})
    pd.DataFrame(qrows).to_csv(TAB / f"stage4{tag}_quintiles.csv", index=False,
                               encoding="utf-8-sig")

    # 成本归因
    crow = []
    for h in HOLDINGS:
        sub = trades[trades["h"] == h]
        tot = sub["L0"].sum()
        row = {"h": h, "L0_yuan": tot}
        prev = tot
        for lv in LEVELS[1:]:
            row[f"{lv}_delta_yuan"] = sub[lv].sum() - prev
            prev = sub[lv].sum()
        row["L5_yuan"] = sub["L5"].sum()
        crow.append(row)
    pd.DataFrame(crow).to_csv(TAB / f"stage4{tag}_cost_attribution.csv", index=False,
                              encoding="utf-8-sig")

    dsum = diag.groupby("h").agg(n_days=("trade_date", "nunique"),
                                 names_mean=("n_names", "mean"),
                                 notional_mean=("notional", "mean"),
                                 contracts_mean=("contracts", "mean")).reset_index()
    dsum.to_csv(TAB / f"stage4{tag}_diagnostics.csv", index=False, encoding="utf-8-sig")

    out = {"runtime_s": round(time.time() - t0, 1), "n_cohorts": len(trades),
           "entry": args.entry, "exit": args.exit, "hedge": args.hedge,
           "start": str(start), "end": str(end)}
    print(json.dumps(out, indent=2))
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
