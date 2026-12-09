#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段五：波动率风险溢价（VRP）——月度卖出平值跨式，Δ 每日对冲。

设计（与阶段四刻意区分的三点）
------------------------------
1. 频率：每 21 个交易日建一次仓、持有 20 个交易日（非重叠），**换手从 252 次/年降到 12 次/年**，
   这是本阶段唯一真正改变「成本 / vega」比的结构性变量。
2. 信号：用 SVI 曲面在 k=0 处取总方差、按 T 线性插值出 30 天 ATM IV，再减 20 日已实现波动。
   曲面在这里是**状态变量提取器**，不是 alpha 来源（阶段四已证明后者不成立）。
3. 对冲：持有期内每日按 sticky-strike 的 BS Δ 用 50ETF 收盘价对冲，只赌波动率不赌方向；
   期权腿在收盘价上成交（月度策略上"开盘 vs 收盘"差一天，可忽略；开盘口径见阶段四）。

输出
----
results/tables/stage5_signal.csv    逐日 IV30 / RV20 / VRP
results/tables/stage5_trades.csv    逐笔交易（含 L0..L5）
results/tables/stage5_summary.csv   年化/Sharpe/回撤/胜率，按信号分档
results/tables/stage5_by_year.csv   逐年
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
CACHE = ROOT / "cache"

MULT = 10_000.0
CAPITAL = 1_000_000.0
FEE_PER_CONTRACT = 1.6 + 0.3 + 2.0
HALF_SPREAD_BPS = 25.0
TICK = 0.0001
MARGIN_RATE = 0.12
PARTICIPATION = 0.10
HOLD = 20
STEP = 21
T_TARGET = 30.0 / 365.0
VEGA_TARGET = 1000.0      # 元 / 波动率点，约 0.1% 资金 / 1 个波动率点
TAU_MIN = 25.0 / 365.0


def log(m):
    print(m, flush=True)


# ------------------------------------------------------------------ 数据
def load_close_chain() -> pd.DataFrame:
    """(day, expiry, strike, cp) -> close，含 ITM 腿（cleaned 数据只有 OTM）。"""
    contracts = pd.read_csv(CACHE / "contracts.csv", parse_dates=["expiry"])
    contracts["root"] = contracts["root"].astype(str).str.zfill(6)
    ctr = contracts[contracts["root"] == "510050"][
        ["contract_id", "security_id", "strike", "expiry", "cp"]].copy()
    ctr["security_id"] = ctr["security_id"].astype(int)

    frames = [pd.read_parquet(f, columns=["SECURITY_ID", "CONTRACT_ID", "trade_date"])
              for f in sorted((CACHE / "universe").glob("*.parquet"))]
    univ = pd.concat(frames, ignore_index=True).rename(
        columns={"SECURITY_ID": "security_id", "CONTRACT_ID": "contract_id"})
    univ["security_id"] = univ["security_id"].astype(int)
    univ["trade_date"] = pd.to_datetime(univ["trade_date"])
    univ = univ.merge(ctr, on=["contract_id", "security_id"], how="inner")

    px = []
    for f in sorted((CACHE / "ohlc").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["date", "close", "volume"])
        d["security_id"] = int(f.stem)
        px.append(d)
    px = pd.concat(px, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    px = px.drop_duplicates(subset=["security_id", "date"], keep="first")

    m = univ.merge(px, left_on=["security_id", "trade_date"], right_on=["security_id", "date"],
                   how="inner")
    m = m.drop_duplicates(subset=["trade_date", "security_id"], keep="first")
    return m[["trade_date", "expiry", "strike", "cp", "close", "volume"]]


def load_params() -> pd.DataFrame:
    p = pd.read_csv(TAB / "svi_calibrated_params.csv", parse_dates=["trade_date", "expiry"])
    p = p[p["status"].eq("ok")].copy()
    p["w0"] = p["a"] + p["b"] * (p["rho"] * (-p["m"]) + np.sqrt(p["m"] ** 2 + p["sigma"] ** 2))
    p["iv0"] = np.sqrt(p["w0"] / p["t"])
    return p[["trade_date", "expiry", "t", "w0", "iv0"]]


def load_signal() -> pd.DataFrame:
    p = load_params()

    def interp(g):
        g = g.sort_values("t")
        t, w = g["t"].to_numpy(), g["w0"].to_numpy()
        if len(t) < 2 or t.min() > T_TARGET or t.max() < T_TARGET:
            return np.nan
        j = np.searchsorted(t, T_TARGET)
        return float(w[j - 1] + (w[j] - w[j - 1]) * (T_TARGET - t[j - 1]) / (t[j] - t[j - 1]))

    w30 = p.groupby("trade_date").apply(interp, include_groups=False).rename("w30").to_frame()
    w30["iv30"] = np.sqrt(w30["w30"] / T_TARGET)

    etf = pd.read_parquet(CACHE / "underlying_510050.parquet")
    etf["date"] = pd.to_datetime(etf["date"])
    etf = etf.drop_duplicates("date").set_index("date").sort_index()
    r = np.log(etf["close"]).diff()
    w30 = w30.join((r.rolling(20).std() * np.sqrt(252)).rename("rv20"))
    w30 = w30.join((r[::-1].rolling(20).std()[::-1].shift(-20) * np.sqrt(252)).rename("rv20_fwd"))
    w30 = w30.join(etf[["open", "close"]].rename(columns={"open": "s_open", "close": "s_close"}))
    w30["vrp"] = w30["iv30"] - w30["rv20"]
    return w30.dropna(subset=["iv30"])


def bs_vega_point(F, K, iv, tau):
    """Black-76 vega：元 / 1 个波动率点 / 张。"""
    if not (F > 0 and K > 0 and iv > 0 and tau > 0):
        return np.nan
    d1 = (np.log(F / K) + 0.5 * iv ** 2 * tau) / (iv * np.sqrt(tau))
    return F * np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * np.sqrt(tau) * MULT * 0.01


def straddle_delta(S, K, iv, tau):
    if tau <= 0 or iv <= 0 or S <= 0:
        return 0.0
    d1 = (np.log(S / K) + 0.5 * iv ** 2 * tau) / (iv * np.sqrt(tau))
    return 2.0 * float(ndtr(d1)) - 1.0


# ------------------------------------------------------------------ 回测
def run(sig: pd.DataFrame, p: pd.DataFrame, ch: pd.DataFrame) -> pd.DataFrame:
    # 同一 (日, 到期, 行权价, 类型) 可能因除息重编码出现两条记录，取最后一条即可
    P, V = {}, {}
    for r in ch.itertuples():
        P[(r.trade_date, r.expiry, r.strike, r.cp)] = r.close
        V[(r.trade_date, r.expiry, r.strike, r.cp)] = r.volume
    days = pd.DatetimeIndex(sorted(set(sig.index) & set(ch["trade_date"].unique())))
    pmap = p.set_index(["trade_date", "expiry"])
    rows = []
    for i in range(0, len(days) - HOLD - 2, STEP):
        d = days[i]
        if d not in pmap.index.get_level_values(0):
            continue
        pe = pmap.loc[d]
        pe = pe[pe["t"] >= TAU_MIN]
        if pe.empty:
            continue
        # 到期候选：|t-30d| 最近的三个，逐个尝试（首个不可成交就换下一个）
        cands = (pe["t"] - T_TARGET).abs().sort_values().index[:3]
        chosen = None
        for expiry in cands:
            e, x0 = days[i + 1], days[i + 1 + HOLD]
            tau_e = (expiry - e).days / 365.0
            if tau_e < 21 / 365.0:
                continue
            ks = ch[(ch["trade_date"] == e) & (ch["expiry"] == expiry)]["strike"].unique()
            if len(ks) == 0:
                continue
            F_e = FWD.get((e, expiry), np.nan)
            if not np.isfinite(F_e):
                F_e = float(sig["s_close"].get(e, np.nan))
            if not np.isfinite(F_e):
                continue
            K = float(ks[np.argmin(np.abs(ks - F_e))])
            pc_e, pp_e = P.get((e, expiry, K, "C")), P.get((e, expiry, K, "P"))
            if None in (pc_e, pp_e) or min(pc_e, pp_e) <= 0:
                continue
            # 平仓日：从 e+20 起最多顺延 5 个交易日，取第一个双腿都有价格的日子
            for x in days[i + 1 + HOLD: i + 1 + HOLD + 5]:
                pc_x, pp_x = P.get((x, expiry, K, "C")), P.get((x, expiry, K, "P"))
                if None in (pc_x, pp_x) or min(pc_x, pp_x) <= 0:
                    continue
                if x >= expiry:
                    continue
                chosen = (expiry, e, x, tau_e, F_e, K, pc_e, pp_e, pc_x, pp_x)
                break
            if chosen is not None:
                break
        if chosen is None:
            continue
        expiry, e, x, tau_e, F_e, K, pc_e, pp_e, pc_x, pp_x = chosen
        S = sig["s_close"]
        iv_e = float(pe.loc[expiry, "iv0"])
        vp = bs_vega_point(F_e, K, iv_e, tau_e)
        if not np.isfinite(vp) or vp <= 1:
            continue
        N = VEGA_TARGET / vp
        prem = N * MULT * (pc_e + pp_e)
        # 每日 Δ 对冲：组合 = 空跨式 + h 张现货，h = Δ_straddle 才中性，故对冲损益 = +Δ·ΔS
        hedge = 0.0
        seg = S.loc[e:x]
        for j in range(len(seg) - 1):
            tt = seg.index[j]
            tau_t = (expiry - tt).days / 365.0
            dlt = straddle_delta(float(seg.iloc[j]), K, iv_e, tau_t)
            hedge += dlt * (float(seg.iloc[j + 1]) - float(seg.iloc[j])) * MULT * N
        opt_pnl = N * MULT * ((pc_e + pp_e) - (pc_x + pp_x))
        gross = opt_pnl + hedge
        fees = 4.0 * N * FEE_PER_CONTRACT
        hs_e = max(HALF_SPREAD_BPS * 1e-4 * pc_e, TICK) + max(HALF_SPREAD_BPS * 1e-4 * pp_e, TICK)
        hs_x = max(HALF_SPREAD_BPS * 1e-4 * pc_x, TICK) + max(HALF_SPREAD_BPS * 1e-4 * pp_x, TICK)
        spread = N * MULT * (hs_e + hs_x)
        N_int = float(np.round(N))
        gross_int = gross / N * N_int if N > 0 else 0.0
        fees_int = 4.0 * N_int * FEE_PER_CONTRACT
        spread_int = spread / N * N_int if N > 0 else 0.0
        adv = float(min(V.get((e, expiry, K, "C"), 0), V.get((e, expiry, K, "P"), 0)))
        N_cap = float(max(min(N_int, PARTICIPATION * adv), 0.0))
        gross_cap = gross / N * N_cap if N > 0 else 0.0
        fees_cap = 4.0 * N_cap * FEE_PER_CONTRACT
        spread_cap = spread / N * N_cap if N > 0 else 0.0
        margin = MARGIN_RATE * K * MULT * N_cap
        scale = min(1.0, CAPITAL / margin) if margin > 0 else 0.0
        rows.append(dict(signal_date=d, entry_date=e, exit_date=x, expiry=expiry, strike=K,
                         tau_e=tau_e, iv_e=iv_e, vega_point=vp, contracts=N, premium=prem,
                         vrp=float(sig.loc[d, "vrp"]), iv30=float(sig.loc[d, "iv30"]),
                         rv20=float(sig.loc[d, "rv20"]),
                         opt_pnl=opt_pnl, hedge_pnl=hedge,
                         L0=gross, L1=gross - fees, L2=gross - fees - spread,
                         L3=gross_int - fees_int - spread_int,
                         L4=gross_cap - fees_cap - spread_cap,
                         L5=scale * (gross_cap - fees_cap - spread_cap),
                         fees=fees, spread=spread, contracts_int=N_int, contracts_cap=N_cap,
                         margin=margin, scale=scale))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 统计
FWD = {}


def stats(r: pd.Series, per_year: int = 12) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 6:
        return {}
    mu, sd = r.mean(), r.std(ddof=1)
    cum = r.cumsum()
    dd = float((cum - np.maximum.accumulate(cum)).min())
    return dict(n=len(r), ann_return_pct=mu * per_year * 100,
                ann_vol_pct=sd * np.sqrt(per_year) * 100,
                sharpe=mu / sd * np.sqrt(per_year) if sd > 0 else np.nan,
                hit=float((r > 0).mean()), max_dd_pct=dd * 100,
                worst_pct=float(r.min()) * 100, best_pct=float(r.max()) * 100)


def main():
    global FWD
    ch = load_close_chain()
    p = load_params()
    sig = load_signal()
    sd = pd.read_csv(TAB / "structure_diagnostics.csv", parse_dates=["trade_date", "expiry"])
    FWD = {(r.trade_date, r.expiry): float(r.forward) for r in sd.itertuples()
           if np.isfinite(r.forward)}

    log(f"[data] chain={len(ch):,} params={len(p):,} signal-days={len(sig)}")
    sig.to_csv(TAB / "stage5_signal.csv", encoding="utf-8-sig")

    tr = run(sig, p, ch)
    tr.to_csv(TAB / "stage5_trades.csv", index=False, encoding="utf-8-sig")
    log(f"[bt] trades={len(tr)}")

    tr["period_ret"] = tr["L2"] / CAPITAL
    tr = tr.sort_values("entry_date").reset_index(drop=True)
    years = (pd.to_datetime(tr["exit_date"]).max()
             - pd.to_datetime(tr["entry_date"]).min()).days / 365.25
    # 事前可知的分档阈值：扩张中位数（只用此前的交易），避免"全样本中位数"的样本内偏差
    tr["vrp_thr_expanding"] = tr["vrp"].expanding(24).median().shift(1)
    rows = []
    for lvl in ("L0", "L1", "L2", "L3", "L4", "L5"):
        s = stats(tr[lvl] / CAPITAL)
        s["ann_cal_pct"] = tr[lvl].sum() / CAPITAL / years * 100     # 日历年化（含空仓时段）
        rows.append(dict(subset="all", level=lvl, **s))
    for name, mask in (("vrp>0", tr["vrp"] > 0),
                       ("vrp>median(全样本, 样本内)", tr["vrp"] > tr["vrp"].median()),
                       ("vrp>扩张中位数(可交易)", tr["vrp"] > tr["vrp_thr_expanding"]),
                       ("vrp<=0", tr["vrp"] <= 0)):
        for lvl in ("L0", "L2"):
            s = stats(tr.loc[mask, lvl] / CAPITAL)
            rows.append(dict(subset=name, level=lvl, **s))
    summ = pd.DataFrame(rows)
    summ.to_csv(TAB / "stage5_summary.csv", index=False, encoding="utf-8-sig")

    tr["year"] = pd.to_datetime(tr["exit_date"]).dt.year
    by = tr.groupby("year").agg(n=("L2", "size"), L0=("L0", "sum"), L2=("L2", "sum"),
                                avg_vrp=("vrp", "mean"))
    by["L0_pct"] = by["L0"] / CAPITAL * 100
    by["L2_pct"] = by["L2"] / CAPITAL * 100
    by.to_csv(TAB / "stage5_by_year.csv", encoding="utf-8-sig")

    print(summ.round(2).to_string(index=False))
    print()
    print(by.round(2).to_string())
    print()
    print("worst 5 trades:")
    print(tr.nsmallest(5, "L2")[["entry_date", "exit_date", "vrp", "L2", "opt_pnl",
                                 "hedge_pnl"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
