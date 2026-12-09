#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 4 路径一检查：开盘执行的证据链（收敛拆分、开盘 IV 溢价、盘口可得性）。

产出
----
results/tables/stage4_open_convergence.csv   残差收敛在 d 收盘 / e 开盘 / e 收盘三段上的分解
results/tables/stage4_open_premium.csv       开盘 IV 相对同日收盘 IV 的溢价（按货币性/权利金）
results/tables/stage4_open_forward_check.csv 开盘远期的两种独立估计对比（平价 vs ETF 隔夜缩放）
results/tables/bidask_availability.csv       各数据端点是否有历史买卖盘
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
CACHE = ROOT / "cache"


def ckey(df):
    return (df["expiry"].dt.strftime("%Y%m%d") + "_" +
            df["strike"].map(lambda x: f"{x:.4f}") + "_" + df["option_type"])


def load():
    q = pd.read_csv(TAB / "cleaned_option_surface_data.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    q["contract"] = ckey(q)
    p = pd.read_csv(TAB / "svi_calibrated_params.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    p = p[p["status"].eq("ok")][["trade_date", "expiry", "t", "a", "b", "rho", "m", "sigma"]]
    q = q.merge(p, on=["trade_date", "expiry"], how="inner")
    km = q["k"] - q["m"]
    w = q["a"] + q["b"] * (q["rho"] * km + np.sqrt(km ** 2 + q["sigma"] ** 2))
    q["resid"] = (q["iv"] - np.sqrt(np.maximum(w, 1e-12) / q["t"])) * 1e4
    q["F_close"] = q["strike"] / np.exp(q["k"])

    o = pd.read_parquet(CACHE / "open_snapshot.parquet")
    o["contract"] = ckey(o)
    return q, p, o


# ------------------------------------------------------------------ 收敛分解
def convergence(q, p, o):
    cal = pd.DatetimeIndex(np.sort(q["trade_date"].unique()))
    pmap = p.set_index(["trade_date", "expiry"])
    close_by_day = {d: g.set_index("contract")["resid"] for d, g in q.groupby("trade_date")}
    rows = []
    for i in range(len(cal) - 6):
        d, e = cal[i], cal[i + 1]
        if d not in pmap.index.get_level_values(0):
            continue
        pe = pmap.loc[d]
        oe = o[o["trade_date"] == e]
        if len(oe) < 25:
            continue
        m = oe.merge(pe.reset_index(), on="expiry", how="inner", suffixes=("", "_p"))
        km_o = m["k_open"] - m["m"]
        w_o = m["a"] + m["b"] * (m["rho"] * km_o + np.sqrt(km_o ** 2 + m["sigma"] ** 2))
        m["resid_open"] = (m["iv_open"] - np.sqrt(np.maximum(w_o, 1e-12) / m["t"])) * 1e4
        ro = m.set_index("contract")["resid_open"].dropna()
        rd = close_by_day[d].dropna()
        rc = close_by_day[e].dropna()
        if len(rd) < 25:
            continue
        qq = pd.qcut(rd.rank(method="first"), 5, labels=False)
        for k in (0, 4):
            nm = rd.index[qq == k]
            rows.append(dict(trade_date=d, quintile=k + 1,
                             d_to_open=float((ro.reindex(nm) - rd.reindex(nm)).dropna().mean()),
                             open_to_close=float((rc.reindex(nm) - ro.reindex(nm)).dropna().mean()),
                             d_to_close=float((rc.reindex(nm) - rd.reindex(nm)).dropna().mean()),
                             n=len(nm)))
    df = pd.DataFrame(rows)
    g = df.groupby("quintile")[["d_to_open", "open_to_close", "d_to_close"]].mean()
    spread = (g.loc[1] - g.loc[5]).rename("Q1_minus_Q5").to_frame().T
    spread.insert(0, "quintile", "Q1-Q5")
    out = pd.concat([g.reset_index(), spread], ignore_index=True)
    out.to_csv(TAB / "stage4_open_convergence.csv", index=False, encoding="utf-8-sig")
    return out, df


# ------------------------------------------------------------------ 开盘 IV 溢价
def premium(q, o):
    cl = q.set_index(["trade_date", "contract"])["iv"]
    o = o.copy()
    o["iv_close"] = cl.reindex(pd.MultiIndex.from_arrays([o["trade_date"], o["contract"]])).to_numpy()
    o["prem_bp"] = (o["iv_open"] - o["iv_close"]) * 1e4
    o["k_bucket"] = pd.cut(o["k_open"], [-1, -.2, -.05, .05, .2, 1],
                           labels=["k<-0.2", "-0.2..-0.05", "-0.05..0.05", "0.05..0.2", "k>0.2"])
    o["prem_bucket"] = pd.cut(o["open"], [0, .005, .01, .03, .1, 1],
                              labels=["<0.005", "0.005-0.01", "0.01-0.03", "0.03-0.1", ">0.1"])
    rows = []
    for name, col in (("moneyness", "k_bucket"), ("premium", "prem_bucket")):
        g = o.groupby(col, observed=True)["prem_bp"].agg(["count", "mean", "median",
                                                          lambda s: s.quantile(.25),
                                                          lambda s: s.quantile(.75)])
        g.columns = ["n", "mean_bp", "median_bp", "p25", "p75"]
        g = g.reset_index().rename(columns={col: "bucket"})
        g.insert(0, "dimension", name)
        rows.append(g)
    allg = pd.DataFrame([dict(dimension="all", bucket="all", n=len(o),
                              mean_bp=o["prem_bp"].mean(), median_bp=o["prem_bp"].median(),
                              p25=o["prem_bp"].quantile(.25), p75=o["prem_bp"].quantile(.75))])
    out = pd.concat([allg] + rows, ignore_index=True)
    out.to_csv(TAB / "stage4_open_premium.csv", index=False, encoding="utf-8-sig")
    return out


# ------------------------------------------------------------------ 开盘远期一致性
def forward_check(q, o):
    cal = pd.DatetimeIndex(np.sort(q["trade_date"].unique()))
    prev = pd.Series(cal[1:], index=cal[:-1])
    fd = (q.groupby(["trade_date", "expiry"])["F_close"].median().rename("Fd").reset_index())
    fd["d"] = prev.reindex(fd["trade_date"]).to_numpy()
    etf = pd.read_parquet(CACHE / "underlying_510050.parquet")
    etf["date"] = pd.to_datetime(etf["date"])
    etf = etf.drop_duplicates("date").set_index("date")[["open", "close"]]

    m = o.merge(fd.dropna(subset=["d"]), on=["trade_date", "expiry"], how="inner")
    m["S_open"] = etf["open"].reindex(m["trade_date"]).to_numpy()
    m["S_close_d"] = etf["close"].reindex(m["d"]).to_numpy()
    m = m[m["F_open"].notna() & m["S_open"].notna() & m["S_close_d"].notna()]
    m["F_etf"] = m["Fd"] * m["S_open"] / m["S_close_d"]
    m["diff_bp"] = (m["F_open"] / m["F_etf"] - 1.0) * 1e4
    m["iv_diff_bp"] = _iv_gap(m)
    rows = []
    for lbl, s in (("forward", m["diff_bp"]), ("iv", m["iv_diff_bp"])):
        rows.append(dict(metric=lbl, n=int(s.notna().sum()), mean=float(s.mean()),
                         median=float(s.median()), p10=float(s.quantile(.1)),
                         p90=float(s.quantile(.9)),
                         share_abs_gt_50bp=float((s.abs() > 50).mean() * 100)))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "stage4_open_forward_check.csv", index=False, encoding="utf-8-sig")
    return out


def _iv_gap(m):
    """同一开盘价下，F 的两种估计带来的 IV 差异（bp）。"""
    from scipy.special import ndtr

    def iv(price, F, D, K, tau, cp):
        pn = price / (F * D)
        k = np.log(K / F)
        lo, hi = np.full(len(price), 1e-6), np.full(len(price), 9.0)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            sw = np.sqrt(mid)
            d1 = -k / sw + 0.5 * sw
            d2 = d1 - sw
            c = ndtr(d1) - np.exp(k) * ndtr(d2)
            qq = np.exp(k) * ndtr(-d2) - ndtr(-d1)
            val = np.where(cp == "C", c, qq)
            hi = np.where(val > pn, mid, hi)
            lo = np.where(val > pn, lo, mid)
        return np.sqrt(0.5 * (lo + hi) / tau)

    tau = m["tau"].to_numpy(float)
    K = m["strike"].to_numpy(float)
    cp = m["option_type"].to_numpy()
    px = m["open"].to_numpy(float)
    a = iv(px, m["F_open"].to_numpy(float), m["D_open"].to_numpy(float), K, tau, cp)
    b = iv(px, m["F_etf"].to_numpy(float), m["D_open"].to_numpy(float), K, tau, cp)
    return pd.Series((a - b) * 1e4, index=m.index)


# ------------------------------------------------------------------ 盘口可得性
def bidask_audit() -> pd.DataFrame:
    """逐端点确认：历史数据里到底有没有买卖盘。"""
    rows = []
    try:
        import akshare as ak
    except Exception:  # noqa: BLE001
        return pd.DataFrame([dict(endpoint="akshare", verdict="not installed")])

    probes = [
        ("option_risk_indicator_sse(date)", "2016-01-04 起逐日", "SSE 每日风险指标"),
        ("option_sse_daily_sina(symbol)", "合约全生命周期", "Sina 逐合约日线"),
        ("option_current_day_sse()", "仅当日", "SSE 当日合约表"),
    ]
    for name, hist, label in probes:
        entry = dict(endpoint=name, history=hist, source=label, has_bid_ask=None,
                     fields="", note="", verdict="")
        try:
            fn_name = name.split("(")[0]
            fn = getattr(ak, fn_name)
            if fn_name == "option_sse_daily_sina":
                df = fn(symbol="10002222")
            elif fn_name == "option_risk_indicator_sse":
                df = fn(date="20160105")
            else:
                df = fn()
            cols = [str(c) for c in df.columns]
            entry["fields"] = ",".join(cols[:12])
            entry["has_bid_ask"] = any(("买价" in c) or ("卖价" in c) or ("申买" in c)
                                       or ("申卖" in c) for c in cols)
            entry["row_count"] = len(df)
            entry["verdict"] = "有买卖盘字段" if entry["has_bid_ask"] else "无买卖盘字段"
        except Exception as e:  # noqa: BLE001
            entry["note"] = f"call failed: {type(e).__name__}: {str(e)[:80]}"
            entry["verdict"] = "不可用"
        rows.append(entry)

    # 唯一带买卖盘的端点：新浪实时 T 型报价（hq.sinajs.cn/list=CON_OP_<code>）。
    # 字段表见 akshare/option/option_finance_sina.py::option_sse_spot_price_sina ——
    # 买量/买价/最新价/卖价/卖量/持仓量/...，接口没有日期参数，只有"此刻"。
    rows.append(dict(endpoint="option_sse_spot_price_sina(symbol)", history="仅当前快照",
                     source="Sina 实时 CON_OP 行情", has_bid_ask=True,
                     fields="买量,买价,最新价,卖价,卖量,持仓量,涨幅,行权价,昨收价",
                     note="无 date 参数；实测返回单行长表（字段/值）",
                     verdict="有盘口，但只有实时，无法回溯历史"))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "bidask_availability.csv", index=False, encoding="utf-8-sig")
    return out


def main():
    q, p, o = load()
    conv, raw = convergence(q, p, o)
    prem = premium(q, o)
    fchk = forward_check(q, o)
    ba = bidask_audit()

    print("== 收敛分解（bp）")
    print(conv.round(2).to_string(index=False))
    print("\n== 开盘 IV 溢价（bp）")
    print(prem.round(1).to_string(index=False))
    print("\n== 开盘远期一致性")
    print(fchk.round(1).to_string(index=False))
    print("\n== 盘口可得性")
    print(ba.to_string(index=False))

    s = conv.set_index("quintile")
    out = dict(
        spread_d_to_close=float(s.loc["Q1-Q5", "d_to_close"]),
        spread_d_to_open=float(s.loc["Q1-Q5", "d_to_open"]),
        spread_open_to_close=float(s.loc["Q1-Q5", "open_to_close"]),
        share_before_open=float(s.loc["Q1-Q5", "d_to_open"] / s.loc["Q1-Q5", "d_to_close"]),
        premium_median_bp=float(prem.loc[0, "median_bp"]),
        n_cohort_days=int(raw.trade_date.nunique()),
    )
    (ROOT / "results" / "meta" / "stage4_open_checks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
