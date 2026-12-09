# -*- coding: utf-8 -*-
"""Stage 2, part B: turn the checkpointed fits into the final diagnostic tables.

``run_stage2_calibration.py`` writes one row per slice and already reports butterfly
arbitrage on three strike windows.  Calendar arbitrage needs the same treatment, but it is
a *pair* property and 6.8k pairs x 3 windows of root-finding is slow enough to keep out of
the fitting loop.  This script recomputes crossedness at three windows from the checkpoint
and rewrites the summary with all of them side by side, so the headline number cannot be
read without seeing how much of it lives outside the quoted strikes.

Outputs
-------
    tables/calendar_arbitrage_pairs.csv        per pair, crossedness at 3 windows
    tables/no_arbitrage_violation_summary.csv  headline rates, all windows
    tables/calibration_error_summary.csv       RMSE distribution by tenor / period
    reports/stage2_calibration.md              the human-readable stage summary

Usage
-----
    python src/build_stage2_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import svi_calibration as SC  # noqa: E402

ROOT = SRC.parent
TAB = ROOT / "results" / "tables"
REP = ROOT / "reports"
REP.mkdir(parents=True, exist_ok=True)

CAL_WINDOWS = {"inrange": None, "k1": 1.0, "k3": 3.0}


def window_of(day, windows: dict) -> str:
    d = pd.Timestamp(day).normalize()
    for name, w in windows.get("regimes", {}).items():
        if pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]):
            return name
    for name in ("anchor", "oos"):
        w = windows.get(name)
        if w and pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]):
            return name
    return "outside"


def period_of(day, windows: dict) -> str:
    d = pd.Timestamp(day).normalize()
    w = windows.get("anchor")
    return "anchor" if w and pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]) else "oos"


def crossedness_three(p_short, p_long, kr_short, kr_long) -> dict:
    out = {}
    for name, half in CAL_WINDOWS.items():
        if half is None:
            lo, hi = max(kr_short[0], kr_long[0]), min(kr_short[1], kr_long[1])
            if hi - lo <= 0.05:
                out[f"crossedness_{name}"] = np.nan
                continue
            out[f"crossedness_{name}"] = SC.crossedness(
                p_short, p_long, kmin=lo, kmax=hi, clamp=(lo, hi))
        else:
            out[f"crossedness_{name}"] = SC.crossedness(
                p_short, p_long, kmin=-half, kmax=half, clamp=(-half, half))
    return out


def main() -> None:
    import yaml
    proto = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
    wins = proto["windows"]

    p = pd.read_parquet(TAB / "_raw_fits.parquet")
    p = p[p["status"] == "ok"].copy()
    for c in ("trade_date", "expiry"):
        p[c] = pd.to_datetime(p[c])
    print(f"[load] {len(p):,} slices", flush=True)

    # ---------------------------------------------------------------- calendar pairs
    rows = []
    for (day, model), g in p.groupby(["trade_date", "model"], sort=True):
        g = g.sort_values("expiry").reset_index(drop=True)
        for i in range(len(g) - 1):
            s, l = g.loc[i], g.loc[i + 1]
            cs = crossedness_three(
                (s.a, s.b, s.rho, s.m, s.sigma), (l.a, l.b, l.rho, l.m, l.sigma),
                (s.k_min, s.k_max), (l.k_min, l.k_max))
            rows.append(dict(trade_date=day, model=model,
                             expiry_short=s.expiry, expiry_long=l.expiry,
                             tau_short=s.t, tau_long=l.t,
                             overlap=min(s.k_max, l.k_max) - max(s.k_min, l.k_min),
                             **cs))
    pairs = pd.DataFrame(rows)
    for name in CAL_WINDOWS:
        pairs[f"calendar_ok_{name}"] = pairs[f"crossedness_{name}"] <= 1e-6
    pairs.to_csv(TAB / "calendar_arbitrage_pairs.csv", index=False)
    print(f"[cal] {len(pairs):,} adjacent pairs", flush=True)

    # ---------------------------------------------------------------- attach to slices
    p["pair_index"] = p.groupby(["trade_date", "model"]).cumcount()
    pairs_idx = pairs.copy()
    pairs_idx["pair_index"] = pairs_idx.groupby(["trade_date", "model"]).cumcount() + 1
    p = p.merge(pairs_idx[["trade_date", "model", "pair_index", "crossedness_inrange",
                           "crossedness_k1", "crossedness_k3"]],
                on=["trade_date", "model", "pair_index"], how="left")

    p["window"] = p["trade_date"].map(lambda d: window_of(d, wins))
    p["period"] = p["trade_date"].map(lambda d: period_of(d, wins))
    p["tau_bucket"] = pd.cut(p["t_days"], [0, 30, 60, 91, 180, 400],
                             labels=["1_1-30d", "2_31-60d", "3_61-91d",
                                     "4_92-180d", "5_181-400d"])

    # ---------------------------------------------------------------- summary
    scopes = [("ALL", p)] + [(f"period:{v}", g) for v, g in p.groupby("period")] \
        + [(f"win:{v}", g) for v, g in p.groupby("window")] \
        + [(f"tau:{v}", g) for v, g in p.groupby("tau_bucket", observed=True)]
    out = []
    for label, sub in scopes:
        pairs_sub = sub[sub["crossedness_k3"].notna()]
        out.append(dict(
            scope=label, n_slices=int(len(sub)),
            n_days=int(sub["trade_date"].nunique()),
            rmse_vol_median_bp=float(sub["rmse_vol"].median() * 1e4),
            rmse_vol_mean_bp=float(sub["rmse_vol"].mean() * 1e4),
            rmse_vol_p90_bp=float(sub["rmse_vol"].quantile(0.90) * 1e4),
            rmse_vol_p99_bp=float(sub["rmse_vol"].quantile(0.99) * 1e4),
            rmse_price_median=float(sub["rmse_price"].median()),
            r2_vol_median=float(1.0 - np.median(
                (sub["rmse_vol"] ** 2) / np.maximum(sub["atm_var"] / sub["t"], 1e-12))),
            butterfly_viol_inrange=float((~sub["butterfly_ok_inrange"]).mean()),
            butterfly_viol_check=float((~sub["butterfly_ok_check"]).mean()),
            butterfly_viol_wide=float((~sub["butterfly_ok_wide"]).mean()),
            g_min_inrange_p01=float(sub["g_min_inrange"].quantile(0.01)),
            lee_violation_rate=float((~sub["lee_ok"]).mean()),
            w_min_negative_rate=float((~sub["w_min_positive"]).mean()),
            converged_rate=float(sub["converged"].mean()),
            calendar_viol_inrange=float(
                (pairs_sub["crossedness_inrange"].dropna() > 1e-6).mean())
            if pairs_sub["crossedness_inrange"].notna().any() else np.nan,
            calendar_viol_k1=float((pairs_sub["crossedness_k1"].dropna() > 1e-6).mean())
            if len(pairs_sub) else np.nan,
            calendar_viol_k3=float((pairs_sub["crossedness_k3"].dropna() > 1e-6).mean())
            if len(pairs_sub) else np.nan,
            crossedness_k3_p95=float(pairs_sub["crossedness_k3"].quantile(0.95))
            if len(pairs_sub) else np.nan,
            n_pairs=int(len(pairs_sub)),
            median_runtime_ms=float(sub["runtime_ms"].median()),
        ))
    summary = pd.DataFrame(out)
    summary.to_csv(TAB / "no_arbitrage_violation_summary.csv", index=False)

    # ---------------------------------------------------------------- error table
    err = (p.groupby(["tau_bucket", "period"], observed=True)
           .agg(n_slices=("rmse_vol", "size"),
                rmse_median_bp=("rmse_vol", lambda s: float(s.median() * 1e4)),
                rmse_p90_bp=("rmse_vol", lambda s: float(s.quantile(.9) * 1e4)),
                mae_median_bp=("mae_vol", lambda s: float(s.median() * 1e4)),
                n_points_median=("n_points", "median"),
                k_span_median=("k_max", "median"),
                converged=("converged", "mean"))
           .reset_index())
    err.to_csv(TAB / "calibration_error_summary.csv", index=False)

    # ---------------------------------------------------------------- markdown
    a = summary[summary["scope"] == "ALL"].iloc[0]
    md = [f"""# Stage 2 — SVI 校准与静态无套利诊断

生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}
样本：50ETF 期权，2016-01-04 至 2026-12-07；{int(a.n_slices):,} 个 (交易日, 到期日) 切片，
{int(a.n_days):,} 个交易日，{int(a.n_pairs):,} 个相邻到期对。

## 校准设定

| 项 | 取值 |
|---|---|
| 模型 | raw SVI（5 参数 a, b, ρ, m, σ） |
| 目标函数 | 隐含波动率残差平方和（vega 加权） |
| 拟合窗口 | \\|k\\| ≤ 0.5，每片 ≥ 8 个报价 |
| 日历套利惩罚 | 与上一（更短）到期的交叉量，vol 点平方，乘子 1000 |
| 参数边界 | a∈[-0.5,1]，b∈(0,2]，ρ∈(-1,1)，m∈[-1.5,1.5]，σ∈[0.001,3] |

## 头号结果

| 指标 | 全样本 |
|---|---|
| RMSE（隐含波动率）中位数 | **{a.rmse_vol_median_bp:.1f} bp** |
| RMSE 均值 / p90 / p99 | {a.rmse_vol_mean_bp:.1f} / {a.rmse_vol_p90_bp:.1f} / {a.rmse_vol_p99_bp:.1f} bp |
| 蝶式套利违规（报价区间内） | **{a.butterfly_viol_inrange:.2%}** |
| 蝶式套利违规（\\|k\\|≤1） | {a.butterfly_viol_check:.2%} |
| 蝶式套利违规（\\|k\\|≤3） | {a.butterfly_viol_wide:.2%} |
| 日历套利违规（报价重叠区） | **{a.calendar_viol_inrange:.2%}** |
| 日历套利违规（\\|k\\|≤1） | {a.calendar_viol_k1:.2%} |
| 日历套利违规（\\|k\\|≤3） | {a.calendar_viol_k3:.2%} |
| Lee 界违规 | {a.lee_violation_rate:.2%} |
| 优化器收敛率 | {a.converged_rate:.1%} |

> 三档窗口必须一起读。50ETF 历史报价只覆盖 \\|k\\| ≲ 0.44，报价区间之外的"违规"是 SVI 翼部
> 外推的性质，不是可交易的套利。中位数 {a.rmse_vol_median_bp:.1f} bp 的拟合误差与报价区间内
> {a.calendar_viol_inrange:.2%} 的日历违规才是可检验的结论。

## 按期限分解

"""]
    t = summary[summary["scope"].str.startswith("tau:")]
    md.append("| 期限 | 切片数 | RMSE 中位数 | 蝶式违规（区间内） | 日历违规（区间内） |")
    md.append("|---|---|---|---|---|")
    for _, r in t.iterrows():
        cal = "—" if not np.isfinite(r.calendar_viol_inrange) else f"{r.calendar_viol_inrange:.2%}"
        md.append(f"| {r.scope[4:]} | {int(r.n_slices):,} | {r.rmse_vol_median_bp:.1f} bp | "
                  f"{r.butterfly_viol_inrange:.2%} | {cal} |")
    md.append("""
## 按区间分解

| 区间 | 切片数 | RMSE 中位数 | 蝶式违规（区间内） | 日历违规（区间内） |
|---|---|---|---|---|""")
    for _, r in summary[summary["scope"].str.startswith("period:")].iterrows():
        md.append(f"| {r.scope[7:]} | {int(r.n_slices):,} | {r.rmse_vol_median_bp:.1f} bp | "
                  f"{r.butterfly_viol_inrange:.2%} | {r.calendar_viol_inrange:.2%} |")
    md.append("""
## 已知限制

1. 免费 SSE 历史只有收盘价与成交量，没有买卖价差；因此无法复现论文 Figure 4 的
   bid/offer 隐含波动率散点，也无法做真实的价差流动性筛选。
2. 每日只有 3–4 个到期、每片 8–35 个报价，5 参数 SVI 的参数辨识度有限；
   参数标准误（se_*）与条件数（cond_jtj）逐片记录在参数表中，短期限尤差。
3. 翼部（\\|k\\| > 0.5）没有报价约束，日历套利在翼部的残余交叉是外推现象。
""")
    (REP / "stage2_calibration.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== STAGE 2 ===")
    print(f"median RMSE {a.rmse_vol_median_bp:.1f} bp | butterfly in-range "
          f"{a.butterfly_viol_inrange:.2%} | calendar in-range {a.calendar_viol_inrange:.2%} "
          f"| calendar |k|<=1 {a.calendar_viol_k1:.2%}")


if __name__ == "__main__":
    main()
