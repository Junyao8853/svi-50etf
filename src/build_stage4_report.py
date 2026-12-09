#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 4 报告图与诊断：读 stage4_* 结果表，产出 fig5 / fig6 与收敛性诊断表。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.dpi": 120, "savefig.dpi": 170, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.6,
    "figure.facecolor": "white",
})
C_MAIN, C_ALT, C_GREEN, C_GREY = "#1f4e79", "#c0392b", "#2e8b57", "#7f8c8d"


def convergence_stats():
    q = pd.read_csv(TAB / "cleaned_option_surface_data.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    p = pd.read_csv(TAB / "svi_calibrated_params.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    p = p[p["status"].eq("ok")][["trade_date", "expiry", "t", "a", "b", "rho", "m", "sigma"]]
    q = q.merge(p, on=["trade_date", "expiry"])
    km = q["k"] - q["m"]
    w = q["a"] + q["b"] * (q["rho"] * km + np.sqrt(km ** 2 + q["sigma"] ** 2))
    q["resid"] = (q["iv"] - np.sqrt(np.maximum(w, 1e-12) / q["t"])) * 1e4
    q["contract"] = (q["expiry"].dt.strftime("%Y%m%d") + "_" +
                     q["strike"].map(lambda x: f"{x:.4f}") + "_" + q["option_type"])
    res = q.pivot_table(index="trade_date", columns="contract", values="resid", aggfunc="last")
    a = res.iloc[:-1].to_numpy()
    b = res.iloc[1:].to_numpy()
    m = np.isfinite(a) & np.isfinite(b)
    ac = float(np.corrcoef(a[m], b[m])[0, 1])
    cal = res.index
    acc = {0: [], 4: []}
    acc5 = {0: [], 4: []}
    for i in range(len(cal) - 6):
        r = res.iloc[i].dropna()
        if len(r) < 25:
            continue
        qq = pd.qcut(r.rank(method="first"), 5, labels=False)
        e, x = res.iloc[i + 1], res.iloc[i + 6]
        for k in (0, 4):
            nm = r.index[qq == k]
            acc[k].append((e.reindex(nm) - r.reindex(nm)).dropna().mean())
            acc5[k].append((x.reindex(nm) - r.reindex(nm)).dropna().mean())
    out = {
        "resid_autocorr_1d": round(ac, 3),
        "q1_d_to_e": round(float(np.nanmean(acc[0])), 2),
        "q5_d_to_e": round(float(np.nanmean(acc[4])), 2),
        "q1_d_to_d5": round(float(np.nanmean(acc5[0])), 2),
        "q5_d_to_d5": round(float(np.nanmean(acc5[4])), 2),
        "spread_d_to_e": round(float(np.nanmean(acc[0]) - np.nanmean(acc[4])), 2),
        "spread_d_to_d5": round(float(np.nanmean(acc5[0]) - np.nanmean(acc5[4])), 2),
        "spread_e_to_x": round(float((np.nanmean(acc5[0]) - np.nanmean(acc[0])) -
                                     (np.nanmean(acc5[4]) - np.nanmean(acc[4]))), 2),
        "resid_std": round(float(res.stack().std()), 2),
        "resid_abs_median": round(float(res.stack().abs().median()), 2),
    }
    pd.DataFrame([out]).to_csv(TAB / "stage4_convergence.csv", index=False, encoding="utf-8-sig")
    return out


def close_figure(cv):
    """图5：首版（d+1 收盘进场）的结果。"""
    daily = pd.read_csv(TAB / "stage4_daily_returns.csv", parse_dates=["trade_date"])
    summ = pd.read_csv(TAB / "stage4_summary.csv")
    diag = pd.read_csv(TAB / "stage4_diagnostics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    # (a) 毛收益（L0）
    ax = axes[0, 0]
    for h, c in zip((1, 5, 10), ("#1f4e79", "#2e8b57", "#c0392b")):
        col = f"h{h}_L0"
        ax.plot(daily["trade_date"], daily[col].cumsum() * 100, lw=1.3,
                color=c, label=f"h={h}")
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_title("(a) 毛收益（L0：无摩擦，Δ 对冲后）", fontsize=10)
    ax.set_ylabel("累计收益（占初始资金 %）")
    ax.legend(loc="upper left")

    # (b) 净收益（L2）
    ax = axes[0, 1]
    for h, c in zip((1, 5, 10), ("#1f4e79", "#2e8b57", "#c0392b")):
        col = f"h{h}_L2"
        ax.plot(daily["trade_date"], daily[col].cumsum() * 100, lw=1.3,
                color=c, label=f"h={h}")
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_title("(b) 净收益（L2：手续费 + 买卖价差）", fontsize=10)
    ax.set_ylabel("累计收益（%）")
    ax.legend(loc="lower left")

    # (c) 残差收敛：Q1 vs Q5
    ax = axes[1, 0]
    xpos = np.arange(2)
    w = 0.35
    q1 = [cv["q1_d_to_e"], cv["q1_d_to_d5"]]
    q5 = [cv["q5_d_to_e"], cv["q5_d_to_d5"]]
    ax.bar(xpos - w / 2, q1, w, color=C_GREEN, label="Q1（便宜）")
    ax.bar(xpos + w / 2, q5, w, color=C_ALT, label="Q5（贵）")
    for i, (a1, a2) in enumerate(zip(q1, q5)):
        ax.text(i - w / 2, a1 + 1.2, f"{a1:+.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(i + w / 2, a2 - 1.2, f"{a2:+.1f}", ha="center", va="top", fontsize=7.2)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_ylim(-30, 30)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["信号日 d → 进场日 e\n（我们吃不到）", "信号日 d → d+5\n（含进场日）"])
    ax.set_ylabel("残差变化（bp）")
    ax.set_title(f"(c) 残差收敛几乎全在进场前：Q1-Q5 首日 {cv['spread_d_to_e']:.0f}bp，"
                 f"进场后仅 {cv['spread_e_to_x']:.0f}bp", fontsize=9.6)
    ax.legend(loc="lower left")

    # (d) 盈亏平衡 vs 可交易收敛
    ax = axes[1, 1]
    coh = pd.read_csv(TAB / "stage4_cohorts.csv")
    be = [(coh[coh.h == h]["fees"] / coh[coh.h == h]["vega"].replace(0, np.nan)).median() * 1e4
          for h in (1, 5, 10)]
    ax.bar([0, 1, 2], be, 0.5, color=["#1f4e79", "#2e8b57", "#c0392b"], log=True)
    ax.axhline(abs(cv["spread_e_to_x"]), color="#111", ls="--", lw=1.1)
    ax.text(-0.42, abs(cv["spread_e_to_x"]) * 1.25,
            f"可交易收敛 {abs(cv['spread_e_to_x']):.0f}bp", ha="left", fontsize=7, color="#111",
            bbox=dict(fc="white", ec="none", alpha=0.85))
    for i, b in enumerate(be):
        ax.text(i, b * 1.12, f"{b:.0f}bp", ha="center", fontsize=7.4)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["h=1", "h=5", "h=10"])
    ax.set_ylabel("bp（对数轴）")
    ax.set_title("(d) 手续费盈亏平衡（=手续费/组 vega）vs 可交易收敛", fontsize=9.8)
    ax.set_ylim(1, 1000)

    fig.suptitle("图5 阶段四：曲面残差相对价值的毛收益、净收益与成本门槛（d+1 收盘进场）",
                 fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig5_stage4_pnl.png"
    fig.savefig(p)
    plt.close(fig)
    return p, be


def open_figure():
    """图6：路径一（d+1 开盘执行）——收益、收敛去哪了、开盘 IV 溢价。"""
    d_close = pd.read_csv(TAB / "stage4_daily_returns.csv", parse_dates=["trade_date"])
    d_open = pd.read_csv(TAB / "stage4_open_daily_returns.csv", parse_dates=["trade_date"])
    d_oo = pd.read_csv(TAB / "stage4_openopen_daily_returns.csv", parse_dates=["trade_date"])
    conv = pd.read_csv(TAB / "stage4_open_convergence.csv", dtype={"quintile": str})
    prem = pd.read_csv(TAB / "stage4_open_premium.csv")
    summ = pd.read_csv(TAB / "stage4_open_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4))

    # (a) 累计毛收益 h=1：三种执行
    ax = axes[0, 0]
    for df, lbl, c, ls in ((d_close, "d+1 收盘进场（原）", C_GREY, "-"),
                           (d_open, "d+1 开盘进场（路径一）", C_MAIN, "-"),
                           (d_oo, "开盘进 / 开盘出", C_GREEN, "--")):
        ax.plot(df["trade_date"], df["h1_L0"].cumsum() * 100, lw=1.4, color=c, ls=ls, label=lbl)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_title("(a) h=1 毛收益（L0，Δ 对冲后）累计", fontsize=10)
    ax.set_ylabel("占初始资金 %")
    ax.legend(loc="upper left")

    # (b) 毛收益 vs 手续费拖累（年化）
    ax = axes[0, 1]
    hs = [1, 5, 10]
    gross = [float(summ[(summ.h == h) & (summ.level == "L0")]["ann_return_pct"].iloc[0])
             for h in hs]
    drag = [g - float(summ[(summ.h == h) & (summ.level == "L1")]["ann_return_pct"].iloc[0])
            for h, g in zip(hs, gross)]
    x = np.arange(3)
    ax.bar(x - 0.2, gross, 0.38, color=C_GREEN, label="毛收益")
    ax.bar(x + 0.2, [-d for d in drag], 0.38, color=C_ALT, label="手续费拖累")
    for i, (g, d) in enumerate(zip(gross, drag)):
        ax.text(i - 0.2, g + (0.15 if g >= 0 else -0.35), f"{g:+.2f}", ha="center", fontsize=7.2)
        ax.text(i + 0.2, -d - 0.25, f"{-d:.2f}", ha="center", va="top", fontsize=7.2)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["h=1", "h=5", "h=10"])
    ax.set_ylabel("年化（占初始资金 %）")
    ax.set_title("(b) 开盘执行的毛收益 vs 手续费拖累（L0 与 L1 之差）", fontsize=9.8)
    ax.legend(loc="lower right")

    # (c) 42bp 收敛的拆分
    ax = axes[1, 0]
    s = conv.set_index("quintile")
    q1 = [float(s.loc["1", "d_to_open"]), float(s.loc["1", "open_to_close"])]
    q5 = [float(s.loc["5", "d_to_open"]), float(s.loc["5", "open_to_close"])]
    xp = np.arange(2)
    ax.bar(xp - 0.18, q1, 0.34, color=C_GREEN, label="Q1（便宜）")
    ax.bar(xp + 0.18, q5, 0.34, color=C_ALT, label="Q5（贵）")
    for i, (a, b) in enumerate(zip(q1, q5)):
        ax.text(i - 0.18, a + (1.5 if a >= 0 else -1.5), f"{a:+.0f}", ha="center",
                va="bottom" if a >= 0 else "top", fontsize=7.2)
        ax.text(i + 0.18, b + (1.5 if b >= 0 else -1.5), f"{b:+.0f}", ha="center",
                va="bottom" if b >= 0 else "top", fontsize=7.2)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(["d 收盘 → e 开盘\n（执行之前）", "e 开盘 → e 收盘\n（执行之后）"])
    ax.set_ylabel("残差变化（bp）")
    ax.set_title(f"(c) 42bp 收敛的拆分：开盘前 {float(s.loc['Q1-Q5','d_to_open']):.0f}bp，"
                 f"开盘后 {float(s.loc['Q1-Q5','open_to_close']):.0f}bp", fontsize=9.4)
    ax.legend(loc="upper right")

    # (d) 开盘 IV 溢价
    ax = axes[1, 1]
    p = prem[prem["dimension"] == "moneyness"].copy()
    ax.bar(range(len(p)), p["median_bp"], 0.55, color=C_MAIN,
           yerr=[p["median_bp"] - p["p25"], p["p75"] - p["median_bp"]],
           error_kw=dict(ecolor="#555", lw=0.9, capsize=3))
    ax.axhline(0, color="#111", lw=0.8)
    ax.axhline(float(prem.loc[0, "median_bp"]), color=C_ALT, ls="--", lw=1.0,
               label=f"全样本中位 {float(prem.loc[0,'median_bp']):.0f}bp")
    for i, v in enumerate(p["median_bp"]):
        ax.text(i, v + 5, f"{v:.0f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(len(p)))
    ax.set_xticklabels(p["bucket"], fontsize=7.4, rotation=12)
    ax.set_ylabel("IV 差（bp）")
    ax.set_title("(d) 同日「开盘 IV − 收盘 IV」：开盘价的波动溢价（中位与四分位）", fontsize=9.4)
    ax.legend(loc="upper left")

    fig.suptitle("图6 阶段四·路径一：把执行提前到 d+1 开盘后的收益、收敛拆分与开盘 IV 溢价",
                 fontsize=11.5, y=0.995)
    fig.tight_layout()
    pth = FIG / "fig6_stage4_open.png"
    fig.savefig(pth)
    plt.close(fig)
    import hashlib
    pd.DataFrame([{"file": pth.name, "bytes": pth.stat().st_size,
                   "sha256": hashlib.sha256(pth.read_bytes()).hexdigest()}]).to_csv(
        TAB / "stage4_open_figures_manifest.csv", index=False, encoding="utf-8-sig")
    return pth


def main():
    cv = convergence_stats()
    summ = pd.read_csv(TAB / "stage4_summary.csv")
    p5, be = close_figure(cv)

    out = {"convergence": cv,
           "be_bp": {f"h{h}": round(float(b), 0) for h, b in zip((1, 5, 10), be)}}
    import hashlib
    pd.DataFrame([{"file": p5.name, "bytes": p5.stat().st_size,
                   "sha256": hashlib.sha256(p5.read_bytes()).hexdigest()}]).to_csv(
        TAB / "stage4_figures_manifest.csv", index=False, encoding="utf-8-sig")
    (ROOT / "results" / "meta" / "stage4_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(summ.round(3).to_string(index=False))

    p6 = open_figure()
    print(f"[fig6] {p6}")


if __name__ == "__main__":
    main()
