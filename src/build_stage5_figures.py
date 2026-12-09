#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段五图件：图7（VRP 时序）、图8（策略净值与逐年）、图9（事件研究）。"""
from __future__ import annotations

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


def fig7(sig: pd.DataFrame):
    real = (sig["iv30"] - sig["rv20_fwd"]) * 100      # 已实现：IV30 - 未来 20 日 RV
    signal = sig["vrp"] * 100                         # 可交易信号：IV30 - 过去 20 日 RV
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))

    ax = axes[0, 0]
    ax.plot(sig.index, sig["iv30"] * 100, lw=1.0, color=C_MAIN, label="IV30（SVI，k=0 插值）")
    ax.plot(sig.index, sig["rv20"] * 100, lw=1.0, color=C_ALT, label="RV20（过去 20 日已实现）")
    ax.plot(sig.index, sig["rv20_fwd"] * 100, lw=0.9, color=C_GREY, ls="--",
            label="RV20（未来 20 日，仅用于评估）")
    ax.set_ylabel("年化波动率 %")
    ax.set_title("(a) 隐含波动率与已实现波动率", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.2)

    ax = axes[0, 1]
    ax.plot(sig.index, real, lw=0.85, color=C_MAIN, alpha=0.85,
            label="已实现 VRP（IV30 - 未来 RV20）")
    ax.plot(sig.index, signal, lw=0.75, color=C_GREY, alpha=0.50,
            label="信号 VRP（IV30 - 过去 RV20）")
    ax.plot(sig.index, real.rolling(21).mean(), lw=1.4, color=C_ALT,
            label="已实现 VRP 21 日均值")
    ax.axhline(0, color="#111", lw=0.8)
    ax.axhline(float(real.median()), color=C_GREEN, ls="--", lw=1.0,
               label=f"已实现中位 {real.median():.2f} 点")
    ax.set_ylabel("波动率点")
    ax.set_title("(b) 已实现 VRP 与可交易信号", fontsize=10)
    ax.legend(loc="upper right", fontsize=6.6)

    ax = axes[1, 0]
    ax.hist(real.dropna(), bins=60, color=C_MAIN, alpha=0.85)
    ax.axvline(0, color="#111", lw=0.9)
    ax.axvline(float(real.median()), color=C_GREEN, ls="--", lw=1.0,
               label=f"已实现中位 {real.median():.2f}")
    ax.axvline(float(signal.median()), color=C_GREY, ls=":", lw=1.1,
               label=f"信号中位 {signal.median():.2f}")
    ax.axvline(0.9, color=C_ALT, ls=":", lw=1.1, label="单张成本门槛 ≈0.9 点")
    ax.set_xlabel("波动率点")
    ax.set_ylabel("交易日数")
    ax.set_title(f"(c) 已实现 VRP 分布：{float((real > 0).mean()):.0%} 的交易日为正", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1, 1]
    g = (real.groupby(real.index.year).median())
    gs = (signal.groupby(signal.index.year).median())
    colors = [C_GREEN if x > 0 else C_ALT for x in g.values]
    ax.bar(g.index.astype(str), g.values, color=colors, width=0.62,
           label="已实现 VRP 中位")
    ax.plot(range(len(gs)), gs.values, "o", color=C_GREY, ms=3.5,
            label="信号 VRP 中位")
    ax.axhline(0, color="#111", lw=0.8)
    for i, val in enumerate(g.values):
        ax.text(i, val + (0.15 if val >= 0 else -0.15), f"{val:.1f}", ha="center",
                va="bottom" if val >= 0 else "top", fontsize=7)
    ax.set_ylabel("波动率点")
    ax.set_title("(d) 已实现 VRP 逐年中位数（灰点=信号口径）", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper right", fontsize=7)

    fig.suptitle("图7 阶段五：SVI 曲面提取的 30 天 ATM 隐含波动率与波动率风险溢价（2016–2026）",
                 fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig7_vrp.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig8(tr: pd.DataFrame):
    tr = tr.sort_values("exit_date").reset_index(drop=True)
    r2 = tr["L2"] / 1e6 * 100
    r0 = tr["L0"] / 1e6 * 100
    cum = r2.cumsum()
    dd = cum - np.maximum.accumulate(cum)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    ax = axes[0, 0]
    ax.plot(pd.to_datetime(tr["exit_date"]), r0.cumsum(), lw=1.2, color=C_GREY, label="L0 毛收益")
    ax.plot(pd.to_datetime(tr["exit_date"]), cum, lw=1.6, color=C_MAIN, label="L2 净收益（费+价差）")
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_ylabel("累计（占初始资金 %）")
    ax.set_title("(a) 月度卖出平值跨式：累计收益（每 21 个交易日一笔）", fontsize=9.8)
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    colors = [C_GREEN if x > 0 else C_ALT for x in r2]
    ax.bar(pd.to_datetime(tr["exit_date"]), r2, width=18, color=colors, alpha=0.9)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_ylabel("单笔（% 资金）")
    ax.set_title(f"(b) 逐笔净收益：胜率 {float((r2 > 0).mean()):.0%}，最差 {r2.min():.2f}%",
                 fontsize=9.8)

    ax = axes[1, 0]
    ax.fill_between(pd.to_datetime(tr["exit_date"]), dd, 0, color=C_ALT, alpha=0.45)
    ax.plot(pd.to_datetime(tr["exit_date"]), dd, lw=1.0, color=C_ALT)
    ax.set_ylabel("回撤（% 资金）")
    ax.set_title(f"(c) 回撤：最深 {dd.min():.2f}%，发生在 2020-02 疫情跳空", fontsize=9.8)

    ax = axes[1, 1]
    by = tr.assign(y=pd.to_datetime(tr["exit_date"]).dt.year).groupby("y")["L2"].sum() / 1e4
    colors = [C_GREEN if x > 0 else C_ALT for x in by.values]
    ax.bar(by.index.astype(str), by.values, color=colors, width=0.62)
    ax.axhline(0, color="#111", lw=0.8)
    for i, val in enumerate(by.values):
        ax.text(i, val + (0.2 if val >= 0 else -0.2), f"{val:.1f}", ha="center",
                va="bottom" if val >= 0 else "top", fontsize=7)
    ax.set_ylabel("年净收益（万元）")
    ax.set_title("(d) 逐年净收益：2017–2018 溢价被成本吃掉", fontsize=9.8)
    ax.tick_params(axis="x", rotation=30)

    fig.suptitle("图8 阶段五：波动率风险溢价策略的收益、回撤与逐年表现（L0–L5 分层）",
                 fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig8_vrp_strategy.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig9(daily: pd.DataFrame, events, names):
    """daily 需含 iv_atm 与 bf_viol（已做 21 日滚动平均）。"""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    n = len(daily)
    for ax, ev, name in zip(axes.ravel(), events, names):
        ev = pd.Timestamp(ev)
        pos = int(np.searchsorted(daily.index.values, ev.to_datetime64()))
        lo, hi = max(0, pos - 20), min(n - 1, pos + 40)
        w = daily.iloc[lo:hi + 1]
        x = np.arange(len(w))
        ax.plot(x, w["iv_atm"] * 100, lw=1.7, color=C_MAIN, label="ATM IV（30 天切片）")
        ax.set_ylabel("IV %", color=C_MAIN)
        ax.tick_params(axis="y", labelcolor=C_MAIN)
        ax2 = ax.twinx()
        ax2.plot(x, w["bf_viol"] * 100, lw=1.4, color=C_ALT,
                 label="蝶式违规率（21 日滚动，报价区内）")
        ax2.set_ylabel("违规率 %", color=C_ALT)
        ax2.tick_params(axis="y", labelcolor=C_ALT)
        ax2.grid(False)
        ax.axvline(pos - lo, color="#111", ls="--", lw=1.0)
        ax.set_title(f"{name}（{ev.date()}）", fontsize=9.8)
        ax.set_xlabel("事件日前后交易日")
    fig.text(0.5, -0.01, "蓝线（左轴）：ATM IV（最近 30 天切片）；红线（右轴）：报价区内蝶式违规率，21 日滚动",
             ha="center", fontsize=8, color="#333")
    fig.suptitle("图9 阶段五·事件研究：极端行情下 ATM IV 与无套利违规率的联动", fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig9_event_study.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    sig = pd.read_csv(TAB / "stage5_signal.csv", parse_dates=["trade_date"]).set_index("trade_date")
    tr = pd.read_csv(TAB / "stage5_trades.csv", parse_dates=["entry_date", "exit_date"])

    p7 = fig7(sig)

    p = pd.read_csv(TAB / "svi_calibrated_params.csv", parse_dates=["trade_date", "expiry"])
    p = p[p["status"].eq("ok")].copy()
    p["w0"] = p["a"] + p["b"] * (p["rho"] * (-p["m"]) + np.sqrt(p["m"] ** 2 + p["sigma"] ** 2))
    p["iv0"] = np.sqrt(p["w0"] / p["t"])
    near = p.loc[p.groupby("trade_date")["t"].apply(lambda s: (s - 30 / 365).abs().idxmin())]
    atm = near.set_index("trade_date")["iv0"]
    arb = pd.read_csv(TAB / "arbitrage_diagnostics.csv", parse_dates=["trade_date"])
    bf = (arb.groupby("trade_date")["butterfly_ok_inrange"].apply(lambda s: 1 - s.mean())
          .rolling(21, min_periods=5).mean())
    daily = pd.DataFrame({"iv_atm": atm, "bf_viol": bf}).dropna()

    events = ["2016-01-05", "2018-02-05", "2020-02-03", "2024-09-30"]
    names = ["2016-01 熔断余波/人民币贬值", "2018-02 全球波动率冲击",
             "2020-02 疫情跳空", "2024-09 政策脉冲"]
    p9 = fig9(daily, events, names)
    p8 = fig8(tr)
    for x in (p7, p8, p9):
        print(f"[fig] {x}")
    print(daily.describe().round(4).to_string())


if __name__ == "__main__":
    main()
