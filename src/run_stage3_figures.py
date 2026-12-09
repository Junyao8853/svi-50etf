#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3 — 基准复现与原样本锚点对齐（只读阶段二产物，不重校准）。

产出
----
results/figures/fig1_smiles.png            单日多期限微笑（全窗口 + 报价区放大，3 个代表日）
results/figures/fig2_surface_3d.png        3D 波动率曲面 + 全样本 ATM IV 演化
results/figures/fig3_rmse_lee.png          RMSE 分布 + R.Lee 翼部界 + 违规率
results/figures/fig4_params_ts.png         参数时间序列 + 识别质量 + 报价覆盖
results/tables/stage3_repr_days.csv        代表日选取规则与当日统计
results/tables/stage3_parameter_dynamics.csv 参数动态规律检验
results/tables/stage3_anchor_alignment.csv 论文/研报命题 ↔ 本项目证据 ↔ 判定
results/tables/stage3_figures_manifest.csv 图表 sha256 清单
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "Arial Unicode MS"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
    }
)

C_MAIN = "#1f4e79"
C_ALT = "#c0392b"
C_GREEN = "#2e8b57"
C_GREY = "#7f8c8d"
REGIMES = [
    ("2016-01-04", "2017-12-29", "anchor 16-17", "#dfe9f3"),
    ("2018-01-02", "2019-12-31", "平静 18-19", "#eaf3e6"),
    ("2020-01-01", "2020-12-31", "疫情 2020", "#f9e6e4"),
    ("2021-01-01", "2023-12-31", "扩张 21-23", "#f3eee2"),
    ("2024-01-01", "2026-12-07", "近端 24-26", "#e8e8f4"),
]
BUCKETS = ["1_1-30d", "2_31-60d", "3_61-91d", "4_92-180d", "5_181-400d"]
BUCKET_LABEL = ["1-30", "31-60", "61-91", "92-180", "181-400"]
BOOT_LABEL = ["1-30", "31-60", "61-91", "92-180", "181-400"]
ANCHOR = ("2016-01-04", "2017-12-29")


def plain(v, _pos=None):
    return f"{v:g}"


def style_log(ax, which: str = "y", numticks: int = 6) -> None:
    """对数轴：仅主刻度标注十进制数，次刻度不标注（避免重叠成一团）。"""
    axv = ax.yaxis if which == "y" else ax.xaxis
    axv.set_major_locator(LogLocator(base=10, numticks=numticks))
    axv.set_major_formatter(FuncFormatter(plain))
    axv.set_minor_formatter(NullFormatter())


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- 数据
def load() -> dict[str, pd.DataFrame]:
    par = pd.read_csv(
        TAB / "svi_calibrated_params.csv",
        parse_dates=["trade_date", "expiry"],
        low_memory=False,
    )
    par["tau_bucket"] = pd.cut(
        par["t_days"], bins=[0, 30, 60, 91, 180, 401], labels=BUCKETS, right=True
    )
    par["rmse_bp"] = par["rmse_vol"] * 1e4
    par["lee_psi"] = par["b"] * (1.0 + par["rho"].abs())
    par["iv_atm"] = np.sqrt(par["atm_var"] / par["t"])
    par["k_span"] = par["k_max"] - par["k_min"]
    for c in ("lee_ok", "butterfly_ok_inrange", "butterfly_ok_check",
              "butterfly_ok_wide", "calendar_ok"):
        par[c] = par[c].map({True: True, False: False, "True": True, "False": False})
        par[c] = par[c].astype("boolean").fillna(False).astype(bool)
    par = par[par["status"].eq("ok")].copy()
    quotes = pd.read_csv(
        TAB / "cleaned_option_surface_data.csv",
        parse_dates=["trade_date", "expiry"],
        low_memory=False,
    )
    summary = pd.read_csv(TAB / "no_arbitrage_violation_summary.csv")
    return {"par": par, "quotes": quotes, "summary": summary}


# ----------------------------------------------------------------------------- 代表日
def pick_days(par: pd.DataFrame) -> pd.DataFrame:
    """代表日规则（事前定义）：
    1) 高波动日 = ATM IV 中位数最高的交易日（须 4 个到期）；
    2) 平静日   = 2023 年内 RMSE 中位数最低的交易日（4 个到期）；
    3) 锚点日   = anchor 窗口内 4 个到期日中 RMSE 最接近 anchor 中位数的交易日。
    """
    g = par.groupby("trade_date").agg(
        n_exp=("expiry", "nunique"), n_pts=("n_points", "sum"),
        rmse=("rmse_vol", "median"), iv_atm=("iv_atm", "median"),
    )
    g4 = g[g["n_exp"] == 4]
    crisis = g4.sort_values("iv_atm", ascending=False).index[0]
    calm = g4.loc["2023-01-01":"2023-12-31"].sort_values("rmse").index[0]
    anchor_med = par.loc[par["trade_date"].between(*ANCHOR), "rmse_vol"].median()
    anchor = (g4.loc[ANCHOR[0]:ANCHOR[1], "rmse"] - anchor_med).abs().sort_values().index[0]

    rows = []
    for role, day, rule in [
        ("高波动日", crisis, "ATM IV 中位数全样本最高（4 到期）"),
        ("平静日", calm, "2023 年内 RMSE 中位数最低（4 到期）"),
        ("锚点日", anchor, "anchor 窗口 4 到期日中 RMSE 最接近 anchor 中位数"),
    ]:
        r = g.loc[day]
        rows.append({
            "role": role, "trade_date": day, "rule": rule,
            "n_expiries": int(r["n_exp"]), "n_points": int(r["n_pts"]),
            "rmse_median_bp": round(float(r["rmse"]) * 1e4, 1),
            "atm_iv_median": round(float(r["iv_atm"]), 4),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 图 1
def fig_smiles(par, quotes, days) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.4, 8.4))
    for col, (_, row) in enumerate(days.iterrows()):
        day = row["trade_date"]
        sl = par[par["trade_date"] == day].sort_values("t")
        q = quotes[quotes["trade_date"] == day]
        colors = cm.viridis(np.linspace(0.05, 0.82, len(sl)))
        kq_all = q["k"].to_numpy()
        kmin, kmax = float(kq_all.min()), float(kq_all.max())
        kk = np.linspace(-0.5, 0.5, 600)
        ax_t, ax_b = axes[0, col], axes[1, col]
        # 上排：报价区之外是纯外推，灰底标出；下排整幅都在报价区内，不再铺灰
        ax_t.axvspan(-0.52, kmin, color="#dcdcdc", lw=0, zorder=0)
        ax_t.axvspan(kmax, 0.52, color="#dcdcdc", lw=0, zorder=0)
        for i, (_, s) in enumerate(sl.iterrows()):
            a, b, rho, m, sig = (s[c] for c in ("a", "b", "rho", "m", "sigma"))
            w = a + b * (rho * (kk - m) + np.sqrt((kk - m) ** 2 + sig**2))
            iv = np.sqrt(np.maximum(w, 1e-12) / s["t"])
            lab = f"{int(s['t_days'])}d  RMSE {s['rmse_bp']:.0f}bp"
            ax_t.plot(kk, iv, color=colors[i], lw=1.8, zorder=3, label=lab)
            ax_b.plot(kk, iv, color=colors[i], lw=2.0, zorder=3)
            qq = q[q["expiry"] == s["expiry"]]
            for ax, ms, zo in ((ax_t, 16, 4), (ax_b, 24, 4)):
                ax.scatter(qq["k"], qq["iv"], s=ms, color=colors[i],
                           edgecolor="white", linewidth=0.5, zorder=zo)
        ax_t.set_xlim(-0.52, 0.52)
        ax_t.set_title(f"({row['role']}) {day:%Y-%m-%d}  全窗口 [-0.5, 0.5]  "
                       f"RMSE 中位 {row['rmse_median_bp']:.0f}bp", fontsize=9.8)
        ax_b.set_xlim(kmin - 0.02, kmax + 0.02)
        ax_b.set_xlabel("对数货币性 $k=\\ln(K/F)$")
        ax_t.text(0.02, 0.02, f"报价 k∈[{kmin:+.2f}, {kmax:+.2f}]；灰底 = 无报价（SVI 外推）",
                  transform=ax_t.transAxes, fontsize=6.6, color="#555555")
        if col == 0:
            ax_t.set_ylabel("隐含波动率 IV（全窗口，纵轴各自缩放）")
            ax_b.set_ylabel("隐含波动率 IV（放大，纵轴各自缩放）")
            ax_t.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2,
                        framealpha=0.92, fontsize=6.6, handlelength=1.0,
                        columnspacing=1.0)
    fig.suptitle("图1 单日多期限微笑：上排为 [-0.5, 0.5] 全窗口（灰底 = 无报价，SVI 外推），"
                 "下排为报价覆盖区放大；散点=市场 IV，实线=SVI 拟合", fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig1_smiles.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- 图 2
def _w_interp_grid(sl, kk, n_tau=40):
    sl = sl.sort_values("t")
    t_sorted = sl["t"].to_numpy()
    wmat = np.empty((len(sl), len(kk)))
    for i, (_, s) in enumerate(sl.iterrows()):
        wmat[i] = s["a"] + s["b"] * (
            s["rho"] * (kk - s["m"]) + np.sqrt((kk - s["m"]) ** 2 + s["sigma"] ** 2)
        )
    tau = np.linspace(t_sorted.min(), t_sorted.max(), n_tau)
    wg = np.empty((n_tau, len(kk)))
    for j in range(len(kk)):
        wg[:, j] = np.interp(tau, t_sorted, wmat[:, j])
    return tau, np.sqrt(np.maximum(wg, 1e-12) / tau[:, None])


def fig_surface(par, quotes, days) -> Path:
    crisis = days.loc[days["role"] == "高波动日", "trade_date"].iloc[0]
    sl = par[par["trade_date"] == crisis].sort_values("t")
    q = quotes[quotes["trade_date"] == crisis]
    k_lo, k_hi = float(q["k"].min()), float(q["k"].max())
    kk = np.linspace(-0.35, 0.35, 161)
    fig = plt.figure(figsize=(16.4, 6.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    tau_d = sl["t_days"].to_numpy()
    cmap3 = plt.get_cmap("coolwarm")
    for i, (_, s) in enumerate(sl.iterrows()):
        w = s["a"] + s["b"] * (s["rho"] * (kk - s["m"]) + np.sqrt((kk - s["m"]) ** 2 + s["sigma"] ** 2))
        iv = np.sqrt(np.maximum(w, 1e-12) / s["t"])
        c = cmap3(0.1 + 0.8 * i / max(len(sl) - 1, 1))
        ax.plot(kk, np.full_like(kk, s["t_days"]), iv, color=c, lw=2.0, zorder=3)
        kq = q[q["expiry"] == s["expiry"]]
        ax.scatter(kq["k"], np.full(len(kq), s["t_days"]), kq["iv"], s=9,
                   color=c, edgecolor="white", linewidth=0.4, depthshade=False, zorder=4)
    ax.set_xlabel("$k$", labelpad=1)
    ax.set_ylabel("到期 τ (天)", labelpad=2)
    ax.set_zlabel("IV", labelpad=1)
    ax.view_init(elev=20, azim=-62)
    ax.set_title(f"(a) {crisis:%Y-%m-%d} 曲面：{len(tau_d)} 条校准微笑的 3D 堆叠（未插值）\n"
                 f"点=报价（k∈[{k_lo:+.2f}, {k_hi:+.2f}]；两侧为外推）", fontsize=9.0)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0.96))

    ax2 = fig.add_subplot(1, 2, 2)
    h = par.copy()
    h["month"] = h["trade_date"].dt.to_period("M").dt.to_timestamp()
    piv = (h.groupby(["month", "tau_bucket"], observed=True)["iv_atm"].median()
           .unstack().reindex(columns=BUCKETS))
    X = mdates.date2num(piv.index.to_pydatetime())
    Z = piv.to_numpy().T
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#cfcfcf")
    vmin, vmax = float(np.nanmin(Z)), float(np.nanmax(Z))
    im = ax2.pcolormesh(X, np.arange(len(BUCKETS)) + 0.5, np.ma.masked_invalid(Z),
                        cmap=cmap, shading="nearest", vmin=vmin, vmax=vmax)
    # 缺失格画成实心灰块，避免与低 IV（深紫）混淆
    wdays = float(np.median(np.diff(X))) if len(X) > 1 else 30.4
    for j, xj in enumerate(X):
        for i in range(Z.shape[0]):
            if np.isnan(Z[i, j]):
                ax2.add_patch(Rectangle((xj - wdays / 2, i), wdays, 1.0,
                                        facecolor="#cfcfcf", edgecolor="#b5b5b5",
                                        lw=0.25, zorder=3))
    cb = fig.colorbar(im, ax=ax2, pad=0.015, fraction=0.045)
    cb.set_label("ATM IV 中位数")
    ax2.set_xlim(X[0] - wdays / 2, X[-1] + wdays / 2)
    ax2.set_yticks(np.arange(len(BUCKETS)) + 0.5)
    ax2.set_yticklabels(BUCKET_LABEL)
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("月份")
    ax2.set_ylabel("到期分桶（天）")
    ax2.set_title("(b) 全样本 ATM 期限结构演化（月×期限中位数，2,654 个交易日）",
                  fontsize=9.8)
    ax2.text(0.005, -0.16,
             f"灰块 = 该月无该期限校准切片；色标取实际极值 {vmin:.2f}–{vmax:.2f}"
             "（每格中位 10–20 个切片）",
             transform=ax2.transAxes, fontsize=6.4, color=C_GREY)
    ax2.grid(False)
    fig.suptitle("图2 波动率曲面：单日截面（4 条微笑）+ 全样本 ATM 期限结构", fontsize=11.5, y=1.0)
    fig.tight_layout()
    p = FIG / "fig2_surface_3d.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- 图 3
def _ecdf(x):
    x = np.sort(np.asarray(x, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def fig_rmse_lee(par, summary) -> Path:
    full = summary[summary["scope"] == "ALL"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2))
    ax = axes[0, 0]
    data = [par.loc[par["tau_bucket"] == b, "rmse_bp"].dropna().to_numpy() for b in BUCKETS]
    bp = ax.boxplot(data, tick_labels=BUCKET_LABEL, patch_artist=True, showfliers=False,
                    widths=0.55, medianprops=dict(color="#111", lw=1.4))
    for patch in bp["boxes"]:
        patch.set_facecolor("#c9d8ea")
        patch.set_edgecolor(C_MAIN)
    ax.set_yscale("log")
    style_log(ax, "y")
    ax.set_ylabel("IV 拟合 RMSE（bp，对数轴）")
    ax.set_xlabel("到期分桶（天）")
    for i, d in enumerate(data):
        ax.text(i + 1, np.median(d) * 1.15, f"{np.median(d):.1f}", ha="center",
                fontsize=7.5, color=C_MAIN)
    ax.set_title(f"(a) RMSE 按到期期限：全样本中位数 {par['rmse_bp'].median():.1f} bp"
                 "（数字=桶内中位数）", fontsize=10)
    ax.text(0.02, 0.03,
            f"p90 {par['rmse_bp'].quantile(0.9):.0f}bp / p99 {par['rmse_bp'].quantile(0.99):.0f}bp"
            f" / max {par['rmse_bp'].max():.0f}bp（箱线为 1.5IQR，尾部未画）",
            transform=ax.transAxes, fontsize=6.4, color=C_GREY)

    ax = axes[0, 1]
    for lab, mask, col in [("anchor 2016-17", par["trade_date"].between(*ANCHOR), C_ALT),
                           ("oos 2018-26", par["trade_date"] > ANCHOR[1], C_MAIN)]:
        x, y = _ecdf(par.loc[mask, "rmse_bp"])
        ax.plot(x, y, color=col, lw=1.8,
                label=f"{lab}（n={int(mask.sum()):,}，中位 "
                      f"{par.loc[mask, 'rmse_bp'].median():.1f}bp）")
    ax.set_xscale("log")
    style_log(ax, "x")
    ax.set_xlabel("IV 拟合 RMSE（bp，对数轴）")
    ax.set_ylabel("累积概率")
    ax.axhline(0.5, color=C_GREY, ls=":", lw=0.9)
    ax.legend(loc="lower right")
    ax.set_title("(b) RMSE 经验分布：anchor vs 样本外", fontsize=10)

    ax = axes[1, 0]
    ok = par["lee_ok"].astype(bool)
    ax.scatter(par.loc[ok, "t_days"], par.loc[ok, "lee_psi"], s=5, color=C_MAIN,
               alpha=0.25, lw=0, label=f"满足界（{ok.mean():.2%}）")
    ax.scatter(par.loc[~ok, "t_days"], par.loc[~ok, "lee_psi"], s=12, color=C_ALT,
               alpha=0.9, lw=0, label=f"越界 {int((~ok).sum())} 片（{(~ok).mean():.2%}）")
    ax.axhline(2.0, color="#111", ls="--", lw=1.1,
               label="Lee 界 b(1+|ρ|)=2（论文 Remark 4.3）")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 450)
    ax.set_ylim(1e-6, 10)
    style_log(ax, "x", 5)
    style_log(ax, "y", 6)
    ax.set_xlabel("到期 τ（天，对数轴）")
    ax.set_ylabel("b(1+|ρ|)（对数轴）")
    ax.legend(loc="lower right", markerscale=2.2, fontsize=6.6)
    ax.set_title(f"(c) 翼部斜率界：中位 {par['lee_psi'].median():.2f}（约为界的 1/"
                 f"{2 / par['lee_psi'].median():.0f}），越界 {int((~ok).sum())} 片\n"
                 "底部横带 = 4.1% 的切片 b 贴在下界 1e-6（参数未被数据约束）",
                 fontsize=9.2)

    ax = axes[1, 1]
    groups = ["报价区内\n（可检验）", "|k|≤1\n（翼部外推）", "|k|≤3\n（翼部外推）"]
    bf = np.array([full["butterfly_viol_inrange"], full["butterfly_viol_check"],
                   full["butterfly_viol_wide"]], dtype=float) * 100
    cal = np.array([full["calendar_viol_inrange"], full["calendar_viol_k1"],
                    full["calendar_viol_k3"]], dtype=float) * 100
    xpos = np.arange(3)
    wbar = 0.36
    ax.axvspan(0.5, 2.5, color="#f2f2f2", lw=0, zorder=0)
    ax.text(1.5, 0.985, "翼部 = 纯外推，不可交易", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7, color=C_GREY)
    b1 = ax.bar(xpos - wbar / 2, bf, wbar, color=C_MAIN, label="蝶式")
    b2 = ax.bar(xpos + wbar / 2, cal, wbar, color=C_GREEN, label="日历",
                hatch="///", edgecolor="white", linewidth=0.4)
    for bars, vals in ((b1, bf), (b2, cal)):
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.2f}%",
                    ha="center", fontsize=7.2)
    ax.set_xticks(xpos)
    ax.set_xticklabels(groups, fontsize=7.8)
    ax.set_ylabel("违规率（%）")
    ax.set_ylim(0, max(bf.max(), cal.max()) * 1.25)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=7.4)
    ax.set_title("(d) 静态无套利违规率（蝶式 n=9,432 片；日历 n=6,778 对）\n"
                 "报价区内可检验，翼部为外推", fontsize=9.6)
    fig.suptitle("图3 校准误差与静态无套利诊断（9,432 个切片，2,654 个交易日）",
                 fontsize=11.5, y=0.995)
    fig.tight_layout()
    p = FIG / "fig3_rmse_lee.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- 图 4
def fig_params(par) -> Path:
    daily = par.groupby("trade_date").agg(
        a=("a", "median"), b=("b", "median"), rho=("rho", "median"),
        m=("m", "median"), sigma=("sigma", "median"), skew=("atm_skew", "median"),
        relse=("rel_se_rho", "median"), kspan=("k_span", "median"),
    ).sort_index()
    roll = daily.rolling("30D", min_periods=10).mean()
    specs = [
        ("a", "a（水平项）", C_MAIN, False),
        ("b", "b（翼部斜率）", C_MAIN, False),
        ("rho", "ρ（偏斜方向）", C_ALT, False),
        ("m", "m（偏斜位置）", C_MAIN, False),
        ("sigma", "σ（ATM 曲率尺度）", C_MAIN, False),
        ("skew", "ATM 偏斜 $\\partial\\sigma/\\partial k$", C_GREEN, False),
        ("relse", "ρ 的相对标准误（log）", C_ALT, True),
        ("kspan", "报价覆盖宽度 $\\Delta k=k_{max}-k_{min}$", C_GREEN, False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17.6, 8.2), sharex=True)
    for ax, (col, lab, colr, islog) in zip(axes.ravel(), specs):
        for s, e, name, fc in REGIMES:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=fc, lw=0, zorder=0)
        ax.plot(daily.index, daily[col], color=colr, lw=0.45, alpha=0.28, zorder=2)
        ax.plot(roll.index, roll[col], color=colr, lw=1.8, zorder=3)
        if islog:
            ax.set_yscale("log")
            style_log(ax, "y", 5)
            ax.set_ylim(0.1, 1e4)
            ax.axhline(1.0, color="#111", ls=":", lw=0.8)
        ax.set_title(lab, fontsize=9.2)
    n_hi = int((daily["relse"] > 1e4).sum())
    n_lo = int((daily["relse"] < 0.1).sum())
    axes.ravel()[6].set_title(f"ρ 的相对标准误（log；{n_hi} 天 >1e4 截断）", fontsize=8.4)
    for ax in axes[1]:
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles = [Patch(facecolor=fc, edgecolor="#bbb", label=name) for _, _, name, fc in REGIMES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("图4 SVI 参数时间序列与识别质量：浅色=日度中位数，实线=30 个自然日滚动均值；"
                 "ρ 的相对标准误中位数 >1（虚线）说明参数层结论不可检验", fontsize=10.6, y=0.995)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    p = FIG / "fig4_params_ts.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- 检验
def dynamics(par, summary) -> tuple[pd.DataFrame, dict]:
    full = summary[summary["scope"] == "ALL"].iloc[0]
    rows = []

    def add(metric, value, unit, note):
        rows.append({"metric": metric, "value": value, "unit": unit, "note": note})

    add("n_slices", len(par), "片", "校准成功切片")
    add("k_span_median", round(float(par["k_span"].median()), 3), "Δk",
        "单切片报价覆盖的 |k| 宽度中位数")
    add("k_span_p95", round(float(par["k_span"].quantile(0.95)), 3), "Δk", "95 分位覆盖宽度")
    add("halfspan_median",
        round(float(np.maximum(par["k_max"].abs(), par["k_min"].abs()).median()), 3),
        "|k|", "单边覆盖宽度中位数（max(|k_min|,|k_max|)，勿与 Δk 混用）")
    add("rmse_median_bp", round(float(par["rmse_bp"].median()), 1), "bp", "IV 拟合 RMSE 中位数")
    add("converged_rate", round(float(par["converged"].mean()), 4), "比例", "优化器收敛率")
    add("rho_median", round(float(par["rho"].median()), 4), "-", "全样本 ρ 中位数")
    add("rho_share_negative", round(float((par["rho"] < 0).mean()), 4), "比例", "ρ<0 切片占比")
    add("rel_se_rho_median", round(float(par["rel_se_rho"].median()), 3), "倍",
        "ρ 相对标准误中位数（>1 即不可辨识）")
    add("rel_se_m_median", round(float(par["rel_se_m"].median()), 3), "倍", "m 相对标准误中位数")
    add("cond_jtj_median", float(par["cond_jtj"].median()), "-", "JᵀJ 条件数中位数")

    rho_t = par.groupby("trade_date")["rho"].median().sort_index().to_numpy()
    phi = float(np.polyfit(rho_t[:-1], rho_t[1:], 1)[0])
    hl = float(-np.log(2) / np.log(abs(phi))) if 0 < abs(phi) < 1 else np.nan
    add("rho_ar1_phi", round(phi, 4), "-", "日度 ρ 中位数的 AR(1) 系数")
    add("rho_half_life_days", round(hl, 1), "交易日", "AR(1) 隐含均值回复半衰期")

    k = 1.0 / par["t"].to_numpy()
    b = par["b"].to_numpy()
    A = np.vstack([np.ones_like(k), k]).T
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    pred = A @ coef
    r2 = 1 - ((b - pred) ** 2).sum() / ((b - b.mean()) ** 2).sum()
    b_at_bound = float((par["b"] <= 1.000001e-6).mean())
    add("b_median", round(float(par["b"].median()), 4), "-",
        f"b 中位数（{b_at_bound:.1%} 的切片贴在下界 1e-6）")
    add("b_at_lower_bound_share", round(b_at_bound, 4), "比例",
        "b 恰在 1e-6 下界的切片占比（图3c 的底部横带）")
    add("lee_bound", 2.0, "-", "Lee 斜率上界 b(1+|ρ|)≤2（论文 Remark 4.3）")
    add("lee_psi_median", round(float(par["lee_psi"].median()), 4), "-",
        f"b(1+|ρ|) 中位数，约为界的 1/{2 / par['lee_psi'].median():.0f}")
    add("b_on_invT_slope", round(float(coef[1]), 5), "b per 1/year", "b 对 1/T 的 OLS 斜率")
    add("b_on_invT_r2", round(float(r2), 4), "-", "b ~ 1/T 的 R²")

    g = par.groupby("tau_bucket", observed=True).agg(
        t=("t", "median"), skew=("atm_skew", "median")).dropna()
    g = g[g["skew"].abs() > 1e-5]
    slope = float(np.polyfit(np.log(g["t"]), np.log(-g["skew"] * np.sign(g["skew"])), 1)[0]) \
        if len(g) >= 3 else np.nan
    add("atm_skew_loglog_slope", None if np.isnan(slope) else round(slope, 3), "-",
        "log|ATM 偏斜| 对 log T 的斜率（理论 ≈ -0.5；本项目 ATM 偏斜中位数近 0）")

    tv = par["atm_var"].to_numpy()
    A2 = np.vstack([np.ones_like(par["t"]), par["t"]]).T
    c2, *_ = np.linalg.lstsq(A2, tv, rcond=None)
    pred2 = A2 @ c2
    r2b = 1 - ((tv - pred2) ** 2).sum() / ((tv - tv.mean()) ** 2).sum()
    add("atm_var_on_T_slope", round(float(c2[1]), 4), "w per year",
        f"ATM 总方差对 T 的斜率（≈ATM 方差），截距 {c2[0]:.5f}")
    add("atm_var_on_T_r2", round(float(r2b), 4), "-", "ATM 总方差 ~ T 的 R²")

    for key, note in [
        ("butterfly_viol_inrange", "蝶式违规（报价区 ±5%）"),
        ("butterfly_viol_check", "蝶式违规（|k|≤1，翼部外推）"),
        ("butterfly_viol_wide", "蝶式违规（|k|≤3，翼部外推）"),
        ("calendar_viol_inrange", "日历违规（相邻到期报价重叠区）"),
        ("calendar_viol_k1", "日历违规（|k|≤1）"),
        ("calendar_viol_k3", "日历违规（|k|≤3）"),
        ("lee_violation_rate", "翼部斜率界 b(1+|ρ|)>2 的切片占比（论文 Remark 4.3）"),
    ]:
        add(key, round(float(full[key]), 4), "比例", note)

    df = pd.DataFrame(rows)
    s = {r["metric"]: r["value"] for r in rows}
    return df, s


def anchor_table(par, s) -> pd.DataFrame:
    q = lambda v: f"{v:.2%}"  # noqa: E731
    rows = [
        ("SVI 拟合的 ρ 系统性为负，表征下行偏斜",
         "Gatheral-Jacquier (2013) §4；华泰研报 图1-3",
         f"ρ 中位数 {s['rho_median']:+.3f}，ρ<0 占比 {q(s['rho_share_negative'])}；"
         f"ρ 相对标准误中位 {s['rel_se_rho_median']:.1f} 倍",
         "不成立（不可辨识）"),
        ("ρ 是稳定的状态变量，可作风险情绪代理",
         "华泰研报 参数时序图",
         f"日度 ρ 中位数 AR(1) φ={s['rho_ar1_phi']:.3f}，半衰期 {s['rho_half_life_days']:.0f} 日；"
         f"条件数中位 {s['cond_jtj_median']:.1e}",
         "不可检验（参数方差淹没信号）"),
        ("翼部线性 ⇒ b 随 1/T 放大",
         "Gatheral-Jacquier (2013) §3",
         f"b 中位 {s['b_median']:.3f}（{s['b_at_lower_bound_share']:.1%} 的切片贴在下界 1e-6）；"
         f"b~1/T 斜率 {s['b_on_invT_slope']:.5f}，"
         f"R²={s['b_on_invT_r2']:.3f}",
         "不成立（报价区不含翼部，b 无约束）"),
        ("翼部须满足 b(1+|ρ|)≤2（Lee 斜率上界）",
         "Lee (2004)；Gatheral-Jacquier (2013) Remark 4.3",
         f"越界 {int((par['lee_psi'] > 2).sum())} 片（{q(s['lee_violation_rate'])}），"
         f"全部 |ρ|>0.8、b>1（多为边界解）；b(1+|ρ|) 中位 {par['lee_psi'].median():.3f}，"
         f"约为界的 1/{2 / par['lee_psi'].median():.0f}",
         "基本通过但无检验功效（越界点为边界解）"),
        ("微笑随期限变平，ATM 偏斜按 T^(-1/2) 衰减",
         "华泰研报 微笑曲线图；SVI 经验规律",
         f"ATM 偏斜中位 {par['atm_skew'].median():+.4f}（近 0）；"
         f"log-log 斜率 {s['atm_skew_loglog_slope'] if s['atm_skew_loglog_slope'] is not None else '—'}",
         "不成立（N形微凸，仅见 U 形近 ATM 段）"),
        ("ATM 总方差对 T 近似线性（日历无套利前提）",
         "Gatheral-Jacquier (2013) §2",
         f"斜率 {s['atm_var_on_T_slope']:.4f}，R²={s['atm_var_on_T_r2']:.3f}",
         "支持（斜率即 ATM 方差水平，R² 受时变波动率限制）"),
        ("单套 5 参数可拟合整条微笑，误差进入 bp 量级",
         "Gatheral-Jacquier (2013) 图1-2；华泰研报 误差表",
         f"RMSE 中位 {s['rmse_median_bp']:.1f} bp，p90 "
         f"{par['rmse_bp'].quantile(0.9):.0f} bp；收敛率 {q(s['converged_rate'])}",
         "支持（限报价覆盖区单边 |k| 中位 {:.2f}）".format(s["halfspan_median"])),
        ("蝶式静态无套利在报价覆盖区成立",
         "Gatheral-Jacquier (2013) 无套利约束",
         f"区间内违规率 {q(s['butterfly_viol_inrange'])}；|k|≤1 时 {q(s['butterfly_viol_check'])}",
         "部分支持（区间内 3.3%，翼部外推失效）"),
        ("日历静态无套利在相邻到期重叠区成立",
         "Gatheral-Jacquier (2013) 日历约束",
         f"重叠区违规率 {q(s['calendar_viol_inrange'])}；|k|≤1 时 {q(s['calendar_viol_k1'])}",
         "支持（区间内 0.19%）"),
        ("论文 Figure 4：bid/offer IV 散点与价差流动性筛选",
         "Gatheral-Jacquier (2013) 图4",
         "免费 SSE 历史仅收盘价，无买卖价差，无法构造 bid/ask IV",
         "不可检验（数据）"),
        ("论文算例：SPX 2011-09-15，14 个到期，逐点数值复现",
         "Gatheral-Jacquier (2013) 图1-3；华泰研报 示例日",
         "原始数据集不可获取；本项目为 50ETF、每日 3-4 个到期、单边 |k| 中位 "
         f"{s['halfspan_median']:.2f}",
         "不可检验（数据）"),
    ]
    return pd.DataFrame(rows, columns=["命题", "文献出处", "本项目证据", "判定"])


# ----------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    d = load()
    par, quotes, summary = d["par"], d["quotes"], d["summary"]
    print(f"[data] slices={len(par)} days={par['trade_date'].nunique()} quotes={len(quotes)}")

    days = pick_days(par)
    days.to_csv(TAB / "stage3_repr_days.csv", index=False, encoding="utf-8-sig")
    print(days.to_string(index=False))

    figs = [fig_smiles(par, quotes, days), fig_surface(par, quotes, days),
            fig_rmse_lee(par, summary), fig_params(par)]

    dyn, s = dynamics(par, summary)
    dyn.to_csv(TAB / "stage3_parameter_dynamics.csv", index=False, encoding="utf-8-sig")
    anchor_table(par, s).to_csv(TAB / "stage3_anchor_alignment.csv", index=False,
                                encoding="utf-8-sig")

    pd.DataFrame([{"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_of(p)}
                  for p in figs]).to_csv(TAB / "stage3_figures_manifest.csv",
                                         index=False, encoding="utf-8-sig")

    summary_json = {
        "runtime_seconds": round(time.time() - t0, 1),
        "figures": [p.name for p in figs],
        "repr_days": days.to_dict("records"),
        "dynamics": s,
    }
    (ROOT / "results" / "meta" / "stage3_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary_json, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
