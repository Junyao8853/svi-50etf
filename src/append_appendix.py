# -*- coding: utf-8 -*-
"""把阶段五逐笔交易明细与指标字典追加为主报告的附录 C / D（幂等）。"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "reports" / "main_report.md"
tr = pd.read_csv(ROOT / "results" / "tables" / "stage5_trades.csv",
                 parse_dates=["entry_date", "exit_date", "expiry"])

lines = ["", "---", "", "## 附录 C 阶段五逐笔交易明细", "",
         f"共 {len(tr)} 笔，按进场日排序。L2 = 毛收益 − 手续费 − 半价差；VRP 单位为波动率点。", "",
         "| # | 进场 | 平仓 | 到期 | 行权价 | VRP | 组约数 | L2（元） |",
         "|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(tr.itertuples(), 1):
    lines.append(f"| {i} | {r.entry_date:%Y-%m-%d} | {r.exit_date:%Y-%m-%d} | "
                 f"{r.expiry:%Y-%m-%d} | {r.strike:.2f} | {r.vrp*100:.2f} | "
                 f"{r.contracts:.0f} | {r.L2:,.0f} |")

lines += ["", "---", "", "## 附录 D 指标字典", "",
          "| 指标 | 定义 | 单位 |", "|---|---|---|",
          "| RMSE | 切片内 IV 残差的均方根 | bp |",
          "| resid | IV_market − IV_SVI(k)，逐报价 | bp |",
          "| Δk | 切片内 k_max − k_min（全宽） | 对数货币性 |",
          "| Q1−Q5 | 每日横截面 5 等分后，最便宜组减最贵组的收益/残差变化 | bp 或元 |",
          "| 盈亏平衡 | 手续费 / 组 vega × 10⁴ | bp |",
          "| IV30 | SVI 在 k=0 处的总方差，按 T 线性插值到 30 天 | 年化 % |",
          "| RV20 | 50ETF 日对数收益的 20 日标准差 × √252 | 年化 % |",
          "| VRP | IV30 − RV20 | 波动率点 |",
          "| L0–L5 | 0 无摩擦 / 1 手续费 / 2 +半价差 / 3 整数张 / 4 10% ADV / 5 保证金 | — |",
          "| Sharpe | 年化收益 / 年化波动（阶段五按 12 期/年） | — |"]

txt = MD.read_text(encoding="utf-8")
cut = txt.find("## 附录 C")
if cut > 0:
    txt = txt[:cut].rstrip() + "\n"
MD.write_text(txt + "\n".join(lines) + "\n", encoding="utf-8")
print(f"[appendix] C={len(tr)} trades, D 指标字典；main_report.md 已更新")
