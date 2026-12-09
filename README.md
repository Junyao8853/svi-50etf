# Raw SVI on SSE 50ETF Options

**Reproduction of the raw SVI volatility surface, the identifiability limits of the data, and what the surface is actually good for — a pricing study, not an alpha claim.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-not%20redistributed-lightgrey)](data/README.md)

---

## TL;DR

- **The surface reproduces.** raw SVI on 9,432 (day, expiry) slices / 155,618 quotes of SSE 50ETF options (2016-01 → 2026-12): median IV **RMSE 14.7 bp**, butterfly violations **3.29 %** and calendar violations **0.19 %** *inside the quoted window*.
- **But the parameters do not.** The quoted window is only `|k| ≲ 0.16` wide, so parameter-level claims (ρ<0, b~1/T, "parameters as a sentiment gauge") are **not identified**: ρ's relative standard error is 2.02, the JᵀJ condition number is 3×10⁹, 4.1 % of slices pin b at its lower bound. This is a property of the data, not of the optimiser.
- **Trading the residual fails, and the failure is priceable.** 70.4 % of the 42 bp first-day convergence happens *before the next open*; the harvestable part is ~12.4 bp in residual terms and **~3.3 bp in P&L terms**, against a 149–182 bp fee breakeven. The strategy would need the fee to fall to **¥0.30 / contract** (today: ¥7.8).
- **The surface is useful as a state variable.** 30-day ATM IV (extracted at k=0 from the SVI parameters) minus the **next** 20-day realised vol (ex post) has a median of **3.37 vol points**, positive on **68.9 %** of days; the tradable signal uses **trailing** RV and has a median of **2.26 points** (positive on 74.0 %). A monthly short ATM straddle, delta-hedged daily, earns **2.9 %/yr (calendar) / 3.9 %/yr (per holding period) net**, Sharpe 0.95, max drawdown 7.5 %.
- **Everything that is a limitation is written down.** No historical bid/ask exists in any free source (endpoint-by-endpoint audit included), so the spread layer stays a pre-registered parameter rather than a hidden assumption.

---

## Scope（本项目做什么、不做什么）

This is a **raw SVI** study on one underlying (510050). It asks a narrow question: *given a narrow quoted window, what can the raw SVI curve support — and what can it not tell us?*

- **In scope**：曲线层复现（RMSE、区间内无套利）、参数可辨识性审计、残差交易的完整成本证明、把曲面当状态变量（VRP）。
- **Out of scope**：SSVI 多模型对照（A/B/C）、风险中性密度（RND）提取、做市/盘口仿真、多标的推广。
- **Why**：本数据只有收盘价与成交量，没有历史盘口；在 `|k|≲0.16` 的窄窗里，先把“能信什么”钉死，比再加一个参数化更有价值。G&J 的 SPX 算例因原始数据不可得，只列为“不可检验”，不做伪造。

If you need SSVI/RND/market-making, this repository is not that paper; it is the identifiability-and-application study that should come **before** those extensions.

---

## Why this repository exists

Most option-surface repos show a beautiful fit and stop there. The interesting question is the next one: *so what is it for?* This repository walks the whole chain — reproduce → stress the identifiability → try the obvious application → show why it fails → find the application that survives the cost structure — and keeps every negative result visible.

The practical takeaway for 50ETF options (and for any narrow-window chain):

> **Frequency beats alpha.** The same residual idea loses 6.75 %/yr to fees at daily turnover and only 0.4 %/yr at monthly turnover. The binding constraint is `fee per contract / vega per contract`, not the signal.

---

## Results

| # | Question | Answer | Key number |
|---|---|---|---|
| 1 | Does the paper reproduce? | Curve level: yes | RMSE 14.7 bp median |
| 2 | Are the parameters trustworthy? | No — not identified in this window | \|k\| ≲ 0.16, ρ rel. s.e. 2.02 |
| 3 | Is the residual tradeable? | No, and here is the proof | 3.3 bp vs 149–182 bp |
| 4 | What else is the surface good for? | A state variable | VRP 3.37 pts (ex post) |
| 5 | Can that premium be collected? | Yes, but thin | 2.9 %/yr net, Sharpe 0.95 |

**Reproduction (stage 2–3)**

| Metric | Value |
|---|---|
| IV RMSE median / p90 / p99 | 14.7 / 48.2 / 132.2 bp |
| Butterfly violations, quoted window / \|k\|≤1 | 3.29 % / 28.60 % |
| Calendar violations, quoted window / \|k\|≤1 | 0.19 % / 68.78 % |
| Optimiser convergence | 90.4 % |

**Residual trading (stage 4)**

| Execution | h=1 gross | h=1 net (fees + spread) |
|---|---|---|
| d+1 close (first attempt) | +0.10 %/yr | −8.46 %/yr |
| d+1 open (protocol-faithful) | +0.26 %/yr | −8.30 %/yr |

The open-vs-close decomposition is the core evidence: of the 42 bp spread convergence, **29.6 bp happen before the open** and only 12.4 bp remain for a position entered at the open.

**Risk premium (stage 5)**

| Subset | Trades | Net p.a. | Sharpe | Max DD |
|---|---|---|---|---|
| All | 97 | 3.87 % | 0.95 | −7.49 % |
| VRP > 0 | 73 | 4.62 % | 1.32 | −3.07 % |
| VRP > expanding median (tradable) | 33 | 5.36 % | 1.37 | −2.66 % |

---

## Figures

| | |
|---|---|
| ![smiles](results/figures/fig1_smiles.png) | ![surface](results/figures/fig2_surface_3d.png) |
| **Fig 1** Single-day smiles across expiries (calm / high-vol / anchor days) | **Fig 2** Parameter trajectories and ATM term structure |
| ![path one](results/figures/fig6_stage4_open.png) | ![vrp](results/figures/fig7_vrp.png) |
| **Fig 6** Where the 42 bp goes: 70 % of it is gone before the open | **Fig 7** IV30 vs RV20 and the resulting variance risk premium |
| ![strategy](results/figures/fig8_vrp_strategy.png) | ![events](results/figures/fig9_event_study.png) |
| **Fig 8** Monthly short-straddle: equity, drawdown, per-year P&L | **Fig 9** Event study: ATM IV and no-arbitrage violations |

---

## Quickstart

```bash
git clone https://github.com/<your-handle>/svi-50etf.git
cd svi-50etf
python -m pip install -r requirements.txt

# 1) fetch data (≈1 h, needs network; SSE/Sina endpoints)
python src/fetch_sse_panel.py --phase all --workers 6

# 2) run everything else (≈25 min)
python run_all.py
```

Without data you can still read every number in [`docs/REPORT.pdf`](docs/REPORT.pdf) — the curated result tables are committed under `results/tables/`.

`run_all.py` is idempotent: it skips steps whose output already exists (`--force` to rebuild, `--fetch` to include the download step).

---

## Repository layout

```
├── run_all.py                 # one-command pipeline, stages 1→5
├── configs/protocol.yaml      # frozen filters: no per-result tuning
├── src/
│   ├── fetch_sse_panel.py     # acquisition (universe / OHLC / calendar)
│   ├── data_pipeline.py       # parity-implied forward, BS inversion, chain filters
│   ├── build_dataset.py       # stage 1: cleaning funnel + slice construction
│   ├── svi_calibration.py     # raw SVI fit with calendar penalty
│   ├── run_stage2_calibration.py
│   ├── run_stage3_figures.py  # stage 3: diagnostics, figs 1–4
│   ├── open_snapshot.py       # opening-price forward & IV (no look-ahead)
│   ├── run_stage4_backtest.py # stage 4: residual RV, --entry/--exit/--hedge
│   ├── run_stage4_open_checks.py  # convergence split, opening premium, bid/ask audit
│   ├── run_stage5_vrp.py      # stage 5: monthly variance risk premium
│   ├── build_stage5_figures.py
│   └── md2docx.py             # report → docx → pdf
├── results/
│   ├── figures/               # figs 1–9 (committed)
│   └── tables/                # curated summaries committed, heavy intermediates ignored
├── reports/                   # per-stage markdown + main report (pdf)
└── docs/REPORT.pdf            # the 23-page write-up
```

---

## Data

Raw data is **not** redistributed. Everything is rebuilt from public endpoints by `src/fetch_sse_panel.py`:

| Data | Endpoint | Coverage |
|---|---|---|
| Option daily bars | akshare `option_sse_daily_sina` | per contract, from listing |
| Exchange risk indicators (IV, Greeks) | akshare `option_risk_indicator_sse` | 2016-01-04 → today |
| Underlying 50ETF bars | akshare `fund_etf_hist_sina` | 2015 → today |

Futures of the surface are recovered internally: the forward comes from **put-call parity on the same day**, never from a vendor term structure or a full-sample dividend forecast. See [`data/README.md`](data/README.md) for details and the redistribution caveat.

---

## Reproducibility notes

- All filters (`|k| ≤ 0.5`, `τ ∈ [7, 400]` days, `≥ 8 quotes/slice`) are frozen in `configs/protocol.yaml` **before** any result is produced.
- Anchor vs out-of-sample windows are declared up front and reported separately; no pooling.
- Every parameter carries its standard error and the JᵀJ condition number; those are reported, not swept under the rug.
- The two bugs found along the way are documented in the report appendix (a broadcasting bug in the bisection fallback of the BS inversion, and the dividend re-coding of `security_id`s) because a reproduction that hides its crashes is not a reproduction.

---

## Limitations (read these before citing)

1. **No historical bid/ask.** Audited endpoint by endpoint (`results/tables/bidask_availability.csv`). The spread layer is `max(25 bp of premium, 1 tick)` — a parameter, not a quote.
2. **The stage-5 return is a risk premium, not alpha.** `corr(IV30, future RV) = 0.17`; the ex-post premium was ~0.65 vol points in 2021 (tradable signal 0.48). It is insurance premia, and it will lose money in a volatility crisis.
3. **The stage-4 negative result depends on the fee level.** At a market-maker fee (≈¥0.30/contract) the conclusion would change; at retail fees (¥7.8) it does not.
4. Single underlying (510050), single structure (ATM straddle), 97 trades in stage 5 — finite statistical power.

---

## 中文摘要

本仓库复现 Gatheral–Jacquier 的 SVI 曲面，并评估它在上证 50ETF 期权（2016–2026，9,432 切片 / 155,618 报价）上的能力边界：

1. **曲线层成立**：IV 拟合误差中位 14.7bp，报价区内蝶式违规 3.29%、日历违规 0.19%。
2. **参数层不可检验**：单边报价窗仅 \|k\|≲0.16，ρ 的相对标准误 2.02、条件数 3×10⁹——这是数据边界而非算法问题。
3. **残差不可交易，且可定价**：42bp 首日收敛里 70.4% 发生在开盘前；可收割部分约 3.3bp，盈亏平衡 149–182bp，需费率降到 0.30 元/张。
4. **真正可用的是状态变量**：30 天 ATM IV 减未来 20 日已实现波动，**已实现**溢价中位 3.37 个波动率点（68.9% 为正；可交易信号为 2.26 点、74.0% 为正）；月度卖出平值跨式扣费后 2.9%/年（Sharpe 0.95，最深回撤 7.5%）。

完整中文报告见 [`docs/REPORT.pdf`](docs/REPORT.pdf)（23 页）。

---

## Citation

```bibtex
@misc{svi50etf2026,
  title  = {SVI on SSE 50ETF options: reproduction, identifiability limits, and the price of trading the residual},
  author = {Anonymous},
  year   = {2026},
  note   = {https://github.com/<your-handle>/svi-50etf}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). Text and figures: CC BY 4.0.
Market data: property of the Shanghai Stock Exchange / Sina; obtain it through the provided scripts, do not redistribute it.
