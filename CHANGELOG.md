# Changelog

本文件记录对外可见的变更。方法层面的变更（`configs/protocol.yaml` 的任何数值 / 口径改动）也必须在此留痕，见 §Protocol changes —— 该小节即 `configs/protocol.yaml` 文件头所指的变更记录。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [SemVer](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- 工程文件：`CONTRIBUTING.md`、`CHANGELOG.md`、`.github/ISSUE_TEMPLATE/`、`.github/pull_request_template.md`

## [1.0.0] - 2026-12-09

首个可复现版本：raw SVI 在 50ETF 期权（510050，2016-01 → 2026-12，9,432 切片 / 155,618 报价）上的
曲线复现、参数可辨识性审计、残差交易的完整成本证明、以及把曲面当状态变量的 VRP 策略。

### Added

- 取数与缓存层 `src/fetch_sse_panel.py`（universe / OHLC / calendar 三段，`--phase`、`--workers`）
- 阶段一清洗与切片 `src/build_dataset.py`：清洗漏斗、看跌看涨平价隐含远期、BS 反解 IV
- 阶段二 raw SVI 校准 `src/svi_calibration.py`、`src/run_stage2_calibration.py`（含日历惩罚、标准误、JᵀJ 条件数）
- 阶段三诊断与图 1–4 `src/run_stage3_figures.py`
- 阶段四开盘快照 `src/open_snapshot.py`、残差回测 `src/run_stage4_backtest.py`（`--entry/--exit/--hedge`，五组口径：`close`、`open`、`openopen`、`openfwd`、`openrob`）、盘口与收敛审计 `src/run_stage4_open_checks.py`、图 5–6 `src/build_stage4_report.py`
- 阶段五 VRP 策略 `src/run_stage5_vrp.py`、图 7–9 `src/build_stage5_figures.py`
- 一条命令流水线 `run_all.py`（幂等；`--force` / `--fetch` / `--only`）
- 事前冻结协议 `configs/protocol.yaml`：过滤规则、anchor / oos 窗口、摩擦假设
- 报告：`docs/REPORT.pdf`（23 页）、`reports/*.md`、`results/figures/fig1…fig9`、精选表 `results/tables/`
- CI：字节码编译 + 无数据导入冒烟测试（`.github/workflows/ci.yml`）

### Fixed

- BS 反解二分回退中的广播错误（详见报告附录）
- 除权换码时把 `security_id` 当作 `contract_id`，导致合约张冠李戴（详见报告附录）

### Protocol changes

- 无。v1.0.0 为冻结基线。

<!--
今后每次改动 configs/protocol.yaml，在此追加：

### Protocol changes
- 2026-12-10：`filters.max_abs_k` 2.0 → 1.5（理由：…）
  失效产物：results/tables/calibration_error_summary.csv、fig3_rmse_lee.png
-->
