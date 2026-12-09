# Contributing

先把三件事读一遍再动手：`README.md`（这个项目做什么、不做什么）、`configs/protocol.yaml`（事前冻结的协议）、
`data/README.md`（行情数据不可再分发）。

## 1. 项目边界

本仓库是 **raw SVI** 的「复现 + 可辨识性 + 残差 + VRP」研究，单一标的（510050）。

- 在范围内：曲线拟合质量、参数可辨识性、残差交易的完整成本、把曲面当状态变量。
- 不在范围内：SSVI 多模型对照（A/B/C）、风险中性密度（RND）、做市/盘口仿真、多标的推广。
  这些不是「顺手加一下」，而是另一篇论文；想推进请先开 issue 讨论，不要直接提 PR。

## 2. 环境

需要 Python 3.10+（结果口径用 3.10.8 + `requirements.txt` 的 pin）。

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

跑全链路：

```bash
python src/fetch_sse_panel.py --phase all --workers 6   # 约 1 小时，需联网
python run_all.py                                        # 约 25 分钟；幂等，已有产物会跳过
python run_all.py --force --only 阶段四                   # 只重跑某一步
```

没有数据也能做的检查（CI 就只跑这两个）：

```bash
python -m compileall -q src run_all.py
python -c "import sys; sys.path.insert(0, 'src'); import data_pipeline, svi_calibration; print('ok')"
python tests/test_stage1_integrity.py      # 需要 cache/，无数据会失败，属正常
```

## 3. 目录与命名（硬规则）

| 类型 | 规则 | 例子 |
|---|---|---|
| 仓库 / 目录 | 小写、连字符或复数、语义化 | `svi-50etf`、`results/`、`reports/` |
| Python | `snake_case.py`，放 `src/` | `run_stage4_backtest.py` |
| 图 | `figN_topic.png`，N 与报告出现顺序一致，**纯 ASCII** | `fig7_vrp.png`（不要 `图7.png`） |
| 表 | `stageN_topic.csv`，口径后缀沿用现有写法 | `stage4_open_summary.csv` |
| 文档 | 约定文件用大写；其余小写 | `README.md`、`CONTRIBUTING.md` |
| 分支 | `main` + `feat/...` `fix/...` `docs/...` | `feat/vrp-robustness` |
| 版本 | 语义化 | `v1.0.0` |
| commit | Conventional Commits | `feat: add open-execution backtest` |

代码、文件名统一 ASCII；注释与报告正文可以中文。

**新增需要入库的结果表**：`.gitignore` 用 `results/tables/*` + allowlist 的写法，默认忽略一切。
新表必须同时在该文件加一行 `!results/tables/<name>.csv`，否则它不会进 PR；同时在 PR 里写明重建命令。

## 4. 工作流

```bash
git switch -c feat/vrp-robustness
# ... 改代码、跑通、更新报告 ...
git add -A && git commit -m "feat: add VRP robustness across vega buckets"
git push -u origin feat/vrp-robustness
```

- 一个 PR 只做一件事；口径调整与新增分析不要混在同一个 PR 里。
- 提交前 `git status` 扫一眼：不能出现 `cache/`、`*.parquet`、`*.docx`、`*.log`、19 MB 的 `cleaned_option_surface_data.csv`。
- CI（`.github/workflows/ci.yml`）必须绿：字节码编译 + 无数据导入冒烟测试。CI 不跑全量，也不联网。
- PR 描述用 `.github/pull_request_template.md` 的清单逐条勾。

## 5. 协议冻结（最重要的一条）

`configs/protocol.yaml` 里的过滤规则、窗口划分、摩擦假设是**事前**定死的。改动它的正确姿势：

1. 单开一个分支，PR 标题写明 `protocol:`；
2. 在 `CHANGELOG.md` 的 §Protocol changes 记一行：改了什么、为什么、哪些已归档产物失效；
3. 失效的 `results/` 表要么用新 `--tag` 另存，要么删除后重建——**不要**用新口径覆盖旧结果再声称「结果没变」；
4. 报告中受影响的数字同步更新。

不允许为了让结果好看而调过滤规则、窗口或成本假设。发现问题请开 issue，不要静默改。

## 6. 报告与图

- `reports/*.md` 是唯一源文件；图路径写成 `../results/figures/figN_topic.png`。
- `docs/REPORT.pdf` 由 `reports/main_report.md` 渲染得到，不要手改 PDF：

  ```bash
  python src/md2docx.py reports/main_report.md      # -> reports/main_report.docx
  # 再用 LibreOffice 转 PDF，替换 docs/REPORT.pdf
  ```

- 改图必须同步：`reports/main_report.md` 的图注、`README.md` 的 Figures 表格、正文引用的数字。
- 负结果和已知缺陷照写，不要删掉「不成立」的部分——这个仓库的价值一半在负面结论上。

## 7. 数据

- 不提交任何行情数据、缓存、账号、cookie、API key。`cache/` 已在 `.gitignore` 里。
- 数据只从上交所 / 新浪的公开接口取（`src/fetch_sse_panel.py`），不引入需要登录或付费的源。
- 发现数据源结构变化（字段改名、接口下线）请优先开 bug issue，并在 `data/README.md` 记录。

## 8. Issue 与 PR

- Bug：`.github/ISSUE_TEMPLATE/bug_report.md`（要带复现命令、环境、日志）。
- 新功能：`.github/ISSUE_TEMPLATE/feature_request.md`，先过一遍「是否在边界内」。
- PR：`.github/pull_request_template.md`，清单勾完再提交评审。

## 9. 版本发布

- `MAJOR`：口径/协议变更，旧结果不可比；`MINOR`：新增分析或阶段；`PATCH`：修 bug、文档。
- 打 tag 前把 `CHANGELOG.md` 的 `[Unreleased]` 收成正式版本号，Release notes 直接从中摘。
