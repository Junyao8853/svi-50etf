## 这个 PR 做了什么

<!-- 1–3 行；关联 issue: #... -->

## 类型

- [ ] feat（新分析 / 新脚本 / 新图）
- [ ] fix（修 bug：代码或数字）
- [ ] docs（报告、README、注释）
- [ ] chore（CI、依赖、清理）

## 自检

- [ ] `python -m compileall -q src run_all.py` 通过
- [ ] `python tests/test_stage1_integrity.py` 通过（有 `cache/` 时）
- [ ] 受影响的流水线步骤已重跑：`python run_all.py --force --only <关键字>`
- [ ] 新图符合 `figN_topic.png`、新表符合 `stageN_topic.csv`，全部 ASCII 文件名
- [ ] 未提交 `cache/`、`*.docx`、`cleaned_option_surface_data.csv`、`*_cohorts.csv` 等大数据
- [ ] 若新增需要入库的表，已同步 `.gitignore` 的 allowlist，并在下表写明重建命令
- [ ] 未改 `configs/protocol.yaml`；若改了，已在 `CHANGELOG.md` §Protocol changes 记录，并列出失效的结果表
- [ ] 报告里的图路径仍指向 `../results/figures/`（`reports/*.md`）

## 新产物（含重建命令）

| 文件 | 生成命令 |
|---|---|
|  |  |

## 给 reviewer 的提示

<!-- 哪个数字最容易看错，应该重点核对哪个表 / 哪张图 -->
