---
name: Bug report
about: 复现失败、数字对不上、脚本报错
title: "[bug] "
labels: bug
assignees: ''
---

## 现象

<!-- 一句话说清哪里坏了：报错 / 数字与报告不符 / 图与表不一致 -->

## 复现命令

```bash
# 原样粘贴，保留 --tag、日期区间、--only 等参数
python run_all.py --force --only 阶段二
```

## 预期 vs 实际

| | 内容 |
|---|---|
| 预期 |  |
| 实际 |  |

## 环境

- OS：
- Python（`python -V`）：
- 依赖：`python -c "import pandas,numpy,scipy,matplotlib;print(pandas.__version__,numpy.__version__,scipy.__version__,matplotlib.__version__)"`
- 是否改过 `configs/protocol.yaml`：否 / 是（改了什么）：

## 数据状态

- 是否已运行过 `python src/fetch_sse_panel.py --phase all`：
- `cache/` 是否存在、覆盖到哪一天：
- 相关产物（`results/tables/*.csv`、`results/figures/*.png`）的生成时间：

## 日志

```text
# 贴报错最后 30 行；results/stage2_run.log、results/stage4_run.log 里也有完整日志
```

## 自查

- [ ] 已记录当前 commit（`git log -1 --oneline`）
- [ ] 已用 `--force` 重跑过，排除"产物已存在被跳过"
- [ ] 已确认跑的是本仓库代码，不是 `_quarantine/` 里的旧脚本
