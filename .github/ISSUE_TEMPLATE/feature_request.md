---
name: Feature request
about: 新增分析、脚本或图表（先确认没有越过 raw SVI 的边界）
title: "[feat] "
labels: enhancement
assignees: ''
---

## 想解决什么问题

<!-- 现有代码/报告在哪个问题上不够用，不要从"加个模型"开始 -->

## 是否在本项目边界内

- [ ] 属于 raw SVI：曲线拟合、参数可辨识性、残差交易、VRP
- [ ] 属于 SSVI 多模型对照 / RND / 做市仿真 → **先开 issue 讨论**，不要直接提 PR（见 README「Out of scope」）

## 方案草案

<!-- 新脚本放 src/，snake_case.py；新图 figN_topic.png；新表 stageN_topic.csv -->

- 新脚本：
- 输入：
- 产出表 / 图：

## 对协议与已归档结果的影响

- 是否需要改 `configs/protocol.yaml`：
- 若改，哪些 `results/` 表会失效：
- 是否需要在 `CHANGELOG.md` 的 §Protocol changes 留痕：

## 验收标准

<!-- 别人 clone 后用什么命令能跑出来、落到哪个文件 -->
