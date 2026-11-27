# 循环适配的预测保护与知识迁移取舍

2026-10-18：循环输入适配现支持输入词元轨迹形式的冻结预测 KL 约束。两个初始化种子上，约束显著减少固定相邻诊断中的回答损伤，但同时降低科学改写正确数。它是可选的稳定性工具，没有同时解决知识保留与相关问题泛化，默认不开启。正常常识、多输入及可靠自主学习仍未达成。

## 为什么需要新的 anchor 表示

旧输出侧适配使用冻结隐状态缓存作为原模型预测的锚点。循环输入适配会改变 h/c，旧隐状态不能代表更新后的计算，因此此前明确拒绝这种配置。

新增 `prediction_anchors(..., token_trajectories=True)` 保存问题前缀、冻结核心自由生成的输入词元、答案起始位置和逐步词表概率。更新时用当前适配器从头重算轨迹，再计算冻结概率到当前概率的 KL。旧缓存隐状态路径保持兼容；循环模式仍拒绝没有词元轨迹的锚点。

每次反馈的损失是当前/回放事实交叉熵的平均，加上固定系数的 anchor KL 平均。锚点在优化步间确定性轮换，保存会话同时保存锚点与轮换步数，可精确续训。推理不需要这些记录，独立生成前清空反馈、观察和 anchor 存储。

这保护的是原模型预测，不保证原预测正确，也不构成新的常识标签。教师生成概率由冻结核心产生，未使用 anchor 问题的参考答案；正式事实学习仍只来自明确交付的版本化反馈。

## 固定配置与真实训练

使用 [零初始输出元训练](zero-output-meta-results.md) 的 seed 42/43 三种初始化：未元训练 base、等价问题元监督 candidate、原问题元监督 control。所有初始化和原反馈轨迹固定，每种模式重放相同四个会话，每种共 640 次更新。没有重读来源、没有为原观察失败的问题补发答案。

约束配置预先固定为系数 1、32 个 SciQ **train** 问题、每题 exact/wrapped 两种前缀、每条最多 8 个生成位置，每步取两条轨迹。训练问题按 seed 19011 采样，并排除本次原题、改写、相邻问题的规范化文字。不是语义去污染。约束强度没有按下面诊断结果调优。

| 种子 | 初始化 | 原题：无约束→有约束 /32 | 改写：无约束→有约束 /32 | 相邻原正确保留：无约束→有约束 /12 |
| --- | --- | ---: | ---: | ---: |
| 42 | base | 29→29 | 15→11 | 5→8 |
| 42 | candidate | 28→29 | 19→10 | 3→9 |
| 42 | control | 29→28 | 16→13 | 5→9 |
| 43 | base | 28→29 | 16→12 | 5→10 |
| 43 | candidate | 28→29 | 18→10 | 3→11 |
| 43 | control | 28→29 | 15→12 | 2→10 |

四次来源合成修正的最终原问题，在有约束的六种配置中均能按新目标回答。约束没有消除纠错能力，但泛化到改写明显受抑制。候选原题恢复不意味着整体能力提高：保护与迁移在当前结构下仍冲突。

相邻原正确保留只来自三个手工核实问题、各四个会话，不是 12 条独立知识；原题已接收 SciQ test 显式反馈及合成纠错，改写也是历史代理编写诊断。因此不能把这些数字称为常识基准或独立最终测试。

每会话锚点 tensor 总大小为 4,884,488 字节，包含输入及完整词表概率，不含 Python、优化器和训练激活。每步还增加两条轨迹的循环前向/反向，虽然优化步数相同，计算成本高于无约束方案。本次没有测量吞吐或显存峰值。

## 验证与数值边界

218 项测试通过。新增测试核查冻结生成概率与因果输入位置、约束确实降低小模型预测漂移、保存后继续更新完全一致、删除 anchor/反馈存储后推理不变。真实 CUDA 测试也覆盖带 token anchors 的反向传播、核心无梯度及模式恢复。

独立审计重建 32 个训练问题的抽样，核查保存会话与原运行的反馈问题/答案/版本、步数及回放容量相同。它逐步用冻结核心验证全部 anchor 概率与贪婪输入，再清空含答案的存储，重载 24 个会话，复现 768 次原题、改写和相邻生成探测。生成期间适配器/共享核心逐值不变；审计没有重放全部训练梯度。

实际 CUDA 上整段重算与逐步生成存在数值差异，anchor 词表概率的最大绝对差为约 0.000549。审计按与 anchor 构建相同的增量路径验证其逐值一致，并额外记录整段路径差异，未把不同计算路径声称为位级一致。训练 KL 使用整段重算，目标来自冻结增量生成。

实现为 [online_facts.py](../src/ai/online_facts.py)，真实结果为 `results/recurrent-anchors{42,43}-science.json`，保存会话位于 `runs/recurrent-anchors{42,43}/`。审计脚本为 [audit_recurrent_anchors.py](../scripts/audit_recurrent_anchors.py)，报告为 [初始审计](../results/recurrent-anchors-audit.json) 及 [含纠错分项的审计](../results/recurrent-anchors-corrections-audit.json)。默认语言核心、观察器和来源门控未替换。

## 复跑

```bash
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/recurrent-meta-zero-seed42 \
  --feedback-report results/recurrent-window-feedback.json \
  --anchor-weight 1 --anchor-questions 32 --anchor-batch 2 \
  --anchor-tokens 8 --anchor-seed 19011 \
  --output results/my-recurrent-anchors42.json \
  --sessions-output runs/my-recurrent-anchors42 --device cuda
uv run --no-sync python -m unittest discover -s tests
```

第二种子把 run 改为 `runs/recurrent-meta-zero-seed43`，并使用新的输出目录。固定本次报告的审计可用 `uv run --no-sync python scripts/audit_recurrent_anchors.py --output results/my-recurrent-anchor-audit.json` 重跑。所有输出要求新路径。FineWeb/FineWeb-Edu 仍用于语言核心预训练，具体见 [训练说明](fineweb-training.md)；本次仅更新会话适配器。
