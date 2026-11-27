# 超过回放容量的在线学习与重新学习

将每会话事实从 8 条扩大到 24 条后，容量 8 的回放无法可靠保留早期答案。新增加的同版本反馈重学机制在两组事实上改善最终原问题回答，但仍有修正引起的其他答案损伤。它默认关闭，当前没有稳定长期学习、语义泛化或正常常识的证据。

后续增加 [在线参数重要性约束](consolidation-results.md)，在相同优化步数的三组事实实验中进一步改善保留；下面保留无约束的长会话与重学结果作为基线。

## 问题与实现

此前 [版本化观察实验](versioned-feedback-results.md) 每会话只有八条事实，恰好不超过回放容量。现在两个会话各有 24 条事实、缓存容量 2、回放容量 8。语言核心、查询器、跨度读取器和驱逐策略均保持原检查点，适配器初始化 seed 42，每次反馈 20 步。不同的 seed 9001/9002 只改变事实采样，不是两个优化初始化种子。

原路径在第一次学习后跳过同一来源版本的所有反馈。这避免重复更新，但已被回放驱逐的问题即使生成错误、再次交付正确核验标注，也不会重新学习。

`VersionedFactPipeline(..., refresh_forgotten=True)` 现在支持以下条件全部满足时重新更新：当前交付的反馈对应相同问题和来源版本；该问题已经离开回放；适配器当前生成与交付的核验答案经标准化后不一致。匹配答案、驻留回放的问题、短读未交付标注的情况仍跳过。重学只使用实际观察到的外部标注，不使用跨度读取器猜测，生成入口也不返回标注。

这是一条基于外部反馈的重学规则，没有训练“识别自己已经遗忘”的控制器。来源记录仍按精确问题字符串匹配，事实审计与原始来源历史仍会增长，不能据此宣称总内存有界。

## 受控运行结果

所有运行都先发布 24 条来源，再逐题观察学习、回访一轮，最后更改首条来源的答案并重新观察。初次 EM 是每题首次学习后立即生成的成绩；“回访前”是完成全部初次学习后再统一生成，所以能够看到后续更新造成的遗忘。

| 事实采样 seed | 模式 | 初次正确 | 回访前正确 | 回访后正确 | 修正后最终正确 | 更新步数 |
| --- | --- | --- | --- | --- | --- | --- |
| 9001 | 回放 8，原路径 | 41/48 | 26/48 | 26/48 | 24/48 | 860 |
| 9001 | 回放 24，原路径 | 40/48 | 40/48 | 40/48 | 41/48 | 860 |
| 9001 | 回放 8，允许重学 | 41/48 | 26/48 | 41/48 | 36/48 | 1120 |
| 9001 | 回放 8，允许重学，延迟修正反馈 | 41/48 | 26/48 | 41/48 | 36/48 | 1120 |
| 9002 | 回放 8，原路径 | 45/48 | 30/48 | 30/48 | 32/48 | 940 |
| 9002 | 回放 8，允许重学 | 45/48 | 30/48 | 44/48 | 40/48 | 1200 |

所有运行的首条来源修正都成功，两会话各 2/2。每组重学运行触发 13 次同版本反馈更新，增加 260 步。最终成绩相对原路径分别多正确 12 和 8 条；但修正后从回访成绩分别下降 5 和 4 条，说明局部纠错仍能损伤其他事实。

回放 24 的对照表明，扩大全部事实驻留容量能减轻此任务的遗忘；它每步回放更多样本，不能视为同计算预算。重学也使用更多梯度步，没有匹配额外更新预算的随机重学对照，因此不能将收益归结为重学选择规则优于其他同预算策略。当前没有改动默认配置。

| seed / 模式 | 读取器证据词元 | 外部交付词元 | 观察次数 | 缓存命中 |
| --- | --- | --- | --- | --- |
| 9001：原路径、回放 24、重学 | 10334 | 9822 | 100 | 2 |
| 9001：延迟修正反馈 | 10502 | 9990 | 102 | 2 |
| 9002：原路径、重学 | 10536 | 10460 | 100 | 2 |

已核对每组原路径/重学的事实 ID 和完整来源、版本、词元、外部读取、缓存命中轨迹相同。重学没有新增外部观察，但要生成诊断答案并执行额外梯度，不能宣称总计算免费。两个事实采样组都不是完整或独立语义改写评测。

延迟反馈运行先发布版本 2 的修正文档，不附核验标注。短读及完整重读都不更新参数，已知旧问题仍返回 `needs_observation` 和空答案；之后版本 3 才提供核验标注，两次修正均成功。最终答案与直接附反馈的重学运行相同。没有核验标注时，系统尚不能自主可信地学习新事实。

## 验证和复现

新增测试覆盖同版本重学所需的交付跨度、回放驱逐与答案不匹配条件；无反馈更新保持过期；保存恢复保留重学配置并可精确继续优化。共享语言核心和所有观察模块保持不变。

121 项单元测试通过。六组实际运行分别在独立进程恢复两个保存会话，各核验 104 次最终原问题、包装问题和未观察问题输出，共 624 次，全部一致。审计报告为 [原路径](../results/versioned-long-baseline-audit.json)、[回放 24](../results/versioned-long-full-replay-audit.json)、[重学](../results/versioned-long-refresh-audit.json)、[延迟反馈](../results/versioned-long-delayed-audit.json)、[seed 9002 原路径](../results/versioned-long-baseline-seed9002-audit.json) 和 [seed 9002 重学](../results/versioned-long-refresh-seed9002-audit.json)。这些重载探测只证明最终状态恢复，不是新的独立学习样本。

原始报告与比较：

- [seed 9001 原路径](../results/versioned-long-baseline.json)、[回放 24](../results/versioned-long-full-replay.json)、[重学](../results/versioned-long-refresh.json)、[延迟反馈](../results/versioned-long-delayed.json)。
- [seed 9002 原路径](../results/versioned-long-baseline-seed9002.json)、[重学](../results/versioned-long-refresh-seed9002.json)。
- [轨迹与成本比较](../results/versioned-long-comparison.json)。

以下命令使用新输出路径，重跑需选未存在的目录。

```bash
uv run --no-sync python -m ai.versioned_feedback \
  --episodes 2 --facts 24 --replay-capacity 8 \
  --output results/long-new.json --sessions-output runs/long-new
uv run --no-sync python -m ai.versioned_feedback \
  --episodes 2 --facts 24 --replay-capacity 8 --refresh-forgotten \
  --output results/long-refresh-new.json --sessions-output runs/long-refresh-new
uv run --no-sync python -m ai.versioned_feedback \
  --episodes 2 --facts 24 --replay-capacity 8 \
  --refresh-forgotten --withhold-correction-feedback \
  --output results/long-delayed-new.json --sessions-output runs/long-delayed-new
uv run --no-sync python -m ai.versioned_feedback \
  --audit-report results/long-refresh-new.json --output results/long-refresh-new-audit.json
uv run --no-sync python -m unittest discover -s tests
```

将 `--seed` 改为 9002 复测第二组事实，将 `--replay-capacity` 改为 24 复测大回放对照。恢复仍从冷文本缓存开始，不保证恢复后相同观察成本轨迹。

下一步需要匹配额外梯度预算的重学对照、来源修正后的稳定性约束和语义改写测试。此结果定位了短会话掩盖的遗忘问题并部分改善它，没有完成完整智能目标。
