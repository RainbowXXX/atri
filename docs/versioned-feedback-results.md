# 来源版本、观察与推理期反馈学习

本轮将词元查询器、精度控制、文本缓存驱逐与会话参数更新接到同一条路径。四个会话各有八条事实：完整读取后最终原问题正确 30/32，自适应读取正确 29/32；四次来源修正均成功重新观察并更新答案。相同观察路径的冻结适配器仅正确 4/32。这里验证了明确反馈下的局部参数学习，正常常识、语义改写泛化及多输入能力仍未达成。

后续 [超过回放容量的长会话实验](long-session-results.md) 已发现早期事实遗忘，并增加默认关闭的同版本反馈重学选项。以下八事实结果保留作为短会话基线，不能外推为可靠长期保留。

## 实现与数据流

实现入口为 [versioned_observer.py](../src/ai/versioned_observer.py)，实验和独立重载入口为 [versioned_feedback.py](../src/ai/versioned_feedback.py)。

```mermaid
flowchart LR
    Q[自然问题] --> E[词元 LSTM 查询向量]
    E --> P[观察精度策略]
    P --> C[有界文本缓存与驱逐]
    S[带版本的已到达文本源] --> C
    C --> R[LSTM 跨度读取器]
    C --> F[实际交付的外部核验反馈]
    F --> A[会话隐状态低秩适配与回放]
    A --> G[冻结残差 LSTM 核心生成]
    S --> V[来源版本门控]
    V --> G
```

`VersionedTextSource.publish(source_id, version, arrived_at, text, feedback)` 保持逻辑来源 ID 与整数地址，要求同一来源版本严格增加、全局到达时间不倒退。版本水位在缓存驱逐后仍保留。`VerifiedFeedback(question, answer, start, end)` 是外部提供的核验标注，答案必须等于指定文本跨度；短读只有实际交付到答案末尾才暴露该反馈。完整缓存转短读同样过滤标注。

`VersionedFactPipeline.observe_and_learn(question)` 发出查询并读取证据，运行跨度读取器，但只用交付到的明确反馈更新适配器，读取器猜测不进入训练标签。同一来源版本不会重复更新已学习的问题。`publish` 会使旧文本缓存失效并移除该来源对应的旧问题回放；底层来源直接更新后，观察路径也会检测版本变化。

`generate(question)` 在已知问题来源过期时返回 `needs_observation` 和空答案。重新交付新版反馈后，通过适配器生成答案；生成阶段不查询原文或直接返回标注。未知问题走冻结核心。旧来源重新核查可依据已记录的来源 ID 定位，因此纠错步骤不是每次都重新进行自由检索。

当前版本门控按精确问题字符串记录来源。它没有实现语义改写的旧知识阻断，也没有从参数中擦除旧知识。不同来源对同一问题的权威冲突会被拒绝，尚无自动裁决策略。

## 实验设置

使用既有 `runs/edu-qa/checkpoint.pt`，384 宽、4 层残差 LSTM、RMSNorm、共享输入输出嵌入、有界局部注意力和 4096 BPE 词表，约 690 万参数。核心 SHA256 为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。未采用近期没有改善常识的候选核心。

从 SciQ validation 的 813 条可交付精确答案跨度中，以 seed 9001 选择四个独立会话；每会话八条反馈事实、两条未观察问题。适配器 seed 42、rank 32，每次新反馈更新 20 步；缓存容量为 2，回放容量为 8。这是评测时允许监督适配的协议，不能解读为未经学习的 SciQ 验证成绩。

先发布八个版本 1 来源，经自然问题观察学习并回访；再把第一个来源的答案跨度替换为首个干扰答案，发布版本 2，检测过期门控并重读学习。这是人工构造的来源变化，不是现实科学事实更正或自主辨别真假。

## 实际结果

| 模式 | 初次学习 EM | 最终原问题 EM | 修正答案 | 其他最终答案 | 最终包装问题 EM | 梯度更新步数 |
| --- | --- | --- | --- | --- | --- | --- |
| 完整读取、学习驱逐 | 30/32 | 30/32 | 4/4 | 26/28 | 29/32 | 680 |
| 自适应精度、学习驱逐 | 29/32 | 29/32 | 4/4 | 25/28 | 28/32 | 660 |
| 完整读取、冻结适配器 | 5/32 | 4/32 | 0/4 | 4/28 | 1/32 | 0 |
| 完整读取、LRU | 30/32 | 30/32 | 4/4 | 26/28 | 29/32 | 680 |

完整读取与冻结对照的来源、版本、交付词元及缓存命中轨迹一致。完整读取与 LRU 的初次、保留和最终输出一致，当前实验没有学习驱逐优势。报告中的 `current_questions` 只表示来源版本已刷新，不表示生成正确；冻结对照同样有 30 个 current 问题。

四次修正前都已学到该问题，更新到达后都拒绝旧版本输出；短读或自适应首次重读均交付到了修正跨度，各产生 20 步更新，第二次重读没有重复更新。答案超出短读范围时保持待观察的情况由单元测试覆盖，本次四例没有测到该难例。

| 模式 | 读取器证据词元 | 外部交付词元 | 观察次数 | 缓存命中 | 重复外部读取 |
| --- | --- | --- | --- | --- | --- |
| 完整读取 | 7370 | 6678 | 72 | 4 | 34 |
| 自适应精度 | 6386 | 5362 | 84 | 10 | 40 |

冻结和 LRU 对照成本均与完整读取相同。自适应精度减少约 13.35% 读取器词元和 19.71% 外部词元，同时少答对一条事实；这不是总计算节省或成本效用最优的证据。重复外部读取同时包含精度升级和驱逐后的重读，不能当成精确驱逐次数。

八条未观察问题最终目标 EM 均为零；未知问题使用冻结核心本身会隔离适配器影响，不能据此宣称广泛稳定性。包装格式变化也不是独立语义改写测试。漏学事实受检索或交付范围影响，逐题记录保留在报告中。

原始报告：[完整读取](../results/versioned-feedback-full.json)、[自适应精度](../results/versioned-feedback-adaptive.json)、[冻结对照](../results/versioned-feedback-frozen.json)、[LRU 对照](../results/versioned-feedback-lru.json)、[匹配轨迹比较](../results/versioned-feedback-comparison.json)。

## 保存、审计与复现

保存包含适配器、优化器、来源事件历史、版本与问题来源关系、配置和组件哈希；恢复核验核心和组件一致性。文本缓存负载及驱逐循环状态从冷状态开始，恢复后不保证相同观察成本轨迹。来源历史、索引、版本元数据和审计记录仍会增长，容量限制不等于总内存有界。

完整、自适应、冻结和 LRU 四种模式已经在独立进程各重载 80 次最终原问题/包装问题及未观察问题探测，共 320 次，全部输出一致，共享模块权重未变。见 [完整模式审计](../results/versioned-feedback-full-audit.json)、[自适应审计](../results/versioned-feedback-adaptive-audit.json)、[冻结审计](../results/versioned-feedback-frozen-audit.json) 和 [LRU 审计](../results/versioned-feedback-lru-audit.json)。118 项单元测试通过，包含交付跨度过滤、过期缓存、回放失效、版本水位、底层更新检测、恢复优化器续步一致性及错误哈希拒绝。

以下运行需要新的输出目录；默认使用已训练的核心、查询器、读取器和驱逐器。

```bash
uv run --no-sync python -m ai.versioned_feedback \
  --output results/versioned-new.json --sessions-output runs/versioned-new
uv run --no-sync python -m ai.versioned_feedback \
  --precision-policy runs/token-precision-seed42/checkpoint.pt \
  --output results/versioned-adaptive-new.json --sessions-output runs/versioned-adaptive-new
uv run --no-sync python -m ai.versioned_feedback \
  --adapter-kind frozen \
  --output results/versioned-frozen-new.json --sessions-output runs/versioned-frozen-new
uv run --no-sync python -m ai.versioned_feedback \
  --strategy lru \
  --output results/versioned-lru-new.json --sessions-output runs/versioned-lru-new
uv run --no-sync python -m ai.versioned_feedback \
  --audit-report results/versioned-new.json --output results/versioned-new-audit.json
uv run --no-sync python -m unittest discover -s tests
```

FineWeb/FineWeb-Edu 的语言预训练流程见 [训练说明](fineweb-training.md)。本轮统一了显式来源反馈路径，没有把 FineWeb 自回归 loss 变成自主核验、观察策略或遗忘监督。下一阶段需要更长会话、超过回放容量的来源修正、缺失反馈及问题语义改写测试，并继续解决基础常识不足。
