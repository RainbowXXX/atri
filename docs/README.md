# 文档入口与运行路线

这是一个用真实训练检验设计的 LSTM 研究原型。已实现文本语言核心、问题向量观察、两档实际读取、有限缓存驱逐和显式反馈在线适配；尚未达到可靠常识或通用智能。合成空间信号已接入同一冻结语言 LSTM，形成查询、实际读取和文本回答闭环；自然图像/音频仍未训练，空间观察已接入内容适配器、来源版本回放与独立查询校准层；动作监督或外部充分性标量奖励下能适应合成端口的编号修订，但尚未验证自主构造奖励或新观察语义，也未与学习驱逐统一。

## 从哪里开始

| 内容 | 文档 | 实现入口 |
| --- | --- | --- |
| 容量问答最终结果 | [有限泛化收益、常识与保持](capacity-qa-results.md) | `evaluate_capacity_qa.py`、`evaluate_qa_preservation.py` |
| 更多文本与训练量候选（尚未训练） | [绑定设计及已排队执行链](diverse-pretraining-design.md) | `probe_pretraining_precision.py`、`run_diverse_pretraining.py`、`assess_diverse_pretraining.py` |
| 可选 BF16 预训练及实际 dtype 验证 | [环境问题、修正和测试范围](bf16-pretraining.md) | `subword.py --precision bf16`、`language.py` |
| FineWeb 扩充与评估文本重叠 | [缓存审计、发现及过滤复查](fineweb-expansion-and-overlap.md) | `audit_fineweb_expansion.py`、`scan_pretraining_overlap.py`、`filter_pretraining_overlap.py` |
| 容量对照匹配问答（已完成） | [固定训练及评估入口](capacity-qa-progress.md) | `run_capacity_qa.py`、`finish_capacity_qa.py`、`evaluate_capacity_qa.py` |
| 容量预训练最终结果 | [预测改善、常识未达标](capacity-pretraining-results.md) | `evaluate_capacity_experiment.py` |
| 从头训练的 630 万/7,138 万参数容量对照（预训练完成） | [固定方案与进度入口](capacity-pretraining-plan.md) | `run_capacity_pretraining.py`、`audit_capacity_pretraining.py` |
| 审核改写与重复原题的匹配训练 | [来源、训练与迁移验证](reviewed-rewrite-training-results.md) | `prepare_reviewed_replay.py`、`evaluate_reviewed_replay.py` |
| 教师改写质量与审核 | [提案、错误与导出检查](question-rewrite-quality-results.md) | `question_rewrites.py`、`audit_question_rewrites.py` |
| 均衡覆盖第二种子与在线学习保持 | [复现与限制](qa-coverage-replication-results.md) | `evaluate_qa_preservation.py` |
| 每条问题/模式的均衡训练覆盖 | [训练、迁移及覆盖审计](qa-balanced-coverage-results.md) | `qa.py`、`PairedEpochSampler` |
| 长预训练能否改善事实问答 | [匹配训练与曝光诊断](qa-pretraining-transfer-results.md) | `qa.py`、`evaluate_qa_pretraining_transfer.py` |
| 扩大 FineWeb-Edu 预训练 | [固定方案与评估](long-pretraining-results.md) | `subword.py`、`evaluate_pretraining.py` |
| LSTM 遗忘门时间尺度初始化 | [匹配训练与常识诊断](chrono-initialization-results.md) | `language.py`、`subword.py` |
| 奖励查询与文本反馈共存、PIQA 诊断 | [结果及限制](bandit-retention-results.md) | `bandit_retention.py` |
| 状态、来源、观察和遗忘的整体设计 | [架构](observer-memory-architecture.md) | `versioned_observer.py` |
| 当前能力与缺口 | [目标审计](observer-training-status.md) | 各模块独立评估 |
| FineWeb/FineWeb-Edu 流式准备与训练 | [数据训练](fineweb-training.md) | `fineweb.py`、`subword.py` |
| FineWeb 冻结核心的观察器第二种子 | [训练与重载验证](fineweb-observer-replication.md) | `train_observer.py`、`evaluate_memory.py` |
| FineWeb 实际粗/细观察与有限缓存 | [训练、成本对照及长历史](bounded-fineweb-results.md) | `observer_language.py`、`train_observer.py` |
| 统一观察、精度、缓存和在线适配原型 | [合成任务结果与限制](adaptive-agent-results.md) | `adaptive_agent.py` |
| 现代语言核心与 SwiGLU 扩展 | [核心实验](feed-forward-results.md)、[复现](feed-forward-replication-results.md) | `language.py` |
| 无选项常识短答案监督与 FineWeb 回放 | [最新问答实验](commonsense-answer-results.md) | `prepare_commonsense_qa.py`、`qa.py` |
| 训练期人工解释辅助目标与泛化对照 | [解释监督结果](rationale-training-results.md) | `prepare_rationales.py`、`qa.py` |
| NQ-Open 多参考答案知识监督与遗忘诊断 | [NQ 训练结果](nq-training-results.md) | `prepare_nq.py`、`nq_audit.py`、`scripts/evaluate_nq.py` |
| 新知识与旧问答保留的匹配对照 | [旧任务回放结果](nq-retention-results.md) | `qa.py`、`qa_training_audit.py` |
| 五任务监督与 FineWeb 回放 | [多任务结果](multitask-results.md) | `multitask.py`、`scripts/evaluate_multitask.py` |
| 原生续写提示下的常识监督 | [实验方案与结果](native-multitask-results.md) | `multitask.py --native-choice-format` |
| 原生续写第二种子与历史留出复现 | [复现结果](native-replication-results.md) | `scripts/evaluate_native_holdout.py` |
| 答案启动诊断与首词权重训练对照 | [首词实验结果](answer-start-results.md) | `qa_diagnostics.py`、`qa.py` |
| 问题向量与真实观察精度 | [词元查询](token-observer-results.md)、[首次观察](first-observation-results.md) | `token_observer.py`、`observation_gate.py` |
| 问题向量选择正文窗口与精度 | [窗口训练及实际成本](window-observation-results.md) | `window_observer.py`、`window_precision.py` |
| 窗口接入版本缓存与在线参数学习 | [独立来源反馈实验](window-feedback-results.md) | `versioned_observer.py`、`versioned_feedback.py` |
| 改写问题的适配器迁移与错误匹配 | [语义来源诊断](semantic-provenance-results.md) | `provenance_scope.py` |
| LSTM 词元对齐问题比较训练 | [独立 QQP 与迁移结果](pair-equivalence-results.md) | `pair_equivalence.py` |
| 高词汇重叠非等价监督与域内校准 | [PAWS 匹配训练结果](paws-pair-results.md) | `paws_pair.py` |
| PAWS 扩大覆盖与新增保留评测 | [4K 预算与迁移停滞](paws-coverage-results.md) | `evaluate_paws_pairs.py --reserved-development` |
| 校准标签冲突与问题难负例训练 | [标签审计及匹配续训](hard-negative-scope-results.md) | `audit_scope_labels.py`、`paws_pair.py --hard-negatives` |
| 输入侧独立词嵌入训练 | [冻结嵌入对照](pair-embedding-results.md) | `paws_pair.py --train-embedding` |
| 反馈改变循环状态的低秩输入适配 | [匹配训练与改写诊断](recurrent-adaptation-results.md) | `versioned_feedback.py --adapter-kind recurrent` |
| 学习将反馈更新迁移到等价问法 | [一阶元学习及匹配对照](meta-feedback-results.md) | `meta_facts.py train/evaluate` |
| 元训练保持零反馈输出不变 | [两个初始化种子与新增保留诊断](zero-output-meta-results.md) | `meta_facts.py train --zero-output-init` |
| 循环反馈更新时保护原模型预测 | [稳定性与迁移取舍](recurrent-anchor-results.md) | `meta_facts.py evaluate --anchor-weight` |
| 元训练会话扩大到八条事实 | [容量对照与固定保留任务](eight-fact-meta-results.md) | `meta_facts.py train --facts 8` |
| 元训练显式版本纠错 | [新目标、旧事实保留与改写](correction-meta-results.md) | `meta_facts.py train --correction` |
| 排除额外更新次数的课程对照 | [重复反馈与纠错内容](matched-feedback-results.md) | `meta_facts.py train --repeat-feedback` |
| 无动作标签：实际读包奖励训练查询 | [两配置与零成本对照](bandit-query-results.md) | `bandit_query.py`、`train_bandit_query.py` |
| 查询层在线校准端口规则、与内容更新隔离 | [两配置校准与实际包回放](query-adaptation-results.md) | `query_adaptation.py`、`train_query_adaptation.py` |
| 固定反馈下保护查询、适配包与回答 | [控制漂移定位与两配置复现](control-retention-results.md) | `control_retention.py`、`spatial_facts.py` |
| 空间/文本共同推理期学习与版本回放 | [跨输入遗忘及查询保护实验](spatial-online-results.md) | `spatial_facts.py`、`train_spatial_facts.py` |
| 同一语言 LSTM 生成空间查询、接收观察并输出文本 | [语言闭环与两种子验证](spatial-language-results.md) | `spatial_language.py train/evaluate` |
| 查询向量控制二维输入区域与精度 | [空间端口、两种子和读取干预](spatial-observer-results.md) | `spatial_observer.py train/evaluate` |
| 学习驱逐与重新读取 | [缓存实验](text-cache-results.md) | `text_cache.py`、`forgetting.py` |
| 来源修正与推理期学习 | [版本化反馈](versioned-feedback-results.md)、[重要性约束](consolidation-results.md) | `versioned_observer.py`、`online_facts.py` |

## 本机快速验证

使用已安装的 CUDA PyTorch，命令保留 `--no-sync`。以下生成依赖已有检查点；它只生成语言核心续写，没有外部证据。

```bash
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync python -m ai.generate runs/edu-qa/checkpoint.pt \
  --prompt 'Lily was thirsty. She picked up a glass of' --length 64
```

重新运行完整文本来源/观察/反馈会话时，选择新的输出路径：

```bash
uv run --no-sync python -m ai.versioned_feedback \
  --output results/my-versioned.json --sessions-output runs/my-versioned
```

## FineWeb 训练顺序

先流式下载有限文档并按内容去重/划分，然后在训练集拟合 BPE；后续数据复用词表。`subword train` 训练残差 LSTM，可加入逐层 SwiGLU；现有检查点用 `--init` 开始新阶段、`--resume` 严格恢复同阶段。新目录示例：

```bash
uv run --no-sync ai-fineweb prepare --documents 2000 --output data/my-fineweb
uv run --no-sync python -m ai.subword prepare \
  --data data/my-fineweb --output data/my-fineweb-bpe --vocab-size 4096
uv run --no-sync python -m ai.subword train \
  --data data/my-fineweb-bpe --output runs/my-lstm \
  --width 384 --layers 4 --ffn-width 1536 \
  --sample-mode documents --seq-length 512 --batch-size 8 --steps 1000
```

网络镜像、固定数据版本、许可、冻结词表与 FineWeb-Edu 命令见 [完整训练说明](fineweb-training.md)。本入口是有界样本训练，不会加载整个 FineWeb。标准下一词元训练只训练语言核心；观察与遗忘还需要专门任务和目标。

## 如何判断进展

分别报告语言预测、无外部证据自由回答、正确/空/错配上下文常识、观察成本、旧事实保留及来源修正。缓存命中、原文提取或反馈后记住同一道题不能替代常识和语义泛化。规范核心目前为 `runs/edu-qa/checkpoint.pt`，新增候选独立保存；各实验文档保留当时的测试数量和限制。
