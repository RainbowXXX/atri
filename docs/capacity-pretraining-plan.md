# 从头训练的 LSTM 容量对照

已完成预训练与完整能力评估，见 [最终预训练结果](capacity-pretraining-results.md)。下文保留固定方案和历史阶段记录；当前两臂问答阶段正在运行。

2026-10-18：大小模型均已完成全部固定训练预算，完整能力评估与重载复核正在执行。上一轮 [审核改写续训](reviewed-rewrite-training-results.md) 显示小核心能拟合事实，但新问法和正常常识仍弱。本轮直接检验显著增加循环容量在固定 token 预算下是否有帮助，保留完整目标，不以预训练 loss 代替正常常识或自主观察证明。

## 预先固定方案

方案保存在 [plan.json](../results/capacity80/plan.json)，在训练启动前写好并由执行记录绑定哈希。

| 核心 | 宽度 | LSTM 层数 | 参数 | 初始化 |
| --- | ---: | ---: | ---: | --- |
| 小核心对照 | 384 | 4 | 6,305,664 | 从头训练，seed 80 |
| 大核心 | 1,024 | 8 | 71,377,920 | 从头训练，seed 80 |

两者均为残差、RMSNorm、绑定输入/输出词嵌入的 LSTM，词表 4,096，无额外注意力或 FFN。两个模型均从头训练，避免把较大新核心与已经训练过更多 token 的旧核心直接作容量归因。宽度和深度同时变化，不单独归因其中一个；不同参数量也消耗不同的初始化 RNG，因此不要求两种架构的最终 CPU RNG 一致。

使用同一固定 FineWeb-Edu BPE 缓存，55,220,341 个训练词元、44,904 篇训练文档，来源和许可见 [FineWeb 说明](fineweb-training.md)。tokenizer 冻结，所有数据文件及元数据 SHA256 均在方案中固定。每个模型 batch 8、长度 256、32,000 步，共 65,536,000 个采样目标 token；使用相同 Python 采样种子，窗口轨迹应相同。随机窗口可以重复和重叠，这不是唯一数据覆盖量。

AdamW，基础 lr 0.0005，clip norm 1；500 步预热后按固定 32,000 步 horizon 余弦下降至 10%。每 250 步记录训练 loss，每 2,000 步在固定内部验证窗口诊断并原子保存 `latest.pt`。使用固定最后一步，不根据常识题选择停止点；只在运行时或数值失败时处理故障。

预算匹配的是 token 和优化器步数，不匹配 FLOPs。大核心约 11.3 倍参数，但 token/参数更少，不能称其已经充分或最优训练，负面结果也不证明扩大 LSTM 不可行。

## 资源实测与运行

在本机 RTX 5070（12 GB）上，以随机 token 做 3 步热身、20 步计时的 FP32 训练资源探测，见 [资源记录](../results/capacity80-resource-probe.json)。探测权重未作为正式初始化，也未评测常识题。

| 配置 | 单步秒数 | PyTorch 峰值 allocated |
| --- | ---: | ---: |
| 384×4 | 0.0197 | 354 MB |
| 768×8 | 0.0942 | 1.081 GB |
| 1024×8 | 0.1372 | 1.629 GB |

数字不包含桌面等其他进程显存，也不包含完整训练的数据加载、验证和保存开销。大模型纯优化循环预计约 73 分钟，小模型约 10.5 分钟；真实耗时以运行结果为准。

```bash
uv run --no-sync python scripts/run_capacity_pretraining.py \
  --plan results/capacity80/plan.json
```

当前已经用该命令启动；执行器先运行大核心，再运行小核心，避免 GPU 争用。执行记录为 [execution.json](../results/capacity80/execution.json)，日志在 `results/capacity80/large-training.log`、`small-training.log`，检查点写入 `runs/capacity80-large/`、`runs/capacity80-small/`。执行记录只是元数据，不能单独证明进程仍活着；需查询实际会话/进程。

不要重复运行执行器覆盖历史实验。若实际进程已终止且未完成，可从执行记录取出原始 `ai.subword train` 参数并加入 `--resume` 指向相应 `latest.pt`，保持同一数据、seed、优化器设置及调度 horizon。观察超时不代表任务终止，不应据此重启。

## 检查点与后续评估

已实际保存并核验第 2,000 步的固定快照 `runs/capacity80-large/step002000.pt`，SHA256 `1981fc1c76962bd167dc9460a96adfd9ae298bae40874286982b843cdc275e7d`。这时已训练 4,096,000 个目标 token，内部验证 loss 为 4.21024；只完成计划的 6.25%，不是最终结果。快照通过硬链接保留原子保存的文件，后续 `latest.pt` 替换不会改变它。

大模型已正常完成全部 32,000 步、65,536,000 个目标 token。最终内部验证 loss 为 3.476119，训练阶段耗时约 4,442.7 秒（74.0 分钟）。最终检查点 `runs/capacity80-large/checkpoint.pt` 的 SHA256 为 `b410d9364992473e7ffe2b4197663c54f97a8ab149b484e4a08e0d5ec4708d9a`，执行器返回码为 0。小模型对照随后也已正常完成 32,000 步、65,536,000 个目标 token，训练耗时约 617.4 秒，最终同窗口内部验证 loss 为 3.696703。两臂均完成固定预算；统一能力评估和独立重载正在运行。下表是大模型在同一固定内部验证窗口上的训练进展，不能作为两容量的最终对照或常识能力证明。

| 训练步数 | 内部验证 token loss |
| ---: | ---: |
| 2,000 | 4.21024 |
| 4,000 | 3.97165 |
| 6,000 | 3.85752 |
| 8,000 | 3.78153 |
| 10,000 | 3.72596 |
| 12,000 | 3.67406 |
| 14,000 | 3.63195 |
| 16,000 | 3.59693 |
| 18,000 | 3.57200 |
| 20,000 | 3.54572 |
| 22,000 | 3.51703 |
| 24,000 | 3.50348 |
| 26,000 | 3.49125 |
| 28,000 | 3.47984 |
| 30,000 | 3.47649 |
| 32,000 | 3.47612 |

[部分训练审计](../results/capacity80/large-step2000-audit.json) 已通过：独立重建 16,000 次窗口选择，核验训练 RNG、初始化 RNG、学习率、全部优化器步数及模型权重有限性；实际涉及 13,286 篇文档、15,976 个不同文档/偏移组合。训练在审计期间继续运行，已经超过该快照步数。此处为历史部分训练审计；现在两臂均已完成、统一能力评估与重载运行中。

`audit_capacity_pretraining.py` 支持部分检查点：按实际保存步数独立重建全部窗口选择，核验采样 RNG、初始化 RNG、计划配置、数据/词表哈希、学习率、优化器步数、参数量与权重有限性。它不重放全部优化器更新。可将一个原子保存完成的 `latest.pt` 硬链接或复制成固定快照，再审计，避免后续覆盖影响历史引用。

```bash
uv run --no-sync python scripts/audit_capacity_pretraining.py \
  --plan results/capacity80/plan.json --arm large \
  --checkpoint runs/capacity80-large/latest.pt \
  --output results/capacity80/large-partial-audit.json
```

训练完成后，使用已有 `evaluate_pretraining.py` 对两种核心运行相同 seed 74 的三语料 loss、上下文重置、因果预测适配、自由续写，以及 PIQA/HellaSwag 各 1,024 题的原题/空问题/打乱问题和总/平均似然。新审计入口可加 `--assessment` 重载重算整份评估。评估程序不修改核心参数，公共历史题目不称密封测试，也没有全网语义去污染证明。

```bash
uv run --no-sync python scripts/evaluate_pretraining.py \
  --checkpoint runs/capacity80-large/checkpoint.pt \
  --output results/capacity80/large-assessment.json
uv run --no-sync python scripts/audit_capacity_pretraining.py \
  --plan results/capacity80/plan.json --arm large \
  --checkpoint runs/capacity80-large/checkpoint.pt \
  --assessment results/capacity80/large-assessment.json \
  --output results/capacity80/large-final-audit.json
```

逐模型的最终评估与完整重载已通过下述统一入口启动，结果尚未齐备。完成预训练后还需匹配下游问答与显式推理期反馈检查；原有空间观察桥和查询策略仍绑定原冻结核心，不能直接替换。正常常识、可靠推理期学习以及不同输入端的自主向量观察，当前仍未共同达成。

大模型的 [完整训练审计](../results/capacity80/large-training-audit.json) 已通过，独立重建全部 256,000 次窗口选择，覆盖 41,510 篇文档、252,113 个不同文档/偏移组合。初始化 RNG、最终采样 RNG、所有记录学习率、优化器步数与权重有限性通过；不完整重放参数更新，也尚未重算最终能力评估。

## 两臂统一评估入口

已新增 `evaluate_capacity_experiment.py`，在两个固定最终检查点均完成前拒绝运行完整评估，不创建输出目录。完成后可一次执行两臂评分、全部输出的独立重载、采样/初始化/步数审计，并核验两臂采样轨迹、评估配置、数据来源与标签一致后生成配对比较。总似然与 token 平均似然、原问题与空/打乱问题分开报告；不合并成单一“智能分数”。

```bash
uv run --no-sync python scripts/evaluate_capacity_experiment.py \
  --plan results/capacity80/plan.json --check-ready
uv run --no-sync python scripts/evaluate_capacity_experiment.py \
  --plan results/capacity80/plan.json --output results/capacity80/assessment
```

当前 `--check-ready` 实际返回 `ready: false`，正式调用也已实际确认会拒绝，并且没有创建目标输出目录。新配对计算使用已有真实问答报告核对过 8 改善/1 退步、p=0.0390625 及完全相同结果时 p=1 的边界。记录见 [入口检查](../results/capacity80/assessment-entry-check.json)。这只验证入口和配对计算；该记录是训练完成前的历史入口检查；目前两种核心均已完成，完整容量评分/重载/汇总正在运行，尚无最终评分结论。

## 在最终常识评分前固定的问答后续

预训练运行期间，已提前写入 [问答方案](../results/capacity81-qa/plan.json)，避免看完两个最终模型的成绩后再选择有利条件。两种预训练都完成且无运行/数值故障后，均从各自固定最终检查点开始新的 AdamW 问答阶段，不根据常识分数决定是否运行。

两臂各 8,000 步，seed 81、batch 8、lr 0.0002，SciQ 原始训练题及 `paired_epochs` 问题/模式成轮采样，共各 64,000 次主问答曝光。FineWeb 回放每步 4×256、权重 0.5，共各 8,192,000 个目标 token。保留无注意力/无 FFN 的架构，避免下游同时新增另一种计算分支；不引入本地教师改写或基准答案监督。数据、元数据和词表哈希均固定，使用最终第 8,000 步，不按验证成绩挑检查点。共享 SciQ 中已知的来源噪声并未由此消除。

`run_capacity_qa.py` 会要求父实验的两个执行阶段都实际成功结束，并将初始化权重哈希与父执行记录核对后写入新的执行记录。两个父阶段现在均已完成；在两阶段均未完成时已实测正式入口会拒绝，不创建 QA 训练目录或执行文件，见 [入口核验](../results/capacity81-qa/entry-check.json)。这里只完成方案和入口验证，尚未开始任何问答续训。

```bash
uv run --no-sync python scripts/run_capacity_qa.py --check-ready
uv run --no-sync python scripts/run_capacity_qa.py \
  --plan results/capacity81-qa/plan.json
```

后续评估范围也已固定：训练题拟合、完整 1,000 题 SciQ validation 的闭卷/正确证据/打乱证据，以及原题/空问题/打乱问题的 PIQA/HellaSwag 候选排序；继续同时检查三种文本语料的语言保持。

推理期能力使用相同 16 条历史短答案反馈、两个独立八事实会话，冻结核心，只更新 rank-32 循环适配器，每事实 20 次更新、回放容量 8。检查保存重载、清空显式记录后生成和共享权重不变。原题包装不等于语义改写；固定 rank 在两种宽度下分别有 24,576/65,536 个适配参数，因此这是能力保持检查，不作等适配预算的因果归因。新的空间查询桥仍须另行训练和验证，不能自动替换旧桥绑定的核心。
