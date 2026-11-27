# LSTM 多时间尺度遗忘门初始化

2026-10-18：新增可选的 chrono 风格初始化，并完成 FineWeb-Edu 的匹配训练。它没有带来可靠常识收益，语言验证损失反而升高。保留为实验选项，不替换现有核心。这一结果只否定本次配置的收益，不能证明长时间尺度或 LSTM 架构不可行。

## 改动与假设

已有 [上下文对比训练](context-contrast-results.md) 和 [原生多任务复现](native-replication-results.md) 尚未解决正确语境利用。本轮检验不同的初始记忆时间尺度能否改善语言核心。标准 PyTorch LSTM 的门偏置由默认初始化给出，没有明确覆盖较长时间尺度。

`LSTMLanguageModel.initialize_timescales(N)` 将各层单元的名义时间常数 τ 按对数等距分布在 2..N。输入门有效偏置设为 −log(τ−1)，遗忘门为 log(τ−1)。PyTorch 相加两份 bias，因此将有效偏置写入 `bias_ih`，对应 `bias_hh` 清零；候选/输出门和所有权重保持相同。初始化不消耗 RNG，不增加参数，全部门参数仍可训练。

在输入与循环驱动均为零时，f=1−1/τ、i=1/τ；这是初始门值，不是训练后或实际输入下的记忆寿命保证，也不是半衰期。默认关闭，仅允许新核心，拒绝在 `--init` 核心上覆盖已学门值。`--chrono-max` 非零值纳入恢复哈希，拒绝以不同时间尺度或默认配置继续恢复；从 chrono 检查点开始新的续训阶段时，使用 `--init` 并省略该初始化选项。

## 固定训练设置

两臂均为新初始化的 BPE LSTM，宽 384、4 层、共享输入输出词嵌入、RMSNorm、残差连接，6,305,664 参数，无局部注意力或 FFN。seed 73、batch 8、序列 256、AdamW lr 0.001、clip 1，各固定 2,000 步。候选 N=256，对照保留 PyTorch 默认偏置；没有按评测结果挑选步骤。

使用已有冻结词表和 FineWeb-Edu 缓存：44,904 篇训练文档、5,096 篇验证文档，来源为固定 revision 的 `HuggingFaceFW/fineweb-edu`，详见 [FineWeb 训练说明](fineweb-training.md)。每臂 16,000 个随机文档窗口、4,096,000 个目标 token，可重复采样，不是全库训练或唯一数据覆盖量。相同数据哈希、配置、采样 RNG 与最终 Torch CPU/CUDA RNG 已核对，独立重建 2,000 步采样后 RNG 一致。初始化本身不同，因此两臂初始输出不相同。

## 结果

历史 PIQA/HellaSwag 各 1,024 题，标签仅用于评分。原始上下文、空上下文和循环错配上下文保留同一组选项和标签。训练没有读取这些基准的答案，但 FineWeb 未做语义去污染，题目也已多次用于本地研究，不能称盲测。

| 指标 | 默认初始化 | 多时间尺度初始化 |
| --- | ---: | ---: |
| FineWeb-Edu 验证 token loss（越低越好） | 4.27745 | 4.34882 |
| PIQA 原始似然准确率 | 53.22% | 52.05% |
| PIQA token 归一化准确率 | 53.13% | 53.91% |
| PIQA 空上下文，原始 / token | 53.03% / 53.22% | 51.86% / 53.52% |
| PIQA 错配上下文，原始 / token | 52.54% / 52.64% | 52.05% / 52.93% |
| HellaSwag 原始似然准确率 | 23.93% | 24.32% |
| HellaSwag token 归一化准确率 | 24.02% | 24.61% |

PIQA 原始分数候选独有正确 54 题、对照独有正确 66 题，配对精确 p=0.315；token 指标为 86/78，p=0.585。HellaSwag 原始为 19/15，p=0.608。指标均无可靠优势，p 值未校正多重探索比较。三个固定自由续写均未正确回答常识提示，并出现短语循环；例如两者都未正确续写法国首都。

另固定抽取验证窗口 256 个，对相同最后 64 个目标比较完整 256-token 前文与丢弃前 192 个输入的预测：

| FineWeb-Edu 上下文探针 loss | 默认 | 多时间尺度 |
| --- | ---: | ---: |
| 完整前文 | 4.30390 | 4.35776 |
| 在第 192 个输入后重置状态 | 4.36297 | 4.44186 |
| 丢弃前文造成的损失增加 | 0.05908 | 0.08410 |

候选丢弃前文的代价更高，但完整前文预测本身仍更差，不能把差距增加解释为能力改善。这是相同语料中的条件预测诊断，不是常识验证。

现有输出侧会话适配仍可用：每臂独立四文档、每文档六段，先评分再用已消费词元更新；默认平均 loss 4.28455→4.25337，候选 4.34101→4.31055，共享核心不变。此处只有预测适配，没有接入事实反馈、查询观察或学习驱逐，不代表统一目标达成。

## 复现与审计

```bash
uv run --no-sync python -m ai.subword train \
  --data data/fineweb-edu-bpe --output runs/chrono73-default \
  --steps 2000 --batch-size 8 --seq-length 256 --width 384 --layers 4 \
  --seed 73 --lr 0.001 --eval-batches 32 --online-episodes 4 \
  --log-every 250 --save-every 1000 --device cuda
```

候选使用新的输出 `runs/chrono73-timescales` 并添加 `--chrono-max 256`。检查点可用现有 `ai.generate`、`ai.subword evaluate`、`--resume` 和会话适配工具加载，无需新架构加载器。

```bash
uv run --no-sync python scripts/evaluate_timescales.py \
  --default runs/chrono73-default/checkpoint.pt \
  --chrono runs/chrono73-timescales/checkpoint.pt \
  --output results/chrono73-evaluation.json
uv run --no-sync python scripts/audit_timescales.py \
  --report results/chrono73-evaluation.json --output results/chrono73-audit.json
uv run --no-sync python -m unittest discover -s tests
```

上述命令要求新输出。238 项测试通过，包括有效门偏置、受控零驱动 c 衰减、训练梯度、分块推理以及 CPU 4 步和 2+2 步恢复的权重一致性；拒绝恢复配置变化和对预训练核心重新初始化。独立重载复算了所有上下文条件下的基准分数（PIQA 12,288 个、HellaSwag 24,576 个，含两个模型）、全部上下文探针、语言验证 loss 与在线适配指标，结果一致。不同上下文模式不是独立题目；未完整重演训练参数更新。

下一阶段仍需处理语言学习效率和真实常识泛化。当前证据不支持仅靠此初始化更换默认核心，也不足以证明架构不可行；多输入语义、可靠反馈迁移及统一学习遗忘仍为完整目标的一部分。
