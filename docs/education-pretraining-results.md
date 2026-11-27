# FineWeb-Edu 续训实验

## 实现与数据

本轮针对前轮常识不足，接入教育筛选的 FineWeb-Edu，并提供冻结 BPE 词表的文档编码、从已有 LSTM 核心开始的新预训练阶段，以及独立固定窗口语言评估。配对问答比较工具会检查数据哈希、输入长度、逐题 ID/问题/答案和重复记录，再报告准确率、修正/变错数及双侧精确二项检验。

数据来源 `HuggingFaceFW/fineweb-edu`，固定 revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`，`sample/10BT/000_00000.parquet`，通过镜像按 Parquet 行组读取。数据库许可 ODC-BY，原网页自身的权利仍需保留。仅取首个分片前部，非全库均匀采样，也未独立验证所有网页的教育质量。

保存 50,000 篇文档、209,535,208 文本字节，逐篇最多 16,384 字节。按截断文本哈希分配完整文档：44,904 train / 5,096 validation，精确去重；排除了与旧 FineWeb train/validation 相同的 2 篇。这个排除不等于近重复、片段或基准去污染，不能宣称知识或 benchmark 完全隔离。没有把 SciQ/HellaSwag/PIQA 验证标签用于训练，SciQ 官方 test 仍不评测。

沿用旧 FineWeb train-only 4096 BPE 词表，tokenizer JSON 逐字节相同，SHA-256 为 `27dcec8101209a57c0f12667803f3e57e5b64ea628e9b2a52ef87b23a80bd393`。新语料不再拟合词表；训练 55,220,341 token，验证 6,182,269 token。原始数据目录 `data/fineweb-edu-50k/`，缓存 `data/fineweb-edu-bpe/`，两者元数据保存来源、排除输入和文件哈希。

## 预训练对照

均从 `runs/subword-4k/checkpoint.pt` 开始，宽 384、4 层残差 LSTM、6,305,664 参数；各新增 8,000 步、16,384,000 采样 token，batch 8×256，AdamW 学习率 0.0005、seed=42，阶段开始重建优化器。教育组使用新语料；对照使用原 20K FineWeb。模型容量和训练步数一致，语料规模/来源/采样分布不同，不能单独归因于教育质量筛选。

| 模型 | 原 FineWeb 固定窗口 loss | FineWeb-Edu 固定窗口 loss |
| --- | ---: | ---: |
| 原始子词核心 | 4.3166 | 4.3677 |
| 原 FineWeb 再训练 | 4.1626 | 4.1992 |
| FineWeb-Edu 再训练 | 4.1806 | 3.8982 |

窗口 seed=43、batch 8、长度 256、20 批；同一数据列使用相同文档窗口。两组均改善原网页预测，教育组明显改善教育网页预测，但这不是常识问答指标，也不保证接近完整语料的平均 loss。

教育组预训练后 PIQA 1024 题总似然/词元归一化为 52.93%/52.73%，HellaSwag 1024 题为 23.93%/25.88%，尚无常识达标证据。对应对照结果也保存在 `results/*-edu-control-pretrain.json`。

教育验证上的 20 文档会话在线适配 loss 4.0072 -> 3.9569，共享权重不变；这是已消费 token 的因果适配，不证明可靠事实纠错或长期记忆。语言核心检查点为 `runs/edu-pretrain/` 和 `runs/edu-control-pretrain/`。

## 验证与复现

实现验证包含精确旧语料排除、冻结 tokenizer 逐字节一致、新阶段初始化后的连续/分段训练权重一致、配对报告一致性。45 项测试通过。真实 GPU 从教育阶段 8,000 步恢复至 8,001 步，`runs/edu-pretrain-resume-smoke/`，仅作续训兼容检查。

命令入口见 [FineWeb 训练说明](fineweb-training.md)。独立语言评估的结果为 `results/edu-loss-{base,control,pretrain}.json`、`results/fineweb-loss-edu-{control,pretrain}.json`；生成报告记录检查点、验证缓存和 tokenizer 的文件哈希。

## 匹配的问答训练

从两组预训练核心分别加入窗口 256、6 头局部注意力，完成相同 8,000 步 SciQ 问答监督和旧 FineWeb 回放，不使用教师蒸馏。检查点为 `runs/edu-qa/checkpoint.pt` 和 `runs/edu-control-qa/checkpoint.pt`。最终 QA、FineWeb、Torch CPU/CUDA 随机数状态逐项相同，保证两组使用相同的采样轨迹。

完整 SciQ validation 共 1,000 题，其中 887 题有支持文本。EM 是自由生成答案的精确匹配率；乱序证据用于检查模型是否利用当前题的证据。

| 模型 | 闭卷 EM | 有证据 EM | 乱序证据 EM | 原 FineWeb 固定窗口 loss |
| --- | ---: | ---: | ---: | ---: |
| 原 FineWeb 对照 | 7.20% | 10.15% | 5.64% | 4.2926 |
| FineWeb-Edu | 7.40% | 10.82% | 5.86% | 4.1751 |

有证据 F1 分别为 13.72% 和 14.52%。语言评估使用 batch 4，与前面的预训练表不是同一组窗口，不能跨表直接比较。

配对比较中，教育组闭卷修正 34 题、变错 32 题，双侧精确 p=0.9022；有证据修正 42 题、变错 36 题，p=0.5716；乱序证据 p=0.8804。差距不足以确认问答改善。检验属于探索性分析，没有多重比较校正，也不能归因于单一语料因素。报告为 `results/qa-edu.json`、`results/qa-edu-control.json` 和 `results/qa-edu-paired.json`。

教育组在 128 个训练样本上的闭卷 EM 为 73.44%，120 个有证据样本上为 79.17%，乱序证据为 60.00%，与验证集形成明显差距，仍存在严重过拟合。训练样本报告为 `results/qa-edu-train-128.json`。

## 常识与在线学习

| 问答训练后的模型 | PIQA 总似然 / 词元归一化 | HellaSwag 总似然 / 词元归一化 |
| --- | ---: | ---: |
| 原 FineWeb 对照 | 52.83% / 54.39% | 23.44% / 25.59% |
| FineWeb-Edu | 53.42% / 54.79% | 24.71% / 25.78% |

每个基准使用同一组 1,024 题。PIQA 随机水平为 50%，HellaSwag 为 25%；这些结果没有正常常识的证据。四个基础事实自由生成探针也全部失败：教育组将法国首都回答为 “House of Representation”，水的摄氏冰点为 “nitrogen”，口渴该喝什么为 “a nucleus”，冰为什么漂浮为 “water”。报告在 `results/{piqa,hellaswag}-edu-{qa,control-qa}.json` 和 `results/generation-edu-{qa,control-qa}.json`。

独立 50 文档因果在线适配：教育组 loss 4.2071 -> 4.1754，对照 4.3443 -> 4.3137。每篇文档重置适配器，更新只使用已消费词元，排除未消费的边界标签，共享核心权重不变。结果支持小幅文本预测适配，不证明稳定的事实纠错或长期知识学习。报告为 `results/online-edu-{qa,control-qa}.json`。

## 观察器与读取兼容

冻结教育组问答核心后，另行训练观察器 400 个 episode、指针读取 1,500 步，均使用旧 FineWeb。新检查点在 `runs/edu-qa-observer/` 和 `runs/edu-qa-pointer/`，独立重新加载后各评估 60 个 episode；语言核心及局部注意力的每个张量与初始化完全相同。

观察器历史 Top-1 和活动集合命中均为 100%，开启/关闭观察 loss 为 4.2228/4.2265，在线适配后为 4.2028。任务仍给出原文前缀，因此不代表自然问题的语义查询。指针读取片段和词元恢复率均为 100%，无记忆和乱序记忆的完整片段恢复率均为 0%；相关/无关历史 detail 为 0.99813/0.00441。无支持历史时 loss 4.2157，高于无记忆的 4.2137，存在轻微干扰。报告为 `results/observer-edu-qa-independent.json` 和 `results/pointer-edu-qa-independent.json`。

这是与新核心兼容的历史检索和复制验证，不是常识问答达标。当前 detail 不减少实际历史编码或 IO 成本；学习驱逐仍是独立合成实验，尚未接入文本观察器。完整目标继续未达成，后续需要语义查询监督、遗忘集成和可靠在线纠错评估。
