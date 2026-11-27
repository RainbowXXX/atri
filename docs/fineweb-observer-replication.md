# FineWeb 观察器第二种子验证

2026-10-18 在现有 FineWeb BPE 语料和语言检查点上，完成新的 seed 43 观察器训练及独立重载。没有重新下载语料。语言预训练和第一次观察器实验见 [子词实验](subword-results.md)。

## 数据与训练

使用 `data/fineweb-bpe/`：18,117 篇训练、1,883 篇验证文档，4096 BPE 词表只在训练文本拟合。原始数据为 FineWeb `sample-10BT` 首个分片的有界样本，固定版本、URL 和文档哈希见 `data/fineweb-20k/metadata.json`。训练/验证按完整截断文档划分，精确去重不代表语义去污染或全库均匀采样。

初始化为 `runs/subword-4k/checkpoint.pt`，宽度 384、4 层、约 630 万参数的残差 LSTM。冻结语言核心，只训练观察器，400 个 episode，每个包含 6 段 × 64 token，另加原文前缀检索辅助监督；容量 2，线索长度 16，学习率 0.0003。观察源只在每段预测结束后加入已消费的输入；在线适配排除尚未消费的边界目标。

## 结果

同一固定验证抽样上，语言计分为 23,040 token，历史检索为 60 个 episode：

| 指标 | 数值 |
| --- | --- |
| 训练前观察器 token loss | 4.384714 |
| 训练后开启观察 token loss | 4.381284 |
| 训练后关闭观察 token loss | 4.384588 |
| 观察 + 会话在线适配 token loss | 4.350273 |
| 历史片段 Top-1，训练前 → 后 | 20% → 98.33%（59/60） |
| 目标片段进入 top-2 | 100%（60/60） |
| 冻结语言核心是否改变 | 否 |

独立进程重新加载检查点后，observer、no_observer、online 和 retrieval 指标与训练报告完全一致，并检查评估未改变共享参数。结果为 `results/fineweb-observer-seed43-evaluated.json`；训练记录和数据/检查点哈希审计保存在 `results/fineweb-observer-seed43-training.json`、`results/fineweb-observer-seed43-audit.json`。

本次全量 180 项测试通过，包含新加入的统一原型重载轨迹一致、驱逐后恢复测试。

这是第二个观察器优化种子，复用同一语言核心；不是第二个从头预训练种子。两个种子的验证抽样也不同，不直接比较 loss 排名。前缀检索的提升明显，普通续写的观察收益仅约 0.0033 nat/token，尚无统计显著性结论。

此模块的 detail 是摘要与注意力表示之间的连续混合，仍编码全部候选历史；容量只限制融合片段数量，不代表实际读取预算。检索给出原文前缀，不能解释成自然问题语义检索或常识。此次没有训练统一合成原型的 writer，也没有证明学会有效遗忘。

## 复现命令

使用已安装的 PyTorch 环境，输出目录应选新路径：

```bash
uv run --no-sync python -m ai.train_observer \
  --data data/fineweb-bpe --init runs/subword-4k/checkpoint.pt \
  --output runs/fineweb-observer-new --steps 400 --seed 43 \
  --length 64 --chunks 6 --capacity 2 --cue-length 16 \
  --eval-episodes 60 --lr 0.0003 --retrieval-weight 0.5 \
  --freeze-core --max-data-bytes 128000000
uv run --no-sync python -m ai.evaluate_memory \
  runs/fineweb-observer-new/checkpoint.pt --data data/fineweb-bpe \
  --seed 43 --eval-episodes 60 --output results/fineweb-observer-new.json
```

从空数据目录开始的下载、BPE 和语言预训练命令见 [训练入口](README.md#fineweb-训练顺序)。小规模验证已经可运行；整个 FineWeb 的预训练还需要分片数据加载、吞吐优化及更大的训练预算，当前入口只处理受限样本。
