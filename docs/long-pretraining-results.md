# 扩大 FineWeb-Edu 语言预训练

后续已完成 [相同下游训练的问答迁移检查](qa-pretraining-transfer-results.md)：更好的语言预测未转化为可靠问答泛化，实际问题/模式的曝光仍需控制。

2026-10-18：完成更充分的语言预训练及固定评估。语言预测改善，但仍未获得可靠常识能力。正常常识、推理期学习、多输入及自主查询仍是完整目标；本实验只处理其中语言核心的训练不足假设。不能以语言 loss 下降代替常识验证。

## 训练前固定方案

从 `runs/edu-pretrain/checkpoint.pt` 继续新的预训练阶段。该核心已接受 FineWeb 819.2 万目标 token 和 FineWeb-Edu 1,638.4 万目标 token 训练；这是累计采样目标数，不是唯一文本覆盖量。核心为 384 宽、4 层、6,305,664 参数的残差 BPE LSTM，词表 4,096，无注意力和 FFN。较早的门初始化实验只有 409.6 万词元，不能将其无收益推广为充分训练后也无收益。

本阶段固定 seed 74、32,000 步、batch 8、序列 256，共新增 65,536,000 个目标 token。AdamW 基础 lr 0.0005、clip 1；先 500 步线性预热，再按固定 32,000 步 horizon 余弦降至基础 lr 的 10%。每 2,000 步周期保存并诊断相同验证窗口，最终使用预先固定的最后一步，不按最高基准分挑模型。相对于旧检查点，训练量和学习率过程同时变化，没有单独归因于学习率衰减的对照。

数据复用已固定 revision 的 FineWeb-Edu 缓存，来源、去重范围和许可见 [数据训练说明](fineweb-training.md)。语言训练只读取训练文档；内部 validation 用于固定 loss 诊断。公开常识题标签仅评分，不参与训练、在线更新或步骤选择；既有预训练未做全网语义去污染。

新增 `--schedule-steps`、`--warmup-steps`、`--min-lr-ratio`，默认保持固定学习率。horizon 独立于本次停止步数，续训必须保留同一值，避免中断改变学习率轨迹；非默认 schedule 纳入严格恢复哈希。可用较短 `--steps` 进行阶段保存后续训到相同 horizon。CPU 测试核对连续训练与 2+2 步恢复的权重、优化器状态及含验证记录的历史完全一致，并拒绝调度配置变化。

```bash
uv run --no-sync python -m ai.subword train \
  --data data/fineweb-edu-bpe --init runs/edu-pretrain/checkpoint.pt \
  --output runs/edu-long74 --steps 32000 --batch-size 8 --seq-length 256 \
  --width 384 --layers 4 --seed 74 --lr 0.0005 \
  --schedule-steps 32000 --warmup-steps 500 --min-lr-ratio 0.1 \
  --eval-every 2000 --eval-batches 32 --online-episodes 20 \
  --log-every 1000 --save-every 2000 --device cuda
```

## 固定评估

`evaluate_pretraining.py` 对初始和最终核心分别评估：FineWeb-Edu、原 FineWeb 与 TinyStories 固定验证窗口 loss；历史 PIQA/HellaSwag 各 1,024 题的原上下文、空上下文、循环错配上下文；总似然与 token 归一化排序；固定 256 个教育文本窗口中的前文重置探针；20 个文档的因果预测适配；五条常识提示的自由续写。题目已被历史研究多次查看，不称密封测试。

```bash
uv run --no-sync python scripts/evaluate_pretraining.py \
  --checkpoint runs/edu-pretrain/checkpoint.pt --output results/edu-long74-baseline.json
uv run --no-sync python scripts/evaluate_pretraining.py \
  --checkpoint runs/edu-long74/checkpoint.pt --output results/edu-long74-final.json
```

观察控制器和反馈适配器不随本轮语言核心自动迁移；若常识确有收益，仍须重新验证连接器、推理期反馈和自主向量查询，不能仅凭核心评分宣布完整目标完成。

## 完成结果

固定 32,000 步正常完成，训练阶段约 649.5 秒。累计包含初始化历史的采样目标数约 9,011.2 万 token；其中本阶段为 6,553.6 万。各语料使用完全相同的固定验证窗口对比初始/最终核心，不与旧报告不同随机窗口的 loss 直接比较。

| 指标 | 初始核心 | 本阶段最终核心 |
| --- | ---: | ---: |
| FineWeb-Edu token loss | 3.86798 | 3.61745 |
| 原 FineWeb token loss | 4.21874 | 4.02900 |
| TinyStories token loss | 3.94987 | 3.74955 |
| PIQA 原始似然准确率 | 52.93% | 54.20% |
| PIQA token 归一化准确率 | 52.73% | 52.64% |
| PIQA 空上下文，原始 / token | 53.42% / 52.73% | 54.49% / 52.54% |
| PIQA 错配上下文，原始 / token | 52.93% / 52.73% | 53.42% / 52.64% |
| HellaSwag 原始似然准确率 | 23.93% | 24.41% |
| HellaSwag token 归一化准确率 | 25.88% | 25.39% |

PIQA 原始准确率的有限变化也发生于空问题条件，没有可靠正确上下文利用证据。最终模型独有正确 70 题、初始独有正确 57 题，配对精确 p=0.287；HellaSwag 原始为 19/14，p=0.487。多个指标均为探索性比较，p 值未作多重校正。HellaSwag 仍接近 25% 随机基线。五条固定常识贪心续写均未正确完成；例如最终模型将法国首都续写为不相关的世纪描述，将植物需要阳光续写为“不是好的能量来源”。词汇搭配或主题关联有变化，但没有正常常识证据，也不能把换解码策略当作知识验证。

相同最后 64 个词元的上下文探针，初始完整/重置 loss 为 3.87641/3.97813，最终为 3.62589/3.75486。丢弃前 192 个输入使最终模型 loss 增加 0.12897；它在一般文本预测中使用了前文，但这没有转化为上述常识任务的可靠收益。

因果预测适配为每文档六段、20 个文档：初始 3.94094→3.91329，最终 3.70092→3.67887；都在评分后用已消费词元更新，核心逐参数不变。这个输出侧预测适配结果不能替代事实纠错、查询学习或多输入验证。

## 独立复核

239 项测试通过，包括固定 horizon 的调度边界、连续/恢复训练的权重和优化器状态一致性。独立审计命令如下：

```bash
uv run --no-sync python scripts/audit_long_pretraining.py \
  --baseline results/edu-long74-baseline.json --final results/edu-long74-final.json \
  --output results/edu-long74-audit.json
```

审计全部通过：独立重建 256,000 次窗口选择，覆盖 41,596 篇足够长文档中的 41,507 篇、252,209 个不同文档偏移组合；这不是所有 token 的唯一覆盖量。审计重建所有训练窗口的随机选择，核对最终采样 RNG、记录学习率、优化器步数、初始化 RNG 和数据/初始权重哈希；不完整重演 32,000 步参数更新。独立模型重载重算初始和最终核心的全部语料 loss、上下文探针、在线适配、五条生成与所有基准候选分数。PIQA 共 12,288 个、HellaSwag 共 24,576 个分数，包含两个模型和三个上下文条件，不是独立题目数量。训练曲线另保存在 `results/edu-long74-training.json`。

本阶段未替换空间观察所用的 `runs/edu-qa/checkpoint.pt`；当前核心尚无常识收益，不直接迁移旧连接器。结果否定的是这次固定数据、模型容量及训练方案能达到正常常识的假设，不证明 LSTM 或扩大训练一般不可行。完整目标仍未达成。

