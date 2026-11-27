# LSTM 核心的逐词元门控计算扩展

## 训练前固定方案

已有完整文档训练改善预测与 EOS，但常识和自由回答依旧不可靠。当前每层只有归一化与 LSTM 残差，没有独立的逐词元扩展计算。本轮检验增加 SwiGLU 能否改善核心能力；它不是额外外部记忆，也不保证获得智能。

候选在每层 LSTM 残差后加入 `x += W_down(SiLU(W_gate RMSNorm(x)) * W_value RMSNorm(x))`，隐藏维度 1,536。输出矩阵初始化为零，添加时严格保持已有 logits、循环状态和注意力缓存；随后所有核心参数共同训练。新增分支只作用于当前词元，不增加历史状态或观察未来词元。

- 两臂从 `runs/document-curriculum/checkpoint.pt` 初始化，SHA256 `31d22c60012ae5ed5fc872a921c7c6d832913bb6dc75417eb02619a89e1331c7`。候选新增分支；对照保持原架构并继续训练。
- 沿用官方 TinyStories 30K train/2K validation 和 FineWeb 冻结词表缓存。文档前缀最多 512 token、EOS 参与预测、补齐 target=-100。
- 两臂 seed 42、8,000 步、batch 8、lr=0.0003、AdamW、clip=1。每文档 0.25 概率 FineWeb 回放，固定相同抽样与真实目标 token 数。
- 候选参数量和计算量更大，不称等 FLOPs/等参数预算对照；这里只检验添加计算加额外训练相对于额外训练的作用。
- 训练前固定完整前缀 loss、已有 PIQA/HellaSwag 1,024 题及上下文消融、固定十个自由生成问题。最终检查点评分，不按常识验证集选择。
- 常识诊断已被此前实验使用，不是全新保留集。语言 loss 改善不替代常识、在线学习或观察成功；候选不自动替换规范核心或迁移旧观察器。

实现 `ai.subword train --ffn-width 1536`。参数省略时继承初始化核心，已有分支不能静默移除/缩放。检查点保存扩展维度，恢复要求架构匹配，旧检查点默认没有该分支。

训练前 GPU 检查 8×512 个位置，初始 logits、各层 h/c 与注意力缓存逐元素完全相同，报告为 `results/feed-forward/initialization.json`。原核心 6,897,408 参数，候选 13,976,832 参数。初始评估复用上轮同一检查点的已存报告，并逐一检查哈希，来源记录为 `baseline-reused.json`；后续独立重载仍会验证这些报告。

测试覆盖初始化保持、训练后因果/分块一致、分支梯度、模型加载、连续训练与恢复逐参数一致、恢复时架构不匹配拒绝、已有分支继承/缩放拒绝，以及审计器拒绝不同训练数据/采样计数。

## 复现命令

```bash
uv run --no-sync python -m ai.subword train --data data/tinystories-bpe --replay-data data/fineweb-bpe --replay-fraction 0.25 --sample-mode documents --init runs/document-curriculum/checkpoint.pt --ffn-width 1536 --output runs/feed-forward-new --steps 8000 --batch-size 8 --seq-length 512 --lr 0.0003 --eval-batches 100 --online-episodes 20 --log-every 1000 --save-every 2000
```

对照省略 `--ffn-width`，使用新输出目录。固定评估使用 `ai.story_evaluation` 和 `ai.document_evaluation`，分别评分初始/候选/对照。

```bash
uv run --no-sync python -m ai.story_comparison --directory results/feed-forward --output results/feed-forward/comparison.json
uv run --no-sync python -m ai.story_audit --reports results/feed-forward --output results/feed-forward/generation-loss-audit.json
uv run --no-sync python -m ai.feed_forward_audit
```

后一个审计从语料文档长度与独立 RNG 重算来源目标数，并重载三个核心各 64 题 PIQA/HellaSwag 原/空上下文分数；这是部分常识评分审计，不冒充完整 1,024 题全部重算。

## 实际训练与能力结果

两臂均完成 8,000 步，抽样 RNG 和计数完全一致：故事 48,014 文档、12,657,713 目标，FineWeb 15,986 文档、6,450,619 目标，总共 **19,108,332 真实目标 token**，另有 13,659,668 个补齐位置。候选/对照训练器计时为 777.8/665.0 秒，但它们并行训练、末段同时有评估，因此不能用作独立吞吐或延迟基准。

| 语言指标 | 初始核心 | SwiGLU 候选 | 原架构续训对照 |
| --- | ---: | ---: | ---: |
| 故事完整前缀 loss | 1.7720 | 1.7305 | 1.7538 |
| 故事 reset128 前缀 loss | 1.9713 | 1.9525 | 1.9746 |
| FineWeb 完整前缀 loss | 4.0090 | 3.9826 | 4.0057 |
| FineWeb reset128 前缀 loss | 4.1632 | 4.1572 | 4.1806 |
| 故事随机 128-token 窗口 loss | 2.0144 | 2.0071 | 2.0257 |
| FineWeb 随机 128-token 窗口 loss | 4.1884 | 4.1917 | 4.2128 |

前缀诊断分别评分相同的故事 123,477/FineWeb 206,314 目标 token。候选在这些语言预测指标上优于对照，但随机 FineWeb 窗口仍略差于初始核心，不能声称整体语言能力无退步。

| 常识准确率：total / byte / token | 初始核心 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA 原问题 | 52.64 / 54.00 / 53.71% | 52.15 / 52.05 / 52.83% | 52.44 / 53.03 / 53.81% |
| PIQA 空上下文 | 52.25 / 53.12 / 51.37% | 53.03 / 51.46 / 52.44% | 52.44 / 52.25 / 51.76% |
| PIQA 错配上下文 | 51.66 / 53.03 / 53.03% | 51.56 / 52.54 / 53.22% | 50.78 / 53.22 / 52.44% |
| HellaSwag 原上下文 | 25.29 / 26.56 / 25.88% | 25.00 / 27.15 / 27.83% | 25.39 / 26.66 / 26.37% |
| HellaSwag 空上下文 | 23.93 / 25.29 / 24.80% | 24.02 / 25.49 / 24.71% | 24.02 / 25.78 / 25.00% |

各 1,024 题。PIQA token 候选/对照差 -0.98 个百分点，配对 95% 区间 [-2.58,+0.62]，精确 McNemar p=0.282。候选原/空上下文差仅 +0.39 个百分点，原/错配为 -0.39，没有可靠问题语义收益。

HellaSwag token 候选/对照差 +1.46 个百分点，区间 [+0.16,+2.77]，p=0.040；候选原/空差 +3.13 个百分点，区间 [+0.61,+5.64]，p=0.0185。存在局部正向信号，但只有一个训练种子、多指标探索性比较且未校正，total 评分仍为 25% 随机水平；不能宣称可靠迁移或正常常识。下一轮可以固定该信号做独立训练种子复现，而不是挑选某个指标当作成功。

固定自由回答依旧失败：口渴问题生成电池描述，法国首都答 France 并重复，暖冰块续写为“cold and wet”；小狗和道路故事也重复/转向无关事件。完整十条输出在 `story-candidate-generation.json`，未用这些探针作为训练标签。

### 推理期适配兼容性

训练器的 seq512 在线诊断因故事验证没有足够长文而跳过；另在 FineWeb 验证的 20 个 episode、每个 6×128 token 上运行已有会话输出适配器：冻结基准 loss 3.9948，适配 loss 3.9809，核心参数不变。按先评分后更新的时序，更新只用已读目标、排除未读边界。这只证明新核心的该接口能运行和局部预测收益，不证明新事实语义学习、稳定纠错或通用推理训练。结果见 `online-candidate.json`。

## 独立核验与工件

140 项测试通过。独立进程重载三个核心，30 个固定生成、6 个随机窗口 loss、12 个前缀 loss 均与报告完全一致。另独立从长度/RNG 重算两臂数据来源计数与最终采样状态，重载三个核心各 256 个常识评分（PIQA/HellaSwag 各原/空 64 题），共 768 次，分数差为零、预测一致、参数不变。部分评分审计不等于全部 1,024 题评分独立重算。

报告位于 `results/feed-forward/`，包含 `comparison.json`、`generation-loss-audit.json`、`prefix-audit.json` 和 `training-score-audit.json`。候选检查点 `runs/feed-forward-candidate/checkpoint.pt` SHA256 `432f6d53bc4943d3c63bd860d0caf14b73790efeab010bf6d786b767eb40fb87`，对照 `runs/feed-forward-control/checkpoint.pt` SHA256 `e7e13bb97b448b658fe253a8740b150bcd15ab48841fd87b9b626a9296ea3f57`。

规范核心仍为 `runs/edu-qa/checkpoint.pt`，旧观察器没有自动迁移。本轮实现额外逐词元计算并完成匹配实验，得到语言预测改善与一个有待复现的常识指标信号；自由回答和正常常识仍失败，不能据此证明完整架构成功或不可行。其他输入端、可靠在线语义学习和学习遗忘优势仍未达成。
