# 完整文档上下文与片段状态重置对照

## 训练前固定方案

上一轮短故事混合训练改善语言损失但未改善常识。原始采样每次选一个随机 128 token 窗口，可能丢掉人物引入、因果关系或 EOS，不能假定这个限制就是失败原因。本实验只检验更完整的上下文能否改善后续能力。

两臂均从 `runs/story-curriculum/checkpoint.pt` 开始，SHA256 `ab36fdecf0393dacea231e07426f03a57c90d7f04139f12055e52409bde1f581`。语料、官方划分、冻结词表与上一轮相同。

- 文档采样从开头取最多 512 个目标 token，短文的 EOS 参与预测；补齐位置 target 为 -100，不参与 loss。长文保留前缀，不声称全部文档完整。
- 每个文档以 0.25 概率采 FineWeb，否则采故事；因为长短不同，这不是 25% 的目标 token 比例，必须报告实际来源目标数。
- 候选每次处理最多 512 个连续 token；对照使用相同采样和目标，但每 128 token 完全重置 LSTM 与局部注意力状态。同一文档所有片段梯度累加，一次优化器更新；所有目标均评分，包括片段边界。
- 两臂 seed 42、8,000 步、batch 8、AdamW lr 0.0003、clip 1；一共各 64,000 个文档抽样，实际目标 token 数要求完全相同。补齐后各 32,768,000 个位置，不冒充实际训练目标数。
- 这是同目标数/更新次数的对照，不是等 FLOPs：完整上下文有更长注意力范围，片段组有多次前向调用，实际计算结构不同。
- 相同 checkpoint/RNG 起点，没有 observer、adapter 或外部问答监督参与这次核心训练。
- 固定 PIQA/HellaSwag 的 1,024 题和上下文消融，沿用上一轮的完整评估电池，不根据结果改样本或提示。
- 这些常识样本此前已反复评估，属于固定诊断而非从未使用的最终保留集；本轮不使用它们的标签训练或选择检查点。
- 额外评估官方验证文档前缀的 LM loss 和片段重置 loss；它们不能替代常识判断。
- 不替换规范核心或自动迁移其观察器；无论结果如何保留完整智能目标。

实现位于 `src/ai/subword.py`，新增 `--sample-mode documents` 和对照 `--reset-length 128`。采样 RNG、来源文档数/目标数/补齐数保存到检查点，语料和重置长度指纹参与严格恢复校验。

测试覆盖 EOS/补齐屏蔽、片段边界目标、未来补齐不影响已读前缀、连续/恢复逐参数一致、计数一致以及改变重置长度恢复被拒绝。
实际前缀覆盖和原窗口 EOS 理论概率见 `results/document-prefix-coverage.json`。

覆盖诊断：512 token 前缀包含完整故事的比例为 93.30%，随机 128 token 窗口包含 EOS 的理论概率为 1.33%；FineWeb 对应为 47.43% 和 0.97%。这是基于缓存文档长度的采样概率，不是通过模型预测估计。

额外预先固定生成诊断：seed 41 从官方验证文档均匀抽取 64 个前缀，保留前 32 个 token，贪婪生成最多 256 个新 token。记录 EOS 结束数、生成长度、重复四元词元占比；不将它们称为事实正确性或叙事连贯性。同一组文档用于所有模型，完整输出保留。
实现 `python -m ai.narrative_generation`，初始报告 `results/document-curriculum/narrative-base.json`。

独立前缀损失评估 seed 43、64 batch ×8 文档，故事 123,477 目标 token，FineWeb 206,314，两个上下文模式评分完全相同目标。
初始核心故事完整/重置损失为 1.9881/2.1117，FineWeb 为 4.2663/4.3437；更完整上下文已经有 LM 预测收益，但不能据此宣称后续常识改善。
训练 `metrics.json` 的验证 loss 延用固定 512 token 随机窗口，主要覆盖长文；全面的前缀诊断与固定 128 token 对照分别在 `prefix-*.json` 和 `story-*-loss-*.json`，不要混用它们。

## 实际训练与结果

两臂实际采样计数完全相同：故事 48,014 文档、12,657,713 目标；FineWeb 15,986 文档、6,450,619 目标；总共 19,108,332 个真实训练目标。FineWeb 文档占 24.98%，目标 token 占 33.76%，另有 13,659,668 个忽略的补齐位置。
候选约 387.6 秒、对照 397.9 秒；部分训练/评估并行，这不是独立速度基准。未替换规范核心。

| 验证指标 | 初始故事核心 | 完整上下文 | 重置片段对照 |
| --- | ---: | ---: | ---: |
| 故事完整前缀 token loss | 1.9881 | 1.7720 | 1.8057 |
| 故事重置前缀 token loss | 2.1117 | 1.9713 | 1.9163 |
| FineWeb 完整前缀 token loss | 4.2663 | 4.0090 | 4.0490 |
| FineWeb 重置前缀 token loss | 4.3437 | 4.1632 | 4.1462 |
| 128-token 随机窗口故事 loss | 2.1061 | 2.0144 | 1.9901 |
| 128-token 随机窗口 FineWeb loss | 4.3560 | 4.1884 | 4.1736 |
| 64 故事贪婪生成 EOS 结束数 | 0 | 38 | 25 |
| 平均生成 token 数（最多 256） | 256.00 | 211.23 | 221.95 |
| 平均重复四元词元占比 | 57.21% | 33.80% | 36.01% |

完整上下文在与训练匹配的完整前缀 loss 上较好，重置组在片段 loss 和随机短窗口上较好。双方都学会了部分结束行为，不能把初始到候选的全部变化归因于更长上下文。
同一 64 前缀的候选/对照 EOS 差异为 21 次独有结束与 8 次独有未结束，精确 McNemar p=0.0241；单种子、小样本、未做多重比较校正，仅是结束行为的局部证据。
重复率配对差为 -2.22 个百分点，近似 95% 区间 [-8.93, +4.49]，无确定优势。短输出也减少重复机会；结束和少重复都不能证明故事连贯或事实正确。

| 常识准确率：total / byte / token | 初始故事核心 | 完整上下文 | 重置片段对照 |
| --- | ---: | ---: | ---: |
| PIQA 原上下文 | 51.95 / 52.44 / 53.13% | 52.64 / 54.00 / 53.71% | 50.49 / 52.44 / 52.25% |
| PIQA 空上下文 | 52.25 / 52.64 / 52.34% | 52.25 / 53.13 / 51.37% | 52.15 / 52.05 / 51.56% |
| PIQA 错配上下文 | 52.73 / 52.64 / 52.54% | 51.66 / 53.03 / 53.03% | 51.95 / 52.83 / 51.95% |
| HellaSwag 原上下文 | 24.61 / 27.15 / 25.59% | 25.29 / 26.56 / 25.88% | 24.41 / 26.56 / 26.27% |
| HellaSwag 空上下文 | 24.02 / 25.10 / 23.73% | 23.93 / 25.29 / 24.80% | 23.63 / 25.88 / 24.22% |

各 1,024 题。候选相对对照的 PIQA total 差为 +2.15 个百分点，配对区间 [+0.53, +3.77]、精确 p=0.0128，但 byte/token 差的区间包含 0，token p=0.1193。
候选 PIQA token 原/空差为 +2.34 个百分点、p=0.0338，原/错配差只有 +0.68、p=0.5692。不能将空上下文的差异解释成可靠问题语义判断。
HellaSwag token 候选/对照差为 -0.39 个百分点、p=0.689。仍接近随机；多指标描述比较未校正，不能挑选 total 指标宣称常识达标。

固定自由回答仍失败：喝水问题重复 “Answer:”，法国首都答为 “France” 后重复，地球问题转为无关文字。完整 10 条输出见 `story-{base,candidate,control}-generation.json`。
本轮得到更完整上下文改善特定语言预测与结束行为的证据，未实现可靠常识问答，未证明总体架构不可行。

## 独立验证与工件

131 项测试通过。`results/document-curriculum/audit.json` 为独立进程核验：从文档长度和单独 RNG 重算两个训练轨迹计数，验证一致；校验全部训练/验证数据、词表和初始化哈希；重载三个核心，192 个故事生成及 12 项前缀损失完全一致。
`results/document-curriculum/comparison.json` 保存常识配对分析和输入报告哈希；`diagnostic-comparison.json` 保存叙事配对分析。
常识结果没有额外独立重算，不能将生成/损失审计称为全部评估复现。

检查点：`runs/document-curriculum/checkpoint.pt` SHA256 `31d22c60012ae5ed5fc872a921c7c6d832913bb6dc75417eb02619a89e1331c7`；`runs/document-fragment-control/checkpoint.pt` SHA256 `979f9180c069620cb6875f765e73733bcbf21b30955aae766d466894a6b1377e`。
规范 `runs/edu-qa/checkpoint.pt` 哈希仍为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。
seq512 在线诊断因验证中没有足够长文而没有执行，不构成新核心在线学习证据；旧系统推理时适配能力依旧不能替代通用在线语义学习。
本轮未训练首次观察时机、语义遗忘或其他输入端，完整目标保持未完成。

初始到任一训练组的变化同时包含额外训练、改为文档前缀分布及更多 EOS 监督；不能精确拆分这些因素。候选与片段对照之间的差异才用于判断保持上下文的作用。

## 复现命令

```bash
uv run --no-sync python -m ai.subword train --data data/tinystories-bpe --replay-data data/fineweb-bpe --replay-fraction 0.25 --sample-mode documents --init runs/story-curriculum/checkpoint.pt --output runs/document-new --steps 8000 --batch-size 8 --seq-length 512 --lr 0.0003 --eval-batches 100 --online-episodes 20 --log-every 1000 --save-every 2000
uv run --no-sync python -m ai.subword train --data data/tinystories-bpe --replay-data data/fineweb-bpe --replay-fraction 0.25 --sample-mode documents --reset-length 128 --init runs/story-curriculum/checkpoint.pt --output runs/document-control-new --steps 8000 --batch-size 8 --seq-length 512 --lr 0.0003 --eval-batches 100 --online-episodes 20 --log-every 1000 --save-every 2000
uv run --no-sync python -m ai.story_evaluation runs/document-new/checkpoint.pt --label candidate --output results/document-new
uv run --no-sync python -m ai.story_evaluation runs/document-control-new/checkpoint.pt --label control --output results/document-new
uv run --no-sync python -m ai.story_evaluation runs/story-curriculum/checkpoint.pt --label base --output results/document-new
uv run --no-sync python -m ai.story_comparison --directory results/document-new --output results/document-new/comparison.json
uv run --no-sync python -m ai.document_evaluation runs/document-new/checkpoint.pt --output results/document-new/prefix-candidate.json
uv run --no-sync python -m ai.narrative_generation runs/document-new/checkpoint.pt --output results/document-new/narrative-candidate.json
```

`document_evaluation` 和 `narrative_generation` 同样需要分别评估初始与对照核心。
`--resume` 严格要求相同初始化、语料、采样模式、重置长度和优化配置，steps 为累计目标，output 选新目录；已有规范核心未被覆盖。
