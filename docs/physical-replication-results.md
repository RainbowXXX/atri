# PIQA 匹配训练的第二个优化种子

## 结论

seed 43 的两组 8,000 步训练复现了 [seed 42](physical-coverage-results.md) 的 PIQA 监督收益，也复现了主要局限：大部分收益在去掉问题时仍存在，HellaSwag 没有迁移，自由回答仍失败。完整的常识、可靠推理时学习、多输入和自主观察/遗忘目标尚未达成。

这是同一预训练核心的另一个**优化采样种子**，不是独立随机初始化的核心。两个种子评测的是同一批题，不能把结果合并成 2,048 道独立题。官方验证已在之前研究中多次查看，以下统计属于探索性诊断，未作多重比较校正。

## 训练和配对

沿用 13,242 个官方 PIQA 训练问题和 256 个内部 development 问题，从 `runs/edu-qa/checkpoint.pt` 初始化。参数、目标、FineWeb 回放和预设最终步骤与 seed 42 相同，只改变 seed。监督组排序权重 1、正确续写权重 0.1；对照两项均为 0，标签仅用于诊断，不产生标签监督梯度。

每组实际采样 32,000 个问题、8,192,000 个 FineWeb token，覆盖 11,990 个不同训练问题（90.55%）。两组实际问题/回放轨迹哈希、初始模型、数据文件、最终回放 RNG 和 Torch CPU RNG 均匹配。使用固定最终 8,000 步模型，未选择中途最优开发集步骤。

| seed 43 模型 | 前 128 条训练检查 | 内部 development | 固定 FineWeb loss |
| --- | ---: | ---: | ---: |
| 初始核心 | 53.125% | 53.516% | 4.3209 |
| 监督组 | 90.625% | 61.719% | 4.1926 |
| 回放对照 | 49.219% | 55.859% | 4.0719 |

seed 会改变固定语言验证窗口，因此 loss 应优先在本种子内比较。监督开发集在 7,000 步为 62.891%，最终稍有回落。

## 固定验证结果

下表均为 token 归一化选择准确率，每项 1,024 题。

| 优化 seed | PIQA 监督 / 对照 | 无问题 PIQA 监督 / 对照 | HellaSwag 监督 / 对照 |
| --- | ---: | ---: | ---: |
| 42 | 58.496% / 55.078% | 57.129% / 53.809% | 24.902% / 26.660% |
| 43 | 59.277% / 53.711% | 57.813% / 53.027% | 25.781% / 26.660% |

seed 43 原问题监督相对对照修正 161 题、回退 104 题，配对 p=0.000557；无问题条件修正 128、回退 79，p=0.000808。监督原问题仅比无问题高 1.465 个百分点，恢复问题修正 92、回退 77，p=0.2815。对照恢复问题修正 47、回退 40，p=0.5203。因此任务收益复现，可靠上下文关系学习仍缺乏证据。

其他 seed 43 PIQA 评分：总似然 58.496% / 54.395%，byte 归一化 60.547% / 56.152%，上下文差分 57.715% / 51.172%。不能挑选最高数字作为通用智能结论。HellaSwag token 监督相对对照修正 48、回退 57，p=0.4351，没有迁移收益。

四条相同的基础事实生成提示仍失败：监督核心法国首都输出重复 `illegal`，冰点输出购物描述，口渴输出混杂食物/水词语，冰浮水面输出重复 `water`。回放对照同样重复或无关。完整输出在 `results/generation-piqa-coverage-seed43.json`；这个小诊断不提供广泛损伤率，但已否定本轮恢复正常问答的说法。

## 小规模在线事实学习

两个新核心分别运行 4 个会话，每会话 8 条 SciQ 反馈及 2 条未反馈问题；数据 seed 9001、适配器 seed 42、20 步/反馈、最新 8 条回放，共每会话 180 次更新。仅更新隐状态适配器，两份报告均确认共享核心参数未变。

两组原格式即时学习（32 条）、旧答案保留（28 条）、合成冲突目标（4 条）及纠错后其他答案（28 条）均为 100% EM。包装变化后，即时学习两组均为 96.875%，纠错后其他答案监督/对照为 92.857% / 96.429%；监督组包装后的冲突目标仅 3/4 正确。8 条未反馈问题原先 EM 都为 0，不能据此验证原正确答案保护。

报告为 `results/online-piqa-coverage-seed43-{supervised,replay}.json`。这是显式反馈的局部参数学习，不是自主获得可靠监督，也没有证明跨改写泛化或常识水平。

```bash
uv run --no-sync python -m ai.online_facts \
  --core runs/piqa-coverage-seed43-supervised/checkpoint.pt --data data/sciq \
  --output results/online-piqa-seed43-new.json \
  --episodes 4 --facts 8 --steps 20 --seed 9001 --adapter-seed 42 \
  --adapters hidden_replay --replay-capacity 8
```

## 可复用审计

新增 `ai.audit_physical_training` 校验源文件哈希、训练配置与实际采样轨迹、检查点最终步骤、评测题目/标签及上下文协议，并在新进程重新评分每组原问题/无问题各前 32 题。seed 42 与 seed 43 各 128 次评分的最大 token 分数差均为 0，预测一致，评分未改变参数。实现允许至多 1e-5 的 GPU 数值误差。

```bash
uv run --no-sync python -m ai.audit_physical_training \
  --supervised-dir runs/piqa-coverage-seed43-supervised \
  --replay-dir runs/piqa-coverage-seed43-replay \
  --supervised-report results/piqa-coverage-seed43-supervised.json \
  --replay-report results/piqa-coverage-seed43-replay.json \
  --supervised-blank results/piqa-coverage-seed43-supervised-blank.json \
  --replay-blank results/piqa-coverage-seed43-replay-blank.json \
  --output results/piqa-seed43-audit-new.json
```

审计要求新的输出路径。实际报告为 `results/piqa-coverage-seed43-audit.json` 和 `results/piqa-coverage-reproducible-audit.json`。上下文效应及 HellaSwag 配对分别保存为 `results/piqa-coverage-seed43-context-effect.json`、`results/hellaswag-piqa-coverage-seed43-paired.json`。完整代码测试 **99 项通过**；测试验证实现约束，不能验证智能。

训练复现沿用上一轮命令，将 seed 改为 43，并使用新的输出目录。FineWeb 准备、BPE 预训练及严格续训命令见 [FineWeb 文档](fineweb-training.md)。本轮使用已有 `data/fineweb-bpe` 回放，没有重新下载网页。

新核心改变了来源哈希，旧查询器/读取器不能直接混用。本轮未迁移观察器或接入多模态。下一步需要问题必须改变正确答案的训练信号，并保护已有问答能力；单纯增加同目标训练步数没有解决这些瓶颈。
