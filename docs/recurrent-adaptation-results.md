# 循环输入反馈适配实验

后续已加入 [循环 token 轨迹预测约束](recurrent-anchor-results.md)，解决本页历史版本不支持循环 anchors 的接口限制。旧缓存隐状态形式仍被拒绝；新的保护减少相邻损伤，但降低改写迁移。

2026-10-18：新增可选 `--adapter-kind recurrent`，让推理期反馈更新实际参与 LSTM 状态计算。相同观察轨迹下，它保持了原问题学习成绩，但没有改善改写泛化，不替换默认的 `hidden` 模式。常识、多输入和可靠自主学习目标仍未达成。

## 结构及反馈路径

此前会话适配器只改变冻结核心输出后的隐表示。本次在最后一层 LSTM 的 RMSNorm 输出上加入低秩残差：

```text
文本词元 → embedding → 前面的残差 LSTM 层
                       ↓
                 u = RMSNorm(x)
                 u′ = u + W_up tanh(W_down u)
                       ↓
              最后一层 LSTM(u′, h, c)
                       ↓
                残差/可选注意力 → 词表输出
```

上投影零初始化，使初始输出与原核心相同。反馈更新后，最后一层的 h、c 随输入适配而变化；原核心参数始终冻结。真实核心宽度 384、rank 32，两种会话适配器均为 24,576 个参数。该结构没有增加新的 LSTM 遗忘门，也没有证明控制器已学会有效遗忘；有界缓存驱逐及版本纠错仍沿用原管线。

循环适配回放保存输入词元和答案位置，每步用当前参数重算循环轨迹，避免复用旧参数下的缓存隐表示。推理只使用参数和问题；探测前清空含答案的反馈/观察记录，不从记录中检索答案。学习仍需要外部明确交付的核验反馈，不是从模型自己的回答构造可信标签。

CUDA/cuDNN 对冻结 LSTM 的输入求梯度也要求 training forward。实现仅在需要梯度的前向期间临时切换对应单层 LSTM 模式，并在 finally 恢复；不解冻核心。这一同步实现会临时修改共享模块模式，并发服务需要另行隔离。只有缓存隐状态的 KL anchors 不足以重算输入轨迹，因此 recurrent 模式显式拒绝该配置。

## 匹配训练及结果

新旧方案共用同一语言核心、查询器、跨度读取器、区域查询器和驱逐器。审计确认四个会话的来源正文、版本、反馈标签、交付顺序、观察成本、最终问题与目标完全相同；各自完成 180、140、160、160 次优化更新，共 640 次。历史配置缺失的可选 scope 字段按默认 None 比较。

| 指标 | 输出侧 hidden | 循环输入 recurrent |
| --- | ---: | ---: |
| 初次获得反馈阶段的原问题 | 29/32 | 28/32 |
| 最终原问题 | 29/32 | 29/32 |
| 改写问题，直接使用适配器 | 20/32 | 15/32 |
| 改写问题，精确来源门控管线 | 1/32 | 1/32 |
| 相邻问题中原本正确的 12 次回答，直接适配后保留 | 0/12 | 5/12 |

共有 28 条事实实际获得反馈；其余四条没有获得可用于学习的反馈，最终正确数也包含冻结核心原本答对的问题。原题来自 SciQ test，但原问题答案已作为显式反馈交付，并含人工合成来源修正，所以这些成绩衡量会话学习/纠错。32 个改写及相邻问题是事后编写的诊断，不能称为独立常识基准，也不用于本次训练。相邻正确回答仅来自三个手工核实问题、每题四个会话，不是 12 个独立知识点。

循环适配损坏的相邻回答较少，但仍丢失 7/12 条原正确回答，改写成绩也更低。精确来源门控对改写继续回退冻结核心，故两者管线都只有 1/32。现有结果没有支持改进可靠迁移或正常常识的结论；单次小样本实验也不足以否定该架构。

保存的回放 tensor 大小（包含输入/隐状态及目标，不含 Python、优化器、其他档案或训练激活）如下：

| 会话 | hidden 字节 | recurrent 字节 |
| --- | ---: | ---: |
| 0 | 71,024 | 2,824 |
| 1 | 54,040 | 2,232 |
| 2 | 46,320 | 2,152 |
| 3 | 38,600 | 2,392 |

输入词元回放较小，但每次更新需要重算循环网络及梯度，计算量高于缓存输出侧表示的方案。相同参数和更新次数不等于相同计算预算，本次没有测量耗时或峰值显存收益。

## 验证及复现

全部 213 项测试通过，新增测试验证零初始化精确等价、反馈改变 h/c、因果答案位置、增量与整段计算一致、版本覆盖、清除反馈后的推理、优化器保存恢复以及真实 CUDA 反向传播。共享核心无梯度且权重不变。两种适配器的改写/相邻问题报告经独立重载完全相同；生产管线的 recurrent 80 次及旧模式 80 次保存输出也重载一致。

训练使用了已有的 FineWeb/FineWeb-Edu 预训练及 SciQ 续训核心；这次只训练会话适配器。FineWeb 准备、预训练与续训命令见 [FineWeb 数据训练](fineweb-training.md)，观察与遗忘动作需要另行训练，不能由网页下一词元目标自动获得。

```bash
uv run --no-sync python -m ai.versioned_feedback \
  --region runs/window-query-seed42/checkpoint.pt --coarse \
  --split test --episodes 4 --facts 8 --seed 9017 --strategy lru \
  --adapter-kind recurrent --device cuda \
  --output results/recurrent-feedback-new.json \
  --sessions-output runs/recurrent-feedback-new
uv run --no-sync python scripts/probe_feedback_paraphrases.py \
  --report results/recurrent-feedback-new.json \
  --output results/recurrent-paraphrases-new.json
uv run --no-sync python -m unittest discover -s tests
```

本次完整对照报告为 [recurrent-feedback-comparison.json](../results/recurrent-feedback-comparison.json)，审计脚本为 [compare_recurrent_feedback.py](../scripts/compare_recurrent_feedback.py)。固定报告的审计可用 `uv run --no-sync python scripts/compare_recurrent_feedback.py --output results/recurrent-comparison-new.json` 重跑，输出需为新路径。原报告和保存会话保持不变。
