# 会话内事实学习、回放与冲突反馈

后续增加了 [冻结预测的 KL 约束](online-anchor-results.md)，在保留未反馈答案和学习新反馈之间观察到明显取舍。下述为没有该约束的阶段结果，接口默认仍不启用约束。

## 本轮结论

隐状态低秩适配器能在显式答案反馈后，通过会话参数更新学会短答案；加入最多 8 条最新反馈回放后，三个初始化种子的原问题旧事实保留 EM 都达到 100%，纠错后的其他事实保留 EM 为 99.11%–100%。推理时不检索反馈，也不把答案放入上下文。

这仍不是正常常识或通用智能的证据。未反馈问题的生成表现退步，提示词包装改变也会降低正确率；纠错使用的是人为指定的错误选项，并非真实世界事实核验。当前目标尚未完成。

## 实现与因果边界

`src/ai/online_facts.py` 提供独立 `FactSession`。共享 FineWeb/FineWeb-Edu、科学问答续训核心被冻结，只有会话适配器使用 AdamW 更新。`score(question, candidates)` 和 `generate(question)` 不接收正确答案；`observe_feedback(question, answer, version)` 是唯一使用监督标签更新的接口。

新 `HiddenAdapter` 在归一化 LSTM 隐状态上施加 `h + up(tanh(down(h)))`，rank 为 32，up 零初始化，再使用冻结、共享的语言输出头。原 `SessionAdapter` 在输出 logits 上修正，作为基线。当前核心宽度 384、词表 4,096，共 6,897,408 参数；隐状态适配器为 24,576 参数，输出适配器为 262,144 参数。二者参数量及结构不同，不能把差异归因于单独一个因素。

反馈完整交付后，冻结核心以 teacher forcing 编码该反馈，保存预测每个答案词元之前的隐状态及目标（含 EOS）。第一个监督隐状态仅编码问题前缀，没有先读到答案的第一个词元。生成时使用真实自回归循环，贪心解码最多 24 token，不提供 SciQ 支持文本、候选答案或反馈历史。

`hidden_replay` 为隐状态适配器增加 FIFO 的最新反馈表。每个精确问题字符串只保留最新版本；修正替换旧目标，不同时回放互相冲突的目标。当前最多驻留 8 条问题，每条保留答案预测所需的隐状态和标签。推理不读取此表，清空回放表和审计记录不影响已训练适配器的输出。

版本检查仅适用于仍驻留表中的精确问题；被驱逐的问题没有全局版本索引。FIFO 回放不是学习驱逐，也不等同于文本缓存里的 `TextEviction`。审计日志 `observed` 为追加列表，且单条答案长度未设上限，不能宣称整个会话内存严格有界。这里只限制回放条数。

## 评测设置

使用 SciQ validation 的 16 个独立会话，每会话 8 条可反馈事实及 2 条从未反馈的问题，共 160 个不同问题。数据种子固定为 42；适配器初始化种子为 42/43/44，各会话再加 episode 索引。六份扩大实验报告核对了相同题目和阶段顺序。官方 test 未使用，多轮 validation 实验属于探索性验证。

每条反馈更新 20 步，lr=0.005，梯度裁剪 1。学完 8 条后，将第一条的答案改成第一个干扰选项，并明确交付一次冲突反馈；每个活跃会话总计 180 步。冻结基线没有更新。回放虽然步数相同，但每步同时处理其他驻留反馈，监督 token 和计算更多，未匹配 FLOPs。

两种提示格式：`Question: {question}\nAnswer:` 和 `Please answer this question: {question}\nAnswer:`。后者只改变包装，问题文字完全相同，**不是独立语义改写测试**。生成 EM 使用项目统一答案归一化；候选准确率比较四个答案的平均后缀对数似然，包含 EOS。

各阶段分母分别为：最新反馈 128、完成八次学习后的前七条 112、冲突反馈目标 16、冲突反馈后的其他七条 112、未反馈问题 32。“最新反馈”在每次更新后立即测量，不表示会话结束时 128 条全都保留。

## 原问题自由生成结果

以下均为 EM 百分比；三个种子的范围不是置信区间。

| 方法 | 最新反馈 | 学完后的旧事实 | 冲突反馈目标 | 冲突反馈后的其他事实 |
| --- | ---: | ---: | ---: | ---: |
| 冻结核心 | 5.47 | 5.36 | 0.00 | 6.25 |
| 输出 logits 适配 | 85.94–89.84 | 0.00–0.89 | 93.75–100.00 | 0.00–0.89 |
| 隐状态适配，无回放 | 100.00 | 51.79–52.68 | 100.00 | 51.79–54.46 |
| 隐状态适配，8 条回放 | 99.22–100.00 | 100.00 | 100.00 | 99.11–100.00 |

回放 seed 42/43/44 的冲突后保留分别为 112/112、112/112、111/112；seed 43 最新反馈为 127/128，其余两组为 128/128。候选选择方面，回放模型在这四个阶段均为 100%，但无回放隐状态模型的候选保留约 99%，自由生成却只有约 52%。不能用候选选择替代开放回答表现。

## 提示包装变化与未反馈损伤

| 回放初始化种子 | 包装后最新反馈 EM | 包装后旧事实 EM | 包装后冲突目标 EM | 包装后其他事实 EM |
| --- | ---: | ---: | ---: | ---: |
| 42 | 85.16 | 87.50 | 87.50 | 91.07 |
| 43 | 87.50 | 90.18 | 81.25 | 91.96 |
| 44 | 84.38 | 90.18 | 93.75 | 93.75 |

未反馈问题原格式的初始 EM 都是 2/32（6.25%）。无回放 logits/hidden 更新后均为 0/32；回放 seed 42/43 为 0/32、seed 44 为 1/32（3.125%）。逐题配对没有修复任何原来错误的问题，分别损伤原来正确的 2/2/1 题。包装格式的回放三组均从 2/32 降到 0/32。

原格式未反馈候选准确率初始为 43.75%，回放后为 37.50%/40.625%/43.75%。样本只有 32 题，不能据此量化广泛能力损伤，但足以否定“在线学习没有副作用”的说法。冻结参数不变并不意味着适配后的输出保持基础能力。

## 文件与独立重载验证

- 扩大基线：`results/online-facts-eight-seed{42,43,44}.json`。
- 回放实验：`results/online-facts-replay-seed{42,43,44}.json`。
- seed 43/44 的全部 16 个会话各自保存到 `runs/online-facts-replay-seed{43,44}/episode-{n}-hidden_replay.pt`。seed 42 本次没有保存会话检查点。
- 独立重载记录：`results/online-facts-session-reload.json`。

冻结核心为 `runs/edu-qa/checkpoint.pt`，SHA256：`1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。六份报告均逐张量确认共享参数未变。

另在新进程重载 seed 43/44 的 episode 0 保存会话，不进行训练，对最终 8 条事实及 2 条未反馈问题的两种提示各测一次（每个会话 20 次探测）。生成文本及候选预测与原报告完全相同，候选分数最大差为 0；回放驻留 8 条，第一条目标已替换为最新版本，更新次数为 180，共享核心无梯度且参数逐张量未变。这核对了两个实际训练产物，不是全部会话的独立重评。

检查点保存适配器、优化器、回放和审计历史，不重复保存共享核心；加载校验核心哈希及 tokenizer，支持继续会话。新增 7 项测试覆盖共享参数冻结、答案前因果状态、未来探测不影响更新、随机状态隔离、回放替换/容量、推理与回放分离、保存恢复及后续更新一致性。完整测试套件 81 项通过。

## 复现及使用

已有 CUDA PyTorch 环境继续使用 `--no-sync`，输出使用新路径：

```bash
uv run --no-sync python -m ai.online_facts \
  --core runs/edu-qa/checkpoint.pt --data data/sciq \
  --output results/online-facts-new.json \
  --sessions-output runs/online-facts-new \
  --episodes 16 --facts 8 --steps 20 --seed 42 --adapter-seed 43 \
  --adapters hidden_replay --replay-capacity 8
```

默认方法为 `frozen,logits,hidden`；指定 `--adapters hidden_replay` 启用回放。Python 使用例：

```python
from pathlib import Path
import torch
from ai.generate import load_core
from ai.online_facts import FactSession
from ai.train_semantics import digest

path = Path("runs/edu-qa/checkpoint.pt")
core = load_core(path, torch.device("cuda")).requires_grad_(False)
session = FactSession(core, kind="hidden", replay_capacity=8)
question = "What planet do we live on?"
session.observe_feedback(question, "Earth", version=1)
print(session.generate(question))
session.save("runs/my-fact-session.pt", digest(path))
# 可在新进程重新加载；保存路径已存在时拒绝覆盖。
restored = FactSession.load(core, "runs/my-fact-session.pt", digest(path))
print(restored.generate(question))
```

此例展示 API，不保证任意用户事实都能在默认 20 步学会。

## 下一阶段

优先保护未反馈问题的基础输出，并在独立开发集确定适配门控或约束；增加真正改写、跨领域与更长会话的评测。之后把带来源与版本的文本观察反馈接入会话更新，测试过期证据、重新观察和缓存失效。目前更新依赖显式监督答案，没有从普通网页自动核验、抽取可信反馈的能力。

FineWeb/FineWeb-Edu 用于共享语言核心预训练；观察查询、精度选择、学习驱逐和会话事实学习仍使用各自任务信号。当前模块不是统一端到端训练的智能体，也没有图像/音频实现。学习事实、可信纠错、学习遗忘和广泛常识仍需分别验证。
