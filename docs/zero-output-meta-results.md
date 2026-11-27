# 保持初始输出不变的反馈元训练

2026-10-18：新增 `ai.meta_facts train --zero-output-init`，只元训练低秩适配器的下投影，上投影在共享初始化中保持零，会话收到反馈后再训练两者。两个初始化种子的真实训练均完成。反馈前保持原核心行为的约束已验证；科学改写有局部正向信号，但新增保留任务的收益不稳定，反馈后仍损坏相邻正确回答。默认管线保持原配置，正常常识、多输入和可靠自主学习目标仍未达成。

## 发现的问题与结构修改

[上一轮元训练](meta-feedback-results.md) 同时更新适配器上下投影。因此尚未收到任何反馈时，元训练初始化已经改变了问题处理过程。对 32 条原题、32 条固定改写和 8 条相邻问题的零反馈诊断，旧候选改变了 28/72 个回答，旧对照改变了 29/72 个回答；未元训练初始化为 0。回答变化本身不等于答错，但它说明该初始化没有保留原核心行为。

新模式的初始残差为：

```text
u′ = u + W_up tanh(W_down u)
元训练：仅更新 W_down，W_up 恒为零
新会话：复制上述初始化，W_down 和 W_up 均可由明确交付的反馈更新
```

当上投影为零时，任意输入的初始残差都为零。元训练改变的是会话内可用的特征基，不能称为学习了完整优化器或精确二阶元梯度；仍使用一阶 MAML 近似。新检查点带 `zero_output_init` 标记，加载时拒绝标记为零输出但上投影非零的权重。

会话适配器仍有 24,576 个可训练参数；外层只有 12,288 个参数，候选和对照相同。两个会话都重新创建 AdamW，不继承元训练 episode 的优化器状态。全部语言核心参数冻结。

## 两个初始化种子的匹配训练

使用与上一轮相同的 400 个训练任务和随机答案，种子 42 与 43 只改变适配器的初始特征基，共用同一个预训练核心和任务轨迹。每臂各完成 400 次外层更新、4,000 次会话内更新。每任务两条临时事实、每反馈 5 步；参数、学习率、训练数据和末步检查点选择方式见 [原元训练说明](meta-feedback-results.md)。没有根据下表选检查点或继续调参。

QQP 原诊断为 32 个任务、64 次问题对探测。新增保留诊断排除原诊断涉及的全部问题文字，在剩余 685 个正例对上固定抽取 64 个任务、128 次探测，涉及 118 个不同问题对。它是同一 QQP development 中的后续保留实验，不是新的官方测试集。两个种子共用任务和临时随机答案。

| 初始化种子 | 初始化 | 原诊断改写 /64 | 新保留改写 /128 | 科学原题 /32 | 科学改写 /32 |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | base | 53 | 112 | 29 | 15 |
| 42 | 原问题监督 control | 53 | 114 | 29 | 16 |
| 42 | 等价问题监督 candidate | 59 | 112 | 28 | 19 |
| 43 | base | 55 | 111 | 28 | 16 |
| 43 | 原问题监督 control | 57 | 112 | 28 | 15 |
| 43 | 等价问题监督 candidate | 57 | 116 | 28 | 18 |

两种子、三种初始化在 QQP 原诊断的原问题均为 64/64，新保留原问题均为 128/128。科学会话按原运行的已交付反馈重做 640 次更新；仅比较直接适配器生成，没有重新读取证据或改变精确来源门控。

候选在历史科学改写上两次都比匹配对照多答对三次，但样本只有同一批 32 条已多次查看的代理编写问题，不能称为独立知识迁移基准。新增 QQP 保留任务上，候选相对对照在两个种子分别少两次、多四次正确，收益没有稳定复现。种子 42 还损失一条原题成绩。

相邻问题同样不可靠。三个手工核实问题在四个科学会话中产生 12 次冻结核心原正确回答；反馈后，种子 42 的 base/control/candidate 分别保留 5/5/3 次，种子 43 为 5/2/3 次。候选两种子均丢失九次原正确回答。这不是 12 个独立知识点，也没有证据表明已获得正常常识。

临时 QQP 答案仍是随机分配的训练集短字符串，不是真实 QQP 答案。科学原问题接受了显式标签及合成版本修正；它们测量反馈后的适应，不能算闭卷常识测试。保持初始输出不变只约束反馈前，不能保证更新后保护相邻知识。

## 验证及产物

217 项测试通过。新增测试确认外层只改变下投影、上投影保持零，新会话两层投影均可更新，反馈前隐表示/cell 状态精确等价，反馈后循环状态改变；同时保留原一阶梯度、来源校验和优化器隔离测试。新增问题排除测试核查大小写与空白归一化后的排除行为。

真实模型零反馈探测中，新模式的两种子、三种初始化在全部 72 个问题上都没有回答、隐表示或末层 cell 状态变化；旧模式的初始漂移经独立重载一致。所有会话评估在推理前清空含答案的反馈/观察存储，不读取正文，核心权重逐值不变。评估重载包括重新执行全部会话适应，不仅重载已经适应的权重。

训练位于 `runs/recurrent-meta-zero-seed{42,43}/`。报告前缀为 `results/recurrent-meta-zero-` 和 `results/recurrent-meta-zero43-`，分别包含 development、science、reserved、initial-drift 及其独立 reload 报告。审计脚本 [audit_meta_facts.py](../scripts/audit_meta_facts.py) 重建任务轨迹、检查文字隔离/初始权重/优化器步数，并比较重载的完整生成记录；不重放全部外层优化步骤。零反馈探测脚本为 [probe_meta_initialization.py](../scripts/probe_meta_initialization.py)。

FineWeb/FineWeb-Edu 继续提供语言核心预训练基础，本次不更新核心、不训练新模态或观察策略。数据与续训入口见 [FineWeb 说明](fineweb-training.md)。

## 复跑

所有输出使用新路径：

```bash
uv run --no-sync python -m ai.meta_facts train \
  --zero-output-init --adapter-seed 42 --steps 400 \
  --output runs/my-zero-meta --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-zero-meta --output results/my-zero-development.json \
  --episodes 32 --inner-steps 20 --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-zero-meta --output results/my-zero-reserved.json \
  --episodes 64 --seed 15403 --inner-steps 20 \
  --exclude-tasks results/my-zero-development.json --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-zero-meta --output results/my-zero-science.json \
  --feedback-report results/recurrent-window-feedback.json \
  --inner-steps 20 --device cuda
uv run --no-sync python scripts/probe_meta_initialization.py \
  --run runs/my-zero-meta --output results/my-zero-initial-drift.json
uv run --no-sync python -m unittest discover -s tests
```

第二种子把 `--adapter-seed` 改为 43，并选择另一组输出路径。若要严格复现本次新增保留任务，两种子均需排除同一份第一种子的 development 任务报告，而不是任意历史问题集合。
