# 用等价问题元训练推理期反馈学习

后续 [零初始输出实验](zero-output-meta-results.md) 确认本页旧初始化会在零反馈时改变输出，并增加只元训练下投影的可选模式。下文保留原实验记录；新模式的两个初始化种子、新增保留任务及更新后损伤见后续文档。

2026-10-18：实现一阶 MAML 风格的循环适配器初始化训练。候选用另一种等价问法监督适应后的参数，对照用原问题监督。两臂各完成 400 次外层更新和 4,000 次会话内更新，没有获得可靠的科学知识改写迁移收益；默认生产管线保持原配置。正常常识、多输入和可靠自主观察/学习目标仍未完成。

## 要检验的问题

[上一轮循环输入适配](recurrent-adaptation-results.md) 能改变 LSTM 的 h/c，但只对原问题训练。此次直接训练“读到反馈后，通过参数更新把新答案迁移到等价问题”的能力，而不是继续修改来源门控阈值。

每个训练 episode 从 QQP **train** 选择两个无重复问题文字的正例问题对，为两对分别随机分配不同短答案。短答案来自 SciQ **train** 的字符串集合；它们不是对应 QQP 问题的事实答案。任务每次重置会话和内层 AdamW，避免把随机标签当成持久知识累积。

1. 从共享初始化复制一个会话适配器。
2. 仅交付每对中的原问题及临时答案，每条反馈更新 5 步，回放容量为 2。
3. 在已适应的参数上计算外层损失。候选使用等价改写，对照使用原问题，两者目标字符串相同。
4. 把此时的查询梯度复制到初始化参数，由外层 AdamW 更新初始化。这是一阶近似，没有对内层 AdamW 求二阶导数。

核心冻结，适配器在最后一层 LSTM 输入前计算低秩残差。每臂仍为 24,576 个参数。外层学习率 0.0003，内层 0.005，rank 32，固定第 400 步检查点，不按评测选择。两臂共享初始化、任务抽样、随机答案和内层更新数，但外层问题长度不同，不能称同计算预算。

经过长度和相同文字过滤，有 11,299 个训练正例对、752 个 development 正例对，2,039 个训练答案字符串。审计确认元训练问题文字与 QQP development、SciQ 所有划分问题、固定科学改写及相邻诊断问题均无交集。它不是语义去污染；答案字符串可以与其他数据共享常见词汇。训练准备会读取 development 问题/标签以核查隔离及长度，不使用其损失更新或选择检查点。

## 结果

QQP development 使用固定 32 个新任务，每任务两条临时事实，会话内每条反馈训练 20 步。三种初始化均在推理前清空含答案的反馈和观察存储。

| 初始化 | 原问题正确 | 等价问题正确 |
| --- | ---: | ---: |
| 未元训练 base | 64/64 | 53/64 |
| 原问题外层监督 control | 64/64 | 52/64 |
| 等价问题外层监督 candidate | 64/64 | 54/64 |

候选相对对照有 4 次独有正确、2 次独有错误，差距很小。原初始化在这些两事实任务上已经较好，不能从 54/64 推断掌握真实常识。

科学会话重放 [原版本化观察运行](../results/recurrent-window-feedback.json) 实际交付的反馈及纠错序列，使用原容量和每条反馈 20 步，共 640 次会话更新；不重新读取来源，也不补发原运行没有交付的标签。三种初始化对相同最终原题、相同固定改写直接生成：

| 初始化 | 原问题正确 | 改写问题正确 |
| --- | ---: | ---: |
| base | 29/32 | 15/32 |
| control | 29/32 | 17/32 |
| candidate | 28/32 | 16/32 |

候选相对对照只有 2 次独有正确、3 次独有错误，没有超过对照。相邻诊断中，三个手工核实问题在四个会话产生 12 次冻结核心原正确回答，三种初始化适应后均只保留 5/12；可靠性问题没有解决。候选改变了 27/32 个相邻回答，base/control 均为 24/32，改变输出不代表改善答案。

此处原题已获得显式 SciQ 标签和合成来源修正，改写属于此前多次查看的代理编写诊断，不是新的独立最终测试。实验没有把改写问题送入原生产管线，数字是直接适配器生成；精确来源门控及其改写限制未改变。随机标签元训练失败不证明 LSTM 或元学习不可行，也不能排除任务规模/领域不匹配：元训练只有两条临时事实和 5 步适应，科学会话为八条事实、20 步适应并有版本冲突。

## 实现与审计

入口为 [meta_facts.py](../src/ai/meta_facts.py)，包含 `train` 和 `evaluate`。检查点包含核心哈希、分词器、rank、初始化权重及外层优化器；评估创建新的内层优化器，不把训练 episode 的状态带入新会话。此实现训练共享初始化，没有更新语言核心，也没有联合训练观察器或驱逐策略。

216 项测试通过。新增三个测试核对一阶查询梯度与独立适应后的参考梯度、临时任务确定性与无冲突、初始化来源校验和内层优化器隔离。真实 CUDA 训练完成，共享核心无梯度且权重逐值不变。

[audit_meta_facts.py](../scripts/audit_meta_facts.py) 独立重建全部 400 个抽样任务、核查训练/开发文字隔离、初始化参数与优化器步数，并比较重新加载后完整重做会话适应的生成结果。两种评估全部原问题/改写输出以及科学相邻问题输出一致，base 的 32 条改写也逐条复现上一轮输出。审计不重放全部外层优化步骤。第一份科学报告没有后补的反馈文件哈希字段；重载报告记录并核验了这些哈希，生成记录一致。

训练位于 `runs/recurrent-meta-seed42/`。报告为 `results/recurrent-meta-{development,science}.json`，独立重载报告后缀为 `-reload.json`，审计见 [recurrent-meta-audit.json](../results/recurrent-meta-audit.json)。大文件目录仍在 gitignore 中。

```bash
uv run --no-sync python -m ai.meta_facts train \
  --output runs/my-recurrent-meta --steps 400 --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-recurrent-meta --output results/my-meta-development.json \
  --episodes 32 --inner-steps 20 --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-recurrent-meta --output results/my-meta-science.json \
  --feedback-report results/recurrent-window-feedback.json \
  --inner-steps 20 --device cuda
uv run --no-sync python -m unittest discover -s tests
```

输出必须使用新路径。固定的本次审计可用 `uv run --no-sync python scripts/audit_meta_facts.py --output results/my-meta-audit.json` 重跑。FineWeb/FineWeb-Edu 仍提供当前语言核心的预训练基础，数据及断点训练命令见 [FineWeb 训练说明](fineweb-training.md)；本次不把随机答案训练描述为额外常识预训练。
