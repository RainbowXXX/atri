# 扩大元训练会话容量

2026-10-18：把零初始输出元训练从每任务两条事实扩大到八条事实。候选和原问题监督对照各完成 400 次外层更新、16,000 次会话内更新，科学改写均为 18/32，候选没有超过同预算对照；固定 QQP 保留任务也低于对照。容量不匹配尚不足以解释此前泛化失败，默认配置未替换，正常常识及完整目标仍未达成。

## 实验因素

前两轮元训练只有两个临时事实，而实际科学会话有八条事实、有限回放及版本纠错。本次只调整元训练事实数为八，不引入新数据或版本修正监督；每条反馈仍更新 5 步，外层学习率 0.0003、内层 0.005、rank 32、seed 15401、初始化种子 42，固定取第 400 步检查点。

候选与对照共享任务、临时随机答案、初始权重和更新数，候选外层用等价问法、对照用原问法。上下投影在会话内都可训练，外层只训练下投影，初始上投影保持零。会话适配器 24,576 参数、外层 12,288 参数；核心冻结。训练仍来自 QQP train 正例，临时答案字符串来自 SciQ train，不是真实 QQP 答案。

事实增加使每臂内层更新数从 4,000 增至 16,000，回放前向/反向也更多。因此本次与此前两事实实验不是同计算预算；本轮 candidate/control 之间匹配参数、任务和更新数，但查询长度不同。只跑一个初始化种子，不能声称普遍否定八事实课程。

## 固定评估

新增 `evaluate --evaluation-facts` 可独立指定诊断任务大小。本次明确设为 2，使原诊断与保留任务逐条复现此前任务和随机答案，避免训练容量变化同时改变评测难度。科学会话仍重放原来实际交付的反馈及版本修正，每种初始化共 640 次更新，不重读来源，不补发失败观察的标签，未使用预测 KL anchors。

| 初始化 | QQP 原诊断改写 /64 | QQP 固定保留改写 /128 | 科学原题 /32 | 科学改写 /32 | 相邻原正确保留 /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 53 | 112 | 29 | 15 | 5 |
| candidate | 55 | 114 | 28 | 18 | 5 |
| control | 53 | 116 | 28 | 18 | 3 |

三种初始化在 QQP 原题均为 64/64，保留任务原题均为 128/128。候选科学改写高于未元训练初始化，但与对照相同，不能归因于等价问题目标；原题还少答对一条。固定保留任务没有候选优势。候选在相邻诊断仍丢失 7/12 次原正确回答。

相邻 12 次回答来自三个手工核实问题、四个科学会话，不是 12 个独立知识点。科学原题已交付显式 test 标签及合成修正，改写和固定保留任务均被历史实验查看过；这些是诊断，不能当作正常常识或新独立最终测试。两事实任务的临时随机答案也不代表真实知识。此次没有直接测量八事实 QQP 新任务上的成绩，容量训练效果以相同任务的迁移诊断为准。

## 产物与验证

训练位于 `runs/recurrent-meta-eight-seed42/`。报告前缀为 `results/recurrent-meta-eight-`，包括 development、reserved、science、initial-drift 及对应 reload。零反馈时三种初始化在全部 72 个问题上的输出、隐表示和末层 cell 状态仍与冻结核心完全一致。

218 项测试通过。任务/检查点审计使用 [audit_meta_facts.py](../scripts/audit_meta_facts.py)，支持按评估事实数重建任务；训练轨迹、初始权重、优化器步数和问题文字隔离仍核查。独立重载需重新执行会话适应并逐条比较完整输出，审计不重放全部外层训练梯度。

```bash
uv run --no-sync python -m ai.meta_facts train \
  --facts 8 --inner-steps 5 --steps 400 --zero-output-init \
  --adapter-seed 42 --output runs/my-eight-meta --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-eight-meta --evaluation-facts 2 --episodes 32 \
  --output results/my-eight-development.json --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-eight-meta --evaluation-facts 2 --episodes 64 --seed 15403 \
  --exclude-tasks results/recurrent-meta-zero-development.json \
  --output results/my-eight-reserved.json --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-eight-meta --feedback-report results/recurrent-window-feedback.json \
  --output results/my-eight-science.json --device cuda
```

所有输出需选新路径。FineWeb/FineWeb-Edu 仍是语言核心的预训练基础，本次只元训练会话初始化，未更新核心或观察器；见 [FineWeb 训练说明](fineweb-training.md)。此前两事实对照见 [零输出元训练](zero-output-meta-results.md)，保护/迁移冲突见 [预测约束实验](recurrent-anchor-results.md)。
