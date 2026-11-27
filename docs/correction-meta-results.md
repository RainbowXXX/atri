# 版本纠错的反馈元训练

最新 [重复反馈的等步数对照](matched-feedback-results.md) 已消除此前内层更新次数差异。纠错候选改写 88/128、重复候选 83/128，科学迁移没有优势，尚无稳定课程收益；以下按历史记录保留。

后续已补齐同任务的无纠错课程对照，见文末“课程归因补充”。此前缺少该比较的限制现已有直接证据，训练量差异及第二种子仍未解决。

2026-10-18：新增 `meta_facts train --correction`，在每个八事实临时任务内先交付旧答案，再明确交付其中一条的新版本。候选与原问题监督对照各训练 400 次外层、18,000 次会话内更新。八事实纠错开发任务上候选改写较好，但纠错原句损失一题；历史科学迁移和保留任务仍不足，默认管线不变，完整目标未达成。

## 实现与匹配条件

沿用 [八事实元训练](eight-fact-meta-results.md) 的全部 400 个基础任务和临时答案，用独立随机源 seed 19401 为每任务随机选择一条修正，修正字符串不同于该任务全部旧答案。先对八条事实交付 version 1，再对修正事实交付 version 2；有限回放中的旧监督被替换。外层查询损失对全部八条事实计算，修正事实使用新目标，其余事实保留旧目标。

候选外层使用等价问题，对照使用原问题。两臂均固定第 400 步，不使用评估选模型。每条反馈 5 步，内层学习率 0.005、外层 0.0003，rank 32、初始化种子 42；只元训练下投影，初始上投影保持零。每臂会话参数 24,576、外层参数 12,288。语言核心冻结，QQP train 等价对和 SciQ train 短答案字符串来源不变。临时随机标签不是真实 QQP 答案。

本轮比无纠错训练多 2,000 次内层更新，计算预算不同，不能把与历史差异全部归因于纠错监督；本轮候选/对照之间的任务和更新数相同，但外层词元数不同。只跑一个初始化种子。

## 固定诊断

普通 QQP 和保留任务继续使用历史相同的两事实任务及答案，不交付修正。科学会话重放原观察运行实际交付的反馈及版本序列，每种初始化 640 次更新，不重读来源、不补标签、不使用预测 anchors。

| 初始化 | 普通改写 /64 | 固定保留改写 /128 | 科学原题 /32 | 科学改写 /32 | 相邻原正确保留 /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 53 | 112 | 29 | 15 | 5 |
| candidate | 57 | 114 | 28 | 17 | 4 |
| control | 52 | 114 | 29 | 13 | 3 |

候选科学改写高于本轮对照，但低于上轮无纠错候选的 18/32，原题也低于对照。固定保留任务没有候选优势。相邻正确回答仍损坏，未获得可靠迁移。

另固定 QQP development 上 16 个八事实任务（seed 19403），每任务一次 version 2 修正，修正 seed 19402。每条反馈适应 20 步，随后清空反馈存储再生成；这些任务没有按评估结果筛选。

| 初始化 | 纠错原句 /16 | 纠错改写 /16 | 其他事实原句 /112 | 其他事实改写 /112 |
| --- | ---: | ---: | ---: | ---: |
| base | 16 | 9 | 112 | 71 |
| candidate | 15 | 11 | 112 | 77 |
| control | 16 | 10 | 112 | 70 |

候选全部改写 88/128，高于 base/control 的 80/128，但损失一条纠错原句。尚未在同一批纠错任务上比较上一轮无纠错元训练权重，也未复现第二种子，不能证明改进来自新增纠错课程。保留其他事实原句不代表保护广泛常识。

QQP 数据标签只说明等价性，分配的答案是临时符号；科学原题已经获得显式 test 答案和合成修正，改写来自多轮已查看的代理诊断。相邻 12 次保留来自三个问题各四个会话。这些都不是正常常识或独立最终测试，失败也不足以证明架构不可行。

## 验证与复跑

219 项测试通过。新增测试确认修正选择可复现、不改原任务、答案与旧标签不同、回放版本更新至 2，以及外层损失确实使用最新目标。原 CUDA 反向、核心冻结、零输出初始化、保存恢复测试保持通过。训练协议记录 400 个修正及全部原任务，核对与上轮基础任务一致。

新增 `evaluate --evaluation-correction` 及分项评分；纠错标志不能改变真实反馈重放顺序。独立审计重建纠错随机选择和最新目标，核查数据文字隔离、检查点及优化器步数，并重新加载权重后完整重做适应、比较生成记录；不重放全部外层梯度。

训练位于 `runs/recurrent-meta-correction-seed42/`。结果前缀为 `results/recurrent-meta-correction-`，包含 development、science、reserved、versions、initial-drift 及对应 reload。三种初始化在零反馈的 72 个问题上，回答、隐表示及末层 cell 状态均与冻结核心相同。审计见 [recurrent-meta-correction-audit.json](../results/recurrent-meta-correction-audit.json)。

```bash
uv run --no-sync python -m ai.meta_facts train \
  --facts 8 --inner-steps 5 --steps 400 --zero-output-init --correction \
  --output runs/my-correction-meta --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-correction-meta --evaluation-facts 8 --episodes 16 \
  --seed 19403 --evaluation-correction \
  --output results/my-correction-versions.json --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-correction-meta --feedback-report results/recurrent-window-feedback.json \
  --output results/my-correction-science.json --device cuda
uv run --no-sync python -m unittest discover -s tests
```

使用新输出路径。FineWeb/FineWeb-Edu 继续提供冻结语言核心的预训练基础，本轮只训练会话初始化；[训练说明](fineweb-training.md) 中的数据准备与断点训练入口保持可用。

## 课程归因补充

将上轮八事实、无纠错元训练权重放到完全相同的 16 个八事实版本修正任务，使用相同临时答案和 20 步适应。两次独立进程重做全部适应，生成记录完全一致；基础初始化输出也与本页原报告逐条一致。

| 初始化/课程 | 全部改写 /128 | 纠错原句 /16 | 纠错改写 /16 | 其他事实改写 /112 |
| --- | ---: | ---: | ---: | ---: |
| candidate，无纠错课程 | 82 | 16 | 9 | 73 |
| candidate，含纠错课程 | 88 | 15 | 11 | 77 |
| control，无纠错课程 | 79 | 16 | 10 | 69 |
| control，含纠错课程 | 80 | 16 | 10 | 70 |

候选增加六次改写正确，但纠错原句少一条；逐题为 11 次独有正确、5 次独有错误。描述性精确 McNemar p 为 0.210，且同一会话内事实相关，不能把逐题 p 当作独立样本的确定证据。16 个会话中候选七个提高、两个下降、七个相同，仍只有一个初始化种子。

课程与训练量仍混杂：含纠错训练每臂 18,000 次内层更新，无纠错为 16,000 次。这一比较补齐了历史缺失证据，但尚不能认定纠错监督本身有效，更不能说明正常常识提升。没有依据这些分数选择或替换生产权重。

新增报告为 `results/recurrent-meta-eight-versions.json` 及其 `-reload.json`，任务重建/来源审计为 [recurrent-meta-eight-versions-audit.json](../results/recurrent-meta-eight-versions-audit.json)，课程比较为 [correction-curriculum-comparison.json](../results/correction-curriculum-comparison.json)。[compare_correction_curriculum.py](../scripts/compare_correction_curriculum.py) 核对基础训练任务、固定评测任务、检查点哈希及两次重载输出，并给出配对变化。五项元训练专项测试通过；本次未改模型计算或重新训练。

```bash
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/recurrent-meta-eight-seed42 --evaluation-facts 8 \
  --episodes 16 --seed 19403 --evaluation-correction \
  --output results/my-eight-versions.json --device cuda
uv run --no-sync python scripts/compare_correction_curriculum.py \
  --output results/my-correction-comparison.json
```

第二条命令审计本次固定报告；所有输出仍需使用新路径。
