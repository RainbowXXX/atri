# 纠错内容与额外更新次数的对照

2026-10-18：新增 `meta_facts train --repeat-feedback`，为每个八事实任务在与纠错课程相同的位置交付版本 2，但重复原答案。两臂各训练 400 次外层、18,000 次会话内更新，与已有纠错课程匹配。纠错候选在固定版本任务改写上有小幅优势，但没有科学迁移优势，不能确认稳定收益；完整目标仍未达成。

## 解决的归因缺口

[此前课程比较](correction-meta-results.md#课程归因补充) 中，无纠错训练只有 16,000 次会话内更新，纠错为 18,000 次。本次沿用全部 400 个基础任务、答案、初始种子 42、超参数、版本 2 位置与版本序列，只把版本 2 的新答案换回原答案。纠错与重复标志互斥，任务选择随机源保持相同。外层目标也随版本 2 内容变化。

重复监督确实执行额外五步更新，不绕过训练。两个初始化 candidate/control 仍分别用等价问题/原问题作外层监督，核心冻结，只元训练下投影，初始上投影保持零。会话参数 24,576、外层参数 12,288，固定第 400 步权重。两个课程的优化步数相同，但目标词元长度及任务难度不同，不是严格同计算量。

## 结果

两种课程在同一批 16 个八事实版本任务上适应，每条反馈 20 步，任务/临时答案逐条一致：

| 初始化与课程 | 全部改写 /128 | 纠错原句 /16 | 纠错改写 /16 | 其他事实原句 /112 | 其他事实改写 /112 |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate，重复旧答案 | 83 | 15 | 9 | 112 | 74 |
| candidate，纠错新答案 | 88 | 15 | 11 | 112 | 77 |
| control，重复旧答案 | 80 | 15 | 10 | 112 | 70 |
| control，纠错新答案 | 80 | 16 | 10 | 112 | 70 |

候选净增五次改写正确，逐题为 13 次改善、8 次退步，描述性精确 McNemar p=0.383。16 个会话中六个提高、两个下降、八个相同。会话内事实相关，不能把逐题 p 当作独立事实的确证；仅一个初始化种子，样本也是已查看的 QQP development 临时任务。两种课程都损失一条候选纠错原句，因此没有达到可靠更新。

普通历史 QQP 两事实诊断中，重复反馈的 base/candidate/control 改写为 53/54/53（共 64）。科学会话原题为 29/28/28，改写为 15/18/15（共 32）；重复反馈 candidate 的科学改写 18/32 略高于纠错课程 candidate 的 17/32，原题均 28/32。相邻三个手工核实问题、四个会话的 12 次冻结核心原正确回答，重复反馈 candidate/control 均保留 4/12，仍有损伤。

此实验消除了内层更新次数差异，没有消除语料领域、训练答案长度和随机初始化的不确定性。没有依据这批评测调参或替换生产权重，也没有把临时随机答案任务称为正常常识。科学原题接受过显式 test 标签和合成来源修正，改写为历史代理编写诊断，均不是新的独立最终测试。

## 实现与验证

新增标志和抽样逻辑在 [meta_facts.py](../src/ai/meta_facts.py)。219 项测试通过；修正抽样测试现在同时验证重复课程与纠错课程选择相同事实、原任务不变，以及重复课程答案不变。训练审计可独立重建重复反馈任务，核查问题文字隔离、初始化和优化器步数。推理前清空反馈/观察存储，评估没有正文读取，共享权重保持不变。

本轮所有普通、科学和八事实版本任务均独立重载初始化、重新进行完整适应，生成记录完全一致。比较脚本核查两种课程的基础任务、版本位置、配置、更新数、检查点哈希与固定评测任务相同；没有重放全部外层训练梯度。

训练位于 `runs/recurrent-meta-repeat-seed42/`。报告前缀 `results/recurrent-meta-repeat-` 包含 development、science、versions 及对应 reload；审计为 [recurrent-meta-repeat-audit.json](../results/recurrent-meta-repeat-audit.json)，课程比较为 [correction-matched-updates-comparison.json](../results/correction-matched-updates-comparison.json)。没有另跑新的保留样本或第二种子。

```bash
uv run --no-sync python -m ai.meta_facts train \
  --facts 8 --inner-steps 5 --steps 400 --zero-output-init --repeat-feedback \
  --output runs/my-repeat-meta --device cuda
uv run --no-sync python -m ai.meta_facts evaluate \
  --run runs/my-repeat-meta --evaluation-facts 8 --episodes 16 --seed 19403 \
  --evaluation-correction --output results/my-repeat-versions.json --device cuda
uv run --no-sync python scripts/compare_correction_curriculum.py \
  --baseline repeat --output results/my-matched-comparison.json
uv run --no-sync python -m unittest discover -s tests
```

输出使用新路径；第三条命令审计本次固定报告。FineWeb/FineWeb-Edu 仍提供语言核心预训练基础，本轮只训练推理期适配的初始化，数据路径见 [FineWeb 训练说明](fineweb-training.md)。
