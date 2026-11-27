# 容量对照的匹配问答阶段

阶段已完成：[最终结果](capacity-qa-results.md) 包括完整问答/常识、语言遗忘、显式反馈与显存故障恢复。以下保留运行方案和历史阶段记录；其中“运行中”描述已由最终结果替代。

2026-10-18：从 [已完成的容量预训练](capacity-pretraining-results.md) 的两种固定最终核心启动问答阶段。预训练中大核心预测更好、常识仍弱；本阶段检验相同问答监督能否改善其知识调用。两臂训练及最终采样审计已完成，自动能力评分与保持检查运行中，不报告尚未完成的能力收益。

并行 [文本重叠扫描](fineweb-expansion-and-overlap.md) 在旧预训练语料中发现少量与评估文本的 13 词重叠。当前实验按原方案完成、保留分数，但不声称严格去污染；过滤的新文本用于后续独立实验，不改写当前训练。

## 已运行的方案

[固定方案](../results/capacity81-qa/plan.json) 在两个预训练最终基准结果出来前写入。两种核心均无注意力和 FFN，不改变循环架构；分别 630 万/7,138 万参数。共同使用 SciQ、`paired_epochs`、seed 81、8,000 步、batch 8、AdamW lr 0.0002。每臂 64,000 次主问答事件，有证据题每轮闭卷/带证据各出现一次；无证据题两个槽均为闭卷。

每步 FineWeb 回放 4×256、loss 权重 0.5，共每臂 8,192,000 个目标 token。全部训练数据哈希和初始权重哈希被执行记录绑定；初始化来自对应容量的固定预训练最终模型，不按基准成绩选择。输出保存在 `runs/capacity81-qa-small/` 和 `runs/capacity81-qa-large/`，运行记录为 `results/capacity81-qa/execution.json`，日志为同目录 `small-training.log`、`large-training.log`。

```bash
uv run --no-sync python scripts/run_capacity_qa.py \
  --plan results/capacity81-qa/plan.json
```

执行器已顺序完成两臂各 8,000 步，均退出码 0。小模型最终权重 SHA256 为 `74dbefd44d64518e0f26c09fd8315c97dedaa7efa68d83a368a34046ecb6c961`；大模型为 `c1f4bc61990a1b1020d3119bb366ec0940e4297b1775531de814ce574a19ec60`。训练耗时分别约 279.8/1,886.7 秒，训练期固定开发集答案 loss 为 2.30923/2.20767；这不是自由生成准确率。不要重跑覆盖历史输出，后续评估继续使用原有进程。

已实际通过小模型第 7,000 步的 [部分检查点审计](../results/capacity81-qa/small-partial-audit.json)：重建 56,000 次问答事件及 7,168,000 个 FineWeb 目标 token 的采样，核对 RNG、优化器计数及有限权重。该报告不代表大模型或完整对照通过。244 项单元测试通过；新增编排脚本完成语法检查及未完成训练的拒绝检查。

随后 [两臂阶段审计](../results/capacity81-qa/partial-pair-audit.json) 通过：小模型最终 8,000 步、大模型 1,000 步均核对来源、问答及 FineWeb 采样、RNG、优化器步数和有限权重。报告明确 `matched_final_training_complete=false`；两臂步数不同，此时不声称两条完整轨迹已经匹配。

现 [最终两臂审计](../results/capacity81-qa/training-audit.json) 已通过，`matched_final_training_complete=true`：两臂均完成 64,000 次主问答事件、8,192,000 个 FineWeb 目标 token，独立重建的问答和语言窗口轨迹一致，初始化/数据身份、架构、采样 RNG、优化器计数及有限权重核对通过。训练预算匹配不证明常识已达成。

## 自动衔接已启动

`finish_capacity_qa.py --wait-training` 已作为独立进程启动，日志为 `/tmp/capacity81-checks.log`。它已完成最终训练审计，正在继续预问答语言基线、两次完整问答/常识评分、显式反馈保持和保持重载，不启动新训练。任一步失败即停止，已有报告不覆盖。不要重复启动。

```bash
# 仅供新的同配置实验参考；本次已经运行。
uv run --no-sync python scripts/finish_capacity_qa.py --wait-training
```

训练结束后 `results/capacity81-qa/checks-execution.json` 记录各检查阶段、进程与退出状态。最终 `language-retention-comparison.json` 使用同设备、seed 77000、相同三语料窗口比较问答前后 loss；正差值表示预测变差。预问答基线独立加载两次并核对一致。自动排队并不表示这些检查已经通过；以实际报告和执行状态为准。

## 评分和采样核验入口

`audit_capacity_qa.py` 支持大小不同、部分步数不同的检查点。独立重建问答/模式成轮采样以及 FineWeb 窗口轨迹，核对哈希、架构继承、优化器步数、学习率、采样 RNG 和有限权重。相同步数时要求两臂轨迹一致；完整对照还要求两臂均达到固定 8,000 步。不比较不同架构初始化后 CPU RNG 是否相同，不重放全部优化器更新。

```bash
uv run --no-sync python scripts/audit_capacity_qa.py \
  --small runs/capacity81-qa-small/checkpoint.pt \
  --large runs/capacity81-qa-large/checkpoint.pt \
  --output results/capacity81-qa/training-audit.json
```

最终评分入口 `evaluate_capacity_qa.py` 要求两臂成功完成，且检查点哈希与训练执行记录一致，然后使用同一配置评估训练 128 题、开发 256 题、验证 1,000 题的闭卷/证据/错配证据回答，PIQA/HellaSwag 各 1,024 行、原题/空/错配问题与两种候选归一化，以及固定常识/事实问法探测。它独立再运行整份评估，只忽略报告输出路径，要求全部生成和分数一致。共用报告的 `base`/`long` 标签分别指小/大核心，`contrast=capacity` 明确记录含义。

```bash
uv run --no-sync python scripts/evaluate_capacity_qa.py \
  --output results/capacity81-qa/assessment
```

此前实际入口检查拒绝了未完成两臂。现最终训练审计已经通过，完整评分由原有自动流程继续执行；评分进程完成并通过重载前，不能将已接通入口称为模型能力验证。

## 语言保持与推理期训练

评分后生成的 `preservation-source.json` 可直接用于已有保持工具。三语料固定窗口 loss 要与相同 seed 的预训练核心重新评估对比，不能拿不同 seed 的预训练报告直接计算遗忘。推理期显式反馈使用同一批历史 16 条短答案、两个八事实会话、rank 32 循环适配器、lr 0.005、每事实 20 次更新、回放容量 8。保存/加载后清空反馈记录再生成，核验共享核心不变及反馈来源与标签。包装原问题仍不是语义改写；不同宽度的适配参数不同，不作等适配预算因果归因。

```bash
uv run --no-sync python scripts/evaluate_qa_preservation.py run \
  --report results/capacity81-qa/assessment/preservation-source.json \
  --output results/capacity81-qa/preservation.json --sessions runs/capacity81-qa-preservation
uv run --no-sync python scripts/evaluate_qa_preservation.py reload \
  --report results/capacity81-qa/preservation.json \
  --output results/capacity81-qa/preservation-reload.json
```

这些最终保持评估尚未执行。空间查询桥仍绑定历史冻结核心，不自动迁移；自然图像/音频、可靠新知识改写迁移和正常常识仍需证明。完整目标继续未完成。
