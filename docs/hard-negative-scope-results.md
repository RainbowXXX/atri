# 范围标签审计与 QQP 难负例训练

2026-10-18：开发数据中发现两条存在答案冲突的来源启发式负例。隔离它们没有改变已选阈值或生成。另完成两臂各 800 步 QQP 难负例对照；候选改写 9/32、对照 8/32，均误激活三次并出现错误来源身份匹配，尚无稳定收益，不替换默认管线。

## 标签问题先于新训练

历史范围校准把不同来源的问题当作非等价请求。这不是可靠的语义标注。`scripts/audit_scope_labels.py` 仅检查 SciQ development 校准数据，发现两条“负例”与已学问题具有相同规范化答案：

| 负例问题 | 已学问题 | 相同答案 |
| --- | --- | --- |
| What are the high points in a transverse wave called? | What are the high points of a transverse wave called? | crests |
| What is the measure of change in velocity of a moving object? | What is the rate of change of velocity called? | acceleration |

新流程将**与任一已学问题答案相同的负例隔离为不确定样本**，不把相同答案自动视作等价标签；两个不同问题也可能有相同答案。校准从 128 条保留 126 条，其中困难负例由 32 减为 30。不同答案也不保证语义非等价，因此余下标签仍是启发式。

余弦模型、训练前比较器、800 步 PAWS 候选和 4K 预算候选的开发阈值全部保持原值。独立重载三个比较器的实际会话，192 次诊断输出完全复现，答对数仍为 1/7/7，误激活 0/2/2。标签审计纠正了评估依据，但没有修复模型。对应产物为 `results/scope-label-audit-filtered.json`、`scope-label-{initial,short,coverage}-calibration.json` 和 `scope-label-filter-inference-audit.json`。

## 新训练改变负例分布

`ai.paws_pair train --hard-negatives` 从 [4K 预算候选](paws-coverage-results.md) 的同一检查点初始化两臂。使用冻结的初始化比较器为 **QQP train 中 28,690 条已标注负例**打分，按分数降序及稳定索引选前四分之一，共 7,172 条困难负例。没有使用 SciQ、QQP development 或保留评测挖掘难例，也没有自动生成新负标签。

每步 QQP batch 32，其中 16 条正例、16 条负例；对照负例全均匀抽取，候选将其中 8 个位置替换为难池抽样。两臂正例及每步 PAWS batch 32 完全相同，均使用 QQP loss + PAWS loss。候选和对照不再拥有相同 QQP 负例，协议明确记录了这个差异。保留冻结核心 embedding，lr 0.0001、seed 42、800 步；挖掘额外增加了推理工作，不称同总计算预算。

每 100 步仍仅按 QQP/PAWS 两个开发 F1 的平均值选择检查点，两臂均选中续训第 600 步。完整运行每任务抽样 25,600 对次；候选 QQP 不同对为 18,085，对照 18,039，PAWS 为 19,855。所选 600 步候选 QQP 不同对为 14,732，对照 14,658，PAWS 为 15,857。不是新的独立随机初始化，也不是独立种子复现。

## 固定结果

两臂均按过滤后的同一 SciQ development 工作负载选择范围阈值，然后生成实际改写，不替换为原问题：

| 模型 | 改写答对 / 32 | 唯一匹配 / 32 | 匹配预期问题 / 32 | 非等价误激活 / 32 |
| --- | ---: | ---: | ---: | ---: |
| 续训前 4K 预算候选 | 7 | 9 | 9 | 2 |
| 均匀负例续训对照 | 8 | 11 | 10 | 3 |
| 难负例续训候选 | 9 | 12 | 11 | 3 |

候选仅比匹配对照多答对一题，不能确认稳定训练收益。两臂都将“做功的能力是什么物理量”错配到“有大小和方向的运动量”，生成 `vector`，说明唯一匹配也可能认错来源身份；若用于版本检查，可能继而跟踪错误来源。两臂都错误启用“有脊椎”“中间较厚的透镜”和“把物体拉向地球的力”，最后一条仍把正确的 `gravity` 改成 `motion`。

重复使用的 5K QQP 上候选 F1 为 0.6789、对照 0.6847，候选更低。重复 PAWS 2,246 对保留样本上候选/对照准确率 74.04%/73.37%，F1 0.7320/0.7352；相较续训前的 72.04% 有变化，但不能全归因于难例采样。所有这些评测都已在此前查看，本轮没有新增独立最终测试，也没有按诊断结果选择模型或阈值。SciQ 自编改写和合成修正会话仍不能替代正常常识评测。

## 审计、实现和复现

208 项测试通过。训练审计支持新采样模式，独立重算 800 步采样轨迹、开发选择、两臂覆盖和冻结 embedding；重新加载初始化模型并重算全部 28,690 个挖掘分数，最大差为 0。审计没有重放全部优化器更新。评测独立重载复现 PAWS 三个模型分数，以及两臂的 5K QQP、各 64 次生成诊断。生成前清空答案回放/审计存储、禁止正文读取，并核对共享及适配器参数不变、原问题生成不变。

实现为 `src/ai/paws_pair.py` 的可选 `--hard-negatives` 和 `--lr`；默认训练仍保留此前的 PAWS 零辅助梯度对照。新模式中两臂都使用 PAWS 梯度，协议和报告明确区分，不能将旧对照解释套用到新模式。检查点与挖掘记录位于 `runs/qqp-hard-negative-seed42/{candidate,control}/checkpoint.pt`、`mining.json`、`protocol.json`、`metrics.json`。

```bash
uv run --no-sync python scripts/audit_scope_labels.py \
  --output results/my-filtered-scope-reference.json
uv run --no-sync python -m ai.paws_pair train \
  --init runs/paws-pair-coverage-seed42/candidate/checkpoint.pt \
  --hard-negatives --lr 0.0001 --steps 800 \
  --output runs/my-hard-negatives --device cuda
uv run --no-sync python scripts/audit_paws_training.py \
  --runs runs/my-hard-negatives \
  --init runs/paws-pair-coverage-seed42/candidate/checkpoint.pt \
  --verify-mining-logits --device cuda --output results/my-hard-training-audit.json
uv run --no-sync python scripts/calibrate_pair_scope.py \
  --checkpoint runs/my-hard-negatives/candidate/checkpoint.pt \
  --reference results/my-filtered-scope-reference.json \
  --output results/my-hard-calibration.json --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-hard-negatives/candidate/checkpoint.pt \
  --scope-calibration results/my-hard-calibration.json \
  --output results/my-hard-transfer.json --device cuda
```

输出路径需不存在。已运行报告为 `results/qqp-hard-negative-training-audit.json`、`qqp-hard-negative-paws-reserved.json` 及其审计、`qqp-hard-negative-{candidate,control}-{calibration,transfer}.json` 和对应 `transfer-audit.json`。评测脚本仍支持 `--audit-report` 独立复核。

这次进展是发现并隔离校准标签问题，以及验证一次新的难例训练对照；未证明事实适用范围、正常常识或完整智能目标已达成。后续仍需要可靠的领域等价/非等价监督与独立评测，不能只依赖来源不同或相同答案来自动造标签。
