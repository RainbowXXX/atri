# 比较器独立词嵌入的冻结对照

2026-10-18：新增 `ai.paws_pair train --train-embedding`，检验冻结词嵌入是否限制范围等价学习。两臂各训练 800 步，可训练嵌入候选和冻结对照在改写诊断上均为 12/32，继续有错误来源匹配及旧答案损伤。此次设置没有支持“解除冻结就能解决迁移”的结论，也不证明冻结嵌入在所有规模或训练设置下无影响。默认来源管线不变，完整目标继续未完成。

## 设置与实际更新

两臂均从 [4K 预算候选](paws-coverage-results.md) 的同一检查点初始化，使用完全相同的 QQP/PAWS 正负样本及顺序，两任务损失权重均为 1；没有难负例采样。seed 42、lr 0.0001、batch 每任务 32、800 步。候选仅解除**比较器自己复制的 embedding** 的冻结，对照仍冻结。生成核心和原证据检索器不是训练模块，比较器的 embedding 不与它们共享参数存储。

| 设置 | 总参数 | 可训练参数 | 开发选择的续训步数 |
| --- | ---: | ---: | ---: |
| 冻结对照 | 1,891,745 | 318,881 | 500 |
| 独立 embedding 可训练候选 | 1,891,745 | 1,891,745 | 700 |

模型及阈值仍只按 QQP/PAWS 两个 2K 开发集选择，以各任务开发 F1 的平均值选检查点。两臂预算相同，但可训练参数数目和选中步数不同，不是同梯度工作量或严格同一步模型的因果对照。

独立审计确认对照 embedding 与初始化完全相同，候选所选 embedding 最大绝对变化为 0.0143738，更新的张量数分别为 26/27。完整运行每任务抽样 25,600 对次，共同覆盖 QQP 17,953 对、PAWS 19,829 对。所选对照实际覆盖 QQP 12,706、PAWS 13,600 对；所选候选为 16,345、17,909 对。审计区分了整个运行和所选检查点的覆盖。

## 固定评测

各模型使用 [隔离答案冲突后的](hard-negative-scope-results.md) 同一 SciQ development 工作负载校准范围阈值：对照 logit −2.3402，候选 −1.8642。然后在历史四个会话的 32 个改写和 32 次相邻非等价请求上固定生成：

| 模型 | 改写正确 / 32 | 唯一匹配 / 32 | 匹配预期问题 / 32 | 非等价误激活 / 32 |
| --- | ---: | ---: | ---: | ---: |
| 续训前共同初始化 | 7 | 9 | 9 | 2 |
| 冻结对照 | 12 | 15 | 14 | 4 |
| 可训练 embedding 候选 | 12 | 15 | 14 | 3 |

续训两臂相较初始化都有变化，不能全归因于 embedding 训练。候选避免了对照的一次“不同物种竞争”误激活，但仍误启用有/无脊椎、透镜厚薄和引力问题；`gravity` 仍被改成 `motion`。两臂都把“做功的能力是什么物理量”错配到向量问题并生成 `vector`。唯一匹配不保证来源身份正确，来源版本保护也因此不能依赖当前模型可靠泛化。

| 重复评测 | 冻结对照 | 可训练 embedding 候选 |
| --- | ---: | ---: |
| QQP 5K accuracy | 74.96% | 73.62% |
| QQP 5K F1 | 0.6832 | 0.6845 |
| PAWS 2,246 对 accuracy | 73.15% | 73.64% |
| PAWS 2,246 对 F1 | 0.7309 | 0.7336 |

差距较小，只有一个优化种子，且所有这些诊断均已被历史实验查看；没有新增独立最终测试，不以这些数字宣称稳定收益。模型与阈值没有依据这些评测选择。SciQ 改写由代理编写，原问题接受过显式标签和合成修正反馈，当前目标按来源版本评分，不是正常常识基准。

## 实现与验证

`--train-embedding` 与 `--hard-negatives` 互斥，防止混合两个实验因素。训练协议记录两臂的损失、可训练参数与独立嵌入模式；保存/加载沿用问题比较器任务类型，推理加载后冻结全部参数。训练审计按模式分别验证对照 embedding 未变和候选 embedding 已变，默认训练仍保持此前行为。

209 项测试通过。新增真实梯度/优化测试核查候选 embedding 更新后，语言核心、初始化查询器和对照的 embedding 逐值不变。独立审计重新生成样本轨迹、开发选择和检查点覆盖，并校验源数据与初始化哈希；没有重放全部优化器。独立进程重载 PAWS 三个模型分数，以及两臂各 5K QQP 和 64 次生成诊断，结果一致。生成先清空答案回放/审计存储，禁止正文读取，并核查原问题输出及共享/适配器参数不变。

训练位于 `runs/pair-embedding-seed42/`，包含 `protocol.json`、`metrics.json` 和 `{candidate,control}/checkpoint.pt`。报告为：

- `results/pair-embedding-training-audit.json`。
- `results/pair-embedding-paws-reserved.json` 及 `-audit.json`。
- `results/pair-embedding-{candidate,control}-calibration.json`、`-transfer.json` 和 `-transfer-audit.json`。

复现使用新输出路径：

```bash
uv run --no-sync python -m ai.paws_pair train \
  --init runs/paws-pair-coverage-seed42/candidate/checkpoint.pt \
  --train-embedding --lr 0.0001 --steps 800 \
  --output runs/my-embedding --device cuda
uv run --no-sync python scripts/audit_paws_training.py \
  --runs runs/my-embedding \
  --init runs/paws-pair-coverage-seed42/candidate/checkpoint.pt \
  --output results/my-embedding-training-audit.json
uv run --no-sync python scripts/calibrate_pair_scope.py \
  --checkpoint runs/my-embedding/candidate/checkpoint.pt \
  --reference results/scope-label-audit-filtered.json \
  --output results/my-embedding-calibration.json --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-embedding/candidate/checkpoint.pt \
  --scope-calibration results/my-embedding-calibration.json \
  --output results/my-embedding-transfer.json --device cuda
```

PAWS 评测仍用 `evaluate_paws_pairs.py --reserved-development`，可加 `--audit-report` 独立重载。这个实验验证了输入侧参数可以独立训练而不改生成核心，但没有训练新的图像或音频输入端，也没有改善模型的闭卷常识。可靠领域等价监督、来源身份判断和自主观察收益仍需解决。
