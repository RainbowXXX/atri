# PAWS 扩大覆盖：同域提高，科学问题迁移停滞

2026-10-18：将 [PAWS 匹配训练](paws-pair-results.md) 从两臂各 800 步扩大至各 4,000 步。PAWS 保留样本准确率提高，但会话改写仍为 7/32，错误适配仍会覆盖 `gravity`。新候选不接入默认来源管线；正常常识与可靠推理期学习仍未完成。

## 训练与覆盖

沿用相同初始化、冻结核心 embedding、QQP/PAWS 数据、seed 42、batch 每任务 32、lr 0.0003、开发选择规则。两臂从原始比较器重新开始训练到 4,000 步，不从两臂各自旧检查点继续，保证采样前缀相同。前 800 步两臂全部已记录开发指标与旧运行完全一致，前缀核对另存报告；这不等于验证全部中间参数。

候选目标仍为 QQP loss + PAWS loss，对照为 QQP loss + 0 × PAWS loss，结构及初始参数相同。两臂均计算两个任务前向，但对照辅助梯度为零，不声称同有效梯度工作量。

| 覆盖项 | 800 步运行 | 4,000 步完整运行 |
| --- | ---: | ---: |
| 每任务抽样对次 | 25,600 | 128,000 |
| QQP 不同训练对 / 40,000 | 17,953 | 36,857 |
| PAWS 不同训练对 / 49,289 | 19,829 | 45,411 |

仍只按两个 2K 开发集的 F1 平均值选模型，各任务阈值在自己的开发集校准。候选选中 3,900 步，对照选中 1,700 步。**最终候选实际见过** 45,144 个 PAWS 对（91.59%）及 36,676 个 QQP 对；最终对照见过 32,646 个 PAWS 对和 27,749 个 QQP 对，其中 PAWS 不产生梯度。不能将完整运行覆盖量直接记为所选检查点覆盖量。审计已增加逐检查点覆盖记录。

## 新增保留样本与重复测试

`scripts/evaluate_paws_pairs.py --reserved-development` 从此前准备的 PAWS 全部可用 validation 中，排除与训练、2K 模型选择样本、已用 QQP 训练/开发共享任一句子文字的对，再去除无序重复对，保留 2,246 对（正例 1,043）。这些对未用于比较器训练、模型或阈值选择，也未在此前报告中评分；本轮仅在模型固定后评分。它们来自同一 PAWS 语料，可能共享主题或文章，文字隔离不是语义去污染。

| 模型 | 新保留样本 accuracy | 新保留样本 F1 | 重复 PAWS test accuracy | 重复 test F1 |
| --- | ---: | ---: | ---: | ---: |
| 前轮 800 步候选 | 63.45% | 0.6804 | 63.45% | 0.6607 |
| 4K 预算对照（选 1,700 步） | 47.51% | 0.6335 | 45.15% | 0.6123 |
| 4K 预算候选（选 3,900 步） | 72.04% | 0.7250 | 73.41% | 0.7250 |

新保留样本全判负准确率 53.56%；候选相较旧候选逐对修复 358、回退 165，相较新对照修复 760、回退 209。重复官方 test 子集仍为同样 7,972 对，相较旧候选修复 1,325、回退 531。该 test 在上一轮已查看，本轮结果是重复探索，不作为新的独立最终测试。模型与阈值未据此选择。两种评测均支持增加 PAWS 覆盖的同域收益，不证明科学领域等价或常识能力。

## 科学问题迁移与旧答案损伤

继续使用历史两个 SciQ development 会话及相同正例/困难负例/随机负例校准范围阈值。候选阈值为 logit 0.5544，开发效用 0.875；对照阈值 2.4316，效用 0.8333。随后固定阈值，复用此前 32 个改写及四个会话中的 32 次相邻非等价请求：

| 范围模型 | 改写答对 / 32 | 唯一预期匹配 / 32 | 非等价误激活 / 32 |
| --- | ---: | ---: | ---: |
| 旧 800 步候选 | 7 | 8 | 2 |
| 新预算对照 | 3 | 2 | 0 |
| 新预算候选 | 7 | 9 | 2 |
| 历史余弦门控 | 12 | 14 | 3 |

九个唯一匹配均指向预期原问题，但生成并非全部正确。候选仍误将“中间较厚的透镜”匹配“边缘较厚”，并将“什么力把物体拉向地球”匹配电池问题，后者把正确的 `gravity` 改为 `motion`。没有获得旧知识保护与真实改写召回同时改善的证据。

相同历史 5K QQP 上候选 F1 0.6839、对照 0.6808、余弦基线 0.6743；候选相较对照差异很小，不能把二者对旧基线的改善全归因于 PAWS。QQP 及 SciQ 诊断都已重复查看，不是新独立测试。SciQ 改写由代理编写，目标按已有显式反馈和合成修正后的来源版本评分，不代表无反馈科学常识。

## 验证与产物

208 项测试通过。独立训练审计复算 4,000 步采样哈希、各检查点覆盖与开发选择，核对来源/初始化哈希、同参数量和冻结 embedding；没有重放全部优化器。新进程重载 PAWS 保留/重复 test 的三个模型分数、两臂各 5K QQP 及 64 次生成诊断，结果一致。生成保持零来源正文读取，先清空答案回放/审计存储；原问题生成及共享/适配器参数不变。模型核心没有训练，不能据此推断 FineWeb 语言常识提升。

检查点位于 `runs/paws-pair-coverage-seed42/{candidate,control}/checkpoint.pt`。报告包括：

- `results/paws-coverage-training-audit.json` 与 `paws-coverage-prefix-audit.json`。
- `results/paws-coverage-reserved.json`、`paws-coverage-test.json` 及各自 `-audit.json`。
- `results/paws-coverage-{candidate,control}-calibration.json`、`-transfer.json` 及 `-transfer-audit.json`。

复现时使用新的输出路径：

```bash
uv run --no-sync python -m ai.paws_pair train \
  --steps 4000 --output runs/my-paws-coverage --device cuda
uv run --no-sync python scripts/audit_paws_training.py \
  --runs runs/my-paws-coverage --output results/my-paws-coverage-training-audit.json
uv run --no-sync python scripts/evaluate_paws_pairs.py \
  --runs runs/my-paws-coverage \
  --baseline runs/paws-pair-matched-seed42/candidate/checkpoint.pt \
  --reserved-development --output results/my-paws-reserved.json --device cuda
uv run --no-sync python scripts/calibrate_pair_scope.py \
  --checkpoint runs/my-paws-coverage/candidate/checkpoint.pt \
  --output results/my-paws-coverage-calibration.json --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-paws-coverage/candidate/checkpoint.pt \
  --scope-calibration results/my-paws-coverage-calibration.json \
  --output results/my-paws-coverage-transfer.json --device cuda
```

评测脚本的 `--audit-report` 可重载原报告；保留评测审计必须同时传 `--reserved-development`。为了兼容既有报告，该模式沿用 `test` 字段存分数，但显式记录 `evaluation_split=unused_validation_question_disjoint_from_training_and_selection`，不将其描述为官方 test。

这次扩大覆盖验证了同域训练仍可提高，但科学问句的适用范围是另一个尚未解决的迁移问题。后续不能只用更高 PAWS 分数替代对关系辨别、旧答案损伤和真实推理期学习的检验。
