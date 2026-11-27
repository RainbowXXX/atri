# 原生续写多任务训练：第二种子与历史留出题

## 设置

本轮复现此前单种子原生续写多任务实验。两个实验臂都从 `runs/answer-start/checkpoint.pt` 初始化，使用 seed 43、相同 8,000 步、五项监督任务和 FineWeb 回放；候选对 PIQA/HellaSwag 选择目标反传，对照保留同一批任务采样及 FineWeb 窗口，但选择任务的损失不反传。两臂参数量均为 13,976,832。训练输出在 `runs/multitask-native-candidate43/` 和 `runs/multitask-native-control43/`，完整评测在 `results/multitask-native43/`。

FineWeb 输入是仓库中固定 FineWeb 数据的 BPE 缓存，来源为 `HuggingFaceFW/fineweb` 的 `sample-10BT` revision `9bb295ddab0e05d785b879661af7260fed5140fc` 首个 Parquet 分片。缓存包含 18,117 篇训练文档和 1,883 篇验证文档，约 56.8 MB 原文；本次每个实验臂实际回放 32,000 个窗口、共 4,096,000 个目标词元。它是有界样本，不是全量 FineWeb，也不能证明与基准语料语义去污染。来源、许可和准备方式见 [FineWeb 训练说明](fineweb-training.md)。

PIQA 留出集有 787 道此前未在本地评测报告中出现的问题；HellaSwag 留出集有 1,024 个此前未评测来源组。题目筛选使用历史题号/来源，不依赖标签或模型分数。两个样本仍来自熟悉的公开基准，而且本地历史排除不能证明全网或 FineWeb 无污染，不应称为外部密封测试。全部五个模型（基线、seed 42/43 候选与对照）均以原上下文、空上下文和错配上下文运行留出评测。

## 复现与留出结果

主要的探索性指标是选项 token 归一化准确率；同时报告不归一化的原始准确率，因为指标选择会影响结论。

| PIQA 留出集（787） | 基线 | seed 42 候选 / 对照 | seed 43 候选 / 对照 |
| --- | ---: | ---: | ---: |
| 原上下文，token 归一化 | 51.72% | 58.45% / 51.33% | 58.32% / 51.84% |
| 原上下文，原始分数 | 55.53% | 58.96% / 56.04% | 58.58% / 56.29% |
| 空上下文，token 归一化 | — | 55.65% / 51.59% | 55.02% / 52.86% |
| 错配上下文，token 归一化 | — | 57.31% / 52.86% | 58.07% / 52.48% |

候选相对对照在 token 归一化指标上两个种子都提高：seed 42 为 +7.12 个百分点（配对精确检验 p=0.000099），seed 43 为 +6.48 个百分点（p=0.000201）。但是，相似增幅也出现在空上下文和错配上下文；seed 43 的错配上下文成绩甚至略高于原上下文。原始分数下 seed 42/43 的原上下文候选/对照差异分别为 +2.92/+2.29 个百分点，配对 p=0.052/0.133。多个上下文模式、多个归一化指标和多个任务均被比较，以上 p 值未经多重检验校正。结果支持“训练选择目标改变了 PIQA 选项排序”的局部信号，不能证明模型学会了使用正确语境，也不是稳健常识能力证据。

| HellaSwag 留出集（1,024 个来源组） | 基线 | seed 42 候选 / 对照 | seed 43 候选 / 对照 |
| --- | ---: | ---: | ---: |
| 原上下文，原始分数 | 23.83% | 24.22% / 24.80% | 23.83% / 24.80% |
| 原上下文，token 归一化 | 25.78% | 28.61% / 25.39% | 28.42% / 25.59% |

原始 HellaSwag 准确率没有提升。token 归一化结果在两个种子方向相同，但配对 p 值为 0.060 和 0.109，尚无明确证据，而且这一指标也不能单独代表可靠的常识推理。

其它 seed 43 指标同样没有形成全面收益：NQ 官方验证 EM 候选/对照为 5.10%/5.18%（配对 p=0.804）；CommonsenseQA 为 2.38%/2.70%（p=0.503）；SciQ 闭卷 EM 两组均为 1.10%，有证据 EM 候选 19.84%、对照 21.98%（配对 p=0.056）。候选/对照 FineWeb 固定窗口 loss 为 4.2071/4.1542（基线 4.2078），TinyStories loss 为 2.9043/2.8086（基线 2.7841）；不同语料的保留表现不一致，显示任务监督和语言保持之间仍有取舍。

## 审计、复跑与边界

`results/multitask-native43/training-audit.json` 通过独立采样重建：两个训练臂输入哈希、任务采样轨迹、FineWeb 轨迹、CPU/CUDA RNG 和参数形状匹配；FineWeb 为 4,096,000 目标词元。QA 报告评分审计和 seed 43 的 30 个多任务报告通过。新 PIQA/HellaSwag 留出集分别对 15 份报告通过来源、标签、预测和文件哈希审计，并对分散抽样的条件分数独立重算。所有验证标签只用于评估，没有进行参数更新。此前的 `/tmp/native43-final-tests.log` 与本次重跑的 170 项 unittest 均通过。

```bash
uv run --no-sync python -m ai.multitask_audit \
  --candidate runs/multitask-native-candidate43/checkpoint.pt \
  --control runs/multitask-native-control43/checkpoint.pt \
  --output results/multitask-native43/training-audit-rerun.json
uv run --no-sync python scripts/evaluate_multitask.py \
  --candidate runs/multitask-native-candidate43/checkpoint.pt \
  --control runs/multitask-native-control43/checkpoint.pt \
  --output results/multitask-native43
uv run --no-sync python scripts/evaluate_native_holdout.py \
  --candidate runs/multitask-native-candidate43/checkpoint.pt \
  --control runs/multitask-native-control43/checkpoint.pt \
  --output results/native-holdout
uv run --no-sync python -m unittest discover -s tests
```

seed 43 检查点 SHA256：候选 `64727e19b97d6c52c32cf592df5484082c2c0d08789333f18028f4be65b24619`，对照 `97b3d38383d8a3f5128304200aa35c3f344fbd6a8ffbb3cb7d5feec54848a18f`。本轮不替换规范核心，也不调整下一轮模型。完整目标——正常常识、可靠的推理期学习、不同输入模态和自主观察——仍未实现。

第一种子原实验见 [原生续写多任务实验](native-multitask-results.md)。
