# 答案启动诊断与首词权重实验

## 为什么做这轮

上一轮旧 QA 回放保住了格式，却没有正常常识证据。本轮先区分首词预测、正确答案前缀条件下的续词、EOS，诊断代码为 `ai.qa_diagnostics`。冻结权重，无优化器，不把提供金答案的结果当作自由回答成绩。使用各准备文件前 2,048 题；旧 QA 开发仅 977、验证仅 1,221，全部使用。只评分首个参考答案，不把别名自由回答 EM 与 token 完全一致混为一谈。GPU batch 16，rank 按严格更高分数计数，并记录并列。

实际诊断文件在 `results/qa-diagnostics/`。下表为 NQ，百分比；续词和 EOS 条件均包含正确答案前缀。

| 核心/划分 | 首词准确率 | 续词准确率 | EOS 准确率 | 金前缀全部词元正确 |
| --- | ---: | ---: | ---: | ---: |
| 旧 QA 初始化 / train | 0.20 | 19.29 | 82.96 | 0.05 |
| 上轮 NQ 无旧回放 / train | 21.04 | 56.12 | 93.12 | 8.40 |
| 上轮 NQ 无旧回放 / validation | 10.99 | 39.65 | 87.70 | 2.59 |
| NQ 旧回放候选 / train | 16.55 | 50.25 | 91.55 | 4.64 |
| NQ 旧回放候选 / development | 11.13 | 39.83 | 89.60 | 2.49 |
| NQ 旧回放候选 / validation | 8.98 | 36.95 | 87.06 | 1.46 |
| NQ 旧回放对照 / validation | 0.24 | 17.06 | 88.09 | 0.00 |

候选 NQ 验证 2,048 题中，1,864 题第一个错误就在首词，154 题在其后；首词 top-20 为 54.74%，并非可用自由回答准确率。旧 QA 候选 train 首词 97.07%、验证 4.10%，再次表明已见题记忆和泛化差距。NQ 训练题首词仅 16.55%，还存在学习不足/任务竞争，不能把全部失败归为解码误差积累，也没有据此证明容量或 LSTM 架构不可行。

## 训练前固定方案

本轮为探索性试验，假设来自已观察的上一轮诊断。两臂从同一个 `runs/nq-retention/checkpoint.pt` 初始化，SHA256 `e4aba5a6653c91b02e90f501a4269120326d2adfed1dba2718684b6ffb3faaf0`。候选仅主 NQ QA 的首个监督词元相对权重设为 4，对照为 1；加权和除以实际权重总和，避免机械扩大总损失尺度。其它答案词和 EOS 权重 1；旧 QA 回放与 FineWeb 都不加权。首词增权也降低续词在归一化损失中的比例，不能说两臂梯度等大。

两臂均有真实 NQ 标签梯度、旧 QA 权重 1/batch 4、FineWeb 权重 0.5/4×128，NQ batch 8，seed 43、AdamW lr 0.0001、4,000 步、grounded-rate 0、max-answer 64。使用最终检查点，不按开发或验证选择。主指标完整 NQ 官方验证自由回答，同时检验旧 QA、PIQA/HellaSwag、语言预测和在线适配。单种子有限预算，不能证明正常常识。

```bash
uv run --no-sync python -m ai.qa train \
  --data data/nq-open --init runs/nq-retention/checkpoint.pt \
  --qa-replay-data data/commonsense-qa --qa-replay-weight 1 --qa-replay-batch-size 4 \
  --replay-data data/fineweb-bpe --grounded-rate 0 --qa-weight 1 \
  --answer-start-weight 4 --steps 4000 --batch-size 8 \
  --replay-batch-size 4 --seq-length 128 --max-answer 64 \
  --lr 0.0001 --replay-weight 0.5 --seed 43 \
  --log-every 1000 --save-every 2000 --output runs/answer-start
```

对照改 `--answer-start-weight 1 --output runs/answer-start-control`。恢复严格校验新增权重，旧检查点默认权重 1。旧 QA/解释/FineWeb 目标继续使用原损失，开发答案 loss 也保持普通 CE，避免与历史失去可比性。

```bash
uv run --no-sync python scripts/evaluate_nq.py \
  --base runs/nq-retention/checkpoint.pt \
  --candidate runs/answer-start/checkpoint.pt \
  --control runs/answer-start-control/checkpoint.pt \
  --training-contrast answer_start --old-task-probes --output results/answer-start
```

正常常识、自主查询/精度、多输入验证与可靠推理期学习仍是完整目标，首词准确率不是替代目标。本轮新核心独立保存。

## 实际训练与自由回答

两臂均完成 4,000 步，候选约 221 秒、对照约 219 秒。普通开发答案 CE 从 3.08169 变为候选 3.04743、对照 3.07691；训练日志中的加权 loss 不能与普通 loss 直接比较。独立采样/配置审计通过：NQ 抽样 32,000 次、覆盖 26,268/78,493 题、答案加 EOS 目标 201,140；旧 QA 抽样 16,000 次、覆盖 7,313/8,763 题、目标 60,125；FineWeb 目标 2,048,000。两臂抽样及 Torch RNG 一致，均为 13,976,832 参数。没有声称相同梯度量或确定实际计算/IO 等大。

候选 SHA256 `a86afd025b0f0f40369fdc0d248177e0514b746776c122c736893c833ee20d6e`；普通损失对照 `7996e482c65d24da1ac07c1a2990f44cca83285f01f19b944febf2d12e48b5a0`。初始化为上轮旧回放候选，本轮 base 报告重新生成；以下百分比为自由回答 EM/F1。

| 数据/问题 | 初始化 | 首词权重 4 | 普通损失 |
| --- | ---: | ---: | ---: |
| NQ 官方验证 3,610 / 原问题 | 2.35 / 5.07 | 3.88 / 6.74 | 3.66 / 6.49 |
| NQ / 空问题 | 0.00 / 0.00 | 0.00 / 0.07 | 0.03 / 0.05 |
| NQ / 错配问题 | 0.03 / 0.18 | 0.03 / 0.33 | 0.03 / 0.27 |
| NQ train 128 | 7.81 / 11.88 | 9.38 / 13.43 | 10.16 / 15.08 |
| NQ development 256 | 2.34 / 5.53 | 4.69 / 8.64 | 3.52 / 7.38 |
| 旧 CommonsenseQA 官方验证 1,221 | 2.54 / 3.76 | 2.70 / 4.25 | 3.19 / 4.53 |
| 旧 QA train 128 | 92.19 / 93.88 | 100.00 / 100.00 | 100.00 / 100.00 |
| 旧 QA 概念隔离 development 256 | 0.00 / 0.59 | 1.17 / 2.07 | 1.56 / 2.11 |

NQ 候选正确 140 题、对照 132 题；配对胜/负 40/32，p=0.410。候选相对初始化配对 96/41，p=2.95e-6，但普通损失也有提升，不能把继续训练收益全部归因于首词增权。原问题显著优于空/错配只是问题依赖的知识收益，绝对水平仍不足。NQ EOS 为候选 99.50%、对照 99.47%，旧 QA 均 100%，没有再次失去答案结束格式。

旧 QA 候选正确 33 题、对照 39 题；配对 2/8，p=0.109。候选相对初始化 12/10，p=0.832，原先正确的 10 题被答错，不能声称完全保留。旧 QA 五选一验证候选 21.54%、对照 22.28%，接近随机水平，没有正常常识证据。训练样本 100% 和概念隔离低成绩继续表明泛化失败。

## 诊断变化与迁移

在相同前 2,048 题上，NQ train 首词准确率变为候选 28.32%、对照 22.31%；validation 为 11.67%/11.38%，development 同为 12.26%。增权确实更强化训练题首词，但没有可靠自由回答优势。验证金前缀续词为 40.15%/40.57%，EOS 为 89.21%/88.67%，全部金前缀词元正确为 2.59%/2.54%。这也不能证明解码优化就会带来正常常识。

| 指标 | 初始化 | 首词权重 4 | 普通损失 |
| --- | ---: | ---: | ---: |
| PIQA token 准确率 % | 52.54 | 54.00 | 54.00 |
| PIQA 空问题 % | 53.03 | 52.73 | 52.73 |
| HellaSwag token 准确率 % | 27.34 | 28.42 | 28.42 |
| TinyStories 固定窗口 loss | 2.78109 | 2.78415 | 2.76723 |
| FineWeb 固定窗口 loss | 4.25268 | 4.20784 | 4.20271 |

两臂常识迁移准确率相同，不能将变化归于首词目标；语言预测略有变化，故事仍未恢复此前旧 QA 初始化的 2.41696 loss。完整目标未达成，本轮不替换规范核心。

## 诊断复现命令与限制

```bash
uv run --no-sync python -m ai.qa_diagnostics runs/nq-retention/checkpoint.pt \
  --data data/nq-open --examples 2048 --output results/my-diagnostics/base.json
uv run --no-sync python scripts/audit_qa_diagnostics.py \
  --reports results/my-diagnostics --output results/my-diagnostics/audit.json
```

此前七份诊断按原 batch 全量重载共 37,314 条完全一致；336 条分散逐题抽查的预测均一致，但 29 条首词 rank 不同，单词元 NLL 最大差 0.005395。第一次将不同批次 NLL 按 1e-4 容差比较失败，此后用原批次全量精确复现，并另报逐题数值/rank 差异，没有放宽原批次精确要求。完整差异与原/新数值保存在 `results/qa-diagnostics/reload-audit.json`，不能声称跨批次位级等价。本轮首词目标比较采用一致批次。

正常常识、自主可信反馈、多输入端验证以及有效的自主观察/学习驱逐仍需各自的证据；本阶段既没有完成完整目标，也没有证明架构不可行。当前证据更支持扩大有效知识覆盖与改进泛化，而非把首词权重作为已验证的突破。
