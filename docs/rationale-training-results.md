# 问题到解释的辅助监督

## 训练前固定方案

上一轮无选项短答案监督在 train 128 题 EM 达 78.13%，官方验证仅 2.05%，概念隔离开发样本仅 0.78%。本轮检验更长的自然语言解释是否比重复答案监督更利于概念泛化，不将学习解释格式视为常识达标。

使用 Salesforce/CoS-E v1.11 的 **train** 人工解释，revision `f01396594b768e0026841176bf770afe58b82fba`，Parquet SHA256 `a03cc8f4ae917b0939c5ad35805f407e21cd68e8c046fe90db64001b1d73f16c`。只下载 train 和 README，不下载其 validation。数据卡许可 unknown，原 CommonsenseQA 的 MIT 声明不能自动覆盖解释数据。解释是有噪声的事后标注，抽查包含含糊、重复答案和错误事实，不作为已核验因果知识。

按原题 ID、完整问题、正确答案和全部选项逐条匹配已有 CommonsenseQA **train**。仅 8,763 个训练问题添加 `rationale` 字段，内部 development 977 题和官方 validation 1,221 题逐字节复制原文件，不带解释。训练解释 BPE 长度中位数 9、90% 为 18、99% 为 31，最大 86；上限 128，超限报错，不静默截断。

辅助任务输入 `Question: <问题>\nExplanation:`，目标为人工解释加 EOS。输入不含正确答案或选项，答案生成仍用原 `Answer:` 提示，不接入外部解释。损失：

```text
answer_CE + rationale_weight * explanation_CE + 0.5 * FineWeb_replay_CE
```

候选解释权重 0.5，对照 0；两臂均执行解释前向和反向计算路径，数据、参数、答案监督和回放一致，仅辅助梯度不同。不声称有效学习信号或梯度量相等。

固定从 `runs/feed-forward-candidate43/checkpoint.pt` 开始（SHA256 `2dedfc69b2e408b3c2888a54826b6b233530dba7514004c7dc4e0778b6a16507`），13,976,832 参数，seed 42，4,000 步，QA batch 8，FineWeb replay 4×128，AdamW lr 0.0002，闭卷 `grounded-rate=0`，不按验证选择检查点。

主要指标完整官方验证自由答案 EM，候选减匹配对照；附 token F1、EOS、五选一似然、空/错配问题，以及 train 128/development 256 的记忆差距。PIQA/HellaSwag 各固定 1,024 验证题、十条固定自由生成、FineWeb/TinyStories 128-token 验证窗口用于迁移和遗忘诊断。全部属于已有验证结果启发后的探索性实验，仅一个优化种子，不是全语料去污染的盲测。

## 运行

```bash
uv run --no-sync python -m ai.prepare_rationales --download --output data/commonsense-rationales
uv run --no-sync python -m ai.qa train \
  --data data/commonsense-rationales --init runs/feed-forward-candidate43/checkpoint.pt \
  --replay-data data/fineweb-bpe --grounded-rate 0 --qa-weight 1 \
  --rationale-task --rationale-weight 0.5 --max-rationale 128 \
  --steps 4000 --batch-size 8 --replay-batch-size 4 --seq-length 128 \
  --lr 0.0002 --replay-weight 0.5 --seed 42 --output runs/rationale-answer
```

对照改为 `--rationale-weight 0 --output runs/rationale-answer-control`。已存在目录时必须用新路径，并同步修改后续命令。

评测使用相同的原 CommonsenseQA 文件，因而不读取解释字段。复现验证入口：

```bash
uv run --no-sync python -m ai.qa evaluate runs/rationale-answer/checkpoint.pt \
  --data data/commonsense-qa --examples 1221 --multiple-choice \
  --output results/my-rationale/candidate-original.json
uv run --no-sync python -m ai.qa_training_audit \
  --candidate runs/rationale-answer/checkpoint.pt \
  --control runs/rationale-answer-control/checkpoint.pt --contrast rationale \
  --output results/my-rationale/training-audit.json
uv run --no-sync python -m ai.story_evaluation runs/rationale-answer/checkpoint.pt \
  --label candidate --output results/my-rationale/transfer
```

对照使用对应检查点，空/错配问题追加 `--question-mode blank/shuffled`；训练/开发样本追加 `--split train/development --examples 128/256`。`ai.qa compare` 比较原问题自由答案，`ai.qa_report_audit` 独立恢复 QA 抽样，`ai.story_audit` 恢复固定生成与语言损失，`ai.story_comparison` 给出迁移配对统计。上述工具均有 `--help`，审计要求相关报告已准备齐全。

## 已完成训练

两臂各完成 4,000 步，耗时约 206 秒。初始开发答案 loss 6.27549，候选 3.40931，对照 3.43376；微小 loss 差不能代替回答能力。答案抽样 32,000 次、覆盖 8,538/8,763 题、120,551 个答案加 EOS 目标；解释加 EOS 抽样 377,306 个目标（对照无其梯度），FineWeb 回放 2,048,000 个目标。核心参数、配置、QA/replay/Torch RNG 匹配，采样器轨迹已独立重算。

| 检查点 | SHA256 |
| --- | --- |
| `runs/rationale-answer/checkpoint.pt` | `d034f414fd04d6394a2bff4fadb898045d77910a675454fda66bf0fc8fc6fde3` |
| `runs/rationale-answer-control/checkpoint.pt` | `c4e9e87d00996aa7b881bbcb6f2f18bc7c534b27b807ff4de05e280f0136941b` |

零解释权重对照的所有核心参数与上一轮 `runs/commonsense-answer/checkpoint.pt` 逐元素完全相同，QA/replay RNG 也相同。额外解释计算没有改变对照训练结果，但增加计算成本；文件哈希不同来自任务配置与日志等检查点元数据，不是核心权重变化。证据见 `zero-weight-equivalence.json`。

## 结果：没有可靠泛化收益

以下均为百分比。原问题列为无选项自由回答，五选一是另算的答案似然诊断。

| 样本/问题 | 候选 EM | 对照 EM | 候选 F1 | 对照 F1 | 候选五选一 | 对照五选一 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方验证 1,221 / 原问题 | 2.21 | 2.05 | 3.74 | 3.22 | 23.75 | 24.32 |
| 官方验证 1,221 / 空问题 | 0.00 | 0.00 | 0.00 | 0.00 | 20.15 | 20.07 |
| 官方验证 1,221 / 错配问题 | 0.08 | 0.00 | 0.31 | 0.13 | 18.92 | 18.84 |
| train 128 / 原问题 | 76.56 | 78.13 | 77.47 | 79.69 | 90.63 | 92.97 |
| 概念隔离 development 256 / 原问题 | 0.78 | 0.78 | 2.53 | 1.84 | 28.13 | 32.03 |

官方验证候选正确 27/1,221、对照 25/1,221，候选修正 19 题、损伤 17 题，配对精确 p=0.868，没有可靠收益。五选一胜/负 86/93，差 −0.57 个百分点，p=0.654。EOS 停止率两组均为原/错配问题 99.92%、空问题及训练/开发样本 100%；停止输出已经学会，知识与概念泛化仍不足。保留 EM/F1 不计同义表达的限制。

迁移 PIQA/HellaSwag 每项固定 1,024 题，使用 token 长度归一化似然：

| 指标 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA 原问题 | 54.00 | 53.42 | 53.42 |
| PIQA 空问题 | 51.76 | 53.42 | 52.73 |
| PIQA 错配问题 | 52.83 | 53.52 | 51.76 |
| HellaSwag 原上下文 | 26.37 | 27.44 | 26.76 |
| HellaSwag 空上下文 | 25.68 | 25.29 | 24.32 |
| TinyStories 固定窗口 loss | 1.98747 | 2.43360 | 2.41696 |
| FineWeb 固定窗口 loss | 4.15648 | 4.21871 | 4.19636 |

候选/对照 PIQA 配对胜/负 62/62，p=1；HellaSwag 52/45，p=0.543。没有可靠常识迁移，语言预测反而略受损。候选口渴回答 `water`，暖冰回答 `burn`，水下呼吸回答 `no longer need equipment`，过马路回答 `being heard`，法国首都回答 `library of party`，人类所在星球回答 `humans`。固定十条探针完整输出在 `transfer/story-candidate-generation.json`，不是新的能力基准。

新候选 FineWeb 推理期适配另测 20 episode×6 段×128 token，先评分再更新并逐会话重置，loss 4.07944→4.05912，共享核心不变。这验证现有适配接口兼容，不证明事实学习、语义纠错泛化或自主可信反馈。

## 审计与下一步

152 项 unittest 通过，包括解释目标的答案输入隔离、EOS/超限、错误源匹配拒绝、含辅助目标的严格恢复、零辅助梯度与标签无关，以及保留同一答案监督的匹配对照审计。`qa.py` 默认不启用辅助任务；恢复时校验开关、权重、上限和数据哈希。

所有本轮报告位于 `results/rationale-answer/`：

- `preparation-audit.json`：逐条人工解释匹配，非解释字段与原训练完全一致，开发/验证逐字节一致且不含解释；核验固定源和准备数据哈希。只核验完整性，不核验解释事实质量。
- `training-audit.json`：配置、架构、梯度对照及采样器独立重算；目标计数来自重算，不是逐步 IO 记录。
- `score-audit.json`：检查 15 份 QA 报告的所有身份/汇总，并每份独立重载分散 16 题，共 240 条自由答案及 1,200 个选项分数完全一致；不是全量数值重跑。
- `transfer/generation-loss-audit.json`：三个核心 30 条固定生成及 6 项语言 loss 独立重载一致；不等同全部迁移常识评分数值审计。
- `comparison.json`、`choice-comparison.json`、`transfer/comparison.json`：配对差异和报告哈希；单种子、多探索性比较，未作多重检验校正。

初始化评测复用上一轮报告，先核验核心与数据哈希，来源及报告哈希保存为 `baseline-reused.json`，后续生成/损失审计再次独立重载。规范核心仍为 `runs/edu-qa/checkpoint.pt`，没有因本轮替换。

本轮给出了辅助解释监督的实际负结果：这种有噪声的短解释并未解决概念泛化，不能据此证明 LSTM 架构不可行，也不能宣布正常常识达标。下一步应改变知识覆盖和训练目标，优先选择可核验的事实/关系语料及真正隔离的组合泛化评测，避免继续重复同一小问答集。完整目标仍包括可靠常识、推理期学习、多输入端和自主观察，当前未达成。
