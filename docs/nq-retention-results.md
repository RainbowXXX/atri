# NQ 知识学习与旧问答回放

## 训练前固定方案

上一轮 NQ 候选正确 143/3,610，但 CommonsenseQA 自由回答损失，纯 FineWeb 对照还失去了短答案结束格式。本轮检验显式任务回放能否缓解旧问答遗忘，并使 NQ 梯度对照更有解释力。不将回放已见题记忆视为常识达标。

从相同 `runs/commonsense-answer/checkpoint.pt` 开始，SHA256 `cb92c6ebbcec24be011f306614909b30c3a9a1bfff7e41099bf99c7942b87b7e`。候选 NQ answer CE 权重 1，对照 0；两臂均执行 NQ 计算，并加入 **相同** CommonsenseQA train 回放权重 1 和 FineWeb 回放权重 0.5。没有给对照 NQ 答案梯度，旧 QA 使用真实 train 答案，不使用模型生成标签或验证答案。

固定 seed 42、12,000 步、NQ batch 8、旧 QA batch 4、FineWeb 4×128、AdamW lr 0.0002、max-answer 64、grounded-rate 0。旧 QA 用独立 seed+1 RNG，严格恢复且不改变 NQ/FineWeb 抽样轨迹；复现审计重算三种采样。检查两套数据的训练对双方 development/validation 问题隔离，交叉四项重合均为 0；启动和审计均拒绝重合数据。仍不证明预训练去污染或概念隔离。

NQ 训练 78,493，旧 QA 训练 8,763；都使用原准备文件，不重新划分。两臂最终步评测，不按验证挑检查点。主要指标完整 NQ 官方验证自由回答 EM，同时看空/错配问题；旧 QA 官方验证 1,221 题 EM、EOS 与候选相对初始化的保留。两套任务均报告 train 128/development 256；旧 QA 开发为概念隔离。PIQA/HellaSwag、FineWeb/TinyStories loss、十条固定生成与新候选在线适配作为迁移/遗忘及接口诊断，设置同上一轮。

本轮对照有旧问答格式监督，但不保证自然迁移到 NQ 题型。实际 EOS 必须报告，不把配置当成格式已被保留的证据。单优化种子，探索性多比较，没有智能达标预设。

## 运行

```bash
uv run --no-sync python -m ai.qa train \
  --data data/nq-open --init runs/commonsense-answer/checkpoint.pt \
  --qa-replay-data data/commonsense-qa --qa-replay-weight 1 --qa-replay-batch-size 4 \
  --replay-data data/fineweb-bpe --grounded-rate 0 --qa-weight 1 \
  --steps 12000 --batch-size 8 --replay-batch-size 4 --seq-length 128 \
  --max-answer 64 --lr 0.0002 --replay-weight 0.5 --seed 42 \
  --log-every 1000 --save-every 4000 --output runs/nq-retention
```

对照改 `--qa-weight 0 --output runs/nq-retention-control`。旧问答回放默认关闭；提供 replay-data 必须有正权重，超长答案仍报错。恢复校验路径、权重、batch、源文件哈希与独立 RNG，不能悄悄改变任务。

评测入口支持不同候选/对照和结果目录，复用初始化前检查核心、数据和评分版本哈希并保存来源。新增旧任务 train/development 探针：

```bash
uv run --no-sync python scripts/evaluate_nq.py \
  --labels base --skip-finalize --output results/nq-retention \
  --reuse-base-from results/nq-answer --old-task-probes
uv run --no-sync python scripts/evaluate_nq.py \
  --labels candidate control --output results/nq-retention \
  --candidate runs/nq-retention/checkpoint.pt \
  --control runs/nq-retention-control/checkpoint.pt --old-task-probes
```

已有结果目录复跑时应更换路径，避免覆写。批量 16 生成，保留上轮已发现 GPU 批次敏感贪心续写的限制；审计按记录批次全量重载，并另作逐题抽查。旧报告只作哈希验证后的初始化复用，候选/对照均实际新评。

## 实际训练与回答

两臂各完成 12,000 步，约 821 秒。NQ 开发答案 loss 从 5.44360 变为候选 3.08169、对照 6.25689。独立训练审计通过：两臂均为 13,976,832 参数，三种抽样 RNG 匹配并独立重算。NQ 抽样 96,000 次、覆盖 55,313/78,493 题，答案加 EOS 目标 606,049；旧 QA 抽样 48,000 次、覆盖 8,723/8,763 题，目标 180,919；FineWeb 目标 6,144,000。计数来自 sampler 重算，非逐步 IO 追踪。

候选检查点 SHA256 `e4aba5a6653c91b02e90f501a4269120326d2adfed1dba2718684b6ffb3faaf0`；对照 `7565b4a4ecc330a6a49989a923452a84c0612d548c3b76795adcb3875d8cfdb5`。

下表为无证据/无选项自由回答 EM/F1，单位百分比。评分为本项目 Unicode 多参考评分，并非宣称官方 NQ 指标完全等价。

| 数据/问题 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| NQ 官方验证 3,610 / 原问题 | 0.03 / 0.47 | 2.35 / 5.07 | 0.00 / 0.35 |
| NQ / 空问题 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| NQ / 错配问题 | 0.06 / 0.10 | 0.03 / 0.18 | 0.00 / 0.05 |
| NQ train 128 | 0.00 / 0.00 | 7.81 / 11.88 | 0.00 / 0.04 |
| NQ development 256 | 0.00 / 0.00 | 2.34 / 5.53 | 0.00 / 0.20 |
| CommonsenseQA 官方验证 1,221 | 2.05 / 3.22 | 2.54 / 3.76 | 2.05 / 3.37 |
| CommonsenseQA train 128 | 78.13 / 79.69 | 92.19 / 93.88 | 93.75 / 94.99 |
| CommonsenseQA 概念隔离 development 256 | 0.78 / 1.84 | 0.00 / 0.59 | 1.56 / 2.37 |

候选 NQ 正确 85/3,610，对照 0，配对胜/负 85/0，p=5.17e-26。对照 NQ EOS 为 99.72%，候选 99.17%；两组旧 QA EOS 均为 100%。本轮确实缓解上一轮对照丢失短答案结束格式的混淆。候选有依赖问题的少量知识收益，但绝对水平很低；上一轮无旧 QA 回放候选为 143/3,610，本轮降至 85。跨轮差异仅为探索性观察，未作多种子权重搜索。

旧 QA 候选正确 31/1,221，初始化与对照各 25。候选相对初始化以及相对对照均为配对胜/负 22/16，p=0.418；没有可靠验证提升，而且初始化原先答对的题有 16 条被候选答错。因此只能说总体旧任务成绩没有再次降为零，不能说逐题能力完整保留。训练题记忆继续提高，概念隔离泛化仍失败。五选一验证为初始化 24.32%、候选 21.46%、对照 22.85%，也没有常识改善证据。

## 迁移与失败示例

| 指标 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA token 准确率 % | 53.42 | 52.54 | 52.93 |
| PIQA 空问题 % | 52.73 | 53.03 | 52.83 |
| HellaSwag token 准确率 % | 26.76 | 27.34 | 26.46 |
| TinyStories 固定窗口 loss | 2.41696 | 2.78109 | 2.66214 |
| FineWeb 固定窗口 loss | 4.19636 | 4.25268 | 4.14733 |

候选在固定探针中口渴回答 `drink water`，暖冰回答 `feel cold`，水下呼吸回答 `wet clothes`，过马路回答 `depressed`，法国首都回答 `city`，所在星球回答 `universe`。全部原始输出见 `results/nq-retention/transfer/story-candidate-generation.json`；不根据其中一个正确回答宣称智能。故事续写仍有重复，语言预测遗忘没有被旧 QA 回放解决。

PIQA 候选/对照 token 配对胜/负 74/78，p=0.808；HellaSwag 57/48，p=0.435，没有可靠迁移收益。候选 FineWeb 在线适配 20 episode×6×128 token，先评分再更新，loss 4.12792→4.10589，共享核心权重不变；这是预测适配接口验证，不是通用事实学习证明。

## 审计与复现

159 项 unittest 通过，包括旧 QA 回放的精确恢复、权重变更拒绝、跨任务保留问题泄漏拒绝、独立采样重算及零主任务梯度对照。`results/nq-retention/` 保存源完整性审计、训练审计、配对报告、在线接口报告及以下重载证据：

- `score-audit.json`：30 份报告、45,783 条回答按记录 batch 全量独立重载一致；480 条分散逐题抽查均一致；1,200 个选项分数抽查最大差 0。抽查一致不能证明所有批量配置等价，仍保留此前发现的 GPU 批次敏感限制。
- `transfer/generation-loss-audit.json`：三个核心共 30 条固定生成及 6 项语言 loss 独立重载一致。迁移选择题使用配对报告，未作全量分数重跑。
- `baseline-reused.json`：16 份初始化报告的来源和哈希，经检查核心、数据、评分版本后复用；新增旧任务探针实际新评，审计再次重载所有初始化回答。
- `comparison-csqa-base.json`：候选对初始化的逐题正确性比较，避免把相同总体准确率误称逐题保留。

全部本轮训练、评测和审计进程正常结束。规范核心仍为 `runs/edu-qa/checkpoint.pt`，SHA256 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。

## 下一步判断

显式旧任务回放能保留答案结束格式并缓解总体旧问答损失，但主要强化已见题记忆，对新知识还有竞争。当前证据不支持将此候选替换规范核心，也不证明 LSTM 不可行。下一阶段需要先改善知识/语言训练的泛化和容量利用，保持训练信号与评测隔离，再以多种子检验；观察器、真实读取成本、学习驱逐和推理期事实修正仍需专门任务，不能靠问答回放自动获得。正常常识、多输入验证、自主观察和完整目标均未达成。
