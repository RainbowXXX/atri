# NQ-Open 知识监督与 FineWeb 回放

## 训练前固定方案

上一轮 CoS-E 辅助解释没有可靠泛化收益。本轮扩大真实短答案知识覆盖，检验闭卷问答及独立常识迁移；NQ 记忆和 loss 下降不视为正常常识或完整目标达成。

数据为 `google-research-datasets/nq_open`，固定 revision `5dd9790a83002ad084ddeb7c420dc716852c6f28`。数据卡声明 CC BY-SA 3.0。原始 train 87,925、官方 validation 3,610；排除重复问题及与验证重合问题共 731 条，剩余按归一化问题 SHA256 分出 train 78,493、development 8,701。保留全部官方答案别名，训练用首个参考答案；参考答案可能有噪声和历史时效问题。问题隔离不等于概念隔离，也没有证明 FineWeb 预训练去污染。

冻结已有 4,096 BPE。训练问题最长 45 token、答案最长 38，开发 44/30、验证 34/46；使用 max-question 96、max-answer 64，不截断训练答案。评分支持全部给定别名，并保留 Unicode、正号、血型和纯符号，避免将非空参考答案归一化成空。此 EM/F1 是本项目评分，不声称等同官方 NQ 评分；与历史报告的评分细节可能不同，所有本轮对照重新评分。

初始化 `runs/commonsense-answer/checkpoint.pt`，SHA256 `cb92c6ebbcec24be011f306614909b30c3a9a1bfff7e41099bf99c7942b87b7e`，13,976,832 参数。已有短答案格式，避免重新学习输出格式的混淆。两臂均执行同一 NQ 前向/反向路径；候选 QA 权重 1，对照 0，其余均为 FineWeb 回放权重 0.5。seed 42、12,000 步、QA batch 8、回放 4×128、AdamW lr 0.0002、grounded-rate 0，不按验证选择最终检查点。单优化种子、探索性试验。

主要指标完整 3,610 题官方验证的无证据/无选项自由回答 EM 和 token F1。同时评测空/错配问题、train 128/development 256 的记忆差距。迁移使用原 CommonsenseQA 官方验证 1,221 题，PIQA/HellaSwag 固定各 1,024 题，固定十条生成和 FineWeb/TinyStories loss。初始化、候选和对照均使用一致评测配置。新核心另做先评分再更新的 FineWeb 会话适配兼容性检查；它不能代表学会事实纠错。

## 命令

```bash
uv run --no-sync python -m ai.prepare_nq --download --output data/my-nq
uv run --no-sync python -m ai.qa train \
  --data data/nq-open --init runs/commonsense-answer/checkpoint.pt \
  --replay-data data/fineweb-bpe --grounded-rate 0 --qa-weight 1 \
  --steps 12000 --batch-size 8 --replay-batch-size 4 --seq-length 128 \
  --max-answer 64 --lr 0.0002 --replay-weight 0.5 --seed 42 \
  --output runs/nq-answer
```

匹配对照改为 `--qa-weight 0 --output runs/nq-answer-control`。输出目录必须为新路径。评测使用 `python -m ai.qa evaluate ... --data data/nq-open --examples 3610 --max-answer 64`，不启用 multiple-choice；空/错配问题追加 question-mode。准备数据与源文件哈希在 `data/nq-open/metadata.json`。结果将追加在下面，规范核心暂保持 `runs/edu-qa/checkpoint.pt`。

## 已完成训练

两臂均完成 12,000 步，耗时约 481 秒。开发答案 loss 从 5.44360 变为候选 3.02947、对照 5.25368。独立重算抽样 96,000 次、覆盖 55,313/78,493 个训练问题，答案加 EOS 目标 606,049 个，FineWeb 回放 6,144,000 个目标。参数形状、配置、QA/replay/Torch RNG 匹配，数据与初始化哈希一致；不声称两臂有效梯度量相同。

| 检查点 | SHA256 |
| --- | --- |
| `runs/nq-answer/checkpoint.pt` | `8677656a191a415718311969c8187c0855a9aad00c6515e371abe26d5041019a` |
| `runs/nq-answer-control/checkpoint.pt` | `3ba37d8fa76e4604ce14e1360feed54dcb82be5c3e594604604782c4c60e7cf5` |

`scripts/evaluate_nq.py` 固定全部评测、配对比较和独立审计。先用 `--labels base --skip-finalize` 评初始化，再用 `--labels candidate control` 评最终两臂并审计；不带参数可在新结果目录一次运行全部。本轮使用 batch 16 按相同提示长度分组，不填充或共享状态；CLI 默认恢复为逐题生成。64 个早期真实 NQ GPU 生成与逐题完全一致，但后续审计发现不同批量的贪心输出可能不同，不能推广为位级等价。独立评分审计按记录批次全量重载，并逐题抽查记录差异；见审计节。

## 问答结果

以下为百分比，输入没有证据或选项。官方验证保留全部参考答案。

| 数据/问题 | 初始化 EM/F1 | 候选 EM/F1 | 对照 EM/F1 |
| --- | ---: | ---: | ---: |
| NQ 验证 3,610 / 原问题 | 0.03 / 0.47 | 3.96 / 6.96 | 0.00 / 0.41 |
| NQ 验证 / 空问题 | 0.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.06 |
| NQ 验证 / 错配问题 | 0.06 / 0.10 | 0.03 / 0.28 | 0.00 / 0.18 |
| NQ train 128 | 0.00 / 0.00 | 6.25 / 12.42 | 0.00 / 0.44 |
| NQ development 256 | 0.00 / 0.00 | 1.56 / 6.39 | 0.00 / 0.33 |
| CommonsenseQA 验证 1,221 | 2.05 / 3.22 | 0.00 / 0.08 | 0.00 / 0.29 |

候选 NQ 正确 143/3,610，对照 0，配对胜/负 143/0，精确 p=1.79e-43；初始化正确 1 题。候选原问题 EM 明显高于空/错配，但总正确率仍只有 3.96%。训练小样本也仅 6.25%，此时既不是普遍知识学会，也不是单纯高训练 EM 过拟合。

重要限制：FineWeb-only 对照已失去短答案结束格式，NQ 原问题 EOS 仅 1/3,610，候选为 99.70%、初始化 99.61%。候选对对照的差距混合了知识监督和格式保留，不能全部归因于知识推理。应同时看初始化对比和空/错配问题。本轮并没有保留原 CommonsenseQA 答案回放：其自由回答从初始化的 25/1,221 降为两组均 0；候选五选一为 22.28%，对照 23.01%，初始化 24.32%。网页回放不能保证保留先前问答能力。

固定六条问答探针：候选把口渴和暖冰都回答 `vitamin D`，水下呼吸回答 `Fort Duke`，过马路回答 `a republic`，法国首都回答 `Maharashtra`，人类所在星球回答 `the Middle Ages`。这些是质性失败示例，不另设智能分数。完整输出保存于 `transfer/story-candidate-generation.json`。

## 迁移、遗忘与在线接口

PIQA/HellaSwag 使用 token 长度归一化似然，各固定 1,024 题。

| 指标 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA 原问题准确率 % | 53.42 | 53.42 | 52.93 |
| PIQA 空问题准确率 % | 52.73 | 51.56 | 52.64 |
| HellaSwag 原上下文准确率 % | 26.76 | 27.05 | 26.27 |
| TinyStories 固定窗口 loss | 2.41696 | 2.83847 | 2.61538 |
| FineWeb 固定窗口 loss | 4.19636 | 4.20338 | 4.03712 |

候选/对照 PIQA 配对胜/负 78/73，p=0.745；HellaSwag 68/60，p=0.536。没有可靠迁移收益；故事预测受损，纯回放对照改善网页预测，候选基本未改善。这里只检验旧能力遗失，没有训练新的记忆驱逐策略。

候选 FineWeb 推理期适配 20 episode×6 段×128 token，loss 4.08342→4.06557，共享核心参数保持不变。每会话重置适配器，先评分再用已消耗文本更新，排除未消费边界 token；只是现有接口兼容性及预测适配验证，不代表自主学会事实纠错或可信反馈选择。

## 下一步

较广短答案监督提供了部分依赖问题的事实回答收益，但总能力仍很弱，并损伤旧问答和故事预测。完整目标未完成，也没有证明 LSTM 架构不可行。下一轮应固定保留旧问答格式与任务回放，再检验新知识训练，而不能把丢失格式的 FineWeb-only 对照差距全当作知识提升；还需更充足知识覆盖、组合泛化评测和多种子验证。观察器、学习驱逐、多输入端和在线事实纠错仍需要各自训练信号与独立评估。本轮不替换规范核心。

## 审计与实际限制

158 项 unittest 通过，包含多参考答案评分、参考字段防篡改、Unicode/符号/血型区分、完整验证保留、问题隔离、独立源数据审计、带/不带注意力批量状态隔离、批量重载错误拒绝及逐题差异明确记录。不是用测试通过替代能力验证。

`results/nq-answer/` 保存以下证据：

- `preparation-audit.json`：逐条对应固定官方源，全部参考答案保留、完整验证覆盖、训练排除/去重及三划分问题零重合；不检验事实真伪或预训练污染。
- `training-audit.json`：匹配配置、参数形状、文件哈希、QA/replay/Torch RNG 及独立抽样轨迹/目标计数。
- `score-audit.json`：24 份报告的身份、引用及指标全部核验，44,631 条自由回答按记录批次独立重载全部一致；逐题抽查 384 条，383 条一致。`control-shuffled.json` index 3127 的长续写不同，两种输出均无 EOS、EM/F1 均 0。具体文本保留在审计中。另抽查 720 个选项分数，最大差 0。
- `transfer/generation-loss-audit.json`：三个核心的 30 条固定生成及 6 项语言 loss 独立重载一致；不是迁移选择题全量数值重跑。
- `comparison-original.json`、`comparison-csqa-original.json`、`transfer/comparison.json`：配对统计与输入报告哈希；单种子、探索性多比较、未做多重检验校正。
- `online-candidate.json`：因果会话适配、逐会话重置和共享参数不变。

初始 64 题批量一致检查没有覆盖所有数据/核心，后续逐题抽查发现了反例，因而不能声称批量与逐题位级一致。CLI 默认 batch 1，本轮报告明确保存 batch 配置；指标是该生成配置下的结果，未全量验证改变 batch 后准确率不变。审计先按相同配置全量验证可复现性，再单独列出逐题差异，不将差异隐藏为通过。GPU 浮点计算和贪心近似并列可能放大成不同续写，批次变化应视为不同评测配置。

评分修正阶段只发现初始化错配问题报告 1 条 F1 变化，完整重新生成该报告，旧版本保留为 `base-shuffled-before-symbol-fix.txt`；`baseline-grading-check.json` 保存修正前检查。初始化其它报告的指标已逐条重算无变化，最终审计全部通过当前评分版本。历史 ASCII 报告需重新评测，当前审计会明确拒绝旧评分版本。

规范核心 SHA256 仍为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。本轮训练、评测和审计进程均正常结束，没有后台训练遗留。
