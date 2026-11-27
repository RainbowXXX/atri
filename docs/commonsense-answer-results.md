# 常识短答案训练：训练前方案与结果

SwiGLU 增加容量改善语言 loss，但两个种子和新来源验证没有稳定常识收益。本轮改变监督信号：使用 CommonsenseQA 的正确短答案，输入仅为问题，生成答案和 EOS。它不是五选一选项输入训练，也不使用验证标签更新模型。

## 训练前固定

- 数据 `tau/commonsense_qa`，固定 revision `94630fe30dad47192a8546eb75f094926d47e155`，经 Hugging Face 镜像下载 train/validation，原仓库声明 MIT。test 未下载。原始文件哈希与 URL 在 `data/benchmarks/commonsense-qa/source.json`。
- 训练问题精确规范化去重，排除与官方 validation 重复问题；训练按 `question_concept` 规范化哈希分组，10% 作内部 development。官方 validation 的概念可以与训练重叠，不声称知识点隔离或 FineWeb 预训练去污染。
- 初始化固定为 `runs/feed-forward-candidate43/checkpoint.pt`，SHA256 `2dedfc69b2e408b3c2888a54826b6b233530dba7514004c7dc4e0778b6a16507`，14M 残差 LSTM/SwiGLU/局部注意力核心。不替换规范核心。
- 候选/对照同 seed 42、4,000 步、batch 8 问答，AdamW lr 0.0002；FineWeb 回放 batch 4×128 token、权重 0.5。候选 QA 权重 1，对照 0；两臂都抽取相同问答与回放并计算 loss，仅改变问答梯度。参数量相同，不声称有用梯度或学习信号相等。
- 所有问题均闭卷，`grounded-rate=0`；问题上限 96 BPE token，答案训练上限 64，评测自由生成上限 32（超限不算精确正确）。保留截断限制，训练答案超限报错。
- 主要指标：完整官方 validation 闭卷自由回答 EM，候选减匹配对照；同时看初始化。报告 token F1、EOS、五选一答案似然及原/空/错配问题消融。选项仅供独立似然诊断，自由生成先执行，不以候选项引导生成；五选一随机基线 20%。开放问题存在同义答案，精确匹配偏保守。
- 另看固定训练 128 题与概念隔离 development 256 题，识别记忆/泛化差距。原 PIQA/HellaSwag 1,024 题和固定十条自由生成、FineWeb loss 用于迁移检查。最终第 4,000 步检查点，不按验证选择。
- 新核心运行 FineWeb 20 episode×6 段×128 token 先评分后更新，仅作在线适配接口检查；仍需独立的事实纠错和语义泛化才能证明推理期学习。

## 命令

```bash
uv run --no-sync python -m ai.prepare_commonsense_qa --download --output data/commonsense-qa
uv run --no-sync python -m ai.qa train \
  --data data/commonsense-qa --init runs/feed-forward-candidate43/checkpoint.pt \
  --replay-data data/fineweb-bpe --grounded-rate 0 --qa-weight 1 \
  --steps 4000 --batch-size 8 --replay-batch-size 4 --seq-length 128 \
  --lr 0.0002 --replay-weight 0.5 --seed 42 --output runs/commonsense-answer
```

对照将 `--qa-weight` 改为 0，输出 `runs/commonsense-answer-control`。

```bash
uv run --no-sync python -m ai.qa evaluate runs/commonsense-answer/checkpoint.pt \
  --data data/commonsense-qa --examples 1221 --multiple-choice \
  --output results/commonsense-answer/candidate-original.json
```

空/错配分别追加 `--question-mode blank/shuffled`，使用独立输出路径。以上是本轮实际路径；重新运行准备或训练时使用新目录，并同步修改后续参数，避免覆盖已保存结果。

## 已完成的训练与数据审计

准备后为 train 8,763、development 977、官方 validation 1,221 题，排除 1 条训练重复/验证重叠问题。独立逐条核验问题、正确答案、四个干扰项与官方源一致，train/development 概念不重叠，训练问题规范化后与官方验证无交集。结果见 `results/commonsense-answer/preparation-audit.json`；这不是语义或全部预训练语料去污染。

两臂均完成 4,000 步，每臂 13,976,832 个独立参数。问答抽样 32,000 次，覆盖 8,538/8,763 题；答案加 EOS 共 120,551 个抽样目标，FineWeb 回放 2,048,000 个目标。对照的 QA 梯度为零，回放权重同为 0.5。训练采样轨迹、回放 RNG 和 Torch RNG 匹配，并从固定采样器独立重算；不是逐步 IO 追踪。开发答案 loss 从初始化 6.2755 变为候选 3.4338、对照 6.9289。

最终检查点 SHA256：

| 检查点 | SHA256 |
| --- | --- |
| `runs/commonsense-answer/checkpoint.pt` | `cb92c6ebbcec24be011f306614909b30c3a9a1bfff7e41099bf99c7942b87b7e` |
| `runs/commonsense-answer-control/checkpoint.pt` | `7e7805adb442fb55a8e5de9e5ff96f7445a032fb8b0cb92e42123e658feea317` |

## 自由回答与记忆差距

官方验证完整 1,221 题，无选项输入、无外部证据。以下均为百分比。

| 核心/问题 | 自由回答 EM | token F1 | EOS 停止 | 五选一似然准确率 |
| --- | ---: | ---: | ---: | ---: |
| 初始化/原问题 | 0.00 | 0.13 | 0.08 | 19.25 |
| 候选/原问题 | 2.05 | 3.22 | 99.92 | 24.32 |
| 对照/原问题 | 0.00 | 0.23 | 0.00 | 21.05 |
| 初始化/空问题 | 0.00 | 0.00 | 0.00 | 19.82 |
| 候选/空问题 | 0.00 | 0.00 | 100.00 | 20.07 |
| 对照/空问题 | 0.00 | 0.00 | 0.00 | 20.88 |
| 初始化/错配问题 | 0.00 | 0.10 | 0.08 | 18.92 |
| 候选/错配问题 | 0.00 | 0.13 | 99.92 | 18.84 |
| 对照/错配问题 | 0.00 | 0.18 | 0.00 | 20.23 |

主要自由回答指标候选正确 25/1,221，对照 0/1,221；配对胜/负 25/0，精确检验 p=5.96e−8。短答案训练确有局部收益，但 2.05% 的绝对正确率仍很低。五选一差 +3.28 个百分点，胜/负 195/155，探索性 p=0.037，未经多重比较校正，不能等同于生成正确答案。

| 固定样本 | 初始化 EM/五选一 | 候选 EM/五选一 | 对照 EM/五选一 |
| --- | ---: | ---: | ---: |
| train 128 题 | 0.00/14.84 | 78.13/92.97 | 0.00/19.53 |
| 概念隔离 development 256 题 | 0.39/19.92 | 0.78/32.03 | 0.00/21.48 |

训练记忆与新概念自由回答的差距非常大。接近 100% 的 EOS 表示学会停止输出，不表示答案正确。EM/F1 不计同义答案，开放问题也可能有歧义；这个限制不能消除实际基础问答错误。仅一个优化种子，不声称稳定跨种子泛化。

## 迁移与语言预测代价

PIQA/HellaSwag 各为固定验证 1,024 题，以下是 token 长度归一化似然百分比。

| 指标 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA 原问题 | 54.00 | 53.42 | 52.93 |
| PIQA 空问题 | 51.76 | 52.73 | 53.03 |
| PIQA 错配问题 | 52.83 | 51.76 | 53.13 |
| HellaSwag 原上下文 | 26.37 | 26.76 | 25.98 |
| HellaSwag 空上下文 | 25.68 | 24.32 | 24.02 |
| TinyStories 固定窗口 loss | 1.98747 | 2.41696 | 2.34986 |
| FineWeb 固定窗口 loss | 4.15648 | 4.19636 | 4.04651 |

候选相对对照的 PIQA/HellaSwag 配对 p 分别为 0.745/0.484，未见可靠迁移收益。候选 HellaSwag 原/空上下文差是探索性信号（p=0.029），存在多个比较且绝对水平接近随机 25%。问答监督同时损伤 FineWeb 预测；两臂继续训练都损伤故事预测。配对统计与输入报告哈希见 `transfer/comparison.json`。

固定十条自由生成中，候选对“口渴喝什么”回答 `drink water`，但暖冰回答 `sweat`、过马路回答 `ship`、法国首都回答 `library`、人类居住星球回答 `seaside town`。这些是预先固定的定性探针，不是独立智能分数；完整输出保存在 `transfer/story-candidate-generation.json`。

FineWeb 在线适配 20 episode×6 段×128 token，先评分后更新，会话间重置，loss 4.05598→4.03417，共享核心权重保持不变。它证明新检查点兼容在线适配接口，不能证明从观察中可靠学习事实或泛化纠错。

## 验证与下一步

149 项 unittest 全部通过。`training-audit.json` 核验两臂架构/配置/采样；`score-audit.json` 核验全部 15 份 QA 报告的身份及统计，并独立恢复每份分散的 16 题：共 240 条自由答案与 1,200 个选项分数完全一致。这是数值抽查，未重跑全部评分。`transfer/generation-loss-audit.json` 独立恢复三个核心的 30 条固定生成和 6 个语言 loss 一致，未核验全部迁移常识数值。

规范核心 `runs/edu-qa/checkpoint.pt` 哈希仍为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。本轮结论是短答案监督改善回答格式和少量正确答案，同时明显记忆训练题；正常常识与完整智能目标仍未达成。下一阶段应优先检查语料质量、答案语义覆盖和概念泛化课程，保留独立测试与 FineWeb 遗忘监测，再决定扩大训练，而不是仅增加同一问答集的重复步数。
