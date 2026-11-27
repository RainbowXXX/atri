# QQP 问题等价训练与在线事实范围迁移

## 本轮结论

已用外部 QQP 问题对训练独立 LSTM 范围查询器。重复问题识别在 QQP development 上有所改善，但没有稳定迁移到 SciQ 事实学习的改写诊断。三个查询器放行 11/13/11 条验证改写，学完后的原格式改写 EM 为 28.125%/31.25%/28.125%，低于原范围查询器的 34.375%。最近邻未反馈问题损伤有所减少，仍没有同时改善保护与泛化。

这轮证据支持“外部重复问题监督可以训练查询器”，不支持“通用重复问题识别足以解决事实相关性”。没有提高共享语言核心的常识能力，完整目标继续未完成。

## 数据及隔离

使用 GLUE 发布的 QQP：`https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip`。下载文件为 41,696,084 字节，SHA256 `40e7c862c04eb26ee04b67fd900e76c45c6ba8e6d8fab4f8f1f8072a1a3fbae0`，保存在 `data/benchmarks/qqp-clean.zip`。准备程序只解析 train/dev TSV，没有解析 QQP test。

从有效训练对中去除与**全部官方 QQP dev 问题文字**相交的对、重复的无序问题对，以及与项目 SciQ 各 split 问题和诊断改写相同的文本。匹配方式是 casefold 和合并空白，不是语义去污染。SciQ 的问题文字只用于排除重复，其答案没有用于 QQP 训练。独立审计重新解析完整 QQP dev，验证这些交集为空。

共排除 90,727 条有效训练对，剩余 273,119 对；固定种子 42 抽取训练 40,000 对，其中重复正例 11,310 对。另抽取 QQP development 2,000 对，其中正例 752 对。样本及源哈希记录在 `data/qqp-scope/metadata.json`。训练/dev 问题不相交并不保证主题或语义不相交。

## 模型和训练

`src/ai/equivalence_query.py` 从原词元查询器 `runs/token-query-seed42/checkpoint.pt` 初始化双向 LSTM 编码器、池化和问题投影头，输出归一化 128 维向量。两个问题的余弦相似度经可学习 bias/scale 转为重复概率，用二分类交叉熵训练。训练 batch 均衡抽取正负例，development 保持自然比例。

冻结核心 embedding 和不使用的 evidence head；更新投影、LSTM、池化及 question head，共 223,809 个查询器参数，另有两个分类标量。三个种子 42/43/44 仅改变优化样本顺序，**共享同一已训练初始化**，不应称为三个独立随机初始化。每组训练 800 步，batch 128、lr=0.0005、问题最多 96 BPE token，每 100 步依据 QQP dev F1 选择模型，分别选中 500/800/500 步。

导出的任务类型为 `question_equivalence_query`，只由范围查询入口 `load_scope_query` 接受。旧证据检索入口拒绝该类型；因为共享编码器已改变，冻结的旧 evidence head 不能继续保证原检索语义。这轮没有改写或替换现有证据检索器。

## QQP 结果及阈值对照

| 查询器 | 保存模型的 dev F1 | 保存模型的 dev accuracy | 同一 dev 重校准阈值后的 F1 |
| --- | ---: | ---: | ---: |
| 原查询器，bias 0.5 | 0.6363 | 60.90% | 0.6452 |
| QQP seed 42 | 0.6800 | 72.90% | 0.6929 |
| QQP seed 43 | 0.6822 | 73.45% | 0.6953 |
| QQP seed 44 | 0.6730 | 72.45% | 0.6869 |

为排除“收益仅来自 bias 改变”，新进程还对原模型及新模型都在相同 2,000 个 dev 对上重新搜索阈值；报告为 `results/equivalence-pair-threshold-audit.json`。模型和这些阈值都依据同一开发集选择，因此这是开发集拟合证据，**不是独立最终测试**，不能把差异作为已确认的跨分布收益。

## 科学事实范围迁移

各查询器分别使用上一轮相同的 SciQ development 原句、改写及来源启发式负例校准范围阈值；不依据 SciQ validation 选权重或模型。阈值为 0.6604903/0.6553004/0.6923606。16 条开发原句均放行，16 条开发改写分别只放行 7/6/5 条；没有稳定超过原查询器的 7 条。

实际会话继续使用 validation 数据种子 42、16 个会话、每会话 8 条反馈及 2 条未反馈问题。**所有会话适配器种子固定为 42**，只改变查询器；没有将问题等价训练收益与适配器初始化混在一起。每会话仍有 180 步反馈/回放更新，不加 KL 锚点。

通过新 `--hard-reference` 参数固定上一轮 `results/scoped-facts-seed42.json` 的近邻未反馈问题和顺序，共 256 次请求、203 个不同问题。不同编码器不重新挑自己的近邻集合，避免因测试题变化导致成绩变化。报告验证引用文件、语言核心及 validation 的哈希。

原格式的最新反馈、旧事实保留、冲突目标及冲突后其他事实 EM 全部为 100%，与适配器 seed 42 基线相同。随机未反馈问题仍全部关闭适配，生成及候选分数保持原输出，保留原来正确的 2/32。48 个新运行的最终适配器权重逐张量等于对应原范围基线，全部无门控生成也逐题一致。

| 查询器 | 验证改写放行（32） | 八条学完原格式改写 EM | 冲突后原格式改写 EM | 固定近邻放行（256） | 原格式原正确答案损伤 | 包装格式原正确答案损伤 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原范围查询器 | 13 | 34.375% | 34.375% | 25 | 2 | 2 |
| QQP seed 42 | 11 | 28.125% | 31.25% | 31 | 1 | 1 |
| QQP seed 43 | 13 | 31.25% | 34.375% | 32 | 1 | 2 |
| QQP seed 44 | 11 | 28.125% | 28.125% | 17 | 0 | 0 |

固定近邻原格式核心原先正确 25/256，QQP 门控后为 24/24/25；包装格式核心原先正确 16/256，门控后为 15/14/16。逐题配对确认没有修复原错误题，变化来自少损伤原正确答案。seed 44 没有损伤这组近邻，但同时漏掉更多相关改写，不能据此认定它是普遍安全或更智能的方案。

原适配器不加任何范围门控时，这 32 条改写学完后的原格式 EM 为 62.50%。新门控显著限制了已有的局部迁移。诊断改写是代理自行编写的小样本，某些改写更明确地提示答案类别；没有独立标注，不能替代自然用户改写或标准常识评测。所有实验仍是多轮 validation 探索，未报告 SciQ 官方 test 成绩。

## 独立加载与测试

范围查询器位于 `runs/equivalence-query-seed{42,43,44}/checkpoint.pt`，相应的 16 个会话分别保存在 `runs/equivalence-scoped-seed{42,43,44}/`。语言核心和 embedding 未变，原检索检查点未覆盖。

新进程重载三个查询器及各自 episode 0 会话，对最终原问题、未反馈问题、改写的两种提示共核对 108 次探测：门控、生成、候选预测一致，最大分数差 0。另清空反馈/审计答案存储，24 个已学原问题仍生成相同答案。审计验证了数据隔离、固定工作负载、48 个适配器权重及共享组件未变：`results/equivalence-scope-audit.json`。

新增三项测试覆盖跨 split 问题排除与反向重复对去重、问题对顺序对称及梯度/embedding 冻结、等价查询检查点加载与证据检索拒绝。完整套件 90 项通过。未进行总计算或延迟评测。

## 复现

已有 QQP zip 时：

```bash
uv run --no-sync python -m ai.equivalence_query prepare \
  --archive data/benchmarks/qqp-clean.zip --sciq data/sciq --output data/qqp-new
uv run --no-sync python -m ai.equivalence_query train \
  --init runs/token-query-seed42/checkpoint.pt --data data/qqp-new \
  --output runs/equivalence-new --steps 800 --seed 42
uv run --no-sync python -m ai.scoped_facts calibrate \
  --core runs/edu-qa/checkpoint.pt --query runs/equivalence-new/checkpoint.pt \
  --data data/sciq --output results/equivalence-calibration-new.json
uv run --no-sync python -m ai.scoped_facts evaluate \
  --core runs/edu-qa/checkpoint.pt --query runs/equivalence-new/checkpoint.pt \
  --data data/sciq --calibration results/equivalence-calibration-new.json \
  --hard-reference results/scoped-facts-seed42.json --adapter-seed 42 --episodes 16 \
  --output results/equivalence-scoped-new.json --sessions-output runs/equivalence-scoped-new
```

准备及训练输出目录需不存在。QQP zip 可从上述 GLUE URL 下载；复现前核对文件哈希，原问题对的数据条款沿用来源说明。训练目前没有中途恢复入口。

报告：`runs/equivalence-query-seed{42,43,44}/metrics.json`、`results/equivalence-scope-calibration-seed{42,43,44}.json`、`results/equivalence-scoped-seed{42,43,44}.json` 以及两份独立审计。

## 对完整目标的影响

跨域重复问题监督没有解决“什么时候可以把新事实应用到另一个问题”的判断。后续需要包含科学事实改写、答案不同的相近问题及未知相关性的训练/独立评测，同时推进共享核心的正常常识训练、来源版本化反馈及不同输入端。不能把 QQP F1、原句记忆或少量错误保留替代这些目标；本轮也没有证明整个目标不可行。

## 后续独立问题保留集（2026-10-11）

新增 `ai.equivalence_holdout` 从官方 QQP dev 未使用部分中抽取 5,000 对。排除与此前 40K 训练对及 2K 模型选择对中的任意问题文字相交的对，并去除无序重复对；余下可抽取 37,383 对，固定种子 20261011。模型和阈值均固定为前一轮开发集选择的产物，评测过程中不调整参数、阈值或检查点。

| 查询器 | 独立样本 accuracy | 独立样本 F1 | 相对原查询器修复 / 回退 |
| --- | ---: | ---: | ---: |
| 原查询器 | 60.76% | 0.6110 | — |
| QQP seed 42 | 72.32% | 0.6772 | 825 / 247 |
| QQP seed 43 | 72.26% | 0.6763 | 890 / 315 |
| QQP seed 44 | 71.08% | 0.6756 | 772 / 256 |

这确认收益不只存在于阈值选择样本，但仍限于同一 QQP 分布；它没有推翻上文科学事实改写迁移不足的结果。保留集有 1,767 个正例，样本之间仍可能共享问题，文字排除也不等于语义去污染。没有读取官方无标签 test，不将本报告称为 GLUE 官方 test 成绩。若后续据此调整模型，则这份保留集也会成为开发数据，需要另设最终评测。

报告保存固定阈值、模型哈希及全部逐对分数：`results/equivalence-independent-holdout-verified.json`。归档、训练/开发文件及阈值选择文件均做哈希核验；推理前后逐张量确认参数未变。新增两项测试覆盖保留集问题隔离、反向重复去重、采样重现及混淆指标，完整套件 92 项通过。

```bash
uv run --no-sync python -m ai.equivalence_holdout \
  --archive data/benchmarks/qqp-clean.zip --data data/qqp-scope \
  --calibration results/equivalence-pair-threshold-audit.json \
  --output results/equivalence-holdout-new.json
```
