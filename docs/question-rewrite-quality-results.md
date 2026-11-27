# 问题改写：教师数据质量与审核入口

后续 [完整审核与匹配续训](reviewed-rewrite-training-results.md) 已审核全部 122 个示例轮格式通过项，释放 54 条并实际训练。下文的“未训练”描述指本次质量检查当时；原有不完整审核文件仍被拒绝，历史记录未改写。

2026-10-18：针对原题学会但改写失败的问题，尝试让本地教师生成同事实不同问法。实际发现语义损坏，尚未进行学生增广训练或重复原题对照。此问题说明当前小教师不能作为未经审核的改写来源，不说明 LSTM 架构整体不可行。正常常识及完整目标仍未达成。

## 数据与生成

从 SciQ train 排除已有命名诊断 `train:138`、`train:10697` 后，用 `random.Random(77)` 抽取 128 条。两轮使用相同来源及顺序，只把问题交给教师，不提供答案、支持文本或留出问题。训练源文件 SHA256 为 `3e82622067f4d565993ae22f8340460dce56ad02a325e3ef1e3200dbc6979a79`。

教师为本地 `Qwen/Qwen2.5-0.5B-Instruct`，revision `7ae557604adf67be50417f59c2c2f167def9a775`，权重 SHA256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。CUDA BF16、贪心生成、batch 16、最多新增 128 token。文件记录配置及 tokenizer 哈希。

```bash
uv run --no-sync python scripts/prepare_question_rewrites.py \
  --output results/question-rewrite77-pilot.json
uv run --no-sync python scripts/prepare_question_rewrites.py --few-shot \
  --output results/question-rewrite77-fewshot.json
```

第二轮的四对手写示例是在查看第一轮错误后制定，且包含部分试验问题，因此不是独立、预先固定的提示对照。最早 pilot 文件没有后来添加的 `few_shot`、`demonstrations` 字段；其生成未使用示例。

## 格式通过不等于语义正确

格式检查仅要求问号、长度、不同措辞及无解释前缀等。它故意不声称能判定语义等价。

| 轮次 | 提案数 | 格式通过 | 抽查数 | 判为等价 | 语义损坏 | 不明确 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无示例 | 128 | 104 | 32 | 13 | 14 | 5 |
| 四对示例 | 128 | 122 | 32 | 19 | 10 | 3 |

抽查为各轮按原始顺序的前 32 条格式通过项；由 Codex 在看过输出后记录判断，不是独立人工标注、盲审或总体质量估计。逐条理由保存在 [pilot 审核](../results/question-rewrite77-pilot-review.json) 和 [示例轮审核](../results/question-rewrite77-fewshot-review.json)。不能用这张表声称提示改进获得了可靠语义收益。

具体错误包括：

- pilot 第 4 项把过流时开关打开电路改成**不打开**；第 38 项把镁换成铁。
- pilot 第 19 项把矩形长乘宽改成面积乘高，第 37 项反转南极洲的分布条件。
- 示例轮第 12 项把“第一种抗生素是什么”改成“何时出现”；第 7 项改坏溶质/溶剂与浓度条件。

以上编号均为 JSON `records` 的零起始下标。沿用原答案训练这些错误问句会引入错误监督。

## 显式审核与导出

`ai.question_rewrites` 将审核绑定到提案 SHA256，并校验训练源哈希、原问题/来源身份、重复身份及重新计算的格式判定。每个格式通过项必须具有 `equivalent`、`broken` 或 `unclear` 判断及理由；仅导出等价项，答案和支持文本取自原始训练行。命令行另查留出问题的精确文本重合与重复改写。

当前两份审核都不完整，**两批均未导出训练行**。函数及命令行已实际验证会拒绝它们，且拒绝后没有生成数据或元数据文件。审核是有记录的判断，不是语义证明；精确文本重合检查也不等于语义去污染。

完整审核后可运行以下入口；当前文件运行会按设计失败：

```bash
uv run --no-sync python -m ai.question_rewrites \
  --proposals results/question-rewrite77-fewshot.json \
  --review results/question-rewrite77-fewshot-review.json \
  --data data/sciq --output data/sciq-rewrites/train.jsonl
```

## 核验与下一步

```bash
uv run --no-sync python scripts/audit_question_rewrites.py \
  --output results/question-rewrite77-audit.json
uv run --no-sync python -m unittest discover -s tests
```

输出路径要求全新；上述审计已经运行，结果见 [审计记录](../results/question-rewrite77-audit.json)。它重新核验本地教师哈希、训练来源、两轮采样身份、格式计数、审核绑定和计数，并测试不完整审核拒绝；不重放教师生成，不独立证明审核语义。244 项测试通过，包括格式与语义的边界、完整审核导出、部分审核拒绝、哈希变化及来源身份检查。

后续应先获得经过核实的改写集合或验证更强教师，再比较同训练步数的改写增广与重复原题，观察独立改写、正常常识和语言遗忘。当前不把这 256 条提案交给学生训练，也不将此数据质量问题扩大解释为架构失败。已有 FineWeb 路径见 [训练说明](fineweb-training.md)，上一轮能力限制见 [均衡覆盖复现](qa-coverage-replication-results.md)。
