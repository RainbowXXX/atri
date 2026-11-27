# LSTM 词元对齐等价模型：训练与迁移失败记录

2026-10-18：针对 [语义来源误匹配](semantic-provenance-results.md)，实现并训练了能比较两个问题词元的独立循环模型。本轮没有改善独立 QQP 识别或会话改写回答，且非等价问题误激活更多。保留为实验模块，不接入默认管线；该结果不证明 LSTM 或完整目标不可行。

## 模型与训练

`src/ai/pair_equivalence.py` 从已有 QQP seed 42 查询器复制冻结 embedding、输入投影和双向 LSTM，输出每个词元的隐状态。两个问题通过缩放点积软对齐，拼接原表示、对齐表示、差与积，经投影和第二个双向 LSTM 合成；分别做平均/最大池化，两边结果相加后分类。交换问题顺序保持输出对称。此处注意力用于问题对比较，生成核心依旧是原 LSTM，未更新其参数。

使用已有 `data/qqp-scope` 的 40,000 个训练对和 2,000 个开发对，按问题文字隔离。训练均衡抽取正负对，800 步、batch 64、lr 0.0005、seed 42、每题最多 96 BPE token，共抽样 51,200 对次，不等于覆盖所有训练对。训练 318,881 个参数，核心 embedding 保持不变。每 100 步仅按 QQP development F1 同时选择检查点与分类阈值，最终选择第 500 步，F1 0.6914、logit 阈值 −0.7781。

没有新增合成的相反关系训练标签，非等价监督来自原 QQP 负例；新结构提供词元比较能力，但不保证学会否定或关系方向。SciQ 问题、诊断改写和相邻问题不参与训练/选择，评测程序额外核查其规范化文字不与 QQP 训练/选择相交。文字隔离不保证语义去污染。

## 新 QQP 保留样本

从官方 dev 排除原 40K 训练、2K 选择及 [此前 5K 保留样本](equivalence-query-results.md) 中任意问题文字，再去除无序重复对，余下 30,744 对；固定种子 20261018 抽取 5,000 对，含 1,759 个正例。只在模型和阈值选择完毕后评分。比较同一个 QQP seed 42 余弦模型，余弦阈值沿用此前 2K 开发集选择值 0.6205155。

| 固定模型 | 新样本 accuracy | 新样本 F1 | TP / FP / FN |
| --- | ---: | ---: | --- |
| 既有余弦模型 | 72.04% | 0.6743 | 1447 / 1086 / 312 |
| 新词元对齐模型 | 70.34% | 0.6615 | 1449 / 1173 / 310 |

逐对比较修复 371、回退 456。新模型多了结构和额外训练，并非同参数、同计算或独立随机初始化的架构对照；只能说明这次具体改动没有得到收益。该保留样本来自 QQP dev，不是官方无标签 test，同一保留样本内部仍可能共享问题。今后据此改模型后，需要新的最终评测。

## 会话适配诊断

复用此前四个八事实窗口会话，不重新训练适配器。将问题与会话中每个原问题直接比较：精确匹配优先，唯一超阈值才启用适配器，多匹配拒答，未匹配回到冻结核心。生成输入实际改写，不替换为原问题。生成前清空答案回放和审计存储，禁止来源正文读取，逐张量检查共享与适配器权重不变。

| 设置 | 改写答对 / 32 | 唯一预期匹配 / 32 | 相邻非等价请求误启用 / 32 |
| --- | ---: | ---: | ---: |
| 直接适配器（历史诊断） | 20 | 不适用 | 无门控 |
| 余弦来源门控（历史诊断） | 12 | 14 | 3 |
| 新词元对齐模型 | 11 | 15 | 6 |

六次错误启用均改变输出，另三次非等价请求因多匹配而拒答，共九次输出变化。其中 `gravity` 被改为 `motion`，两次 `cardiovascular system` 被改成其他答案，`interspecific competition` 再次变为 `intensity`。后者此前正确，因此不能将误激活看作无害。

历史余弦来源阈值曾在 SciQ development 校准；新比较器直接使用 QQP development 阈值，**迁移表不是同域校准的公平架构比较**。本轮有意先测不经 SciQ 调整的直接迁移，未在看到诊断后调阈值。新 QQP 保留样本上两种方法都使用同一开发分布选择阈值，仍未见收益。32 个改写由代理编写且已被历史实验查看，原事实接受过显式 test 标签及合成修正反馈，不能作为独立常识基准；目标按当前来源版本评分。

## 验证与复现

205 项测试通过，新增测试覆盖交换对称、补齐/批次独立性、循环梯度与冻结 embedding、阈值搜索和保存重载。新进程重载后，5,000 对 QQP 和 64 次诊断的分数、匹配、生成及汇总一致，32 个原问题输出也与原会话报告一致。重载只验证可复现性，不验证等价标签在科学领域的正确性。检查点、数据和初始化哈希保存在训练协议与结果中。

```bash
uv run --no-sync python -m ai.pair_equivalence \
  --init runs/equivalence-query-seed42/checkpoint.pt \
  --data data/qqp-scope --output runs/my-pair-model --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-pair-model/checkpoint.pt \
  --output results/my-pair-transfer.json --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-pair-model/checkpoint.pt \
  --audit-report results/my-pair-transfer.json \
  --output results/my-pair-transfer-audit.json --device cuda
```

输出目录需不存在；训练当前无中途恢复入口。已运行检查点为 `runs/pair-equivalence-seed42/checkpoint.pt`，训练过程为同目录 `protocol.json` 与 `metrics.json`；报告为 `results/pair-equivalence-transfer-seed42.json`，独立重载报告为 `results/pair-equivalence-transfer-seed42-audit.json`，附加诊断文字隔离复核为 `results/pair-equivalence-transfer-seed42-isolation-audit.json`。

本轮没有训练 FineWeb 语言核心，也没有提高正常常识的证据。后续需要区分领域校准问题、非等价监督不足与模型本身的表达问题，并检验旧知识保护和真实改写迁移能否同时改善；可靠推理期学习、多输入、自主观察及完整智能目标继续未完成。
