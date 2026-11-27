# WinoGrande 相反答案上下文对训练

## 动机和协议

[随机错配问题对比](context-contrast-results.md) 扩大了消融差距，但真实问题回答没有改善。因此本轮不再把随机问题当作负例，而从真实 WinoGrande 训练集中提取**同组选项、只改变一个词、正确答案相反**的句子对。例如，两句话分别说某人喜欢/厌恶某种食物，空白指代对象应随条件变化。

核心仍为 4096 BPE、384 宽、4 层残差 LSTM、RMSNorm、共享 embedding/head 及既有局部注意力，初始化 `runs/edu-qa/checkpoint.pt`。输入为完整句子加 `Question: What does _ refer to?\nAnswer:`，评分仅覆盖候选对象词元，不含 EOS。词元平均似然用于排序。**这不是标准 WinoGrande 填空续写评分协议，不能与公开排行榜直接比较。**

## 数据和隔离

官方发布者的 Hugging Face 仓库 `allenai/winogrande`、配置 `winogrande_xl`，固定 revision `01e74176c63542e6b0bcb004dcdea22d94fb67b5`，通过 `hf-mirror.com` 下载 train/validation/test Parquet。实际文件与 Hub LFS SHA256 匹配，来源记录在 `data/benchmarks/winogrande-source.json`。

| 文件 | SHA256 |
| --- | --- |
| train | `5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399` |
| validation | `f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1` |
| test | `100885ec03a67f318d50f8a485cb7e55c9ed88fcefbc565c2907fc98de7f8444` |

40,398 个训练记录经大小写/空白归一化和重复冲突处理后保留 40,392 个一致记录。将同组选项、仅一词不同的所有句子连接成分量，**连接不使用答案标签**。按分量内容哈希划分内部开发集，然后用答案相反的句子构成不重复使用原始行的双样本对。选项按归一化文字排序，标签随之重映射，确保同对选项顺序一致。

训练准备仅读 validation/test 的 sentence、option1、option2 列，不读其答案；删除与它们共享单词替换骨架的整个训练分量。本次没有这样的交集。最终有 11,673 对训练（23,346 行）及 1,305 对 development（2,610 行），训练/开发分量不相交。单词替换骨架隔离仅覆盖相同对象选项及近似文字，不等于语义或完整 FineWeb 预训练去污染。

官方 validation 全部 1,267 行另由评测器加载，其中有 182 对符合相同配对规则。test 内容仅用于训练文字隔离，本轮不读 test 答案、不报告 test 成绩。文件的 source_id 是近似句子分量标识，不是作者身份。

## 训练目标及对照

每批采样两个句子对，共四行；每对两个上下文必须不同（token 化后也不同），选项必须完全相同，标签必须相反。保留每行普通答案排序交叉熵和正确选项语言目标，避免只满足两题总分而牺牲其中一题。

令每行 `m` 为正确选项的 token 平均对数似然减错误选项分数。候选增加 `softplus(0.5 - 2 * (m_A + m_B) / 2)`，同组选项的上下文无关偏好在相反标签下抵消。对照同样计算这个目标，权重为零；两组使用完全相同的成对采样。新增目标的作用应由两组差异判断，不能把所有配对监督收益归因于它。

预设两组 seed 42、lr 0.0001、4,000 步、batch 4、排序 scale 2、排序权重 1、正确续写权重 0.1；FineWeb 回放每步 4×256 token、权重 1；SciQ 官方 train 问答回放 batch 2、权重 0.5。候选 paired-context-weight=1，对照为 0。最终使用固定 4,000 步检查点，不根据开发集最高值或官方验证挑步骤。只有一个优化种子。

初始核心内部 development 逐题准确率为 50.268%，整对答对率为 1.916%，预测随上下文翻转为 3.295%。官方 validation 逐题为 50.118%，182 对中仅 1 对全部答对（0.549%），预测翻转为 2.198%。逐题接近 50% 随机水平掩盖了几乎总是选择同一个对象的问题。独立二选一随机猜测的整对正确率为 25%，固定选项偏好的整对正确率为 0；预测翻转本身也可能是两题都错。

## 实际结果：更多响应条件变化，方向判断仍不足

两组完成全部 4,000 步，各采样 16,000 个 WinoGrande 行（8,000 次配对）、8,000 个 SciQ 问题和 4,096,000 个 FineWeb token。实际覆盖 11,596/23,346 个不同训练行（49.67%）。逐行、成对、SciQ 和真实 FineWeb 词元四项轨迹哈希全部一致，初始评测、数据哈希和最终 FineWeb/Torch CPU RNG 一致。

| 模型 | 前 128 行训练检查 | 内部 development 逐题 | FineWeb loss | SciQ development 答案 loss |
| --- | ---: | ---: | ---: | ---: |
| 初始核心 | 51.563% | 50.268% | 4.1650 | 2.4549 |
| 新配对目标 | 61.719% | 50.728% | 4.1338 | 2.3905 |
| 零配对权重对照 | 50.781% | 50.651% | 4.1076 | 2.3535 |

内部开发与官方验证的完整原问题评测：

| 数据 / 模型 | 逐题正确率 | 整对答对率 | 整对答错率 | 预测翻转率 | 翻转时方向正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| development / 初始 | 50.268% | 1.916% | 1.379% | 3.295% | 58.140% |
| development / 新目标 | 50.728% | 11.954% | 10.498% | 22.452% | 53.242% |
| development / 对照 | 50.651% | 5.747% | 4.444% | 10.192% | 56.391% |
| validation / 初始 | 50.118% | 0.549% | 1.648% | 2.198% | 25.000% |
| validation / 新目标 | 49.724% | 11.538% | 8.791% | 20.330% | 56.757% |
| validation / 对照 | 53.275% | 2.747% | 4.396% | 7.143% | 38.462% |

development 包含 1,305 对，validation 的配对指标只覆盖可匹配的 182 对，逐题验证覆盖全部 1,267 行。初始报告尚未输出整对答错/翻转方向字段，上表由保存的逐题预测重建。

新增目标的整对正确率提高是真实行为变化，但不是正常关系推理的充分证据。development 中，新目标整对正确 156 对、错误 137 对；相对对照，整对正确修正 130 对、回退 49 对，而整对错误也新增 122 对、减少 43 对。逐题仅多答对 2 行，配对 p=0.9732。条件反应更强，反应方向接近随机。

validation 中，新目标整对正确 21/182，对照 5/182，修正 20 对、回退 4 对，探索性配对 p=0.00154；整对错误为 16 对，对照 8 对。新目标发生翻转的 37 对中只有 21 对方向正确，相对正反各半的双侧 binomial p=0.5114；development 同项 p=0.2930，不能确认可靠的正确方向。在全验证逐题上，新目标反而修正 203 行、回退 248 行，49.724% 对 53.275%，p=0.03816。相近题目及分量可能相关，所有检验只有一个优化种子、没有多重比较校正，均属探索。

无问题条件下，两组 development 逐题均为 50%，整对正确/错误/翻转均为 0。官方 validation 无问题逐题新目标为 49.487%、对照 50.197%，配对部分也均为 0。这说明已增加对条件文字的反应，但删除上下文诊断本身不能证明对条件的理解。

## 迁移、自由回答和限制

| 模型 | PIQA token（1,024 行） | HellaSwag token（1,024 行） | SciQ 闭卷 EM（1,000 行） | SciQ 正确证据 EM（887 行） |
| --- | ---: | ---: | ---: | ---: |
| 初始核心 | 54.785% | 25.781% | 7.400% | 10.823% |
| 新目标 | 54.395% | 25.879% | 7.700% | 11.499% |
| 对照 | 53.516% | 26.563% | 8.100% | 12.063% |

新目标相对对照，PIQA 修正 42、回退 33，p=0.3557；HellaSwag 修正 22、回退 29，p=0.4011；SciQ 有证据修正 21、回退 26，p=0.5601，闭卷修正 14、回退 18，p=0.5966。新目标相对初始 SciQ 有证据修正 32、回退 26，p=0.5118。没有可靠迁移或开放回答提升。

四条固定基础事实提示仍失败。新目标把法国首都答成 `carrieval system`，摄氏冰点答成 `clouds`，口渴答成 `meganganic enzymes`，冰浮水面答成 `water, water`；初始在口渴提示下的 `water` 没有保留。对照同样错误。这是有限诊断，不能估计全部问题损伤率，但已不支持常识或问答稳定保护的说法。

没有把这两个核心替换为新的默认核心，也没有迁移观察/读取器或重新训练在线事实适配器。新目标改变了上下文敏感性，却没有同时解决方向正确、基础常识和自由生成；本轮没有证明 LSTM 架构不可行。后续应检查预训练知识与关系表示的瓶颈，训练信号必须支持正确方向和生成质量，不能把翻转率或整对指标单独最大化。

## 核验和文件

新进程重载两个最终核心，每组在 development/validation、原问题/无问题各评分前 32 行，共 **256 次评分**。最大 token 分数差为 0，预测一致，评分没有改变参数；最终步骤和源文件哈希也全部核验。完整套件 **110 项测试通过**，覆盖标签重映射、近邻分量隔离且不读 guard 答案、冲突重复处理、配对 token 约束、选项偏好抵消及正确/错误翻转计数。测试验证代码约束，能力结论来自实际运行。

数据准备位于 `data/winogrande-pairs/`，训练和检查点位于 `runs/wino-pairs-seed42-{candidate,control}/`。独立来源检查保存为 `results/wino-pairs-data-audit.json`；最终训练/评分/逐题及整对配对审计为 `results/wino-pairs-seed42-audit.json`，其中记录最终评测代码哈希。

完整 WinoGrande 报告为 `results/wino-pairs-seed42-{candidate,control}-{validation,development}-{original,blank}.json`。迁移和 SciQ 报告为 `results/{piqa,hellaswag,qa}-wino-pairs-seed42-{candidate,control}.json`；问答配对为 `results/qa-wino-pairs-seed42-paired.json`、`results/qa-wino-pairs-seed42-vs-base.json`；自由生成保存在 `results/generation-wino-pairs-seed42.json`。

## 复现

```bash
uv run --no-sync python -m ai.prepare_winogrande --output data/wino-pairs-new
uv run --no-sync python -m ai.train_semantics train \
  --data data/wino-pairs-new --replay-data data/fineweb-bpe \
  --init runs/edu-qa/checkpoint.pt --output runs/wino-pairs-new \
  --steps 4000 --seed 42 --lr 0.0001 --score-scale 2 --replay-weight 1 \
  --paired-context-batches --paired-context-weight 1 --context-margin 0.5 \
  --qa-data data/sciq --qa-weight 0.5 --qa-batch-size 2 \
  --log-every 1000 --save-every 4000 --eval-batches 10 --eval-every 2000
uv run --no-sync python -m ai.benchmark_referent \
  runs/wino-pairs-new/checkpoint.pt --output results/wino-new-validation.json
```

准备入口要求已下载上述固定来源文件，默认位于 `data/benchmarks`。输出目录不能覆盖已有数据。对照改用新运行目录和 `--paired-context-weight 0`；普通训练默认不启用成对采样。评测增加 `--split development` 检查内部完整配对，增加 `--context-mode blank` 检查选项偏好。训练使用预设最大 160/128 context/ending token，本次没有截断；评测保留全部 token。混合训练尚无断点恢复入口。

完整目标仍包含正常常识、稳定在线事实学习、可扩展输入、自主查询与观察精度及学习遗忘。本试验只检验其中的上下文关系学习；新核心的旧观察器来源哈希不匹配，不能自动混用。
