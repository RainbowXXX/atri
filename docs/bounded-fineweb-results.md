# FineWeb 有限缓存与实际观察精度

本轮将实际粗/细读、有限表示缓存和在线适配接到 `ObserverLanguageModel` 的 FineWeb 文本路径。两组各训练 400 个 episode，独立重载一致，187 项测试通过。读取开销有所减少，但没有正常常识的提升证据，精度策略也没有稳定超过固定粗读。

## 实现

`TextArchive(cache_capacity>0)` 在消费输入后复制、发布文本片段，把原始 token 存在 CPU，并在发布时编码前缀索引。之后按查询向量与索引的分数选 top-k，只把选中的正文切片移到模型设备并编码：粗读取前 16 token，细读取完整 64 token。两档返回离散表示，粗读不会先读取完整文本。实际编码的 token 数与索引编码数分别记录。

每会话保留最多两个片段的 embedding 表示。命中后仍按当前查询计算摘要，但不重复调用正文 embedding；粗缓存升级到细读时重新读取完整片段，细缓存可满足后续粗读。缓存驱逐不删除 CPU 原文，旧来源可以再读。原文和检索索引随历史增长，只有正文表示缓存有界，不能称全部内存或全部计算量有界。

策略包括 LRU、FIFO、无缓存和 `retention`。后者按当前检索分数驱逐低分 resident，复用了学到的检索器，没有独立的未来访问效用目标，不能称已经训练成功的学习遗忘。每次访问递增缓存时钟，避免一批 top-k 请求的时间戳并列影响 LRU 对照。

语言核心冻结，避免 resident embedding 和发布时索引在训练中失效。`--cache-capacity` 训练要求 `--freeze-core`。直接使用底层 `TextArchive` 的调用方也必须保持索引及 embedding 编码器不变。默认 `cache_capacity=0` 保留旧版连续精度混合路径；独立评估从检查点配置恢复实际缓存设置，防止重载时默默退回旧版。

## 精度训练

精度头根据上一 LSTM 状态输出细读概率，以 0.5 为阈值。训练时在真实缓存的两个独立副本上比较粗读与细读：

`cost = 下一词元平均交叉熵 + read_cost × 正文编码 token / (当前块 token × top-k)`

选择较低 cost 的动作作为 BCE 标签，权重 0.5。两条比较分支不会改变真实缓存或循环状态，标签只用于离线训练，推理不调用比较函数。未来文本只作为普通训练目标，不会发布到观察来源。两组使用相同 seed 44、语料、语言初始化、采样设置与优化步数；差别是 `read_cost=0.001` 和 `0`。

## 训练与短历史结果

使用既有 FineWeb 18,117 篇训练、1,883 篇验证文档和 4096 BPE 词表，初始化 `runs/subword-4k/checkpoint.pt`。冻结核心为宽度 384、4 层残差 LSTM。训练每个 episode 连续消费 6 × 64 token，再执行原文前 16 token 的检索辅助任务。学习率 0.0003，检索权重 0.5。验证 60 个 episode，23,040 个目标 token：

| 指标 | 读取成本 0.001 | 读取成本 0 |
| --- | --- | --- |
| 观察开启 loss | 4.355073 | 4.354900 |
| 观察关闭 loss | 4.356456 | 4.356456 |
| 观察 + 在线适配 loss | 4.333848 | 4.333656 |
| 实际细读次数 / 有历史的观察步骤 | 0 / 300 | 2 / 300 |
| 正文编码 token | 4,384 | 4,576 |
| 同检查点 LRU 正文编码 token | 4,768 | 4,944 |
| 同检查点无缓存正文编码 token | 8,640 | 8,832 |
| 索引编码 token | 5,760 | 5,760 |
| 原文前缀检索 Top-1 | 60/60 | 60/60 |

两组分别产生粗/细训练标签 1,219/781 和 1,029/971，但推理几乎都选粗读。去掉成本后细读仍很少，说明当前状态特征及训练标签还不能可靠区分细读何时有用。前缀检索满分不代表自然问题语义检索。

## 更长历史与固定精度对照

两个保存检查点再以 seed 31415 评估 100 个 episode，每个包含 24 段，共 153,600 个目标 token；缓存容量仍为 2。这是同一 validation split 上的新窗口抽样，长文档资格筛选会改变文档分布，不是独立新语料或新的优化种子。

| 指标 | 读取成本 0.001 | 读取成本 0 |
| --- | --- | --- |
| 观察开启 loss | 4.412574 | 4.412581 |
| 观察关闭 loss | 4.415987 | 4.415987 |
| 在线适配 loss | 4.346675 | 4.346537 |
| 自适应精度正文编码 token | 52,704 | 56,624 |
| LRU 正文编码 token | 55,712 | 59,616 |
| FIFO 正文编码 token | 55,776 | 59,760 |
| 无缓存正文编码 token | 72,000 | 76,320 |
| 索引编码 token | 38,400 | 38,400 |
| 实际细读次数 | 0/2,300 | 47/2,300 |
| 固定粗读 loss | 4.412574 | 4.412568 |
| 固定细读 loss | 4.413329 | 4.412932 |

检索 Top-1 均为 95/100，目标进入 top-2 为 99/100。检索分数驱逐比 LRU 减少约 5% 正文编码，但加上索引后节省比例更小；未测端到端加速或总 FLOPs，不把 token 数直接解释成算力节省。缓存策略之间的语言 loss 相同。

零成本精度策略会切换档位，但比固定粗读增加读取量，loss 也没有改善；强制细读同样没有收益。当前下一段预测目标给精度头的区分信号偏弱，是待解决的问题。下一步应在明确问题、证据和答案的任务上训练观察选择，再测不同精度是否实际改变答案正确率，而不是继续用更多原文前缀检索满分代替常识。

在线适配每个 episode 重置，只使用已经消费的目标，排除块末尚未消费的边界目标；先评分后更新，共享模型不变。这是文本分布适配，不能解释成可靠事实学习或纠错。此次也未把合成 `AdaptiveAgent` 的版本事件和独立 writer 合并进语言模型，其他模态仍只有接口。

## 保存与核验

- 检查点：`runs/fineweb-observer-bounded-seed44-v2/checkpoint.pt`、`runs/fineweb-observer-bounded-seed44-cost0/checkpoint.pt`。
- 训练报告：`results/fineweb-bounded-{seed44,cost0}-training.json`。
- 独立重载与长历史：`results/fineweb-bounded-{seed44,cost0}-{reloaded,long-history}.json`。
- 两组全部报告字段重载一致、冻结核心/词表与原初始化一致：`results/fineweb-bounded-reload-audit.json`。
- 实际编码调用审计：`results/fineweb-bounded-runtime-audit.json`。在零成本检查点的 16 × 24 步上，用 embedding hook 核对正文编码量；逐步比较缓存/无缓存的完整 logits、LSTM 状态、来源选择、精度及容量约束，共 384 步一致。缓存正文编码 8,944 token，无缓存 12,000 token。

早期 `runs/fineweb-bounded-smoke` 和未带 `v2` 的 `runs/fineweb-observer-bounded-seed44` 是实现过程的试运行，语义与当前离散精度路径不同，不用于上述结论。

## 复现

```bash
uv run --no-sync python -m ai.train_observer \
  --data data/fineweb-bpe --init runs/subword-4k/checkpoint.pt \
  --output runs/bounded-new --steps 400 --seed 44 --lr 0.0003 \
  --length 64 --chunks 6 --capacity 2 --cue-length 16 \
  --eval-episodes 60 --retrieval-weight 0.5 --freeze-core \
  --cache-capacity 2 --eviction retention --coarse-tokens 16 \
  --precision-weight 0.5 --read-cost 0 --max-data-bytes 128000000
uv run --no-sync python -m ai.evaluate_memory runs/bounded-new/checkpoint.pt \
  --data data/fineweb-bpe --seed 31415 --eval-episodes 100 --chunks 24 \
  --output results/bounded-new-long.json
uv run --no-sync python scripts/audit_bounded_observer.py runs/bounded-new/checkpoint.pt \
  --data data/fineweb-bpe --output results/bounded-new-audit.json
```
