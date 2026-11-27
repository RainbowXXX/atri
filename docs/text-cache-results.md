# 文本观察器的有界缓存与学习驱逐

## 实现

`src/ai/text_cache.py` 将 `CachedTextSource` 接入 `TokenObservedQA`，兼容完整读取及学习短读/重读。外部原始文本和查询索引保留；工作缓存最多保存 8 个已观察来源的 packet，每个最多 256 BPE token。遗忘释放缓存槽位，之后仍可从原始源重新交付。缓存不保存答案，所有回答仍经过冻结跨度读取器。

新策略 `TextEviction` 使用 128 维问题查询输入的因果 LSTM（宽度 32），结合候选文本 key 向量、槽位年龄和槽内访问频次，输出离散驱逐分数。满槽时候选含新来源；驱逐新来源表示旁路。策略没有固定来源 ID embedding，可使用训练中未出现的文本 key。年龄、频次和插入时间均只保存在活动槽位中，大小为 O(capacity)，循环状态也是固定大小；外部全文索引仍是 O(archive)。

首次短读只缓存已交付范围，不缓存未观察后缀。完整 packet 可以服务以后的短读；短 packet 不足以服务完整请求，必须调用原始源并计入完整交付量。返回 packet 与缓存 payload 分离，避免调用者修改 token 列表污染工作集。原始源是追加式不可变记录，当前尚无同一事实版本替换或纠错语义。

该模块分别记录 `external_tokens`（实际原始源交付）和 `reader_evidence_tokens`（读取器输入）。缓存命中省去原始源交付，不省去问题编码、检索或跨度读取工作。索引编码、GPU 计算、IO 和延迟均未测量；原始源当前是内存实现，不能将词元交付下降解释为磁盘 IO 或总计算下降。

## 训练和验证

固定查询器 `runs/token-query-seed42/checkpoint.pt` 和读取器 `runs/span-edu-pilot/checkpoint.pt`，沿用 FineWeb/FineWeb-Edu 核心的冻结 embedding。使用 SciQ train/development 的自然问题向量和模型实际选择的文本来源，未输入答案进行驱逐训练。

请求流是**合成局部性**：每个 session 随机选 16 个可请求来源，其中 2 个为隐藏热点，75% 的请求来自热点，每 64 步重选候选池和热点。问题从对应模型选择来源的题目中抽样。它包含真实问题和文本，但不是自然用户行为分布，也不是证明模型理解了请求间语义。

种子 42/43/44 各训练 300 步，batch 16、长度 96、AdamW lr=0.002。未来请求仅生成 Belady 驱逐监督，运行策略没有未来输入；该教师最小化未命中次数，并非变长文本的词元成本最优教师。每 50 步在 32×128 development 请求上按外部交付 token 选择检查点，选中 300/50/300 步。development 工作负载随训练种子变化；validation 对三组策略固定相同工作负载种子 42+2,000,000，便于比较。

validation 使用未参与查询、读取器或驱逐器监督的支持文本。三个模式各 4 个独立 session，每个 128 个请求；常规每 64 步切换、快速每 16 步切换、低局部性热点概率为 0。低局部性仍在 16 来源候选池内采样，并非整个档案均匀随机。官方 test 未评测，多轮使用 validation 的结果属于探索性实验。

## 完整读取的实际结果

以下为实际源交付 token，越低越好；各模式有相同的 512 个请求。每个策略独立重置缓存和循环状态。

| 策略 | 常规局部性 | 快速切换 | 低局部性 |
| --- | ---: | ---: | ---: |
| 无缓存 | 61,698 | 55,502 | 59,053 |
| 学习 seed 42 | 10,699 | 18,502 | 31,335 |
| 学习 seed 43 | 10,398 | 18,521 | 31,150 |
| 学习 seed 44 | 10,350 | 18,502 | 30,816 |
| LRU | 10,001 | 18,521 | 31,184 |
| FIFO | 11,625 | 18,577 | 28,716 |
| LFU，允许旁路 | 10,925 | 36,517 | 44,048 |

常规学习策略命中率为 82.42%/82.81%/82.62%，LRU 为 83.40%。三个学习策略常规都不如 LRU；快速切换几乎相同；低局部性两组略好于 LRU，但均不如 FIFO。不能宣称学会了优于固定规则的遗忘策略。

将控制器的循环状态置零但保留文本 key 和统计量，三个种子的常规交付量为 10,574/10,541/10,663，快速为 18,502/18,577/18,758，低局部性为 31,544/30,582/29,845。循环状态没有稳定收益；这是推理消融，不是无状态模型重训。

所有策略的逐题来源和答案与无缓存完全一致，常规/快速/低局部性 EM 为 34.57%/50.78%/41.02%，不随缓存策略改变。不同模式重复抽取不同问题，不能将这三个准确率与完整 887 题验证集直接比较。读取器处理量仍为表中无缓存交付量。

学习策略 seed 42/43/44 常规被驱逐后的再次请求为 9/7/8 次，快速均为 3 次，低局部性为 145/141/140 次。均已从原始源重读，最终答案与无缓存一致。恢复指标检查来源身份，逐题答案另行比对；不代表模型学到了事实修正或语义恢复。

报告 `results/text-cache-seed{42,43,44}.json` 包含逐题记录和每次交付日志；检查点在 `runs/text-cache-seed{42,43,44}/checkpoint.pt`。每个模式、每个策略均逐项验证读取计费及答案一致性，三个报告均确认查询器、读取器和策略参数未变。

## 与学习精度共同运行

另固定驱逐 seed 42 和精度 `runs/token-precision-seed42/checkpoint.pt`，在相同请求流上真实运行短读与升级。驱逐策略的训练仍使用单次完整读取，尚未在精度动作分布上联合重训。

| 策略 | 常规外部 token | 快速外部 token | 低局部性外部 token |
| --- | ---: | ---: | ---: |
| 无缓存 | 51,511 | 35,929 | 40,360 |
| 学习驱逐 seed 42 | 7,644 | 12,624 | 22,796 |
| 关闭循环状态 | 7,820 | 12,624 | 23,303 |
| LRU | 7,055 | 12,632 | 21,418 |
| FIFO | 8,467 | 12,688 | 20,209 |
| LFU，允许旁路 | 7,390 | 24,309 | 31,008 |

各模式仍有 512 个问题，升级分别为 104/50/56 次。所有策略逐题升级、来源、答案均与无缓存一致，EM 为 33.79%/44.53%/34.77%，读取器 token 为 51,511/35,929/40,360。缓存日志单独计每次观察，命中率分母为观察次数（含重读），不是问题数。完整 packet 命中后的短读/重读仍收取读取器成本，而外部交付可以为 0。

`results/text-cache-adaptive-seed42.json` 保存全部动作和交付量，并检查参数不变。学习策略在常规和低局部性仍弱于 LRU；这是接口接入和计费验证，尚无联合学习收益证据。

## 复现与下一步

输出训练目录需为空，已有 CUDA PyTorch 使用 `--no-sync`。

```bash
uv run --no-sync python -m ai.text_cache train \
  --query runs/token-query-seed42/checkpoint.pt --data data/sciq \
  --output runs/text-cache-new --steps 300 --seed 42
uv run --no-sync python -m ai.text_cache evaluate \
  runs/text-cache-new/checkpoint.pt --query runs/token-query-seed42/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt --data data/sciq \
  --output results/text-cache-new.json --episodes 4 --length 128 --seed 42
uv run --no-sync python -m ai.text_cache evaluate \
  runs/text-cache-new/checkpoint.pt --query runs/token-query-seed42/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt --precision-policy runs/token-precision-seed42/checkpoint.pt \
  --data data/sciq --output results/text-cache-adaptive-new.json
```

新增测试覆盖驱逐恢复、旁路、空档案与后续 ingest、短读/完整缓存升级、payload 隔离、有界槽位元数据、增量/批量因果状态一致性、推理禁止未来教师、训练梯度及精度读取联合计费。完整套件 73 项通过后新增的联合测试也通过（文本缓存 6 项）。

文本学习驱逐已接入实际观察接口，但尚无稳定优于 LRU/FIFO 的证据。下一阶段需训练变长证据的成本敏感策略、按真实精度动作联合训练，以及版本化来源和纠错；常识、推理时事实学习及图像/音频仍须独立验证。完整目标未达成。
