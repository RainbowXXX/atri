# 学习观察精度：真实短读与按需重读

后续已换用可训练的词元级 LSTM 查询器并重训精度策略，见 [新查询与精度结果](token-observer-results.md)。真实检索改善后有更多可修正短读，但策略成本效用仍没有稳定超越固定读取；下文保留旧查询器的实验记录。

## 架构

`src/ai/precision_observer.py` 在已有残差 LSTM 语言核心、自然问题查询器和问题条件化 LSTM 跨度读取器之上，增加独立的精度策略。`AdaptiveObservedQA.ingest(text)` 显式接收历史文本；`answer(question)` 先发出 128 维语义查询加一维精度坐标，取得所选来源的前 64 个 BPE token。精度策略根据问题查询向量和首次读取的 11 项统计量，决定是否向同一来源请求最多 256 token。

策略为 RMSNorm、宽度 64 的 MLP 和 Tanh，预测完整读取相对于短读的正确率收益。统计量包括短读的跨度/无跨度分数、熵、位置和长度，以及来源长度元数据和检索分数。决策不接收正确答案、不查看第二次读取的文本或统计量。完整来源已在 ingest 阶段编码为检索索引，因此这不是从未接触过全文的主动感知实验。精度动作目前只有两档，且总是先读一次；没有学习首次观察时机、多来源选择或任意范围查询。

`PrecisionTextSource.observe(vector)` 只交付所请求范围的原文、原始词元和位置，避免解码再编码改变词元。高精度通过查询向量最后一个坐标控制。来源原文保留，尚未加入文本学习驱逐。短于 64 token 的来源不重复读取。空历史拒答。

## 训练和评估

冻结 `runs/edu-qa/checkpoint.pt`、`runs/semantic-edu-pilot/checkpoint.pt` 和 `runs/span-edu-pilot/checkpoint.pt`。训练数据为 SciQ 的 9,329 个有支持文本的训练问题；development 为 1,052 个，validation 为 887 个。保留所有支持问题，不以字面答案是否可提取筛选。训练缓存同时包含真实检索来源和正确来源 oracle 的短读/完整读取反事实，共 18,658 条训练记录。标签是两种读取是否精确正确的差值，取 -1、0、1，仅用于策略监督及离线评价。

每个种子训练 1,000 步、batch 64、AdamW lr=0.001，每 100 步在 development 校准阈值并选择检查点。目标为 `EM - 0.1 * evidence_tokens / single_full_read_tokens`。阈值及检查点选择使用 development 的真实检索和 oracle 混合记录；这与运行时只使用真实检索的分布不同，是当前实验的限制。种子 42/43/44 分别选择第 800/800/800 步，未根据 validation 选种子。置信度规则对照同样只用 development 校准阈值，在短读置信度较低时升级。

缓存检查核心、查询器、读取器、特征元数据和 split 文件的 SHA-256，验证 split 支持文本隔离、记录 ID 和模式一致性。官方 test 未评测。由于已有多轮实验使用相同 validation，这些结果属于探索性研究。SciQ 来源与许可见 [问答训练](qa-training-results.md)。

## 真实检索结果

以下 EM 的分母都是 887，拒答计错。读取量比例包含首次短读与升级后的完整重读，完整读取基线只读一次。

| 策略 | EM | 升级比例 | 读取量 / 单次完整读取 | 预设效用 |
| --- | ---: | ---: | ---: | ---: |
| 固定短读 | 22.21% | 0% | 52.09% | 0.1700 |
| 固定完整读取 | 24.24% | 无首次短读 | 100% | 0.1424 |
| 短读低置信度时升级 | 24.13% | 51.63% | 121.08% | 0.1202 |
| 学习精度 seed 42 | 23.45% | 14.43% | 76.01% | 0.1585 |
| 学习精度 seed 43 | 23.00% | 6.43% | 64.62% | 0.1654 |
| 学习精度 seed 44 | 23.45% | 11.61% | 71.90% | 0.1626 |

学习策略减少了相对于完整读取的证据词元，但牺牲部分准确率。三个种子的预设效用都低于固定短读，不能宣称已经学到最优观察策略。简单低置信度规则容易在错误检索来源上反复读取，花费超过单次完整读取；当前学习策略避免了部分重复读取，却没有解决检索错误。

正确来源 oracle 的短读/完整读取 EM 为 53.78%/64.49%；学习策略 seed 42/43/44 为 58.06%/56.03%/58.06%，读取量比例为 69.30%/58.31%/65.95%。oracle 的学习策略效用都低于固定完整读取。oracle 只作读取诊断，实际接口不接收目标来源。

## 运行验证和成本边界

seed 42 的 `results/precision-edu-runtime.json` 通过实际接口运行全部 887 题，先逐篇 ingest，再逐题查询、短读并按动作请求第二次读取。全部升级决策、EM、F1 和读取量与缓存评价一致；核心、查询器、读取器的每个张量逐项未变。真实检索 Top-1 为 33.48%，读取词元为 72,493，对照单次完整读取为 95,375。每次源交付均记录到 read log，其总量与接口计费一致。

seed 43/44 同样完成全部 887 题的实际运行，读取词元分别为 61,636/68,571。逐题升级决策及聚合准确率、F1、读取成本均与各自缓存报告完全一致，共享模型参数也逐项未变。报告为 `results/precision-edu-seed43-runtime.json` 和 `results/precision-edu-seed44-runtime.json`。

成本指标仅是传给读取器的证据词元数，**不是总 IO、FLOPs 或延迟**。首次历史索引仍编码了 103,378 个证据词元；问题编码、检索打分、短读后重复编码的问题及策略开销未计入。因此不能把减少 24% 的证据读取词元解释为总计算减少 24%。

结果保存在 `results/precision-edu-{pilot,seed43,seed44}.json`，检查点位于 `runs/precision-edu-{pilot,seed43,seed44}/checkpoint.pt`。模型与训练缓存目录已被 git 忽略。

## 复现

输出目录需为空，复跑时换用新的目录。当前 uv 环境用 `--no-sync` 保留已安装的 CUDA PyTorch。

```bash
uv run --no-sync python -m ai.precision_observer prepare \
  --data data/sciq --features data/sciq-semantic-edu \
  --core runs/edu-qa/checkpoint.pt \
  --observer runs/semantic-edu-pilot/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt \
  --output data/precision-new --coarse-limit 64
uv run --no-sync python -m ai.precision_observer train \
  --cache data/precision-new --output runs/precision-new \
  --steps 1000 --eval-every 100 --cost-weight 0.1 --seed 42 --selection-mode mixed
uv run --no-sync python -m ai.precision_observer evaluate \
  runs/precision-new/checkpoint.pt --cache data/precision-new \
  --output results/precision-new.json
uv run --no-sync python -m ai.precision_observer runtime \
  runs/precision-new/checkpoint.pt --data data/sciq \
  --core runs/edu-qa/checkpoint.pt \
  --observer runs/semantic-edu-pilot/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt \
  --output results/precision-new-runtime.json
uv run --no-sync python -m unittest discover -s tests
```

60 项测试通过，新增覆盖真实范围交付、重复读取计费、阈值成本校准和未读后缀不进入短读统计量。FineWeb/FineWeb-Edu 继续用于语言核心预训练，见 [训练入口](fineweb-training.md)；它没有现成的观察动作或遗忘标签。后续应在真实检索 development 分布上选择策略、改善检索及硬负例拒答、接入文本工作缓存和版本纠错，并分别验证常识与在线学习。当前没有足够通用智能的证据。

## 按运行分布选择策略

后续保留相同训练数据、优化器、步数和三个种子，将 development 阈值与检查点选择改为只使用真实检索记录。新增 `--selection-mode learned`，现为默认值；`mixed` 保留历史实验的混合分布。检查点及评价报告记录选择模式，旧检查点解释为 mixed。oracle 记录仍参与训练，但不参与此次阈值和模型选择。

同时修正阈值搜索的边界：旧代码以固定 -2 表示全部升级，对取值小于 -2 的置信度规则可能产生搜索效用与实际动作不一致。现在使用最小实际分数的前一个浮点值，测试覆盖无界分数及相同分数的成组动作。独立重评旧 pilot 得到 `results/precision-edu-pilot-corrected.json`；本次修正未改变该检查点的已报告策略结果及混合分布置信度规则结果。不能据此假设其他分数范围的旧校准均正确。

| 真实检索选择 | 选择步数 | EM | 实际升级数 | 证据读取词元 | 读取量比例 | 效用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定短读 | 无训练 | 22.21% | 0 | 49,677 | 52.09% | 0.170011 |
| seed 42 | 1,000 | 22.32% | 3 | 50,401 | 52.85% | 0.170379 |
| seed 43 | 0 | 22.21% | 2 | 50,022 | 52.45% | 0.169649 |
| seed 44 | 600 | 22.55% | 6 | 51,090 | 53.57% | 0.171912 |

seed 43 的最佳检查点是训练前初始化，只校准了阈值，不能称为训练带来的改善。seed 42/44 相对短读分别只修正 1/3 题，另有 2/3 次升级没有改变错误答案；seed 43 的两次升级均无改善。两个种子的效用略高，一个略低，不支持稳定超越固定短读的结论。按真实检索 development 校准的低置信度规则选择不升级，与固定短读一致。

新增同等预期证据预算的随机升级解析对照：在可升级样本上用统一概率，令预期新增词元与实际策略相同，计算已有反事实读结果的期望值，不执行随机运行，不用答案决定概率。三个种子的随机预期 EM 分别为 22.23%/22.22%/22.24%，效用分别为 0.169425/0.169732/0.168867。它是诊断对照，不能作为实际执行的准确率或显著性证据。

升级诊断表明，真实检索 validation 有 613 个可升级问题，其中 18 个完整读取修正短读错误、0 个反向变错、95 个两种读取都正确、500 个都错误。即使依赖正确标签挑选所有有益升级，本轮固定来源与固定读取器的 EM 上界仍只有 24.24%，效用上界 0.186646；这是不可用于推理的离线上界。正确来源 oracle 有 99 个修正和 4 个变错，表明当前主要瓶颈之一是来源检索，单纯升级同一错误来源不够。训练记录的真实检索/正确来源修正数为 585/1,172，不能把训练集的较多收益直接解释为 validation 泛化。

本轮 `runs/precision-real-seed{42,43,44}/checkpoint.pt` 和 `results/precision-real-seed{42,43,44}.json` 保留模型、逐题决策、计费和诊断。三个种子各完成 887 题实际接口调用；`results/precision-real-seed{42,43,44}-runtime.json` 的全部升级动作、EM、F1、读取成本与缓存结果完全一致，源 read log 与计费一致，共享核心/查询器/读取器逐项不变。64 项测试通过。

```bash
uv run --no-sync python -m ai.precision_observer train \
  --cache data/sciq-precision-edu --output runs/precision-real-new \
  --steps 1000 --eval-every 100 --cost-weight 0.1 \
  --selection-mode learned --seed 42
```

当前真实精度动作已实现，但几乎退化为固定短读，尚无可靠的学习收益。下一阶段应优先改善真实来源选择与硬负例证据判断，同时继续保留闭卷常识、在线事实学习、集成遗忘和不同输入端的完整目标。
