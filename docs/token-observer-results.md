# 词元级 LSTM 查询与学习观察精度

## 架构与训练信号

`src/ai/token_observer.py` 新增可训练的 `TokenQuery`。它复用 FineWeb/FineWeb-Edu 语言核心的冻结 BPE embedding，经 RMSNorm、线性投影和 GELU 后输入共享双向 LSTM。隐层宽度为 96；带掩码的注意力池化与投影词元均值拼接，分别经问题头、证据头生成归一化的 128 维向量。可训练参数为 261,089。双向编码只作用于已经交付的问题或已经 ingest 的来源，不读取未来事件。

旧查询器对冻结因果核心的均值/末状态做投影；新查询器可以学习词序编码。训练使用对称的多正例对比损失，同一支持文本对应的多个问题不会互为负例。查询训练不输入答案，只使用问题、支持文本及支持文本身份。训练和 development 来源哈希隔离，validation 另行检查与两者无交集。

`TokenObservedQA.ingest(text)` 将来源存入 `PrecisionTextSource`；`answer(question)` 发出查询向量加精度坐标，读取被检索来源，再由冻结的问题条件化 LSTM 跨度读取器回答。跨度提取和拒答不是自由生成，也不是闭卷常识。FineWeb 负责语言核心预训练，SciQ 提供查询/读取监督；FineWeb 本身没有这些动作标签。

语言核心为 `runs/edu-qa/checkpoint.pt`，读取器为 `runs/span-edu-pilot/checkpoint.pt`。三个查询种子均训练 1,000 步，batch 64，AdamW lr=0.001，temperature=0.07，每 100 步按 development MRR 选择检查点。种子 42/43/44 选中 1,000/1,000/900 步，不按 validation 选择种子。

## 检索与读取结果

SciQ 有支持文本的 train/development/validation 分别为 9,329/1,052/887 题，来源在各自 split 内建立目录，不从其他 split 检索。官方 test 未评测。此前已多次使用 validation，因此结果属于探索性实验。数据来源及许可见 [科学问答训练](qa-training-results.md)。

| 查询种子 | 检索 Top-1 | Top-5 | MRR | 完整读取 EM | 完整读取 F1 | 短读 EM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 64.04% | 80.95% | 0.7196 | 46.34% | 52.20% | 39.68% |
| 43 | 63.92% | 83.77% | 0.7243 | 46.79% | 52.37% | 39.91% |
| 44 | 63.92% | 83.09% | 0.7238 | 45.66% | 51.48% | 39.01% |

拒答计错，EM 分母均为 887。完整读取最多 256 BPE token，短读最多 64。三个种子的完整/短读实际交付量分别为 95,520/48,271、94,714/47,607、95,549/47,997 token。打乱问题后的检索 Top-1 为 0%/0%/0.11%。

同一个冻结读取器配合旧查询器的完整读取 EM 为 24.24%。逐 ID 比较，新查询种子 42/43/44 分别修正 225/228/217 题，同时使原来正确的 29/28/27 题变错。查询架构、训练步数及 batch 均有变化，这是系统版本比较，不能将差距归因于单一部件。旧实验 BM25 检索 Top-1 为 92.45%，配合同一读取器的 EM 为 63.02%；新查询器仍明显落后。

报告为 `results/token-query-seed{42,43,44}.json`，检查点为 `runs/token-query-seed{42,43,44}/checkpoint.pt`。每个种子均完成逐题真实接口调用，实际选择与批量向量评分一致，查询器和读取器参数逐项未变，源 read log 与交付量一致。

## 在新查询器上训练精度策略

固定查询种子 42 和读取器种子 42，重新生成 `data/sciq-token-precision` 缓存。三个精度种子只改变策略训练的随机种子，**不是三套查询/读取组合**。策略架构、成本和反事实标签见 [观察精度实验](precision-observation-results.md)。训练仍混合真实检索与正确来源 oracle，但阈值校准及检查点选择只使用 development 的真实检索记录（`--selection-mode learned`）。

先交付最多 64 token，策略只根据查询向量、短读统计量及来源元数据决定是否请求最多 256 token 的完整重读。计费包含首次短读加完整重读，不将第二次当作免费补全。训练 1,000 步，每 100 步选择；种子 42/43/44 分别选中 400/700/800 步。预设效用为 `EM - 0.1 * evidence_tokens / single_full_read_tokens`。

| 策略种子或基线 | EM | 升级题数 | 证据 token | 相对完整读取 | 效用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定短读 | 39.68% | 0 | 48,271 | 50.53% | 0.346308 |
| 单次完整读取 | 46.34% | 无首次短读 | 95,520 | 100% | 0.363360 |
| 精度 seed 42 | 41.26% | 91 | 65,422 | 68.49% | 0.344136 |
| 精度 seed 43 | 41.38% | 94 | 66,695 | 69.82% | 0.343931 |
| 精度 seed 44 | 40.81% | 44 | 57,391 | 60.08% | 0.348035 |

三个策略分别修正短读错误 14/16/11 题，反向变错 0/1/1 题；另有 77/76/32 次升级在两种读取下都错误。一个策略效用略高于固定短读，两个略低，三个都低于单次完整读取。证据读取量减少不等于策略已学到最优精度。

同等预期证据预算的随机升级解析对照 EM 为 41.03%/41.13%/40.40%，效用为 0.341854/0.341524/0.343940。它使用统一概率匹配预期成本，是已有反事实结果的解析期望，不是实际执行或显著性检验。

当前固定来源的 582 个可升级问题中，完整读取可以修正 62 题、变错 3 题。依赖正确标签挑选升级的离线效用上界为 0.404527，EM 46.67%，词元比例 62.22%；该上界不可用于推理。它说明仍有精度选择空间，也说明重读同一来源不能修复大部分检索错误。

三个策略各完成全部 887 题真实运行。缓存报告 `results/token-precision-seed{42,43,44}.json` 与运行报告 `results/token-adaptive-seed{42,43,44}-runtime.json` 的逐题升级动作、EM、F1、升级率及证据成本均一致。查询器、读取器和策略参数逐项未变，实际来源选择与批量评分一致。运行报告的 read log 包含完整读取、短读、自适应三个评估模式；其总计费等于三个模式的交付量总和。

语言核心 SHA-256 保持为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。缓存及策略校验核心、查询器、读取器和数据文件哈希，以及词表、查询宽度和截断限制。

## 复现

输出目录需为空；以下使用新目录。已有 CUDA PyTorch 环境继续用 `--no-sync`。

```bash
uv run --no-sync python -m ai.token_observer train \
  --core runs/edu-qa/checkpoint.pt --data data/sciq \
  --output runs/token-query-new --steps 1000 --eval-every 100 --seed 42
uv run --no-sync python -m ai.token_observer evaluate \
  runs/token-query-new/checkpoint.pt --data data/sciq \
  --reader runs/span-edu-pilot/checkpoint.pt --output results/token-query-new.json
uv run --no-sync python -m ai.token_observer prepare-precision \
  runs/token-query-new/checkpoint.pt --data data/sciq \
  --reader runs/span-edu-pilot/checkpoint.pt --output data/token-precision-new
uv run --no-sync python -m ai.precision_observer train \
  --cache data/token-precision-new --output runs/token-precision-new \
  --steps 1000 --eval-every 100 --selection-mode learned --seed 42
uv run --no-sync python -m ai.precision_observer evaluate \
  runs/token-precision-new/checkpoint.pt --cache data/token-precision-new \
  --output results/token-precision-new.json
uv run --no-sync python -m ai.token_observer evaluate \
  runs/token-query-new/checkpoint.pt --data data/sciq \
  --reader runs/span-edu-pilot/checkpoint.pt --policy runs/token-precision-new/checkpoint.pt \
  --output results/token-adaptive-new-runtime.json
```

68 项测试通过。新测试覆盖 padding 不变性、向量归一化、冻结 embedding 与循环参数梯度、多正例损失、来源去重、空来源拒答以及短读加完整重读的真实计费。

## 仍未验证

该实验改善的是有证据的检索和跨度读取，未改善或证明闭卷常识。尚无独立问题改写/跨域泛化证据，BM25 仍更强。冻结核心不因查询器的训练而获得这些知识。

精度预算仅计交给读取器的证据 token，完整历史仍预先编码，问题编码、索引、检索和策略开销没有计入；不能解释为总 IO、FLOPs 或延迟减少。当前仍先短读一次，不学习首次观察时机、初始读取预算或换源动作。

在线适配仍只有文本预测上的有限证据，稳定事实纠错未证明；学习遗忘仍是独立合成缓存实验，尚未接入此文本源；图像和音频输入未实现。完整智能目标保持未达成，后续需要分别验证这些能力。
