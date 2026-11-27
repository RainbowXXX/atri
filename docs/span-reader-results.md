# 问题条件化 LSTM 证据读取

## 架构与实现

前一轮 [自然问题观察实验](semantic-observer-results.md) 中，即使给出正确证据，自由生成 EM 也只有 10.82%。本轮增加 `src/ai/span_reader.py`，检验问题条件化读取能否改善证据理解。

读取器沿用教育组语言核心的冻结 BPE embedding，另外训练共享的双向 LSTM 问题/证据编码器、RMSNorm 跨注意力、乘积/差分融合、残差双向 LSTM 和起止位置头。独立无跨度头决定是否拒绝提取。约 631,780 个可训练参数；原语言核心不更新。它是新的 LSTM 读取模块，不是重新训练语言核心，也不替代闭卷常识训练。

答案只能从已经观察的文本中提取连续跨度，最多 24 BPE token。推理输入只有问题和证据，没有候选答案或正确答案标签。双向读取发生在完整证据被消费之后，不访问未来环境事件。标签用原文字符位置对齐完整 BPE token，包含重复出现的正确跨度，采用多正样本边缘似然损失；不能对齐的样本保留并训练无跨度，未将验证集筛成仅可提取问题。

`EvidenceReader.read(question, observed_text)` 是独立读取入口；`ObservedQA` 组合上一轮的 `TextObservationController`，通过 `ingest(text)` 显式消费文本，再由 `answer(question)` 发出查询向量、读取选中的证据并提取答案。空历史返回拒答，来源索引和置信分数保留。当前只读 Top-1，读取预算、观察时机和精度尚未由模型自主控制，文本缓存驱逐也未接入。

## 训练与选择

SciQ train 9,329 个有证据问题，其中 8,248 个可在最多 256 token 的证据中对齐答案；其余保留。development 1,052 个问题。问题最多 96 token。每个训练样本以 25% 概率替换为随机不匹配证据，排除同一来源和明显包含答案的片段。这些随机错配不等于经逻辑验证的不可回答问题，尤其不能代表语义接近的硬负例。

每个种子 2,000 步、batch 16、width 96、dropout 0.1、AdamW lr=0.001，每 200 步评估完整 development。只在 development 校准跨度分数相对无跨度分数的阈值，以“正确支持问题 EM 与错配证据拒答率的均值”选择检查点，不把支持问题的拒答算作正确。种子 42/43/44 分别选择 2,000/2,000/1,800 步。种子 42 阈值 -2.7489，43 为 -9.2863，44 为 -1.5919；不同阈值不能当作可直接比较的概率。

训练和检查点选择不使用官方 validation/test 标签，test 未评测。验证检查监督 split 文件哈希与支持文本哈希隔离；读取器保存 tokenizer、初始核心和训练数据哈希。SciQ 许可为 CC BY-NC 3.0，来源见 [问答训练](qa-training-results.md)。多轮使用同一 validation 属于探索性研究，不能当作一次性盲测。

## 独立验证

完整 887 个有证据 validation 问题全部保留，其中 89.85% 可直接对齐字面答案。所有读取器使用同一 seed 42 查询观察器的候选选择，BM25 同样沿用上一轮；下面是校准后 EM，分母始终为 887，拒答计为错误。

| 读取方式 | seed 42 | seed 43 | seed 44 |
| --- | ---: | ---: | ---: |
| 正确证据 oracle | 64.49% | 65.50% | 63.36% |
| 学习查询 Top-1 | 24.24% | 25.14% | 24.80% |
| BM25 Top-1 | 63.02% | 64.15% | 61.56% |
| 乱序问题检索到的证据 | 0.00% | 0.00% | 0.00% |

原自由生成在同题、同源选择上的 oracle/学习查询/BM25 EM 为 10.82%/8.12%/10.82%。seed 42 新读取器相对自由生成的逐题修正/变错数为 oracle 493/17、学习查询 181/38、BM25 483/20；双侧配对精确 p 分别约 1.42e-122、1.63e-23、2.40e-116。属于探索性检验，未做多重比较校正；新模块使用额外参数和跨度监督，不能将改善单独归因于某个层或宣称优于所有语言模型。

seed 42 oracle/学习查询/BM25 F1 为 73.13%/27.90%/71.30%，回答覆盖率为 92.67%/43.74%/93.12%。不启用拒答时 oracle EM 为 65.50%，仍低于字面答案可提取比例。学习查询的整体效果受 Top-1 33.48% 的检索瓶颈限制。

固定原证据、打乱问题后，seed 42 的校准 EM 降至 0.68%，回答覆盖率 2.03%；强制提取时 EM 仍有 23.56%，说明存在证据内答案位置/内容偏置。该消融对原问题答案评分，并不把乱序问题看成正确提问，不证明所有形式的语义理解。

## 拒答局限

随机不匹配证据的拒答率在三个种子上为 98.53%/98.53%/98.99%，但这不能证明可靠拒答。seed 42 在学习查询选出的 568 个无字面答案跨度样本上仍有 16.55% 接受提取；BM25 的 110 个无字面跨度样本有 68.18% 接受提取，seed 43 更达 84.55%。这里的“无字面跨度”可能包含释义或截断，不等于语义上绝对无答案，但当前跨度读取器的拒答显然不能仅用随机错配结果来保证。

后续需要训练/评估语义接近的错误证据、明确的不可回答问题、版本化纠错和缺失信息的重新观察。高 EM 只证明科学证据提取改善，没有闭卷常识达标、事实长期学习或多模态能力证据。

四个手写诊断在明确提供答案文本后，seed 42 返回 Paris、zero、water、less dense。它们没有用于训练或选择模型，也不是独立常识基准；正确答案已经在输入证据中，不能据此宣称模型知道这些事实。

## 实际运行与复现

`results/span-edu-runtime.json` 记录完整 887 题的真实组合接口调用：先逐篇读入证据，再逐题编码自然问题、发出向量查询、读取所选文本并提取答案。检索 Top-1 33.48%，EM 24.24%，F1 27.90%，与批量评估一致；共享核心每个张量逐项完全未变。运行时没有把答案或目标来源传入推理接口。数据和三个检查点的 SHA-256 随报告记录。

读取结果在 `results/span-edu-{pilot,seed43,seed44}.json`，保存逐题跨度、分数、是否可提取、各对照条件及校准阈值。检查点在 `runs/span-edu-{pilot,seed43,seed44}/checkpoint.pt`。

```bash
uv run --no-sync python -m ai.span_reader train \
  --core runs/edu-qa/checkpoint.pt --data data/sciq \
  --output runs/span-new --steps 2000 --seed 42
uv run --no-sync python -m ai.span_reader evaluate \
  runs/span-new/checkpoint.pt --data data/sciq \
  --retrieval-report results/semantic-edu-full.json \
  --output results/span-new.json
uv run --no-sync python -m ai.span_reader runtime \
  runs/span-new/checkpoint.pt --core runs/edu-qa/checkpoint.pt \
  --observer runs/semantic-edu-pilot/checkpoint.pt --data data/sciq \
  --output results/span-new-runtime.json
```

57 项测试通过，覆盖跨度对齐/截断、合法位置与长度、padding 一致性、答案标签不影响推理、无跨度梯度、冻结 embedding、阈值校准和显式读取接口组合。完整目标仍未达成；下一步优先处理硬负例拒答和精度/成本选择，同时保留闭卷常识与学习遗忘的独立要求。
