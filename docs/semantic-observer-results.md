# 自然问题向量观察实验

## 实现与边界

`src/ai/semantic_observer.py` 实现自然问题驱动的文本观察控制器。冻结 `runs/edu-qa/checkpoint.pt`，从残差 LSTM 的真实词元隐状态提取均值和最后状态，再用独立的问题/证据投影生成归一化查询与索引向量。训练使用双向、多正样本对比损失：共享支持文本的问题互为正样本，不当作负例。没有把问题答案输入检索器。

`TextObservationController.ingest(text)` 显式消费证据，再由 `observe(question, budget)` 通过 LSTM 编码自然问题并发出查询向量。`SemanticTextSource` 只索引已追加的证据，返回原文及索引和相似度，未追加文本无法读取。这是与原文前缀检索不同的训练任务，但原始问题可能与证据大量共享词汇，不能据此断言掌握语义改写或推理。

当前 budget 是调用者指定的片段数量，尚未学会自行决定读取时机、源或精度；向量扫描全部已读索引，保留全部原文，也没有学习驱逐。现有文本适配器提供真实运行入口，不等于视觉/音频输入已实现。

## 数据与训练

SciQ 非空支持文本：train 9,329 题、development 1,052 题、官方 validation 887 题。支持文本规范化哈希检查三个 split 两两不重叠。训练及检查点选择只使用 train/development；官方 test 没有编码或评测。SciQ 许可 CC BY-NC 3.0，来源及预处理见 [问答实验](qa-training-results.md)。

问题最多 96 个 BPE token，证据最多 256 个；特征宽 768，查询宽 128。冻结核心 SHA-256 为 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。缓存 `data/sciq-semantic-edu/metadata.json` 记录核心、tokenizer 序列化、数据和特征哈希；这里 tokenizer 哈希针对内存序列化，不与原始 tokenizer 文件的逐字节哈希混用。

每个种子训练 2,000 步，batch 128，AdamW lr=0.001、weight decay=0.01、temperature=0.07，每 100 步评估 development，以最高 MRR 选择检查点。种子 42/43/44 分别选中 700/800/700 步，继续训练后开发集指标下降，没有按 validation 选择模型。

## 独立检索与运行时评估

验证时先显式读入全部 887 个候选证据，再提出问题。正证据也在候选库中，但对应关系不提供给控制器；所有方法读取相同截断文本。这个设置衡量已读历史检索，不是未知网页发现或开放互联网问答。

| 检索器 | Top-1 | Top-5 | MRR |
| --- | ---: | ---: | ---: |
| 学习查询，seed 42 | 33.48% | 55.47% | 0.4391 |
| 学习查询，seed 43 | 34.39% | 56.14% | 0.4455 |
| 学习查询，seed 44 | 32.92% | 56.14% | 0.4386 |
| 冻结 LSTM 特征余弦 | 26.94% | 42.28% | 0.3456 |
| BM25 | 92.45% | 97.29% | 0.9462 |
| 乱序问题，seed 42 | 0.00% | 0.56% | 0.0073 |

三个种子均改善冻结特征检索，但明显弱于词汇检索。没有独立改写或领域外评估，不能声称学习投影已取代 BM25。

seed 42 的全部 887 个问题通过实际文本接口重新编码，选择结果与缓存评分完全一致。全部运行时证据索引与缓存最大绝对误差为 0.0000967；GPU 循环核在不同 batch 大小时存在浮点差异，检查容差为 atol=0.0002、rtol=0.0001。运行时先编码真实证据而非加载答案；语言核心各张量逐项完全未变。

## 检索后的自由问答

沿用冻结 LSTM 的 QA 提示及最多 24 token 的贪心生成；以下均为同一组 887 题，仅 seed 42 做完整自由生成。

| 证据来源 | EM | F1 |
| --- | ---: | ---: |
| 学习查询 Top-1 | 8.12% | 11.15% |
| BM25 Top-1 | 10.82% | 14.37% |
| 正确证据 oracle | 10.82% | 14.52% |
| 乱序问题检索 | 6.09% | 8.59% |
| 闭卷 | 7.67% | 10.65% |

学习检索相对闭卷修正 21 题、变错 17 题，配对双侧精确 p=0.6271，没有充分改善证据；相对乱序修正 34/变错 16，p=0.01535；相对 BM25 修正 5/变错 29，p=0.00003856。检验为探索性，未做多重比较校正，不作因果推断。即使给出正确证据也只有 10.82% EM，说明阅读/生成能力仍是关键瓶颈。完整目标没有达成。

报告 `results/semantic-edu-full.json` 保存逐题检索/生成记录、证据哈希、检查点哈希和运行时检查。另两个种子见 `results/semantic-edu-seed43.json`、`results/semantic-edu-seed44.json`。早期 `semantic-edu-pilot.json` 仅有 100 题缓存原型结果，应以完整运行时报告为准。

## 复现

```bash
uv run --no-sync python -m ai.semantic_observer prepare \
  --data data/sciq --core runs/edu-qa/checkpoint.pt \
  --output data/sciq-semantic-new
uv run --no-sync python -m ai.semantic_observer train \
  --features data/sciq-semantic-new --output runs/semantic-new \
  --steps 2000 --seed 42
uv run --no-sync python -m ai.semantic_observer evaluate \
  runs/semantic-new/checkpoint.pt --features data/sciq-semantic-new \
  --data data/sciq --core runs/edu-qa/checkpoint.pt \
  --qa-examples 887 --output results/semantic-new.json
```

全套 51 项测试通过；新增检查覆盖 padding 因果特征一致性、共享证据正样本、未追加证据不可读取、运行时文本查询及共享权重不变。后续优先改善证据理解，并引入独立改写问题、缺失证据拒答、学习观察精度和文本缓存驱逐；不能将当前检索收益当作正常常识。
