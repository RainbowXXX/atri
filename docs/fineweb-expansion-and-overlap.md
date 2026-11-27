# FineWeb 扩充与评估文本重叠

2026-10-18：容量问答训练仍在运行；本页是并行的数据准备和完整性检查，不是新模型能力结果。完整目标仍未达成。

## 已核验的旧缓存

`audit_fineweb_expansion.py` 对旧 `data/fineweb-edu-50k/` 与 `data/fineweb-edu-bpe/` 做了全量实际核验，见 [报告](../results/fineweb-edu-50k-cache-audit.json)。44,904 篇训练文档、5,096 篇验证文档的文本 SHA、哈希划分、唯一性、旧 FineWeb 文档排除、词表文件、每篇每个 BPE token 和末尾 EOS 均通过。训练缓存为 55,220,341 token，验证缓存为 6,182,269 token。

这证明缓存与原始截断文本一致，不证明没有基准污染。

## 发现的重叠

新增 `scan_pretraining_overlap.py` 对以下固定文件的 question、support、ctx 和所有候选文本建立索引，不读取正确标签：

- SciQ development、validation、test。
- PIQA 与 HellaSwag 的现有 1,024 行评分文件。

使用 Unicode NFKC、casefold 和 Unicode 单词切分，查找连续 13 词完全相同的片段，共 287,453 个不同 n-gram。原始 [扫描报告](../results/fineweb-edu-50k-evaluation-overlap.json) 中训练文档有 5 篇匹配，验证有 2 篇匹配。例如储水容器清洗说明与 PIQA 候选重叠、牙科机构建议与 HellaSwag 上下文重叠；也包括水的热量定义和教育文本的通用导语。

匹配不等于模型记住了答案，通用短语可能产生保守误报；没有匹配也不证明语义去污染。5,099 个字段短于 13 词，不受本规则覆盖。每篇只记录第一个匹配，不能据此计算全部受影响的基准题数。

已有容量模型使用过这份原始训练缓存，因此历史和正在进行的容量评分不能声称严格去污染。保留原始数据、检查点、固定训练方案和原始分数，不事后修改当前实验。容量问答评估入口已补上这一限制。

## 实际过滤验证

`filter_pretraining_overlap.py` 检查扫描绑定的来源文件 SHA、匹配位置和文本身份，写入新目录，删除所有命中文档，记录父数据及扫描报告哈希。已生成独立的 `data/fineweb-edu-50k-filter-check/`，保留 44,899/5,094 篇；没有用它训练或替换旧核心。

重新启动独立进程扫描该新目录，训练、验证命中均为 0，见 [重新扫描](../results/fineweb-edu-50k-filter-check-overlap.json)。这仅证明对上述固定文本集合及 13 词规则的过滤有效。

```bash
uv run --no-sync python scripts/audit_fineweb_expansion.py \
  --data data/fineweb-edu-50k --cache data/fineweb-edu-bpe \
  --output results/new-cache-audit.json
uv run --no-sync python scripts/scan_pretraining_overlap.py \
  --data data/fineweb-edu-50k \
  --source data/sciq/development.jsonl --source data/sciq/validation.jsonl \
  --source data/sciq/test.jsonl \
  --source data/benchmarks/piqa-shuffled-1024.jsonl \
  --source data/benchmarks/hellaswag-shuffled-1024.jsonl \
  --output results/new-overlap.json
uv run --no-sync python scripts/filter_pretraining_overlap.py \
  --scan results/new-overlap.json --output data/new-filtered-corpus
```

报告和输出目录必须全新。新增测试覆盖无声 token 损坏、缓存缺失、重新绑定来源哈希后的跨划分重复、旧文档重新进入、标点大小写归一化、忽略标签、字段边界，以及过滤时来源变更拒绝。

## 已启动的新文本准备

新数据进程已成功从 FineWeb-Edu `sample-10BT/001_00000.parquet` 流式读取完成，revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`。实际 250,000 篇、1,031,824,078 字节正文，每篇最多 16,384 字节，输出 `data/fineweb-edu-next250k/`。明确排除 `data/fineweb-20k/` 和 `data/fineweb-edu-50k/` 的所有训练/验证截断文档，共跳过 127 个重复候选；日志为 `/tmp/fineweb-edu-next250k-prepare.log`。

新文本 [完整扫描](../results/fineweb-edu-next250k-evaluation-overlap.json) 命中 28 篇训练、3 篇验证文档；已生成 `data/fineweb-edu-next250k-filtered/`，并在独立进程 [重新扫描](../results/fineweb-edu-next250k-filtered-overlap.json)，两划分均为零命中。

复用原 BPE4096 的编码进程也已成功结束，缓存 `data/fineweb-edu-next250k-bpe/` 包含 224,971 篇/271,808,784 个训练 token、24,998 篇/30,107,129 个验证 token。[全量逐 token 独立审计](../results/fineweb-edu-next250k-cache-audit.json) 已通过，包括排除旧数据、精确去重、来源哈希、哈希划分和全部 EOS；尚未用于新训练。后续可用的 [BF16 预训练路径](bf16-pretraining.md) 已通过实际小模型 CUDA 与断点测试，目标大模型吞吐仍待探测。255 项测试通过。

新分片前部的有界采样不是 FineWeb 全库均匀采样。数据库来源与许可沿用 [FineWeb 文档](fineweb-training.md)，保留原网页权利说明。

7,138 万参数核心目前只完成约 6,554 万目标 token，不能认为已充分训练。更多不同文本可用于检验训练量/多样性不足，但现有结果不保证扩大预训练就能带来正常常识；也不能通过过滤新数据消除旧初始化已经接触过的文本。若需要严格的去污染结论，应使用过滤后数据从头初始化，并扩充短题与语义污染检查。
