# 中文语料与 LSTM 预训练 pilot

## 数据来源

使用 HuggingFace `HuggingFaceFW/fineweb-2` 的 `cmn_Hani`（普通话、汉字）过滤子集，固定 revision `af9c13333eb981300149d5ca60a8e9d659b276b9`。FineWeb 2 数据集卡声明数据库许可为 ODC-BY 1.0；网页正文仍可能受原站点权利约束，发布或再分发时需保留来源与权利说明。FineWeb 2 报告该语言脚本有约 6.36 亿篇文档、约 543 GB 文本，因此可以从 Parquet 分片做有界采样，不必下载全量数据。

当前样本从 `data/cmn_Hani/train/000_00000.parquet` 前部扫描，最多 50,000 行、最多保留 30,000 篇，每篇最多 8 KiB，原文预算 100 MB。实际保留 30,000 篇，哈希划分为 26,978 train、3,022 validation，原文约 90.5 MB。固定分片前部不是全库均匀样本；数据类型含新闻、小说、问答、论坛与 SEO 内容，人工抽样发现内容质量不均。

词表只在 train 拟合，独立使用 8,192 项 byte-level BPE，不复用英文词表。缓存为 23,678,226 train token 和 2,661,602 validation token。中文小样本 pilot (`data/fineweb2-zh-pilot`, `data/fineweb2-zh-bpe-pilot`) 先验证了源、分词器和中文 round-trip；后续 30K 样本用于正式 pilot。哈希划分确保整篇文档不跨集合，但不构成基准去污染证明。

## 训练结果

从头训练 512 宽、4 层、8K 词表的 LSTM（12,601,856 参数），BF16、batch 8、sequence 512、20,000 步，共 81,920,000 个目标 token。RTX 5070 上训练约 854 秒，运行在 `tmux` 会话 `zh_fineweb2`。检查点和指标位于 `runs/fineweb2-zh-30k-pilot/`；日志及退出状态在 `results/fineweb2-zh-30k-pilot.log` 和 `results/fineweb2-zh-30k-pilot-exit.txt`。退出码 0。

固定验证窗口 token loss 从初始化的 9.110 降至 4.373，说明模型学会了中文文本局部统计。在线预测适配 loss 从 4.748 降到 4.706，幅度很小，不代表稳定事实反馈学习。最终自由续写仍会重复或主题跳跃，例如“春天来了”可混入博彩 SEO 内容；“中国的首都是”会重复错误的日本相关片段，“水在零摄氏度时”也不能可靠回答。因此这个 pilot 证明中文语料、独立词表、训练和 checkpoint 加载管线可运行，不证明中文常识或助手能力。

同一 GPU 和架构在更多训练数据之前不宜仅延长步数：此 pilot 的验证 loss 仍缓慢下降，但训练样本不足以支撑 1,260 万参数模型可靠泛化，扩大到 FineWeb 2 更广分片并做质量抽样、独立留出评估后再判断容量。若目标是交互问答，之后还需要中文指令/问答监督；纯网页下一 token 训练不会自动学出对话格式。

## 复现

```bash
uv run --no-sync ai-fineweb prepare \
  --dataset HuggingFaceFW/fineweb-2 --config cmn_Hani \
  --revision af9c13333eb981300149d5ca60a8e9d659b276b9 \
  --data-file 'https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/cmn_Hani/train/000_00000.parquet' \
  --documents 30000 --max-scan 50000 --max-bytes 100000000 \
  --max-document-bytes 8192 --output data/fineweb2-zh-30k

uv run --no-sync python -m ai.subword prepare \
  --data data/fineweb2-zh-30k --output data/fineweb2-zh-30k-bpe \
  --vocab-size 8192 --max-input-bytes 120000000

uv run --no-sync python -m ai.subword train \
  --data data/fineweb2-zh-30k-bpe --output runs/fineweb2-zh-30k-pilot \
  --width 512 --layers 4 --steps 20000 --schedule-steps 20000 \
  --warmup-steps 500 --min-lr-ratio 0.1 --lr 0.0005 --seed 2026 \
  --precision bf16 --device cuda --batch-size 8 --seq-length 512 \
  --eval-every 1000 --eval-batches 20 --save-every 1000 --log-every 500

uv run --no-sync python -m ai.generate \
  runs/fineweb2-zh-30k-pilot/checkpoint.pt --prompt '中国的首都是' \
  --length 80 --temperature 0.7
```

Fresh output directories are required. The old English `diverse82` weights cannot be used with this Chinese tokenizer because token IDs have different meanings.
