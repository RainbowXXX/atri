# 短故事课程与 FineWeb 匹配对照

## 训练前固定方案

目的：检验简单叙事课程能否改善小型 LSTM 的通用生成和独立常识判断。
此阶段不替换 `runs/edu-qa/checkpoint.pt` 的规范核心，也不复用与其绑定的观察器权重。

- 初始化：规范核心，SHA256 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`。
- 数据：TinyStories 官方 train 首个 parquet 分片的前 30,000 个唯一故事，以及官方 validation 前 2,000 个唯一故事。先取验证，排除训练中的完全重复文本；不是均匀抽样。
- 固定来源：`roneneldan/TinyStories` revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`，CDLA-Sharing-1.0。它是 GPT-3.5/GPT-4 合成故事 parquet，不能称为单独的 V2-GPT4 数据。
- 沿用冻结的 4,096 BPE 词表，训练与验证不得有完全重复文本或编码文档。
- 候选：每个 128 token 窗口以 0.25 概率采 FineWeb，否则采故事。等长窗口使实际窗口比等于实际训练 token 比；报告实际比率。
- 对照：只用 `data/fineweb-bpe`。两臂同初始化、seed 42、8,000 步、batch 8、sequence 128、AdamW lr 0.0005、梯度裁剪 1；每臂 8,192,000 个训练目标 token。
- 主评估：冻结 PIQA 1,024 题和 HellaSwag 1,024 题，原上下文和空上下文；PIQA 补充乱序上下文。报告 total/byte/token 评分，不通过挑选评分方式宣称成功。
- 辅评估：固定窗口种子的故事/FineWeb 验证 loss，固定常识问题和故事开头的贪婪自由生成。语言 loss 和叙事风格不是智能达标指标。
- 断点恢复必须保持模型、优化器、采样 RNG、来源计数和语料/比例指纹；单源旧检查点仍可恢复。

训练实现：`src/ai/subword.py` 的 `--replay-data`、`--replay-fraction`。故事准备：`python -m ai.stories`。
完整数据来源和文件校验值保存在 `data/tinystories-30k/metadata.json`，词元缓存来源校验值保存在 `data/tinystories-bpe/metadata.json`。

## 复现实验

```bash
uv run --no-sync python -m ai.stories --endpoint https://hf-mirror.com --output data/tinystories-new
uv run --no-sync python -m ai.subword prepare --data data/tinystories-new --output data/tinystories-new-bpe --tokenizer data/fineweb-bpe/tokenizer.json
uv run --no-sync python -m ai.subword train --data data/tinystories-new-bpe --replay-data data/fineweb-bpe --replay-fraction 0.25 --init runs/edu-qa/checkpoint.pt --output runs/story-new --steps 8000 --batch-size 8 --seq-length 128 --lr 0.0005 --eval-batches 100 --online-episodes 20 --log-every 1000 --save-every 2000
uv run --no-sync python -m ai.subword train --data data/fineweb-bpe --init runs/edu-qa/checkpoint.pt --output runs/story-control-new --steps 8000 --batch-size 8 --seq-length 128 --lr 0.0005 --eval-batches 100 --online-episodes 20 --log-every 1000 --save-every 2000
uv run --no-sync python -m ai.story_evaluation runs/story-new/checkpoint.pt --label candidate
uv run --no-sync python -m ai.story_evaluation runs/story-control-new/checkpoint.pt --label control
uv run --no-sync python -m ai.story_evaluation runs/edu-qa/checkpoint.pt --label base
uv run --no-sync python -m ai.story_comparison
```

评估命令会覆盖对应 label 的报告，应为新实验选择新输出目录。
来源 README 已保存为 `data/tinystories-30k/SOURCE_README.md`，样本沿用源数据的 CDLA-Sharing-1.0 许可。
`results/story-window-coverage.json` 记录完整窗口覆盖：训练故事 29,593/30,000 可用，验证故事 1,966/2,000 可用，短文不参与这个 128 token 窗口实验。FineWeb 对应训练 17,292/18,117、验证 1,802/1,883 可用。

新增混合采样测试验证逐参数连续/恢复完全一致、来源计数一致和修改回放比例被拒绝；故事测试验证官方划分、跨划分排重和非空输出保护。

## 实际结果

两臂均为 6,897,408 参数、8,000 步、8,192,000 个目标 token。候选实际窗口故事 47,825、FineWeb 16,175，即 74.73%/25.27%；对照 FineWeb 64,000 个窗口。候选约 99.7 秒、对照约 106.9 秒，运行中并行进行部分评估，墙钟时间不是独立性能基准。

| 固定验证指标 | 初始化 | 故事 + FineWeb | FineWeb 对照 |
| --- | ---: | ---: | ---: |
| 故事 token loss | 4.0311 | 2.1061 | 3.7593 |
| FineWeb token loss | 4.3238 | 4.3560 | 4.1200 |
| PIQA 原上下文 total / byte / token 准确率 | 53.42 / 54.39 / 54.79% | 51.95 / 52.44 / 53.13% | 54.39 / 54.10 / 53.71% |
| PIQA 空上下文 total / byte / token 准确率 | 52.15 / 54.39 / 53.52% | 52.25 / 52.64 / 52.34% | 53.91 / 54.69 / 53.71% |
| PIQA 错配上下文 total / byte / token 准确率 | 52.44 / 53.32 / 53.03% | 52.73 / 52.64 / 52.54% | 54.10 / 54.79 / 54.20% |
| HellaSwag 原上下文 total / byte / token 准确率 | 24.71 / 25.88 / 25.78% | 24.61 / 27.15 / 25.59% | 25.20 / 26.56 / 27.93% |
| HellaSwag 空上下文 total / byte / token 准确率 | 24.71 / 25.00 / 25.49% | 24.02 / 25.10 / 23.73% | 24.71 / 26.27 / 24.32% |

两个常识样本各 1,024 题，随机基线分别为 50% 和 25%。评估只评分，不用这些题的标签更新模型。
候选相对对照的 PIQA total 差为 -2.44 个百分点，配对近似 95% 区间 [-4.93, +0.04]、精确 McNemar p=0.0646；token 差为 -0.59 个百分点，p=0.729。
HellaSwag token 差为 -2.34 个百分点，区间 [-4.76, +0.07]、p=0.0687。没有优于对照的可靠证据；只有一个训练种子，多项描述比较没有做多重校正。
FineWeb 对照的 HellaSwag token 原/空上下文差为 +3.61 个百分点、p=0.00215，但原上下文只有 27.93%，依然不足以说明正常常识。

固定自由生成仍不可靠。候选把法国首都答成 “Francesca”，地球问题输出 “The Waterfall Firefalls” 后重复，喝水问题输出骨头相关文字。
故事开头较像叙事文本，但道路问题继续重复，未形成可靠解释。这些输出完整保存在 `results/story-{base,candidate,control}-generation.json`，不按挑选的好例子评分。

这是叙事文本预测改善与网页预测退化的取舍，未得到常识或自由回答改善证据，不能据此认定 LSTM 架构整体不可行，也不能宣称完整智能目标完成。
继续保持 `runs/edu-qa/checkpoint.pt` 为规范核心；新的故事核心没有迁移旧观察器/读取器。
整个系统的自然改写迁移、稳定在线纠错、自主首次观察时机、学习驱逐优势和多模态输入依然未达标。

## 结果文件与验证

- 检查点：`runs/story-curriculum/checkpoint.pt`、`runs/story-fineweb-control/checkpoint.pt`，各有每 2,000 步保存的 `latest.pt` 及完整训练配置/历史。
- 固定评估：`results/story-{base,candidate,control}-*.json`；配对分析及全部输入报告 SHA256：`results/story-comparison.json`。
- 候选训练报告最初误将来源计数字典多嵌套一层，仅展平了 `metrics.json`，没有改动计数、权重、训练或分数；前后报告哈希见 `results/story-metadata-fix.json`。
- 完整测试 128 项通过，包括连续/恢复权重完全一致及配对报告 ID/标签一致性保护。

独立进程重载三个核心通过：30 个固定自由生成输出完全一致，6 项语料验证损失复现一致，规范核心 SHA256 保持不变。报告见 `results/story-reload-audit.json`。此核验覆盖生成与语料损失，常识评分本轮没有独立重算，配对分析只校验其逐题 ID/标签对应关系。

```bash
uv run --no-sync python -m ai.story_audit
uv run --no-sync python -m unittest discover -s tests
```
