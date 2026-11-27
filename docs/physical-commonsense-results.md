# PIQA 物理常识核心训练试验

后续已完成 [8,000 步覆盖与同采样回放对照](physical-coverage-results.md)，得到单种子的 PIQA 任务收益，但没有可靠上下文、跨任务或开放回答改善。下述保留此前 600 步的试验结果。

## 结论

本轮新增 PIQA 官方训练数据准备流程，直接训练共享语言核心，并完成三个优化种子的 600 步试验。PIQA 和 HellaSwag 的固定验证样本均没有稳定改善，基础事实自由回答仍有错误和损伤。在线事实适配仍可运行，但不能替代正常常识能力；完整目标未达成。

这是有限训练量的负面结果，不是 LSTM 或 PIQA 监督不可行的证明。每组只采样 2,400 次训练问题，少于 13,242 个可训练问题，尚未覆盖一轮数据。

## 数据来源与隔离

从发布方 `https://yonatanbisk.com/piqa/data/` 下载 `train.jsonl` 和 `train-labels.lst`，各有 16,113 行；保存为 `data/benchmarks/piqa-official-train.jsonl` 和 `piqa-official-train-labels.lst`。文件 SHA256 分别为 `f805f9c96518d7b59f2f870d90f712457cda949979469d9fa3fd706ce22e0a1a`、`df8ae080c41f02f88e81f6932d425f4b7ee72f433ad552e6a30d45e358e8f8bb`。

`src/ai/prepare_physical.py` 按 casefold 与空白合并后的 goal 排除官方 validation 的所有问题及训练重复项，共删除 1,448 项。剩余问题按 goal 哈希分组，十分之一留作内部 development；训练保留 13,242 条，内部 development 固定抽取 256 条。训练和内部 development 的 goal/source_id 不相交，与全部官方 validation goal 也不相交。未进行语义去污染或 FineWeb 基准去污染。

准备时只读取 validation Parquet 的 goal 列，不读取标签或选项。另在训练之外下载发布方 `valid.jsonl` 和 `valid-labels.lst`，逐条核对已有第三方 Parquet 转存：1,838 个验证问题的文字、两个选项、标签及顺序全部一致。原始验证文件保存在 `data/benchmarks/piqa-official-valid*`，核验报告为 `results/piqa-official-source-audit.json`。核验读取的验证标签只用于检查来源及事后评测，没有进入训练梯度。

数据目录 `data/piqa-supervision/` 的元数据保存全部源文件和准备产物哈希。原始数据的使用条件沿用发布方说明。

## 训练

从 `runs/edu-qa/checkpoint.pt` 的 6,897,408 参数核心开始：宽度 384、4 层残差 LSTM、4096 BPE、RMSNorm、共享 embedding/head、既有有界局部注意力。使用 `ai.train_semantics train` 的通用续写目标，两个选项按平均条件 log probability 排序交叉熵，scale=2，同时正确选项语言 loss 权重 0.1、FineWeb 下一词元回放权重 1。

种子 42/43/44 共享同一已训练初始化，只改变采样及随机过程。各训练 600 步，问题 batch 4，回放 batch 4×256，lr=0.0001；优化所有核心参数。每组采样 2,400 个问题和 614,400 个 FineWeb 预测 token。没有按官方 validation 选择步骤，也没有新增分类头。内部 development 仅在训练前后测量，保存最终模型。

所有 goal 均未截断；训练中 570 个候选续写超过 128 token，内部 development 中 14 个超过。独立 benchmark 保留完整问题及选项。不同种子的 FineWeb 检查窗口随种子变化，只能比较各自前后 loss，不能直接横比种子。

| 种子 | 前 128 条训练准确率（前→后） | 内部 development 准确率（前→后） | FineWeb 固定窗口 loss（前→后） |
| --- | ---: | ---: | ---: |
| 42 | 53.125%→54.688% | 53.516%→53.516% | 4.1650→4.1337 |
| 43 | 53.125%→58.594% | 53.516%→55.078% | 4.3209→4.2921 |
| 44 | 53.125%→64.063% | 53.516%→55.078% | 4.3066→4.2822 |

检查点 `runs/piqa-core-seed{42,43,44}/checkpoint.pt` 为新文件，没有覆盖旧核心或观察器。现有查询/读取器依赖旧核心哈希，不应与新核心随意混用；本轮没有重训或迁移它们。

## 独立 benchmark 评测

继续使用既有 1,024 题 PIQA 和 1,024 题 HellaSwag validation 样本。与训练/内部 development 不相交，但这些样本已经在多轮研究中查看，属于探索性评测，不是最终盲测。两个任务的随机水平分别为 50% 和 25%。

| 核心 | PIQA 总似然 | PIQA token 归一化 | HellaSwag 总似然 | HellaSwag token 归一化 |
| --- | ---: | ---: | ---: | ---: |
| 原核心 | 53.418% | 54.785% | 24.707% | 25.781% |
| PIQA seed 42 | 53.418% | 55.566% | 23.926% | 25.879% |
| PIQA seed 43 | 53.418% | 54.199% | 24.219% | 26.563% |
| PIQA seed 44 | 53.613% | 54.492% | 24.609% | 27.051% |

按训练使用的 token 归一化评分，PIQA 配对修正/回退为 85/77、70/76、66/69，双侧精确 p 为 0.5825、0.6792、0.8634。HellaSwag 对应修正/回退为 39/38、41/33、48/35，p 为 1、0.4160、0.1875。未做多重检验校正；没有稳定的泛化改善证据。其他评分及全部配对记录保存在 `results/piqa-core-audit.json`，不能选择单一最佳评分宣称正常常识。

四个固定自由回答探针中，新核心仍不能正确回答法国首都、摄氏冰点或冰为何漂浮。口渴问题原核心在本次提示下生成 `water`，训练后变成 `water and water`、`waterproof` 或重复 `water`。这是少量定性诊断，不是通用正确率，但说明仅看选择题分数会遗漏生成损伤。完整输出在 `results/generation-piqa-core.json`。

## 在线学习及保存重载

在各新核心上运行 4 个独立 SciQ 会话，每会话 4 条反馈、2 条未反馈问题，数据种子 9001、适配器种子 42，各会话 100 次更新。仅更新隐状态适配器并回放最新反馈，核心参数逐张量未变。三个核心在原格式即时反馈（16）、旧事实保留（12）、合成冲突目标（4）及冲突后其他事实（12）均为 100% EM。

包装格式表现仍较弱：最新反馈 75%–81.25%，冲突后其他事实 75%–83.33%。8 条未反馈问题初始 EM 都为 0，因此不能用其更新后仍为 0 证明没有能力损伤。这只是更新接口与局部学习检查，没有范围门控、可信来源、真实改写或长会话保证。报告为 `results/online-piqa-core-seed{42,43,44}.json`。

另在新进程重载三个实际核心，各评分前 32 条 PIQA 验证题，与完整报告的词元分数完全一致，最大差 0。保存时保留注意力配置和 tokenizer；核心权重确实更新，和原文件不同。配对审计还重新验证目标分组隔离和文件哈希，记录在 `results/piqa-core-audit.json`。

新增两项数据测试覆盖标准化 goal 排除、重复去重、分组隔离、标签行数及合法二选一标签。完整套件 94 项通过。修正了评测报告原先笼统写“没有 PIQA 训练”的措辞：评测器本身不更新标签，但新检查点确有单独的官方 train 监督。

## 复现

发布方原始文件已下载时：

```bash
uv run --no-sync python -m ai.prepare_physical \
  --questions data/benchmarks/piqa-official-train.jsonl \
  --labels data/benchmarks/piqa-official-train-labels.lst --output data/piqa-new
uv run --no-sync python -m ai.train_semantics train \
  --data data/piqa-new --replay-data data/fineweb-bpe \
  --init runs/edu-qa/checkpoint.pt --output runs/piqa-new \
  --steps 600 --seed 42 --lr 0.0001 --score-scale 2 --replay-weight 1 \
  --log-every 100 --save-every 600 --eval-batches 10
uv run --no-sync python -m ai.benchmark_transfer evaluate \
  runs/piqa-new/checkpoint.pt --data data/benchmarks/piqa-shuffled-1024.jsonl \
  --output results/piqa-new.json
uv run --no-sync python -m ai.benchmark_commonsense evaluate \
  runs/piqa-new/checkpoint.pt --data data/benchmarks/hellaswag-shuffled-1024.jsonl \
  --examples 1024 --output results/hellaswag-piqa-new.json
```

数据输出目录需不存在，训练目录需为空；该混合目标尚无断点恢复。报告还有 `runs/piqa-core-seed*/metrics.json`、`results/piqa-core-{baseline,seed42,seed43,seed44}.json`、`results/hellaswag-piqa-{baseline,seed42,seed43,seed44}.json`。

## 下一步

训练量不足和核心知识不足仍是可能原因，当前不能据此证明不可行。下一轮应在内部 development 上检查更充分的数据覆盖，并增加同计算的 FineWeb-only 对照，以区分监督收益和普通续训效应；同时保留基础输出与开放回答评测。若继续只提高训练题准确率而无泛化，应转向容量、tokenizer 与知识预训练的受控试验，而不是把原句事实记忆当作正常常识。多输入、查询精度、来源版本化及可靠在线学习仍需端到端验证。
