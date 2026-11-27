# 更充分的预训练能否改善事实问答

后续已完成 [均衡覆盖对照](qa-balanced-coverage-results.md)：同起点和更新数，修复每题/模式曝光改善了原题拟合及部分 SciQ 泛化，但常识与改写仍未达标。

2026-10-18：在 [扩大 FineWeb-Edu 预训练](long-pretraining-results.md) 后，执行匹配的下游问答训练。语言预测降低不保证知识可被问答调用；本轮直接检验训练拟合、验证泛化和证据利用。完整目标仍未达成。

## 训练前固定方案

旧预训练核心 `runs/edu-pretrain/checkpoint.pt` 与长训练核心 `runs/edu-long74/checkpoint.pt` 各接受固定 8,000 步 SciQ 训练。两臂都增加初始零输出的 256-token、6 头局部注意力，成为 6,897,408 参数的 LSTM 核心。新增注意力参数使用相同 seed；已有语言参数不同。没有继承问答训练权重或从问答验证分挑选初始化。

两臂 seed 75、batch 8、AdamW lr 0.0002、clip 1，每条训练问题在存在 support 时以 0.5 概率带证据。FineWeb 回放每步 4×256 目标 token、loss 权重 0.5。各 64,000 次问题曝光、8,192,000 个 FineWeb 回放目标 token。只读取 SciQ train 进行梯度训练，开发集仅报告 loss；最终使用固定最后一步检查点。

比较检验的是长预训练阶段的整体下游作用，不能将差异单独归因于其新增词元数或学习率衰减。官方验证已在历史研究查看，不是密封测试；FineWeb 未做完整语义去污染。

```bash
uv run --no-sync python -m ai.qa train \
  --init runs/edu-pretrain/checkpoint.pt --output runs/qa-pretrain75-base \
  --steps 8000 --batch-size 8 --replay-batch-size 4 --seq-length 256 \
  --lr 0.0002 --replay-weight 0.5 --grounded-rate 0.5 \
  --attention-window 256 --attention-heads 6 --seed 75 \
  --log-every 1000 --save-every 2000 --device cuda
```

长训练臂只将初始化改为 `runs/edu-long74/checkpoint.pt`、输出改为 `runs/qa-pretrain75-long`。各路径需使用新的输出目录。

固定评估训练原题 128 条、开发题 256 条和全部 SciQ validation 1,000 条，在闭卷、正确证据、乱序证据三种条件生成答案，统一 max_answer=32、等长生成批次上限 32。原题指标仅衡量拟合，不是常识泛化；正确证据指标也不是闭卷常识。另评估历史 PIQA/HellaSwag 各 1,024 题，比较原上下文、空上下文和错配上下文，并记录四条基本事实问答。

```bash
uv run --no-sync python scripts/evaluate_qa_pretraining_transfer.py \
  --base runs/qa-pretrain75-base/checkpoint.pt \
  --long runs/qa-pretrain75-long/checkpoint.pt \
  --output results/qa-pretrain75
```

## 完成结果

两臂均完成固定 8,000 步，单臂报告墙钟约 653.8 秒（两组并发运行，不视为单独 GPU 吞吐率）。开发集答案 loss 为对照 2.44398、长预训练 2.33738，但自由生成泛化没有可靠改善。

| 自由生成 EM | 对照 | 长预训练 |
| --- | ---: | ---: |
| 训练原题闭卷（128） | 67.97% | 73.44% |
| 训练正确证据（120） | 70.83% | 77.50% |
| 训练乱序证据（120） | 43.33% | 57.50% |
| 开发闭卷（256） | 8.98% | 9.77% |
| 开发正确证据（227） | 10.57% | 12.33% |
| 验证闭卷（1,000） | 7.10% | 6.40% |
| 验证正确证据（887） | 9.81% | 10.03% |
| 验证乱序证据（887） | 4.06% | 5.30% |

验证闭卷候选独有正确 31 题、对照独有正确 38 题，配对精确 p=0.470；正确证据为 42/40，p=0.912。训练原题闭卷为 20/13，p=0.296。多个指标、历史公开验证且仅一个下游 seed，p 值未校正多重比较。训练拟合提高没有成为验证泛化收益；正确证据与乱序证据均有差距，但绝对回答能力仍低。

| 常识验证（各 1,024） | 对照 | 长预训练 |
| --- | ---: | ---: |
| PIQA 原始 / token 归一化 | 52.54% / 54.00% | 51.27% / 53.42% |
| PIQA 空上下文，原始 / token | 52.54% / 53.03% | 53.13% / 54.88% |
| PIQA 错配上下文，原始 / token | 51.46% / 53.61% | 52.34% / 55.86% |
| HellaSwag 原始 / token 归一化 | 24.32% / 25.00% | 25.00% / 26.17% |

四条基本事实问答两臂都没有正确回答。长预训练对于法国首都回答 `global`，对于冰点回答 `at every crop`。这不是正常常识；空/错配问题也不能支持正确语境利用。

## 两条训练事实的诊断

诊断问题与代理编写的改写在查看本轮输出前固定，只评分，没有用于训练。每模型分别原句和改写单题生成，不与上表按批次的训练原题指标混用。

| 训练来源、问法 | 对照回答 | 长预训练回答 |
| --- | --- | --- |
| `train:138` 水的沸点与冰点，原题 | cartilage | freezing point |
| 同题改写，保留两个温度的回答要求 | freezing rainfall | freezing point |
| `train:10697` 冰比液态水少什么，原题 | density | dense |
| 同题改写：“When ice is compared with liquid water, it is less what?” | precipitation | water |

训练参考答案分别为 `100 degrees c and 0 degrees c`、`dense`。对照的 `density` 与正确概念相关，严格 EM 判错不表示完全没有该概念；保留原始输出供检查。长预训练能答对冰的原题，但改写失败，仅是一例局部迁移失败，不是总体能力估计。

**实际交付范围改变了失败解释。** 独立重建两组相同采样后，水的沸点与冰点仅在第 249 步以带证据形式出现一次，闭卷曝光为零；冰的原题有七次闭卷曝光，无带证据曝光，最后一次在第 5,788 步。因此不能把前一条闭卷回答失败当作充分训练后仍无法拟合的证据。均匀有放回抽题加随机模式没有保证每条事实及每种模式的覆盖。

逐步曝光记录在 `training-fact-exposure.json`；另保留训练问题的关键词筛查 `results/qa-pretrain75-probe-coverage.json`。关键词命中不保证事实覆盖，也不检查 FineWeb 全部预训练知识。例如该训练问题筛查没有 France/Paris，但不能据此认定预训练中没有法国首都。

## 独立复核与下一步

239 项实现测试通过。`results/qa-pretrain75/audit.json` 全部通过：两组配置/形状/数据哈希匹配（只允许初始权重和输出不同），问题、模式、FineWeb 回放和 CPU/CUDA RNG 相同。独立重建 64,000 次问题抽样，覆盖 10,377/10,389 个训练问题，其中带证据 28,747 次；没有保证每条问题的每种模式都曝光。每臂 8,192,000 个 FineWeb 目标 token。

独立重载每模型 3,852 条训练/开发/验证回答，共 7,704 条，以及所有常识候选分数和 16 个定性探针输出，均完全一致。候选分数 PIQA 共 12,288 个、HellaSwag 共 24,576 个，含重复上下文条件，不是独立样本数。审计检查参数不变、标签及统计，也核对优化器步数；未完整重演训练参数更新。

```bash
uv run --no-sync python scripts/audit_qa_pretraining_transfer.py \
  --report results/qa-pretrain75/summary.json --output results/qa-pretrain75/audit.json
```

未替换已有在线观察会话核心。下一步应控制问题/模式的训练覆盖，区分少量曝光、事实拟合和语义迁移，再检验可靠常识；不能把本次采样下的失败直接视为 LSTM 架构不可行。完整目标仍保留推理期学习、多输入及自主查询。

