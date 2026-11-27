# 每条问题及输入模式的均衡覆盖

后续 [第二种子与保持复核](qa-coverage-replication-results.md) 中验证收益明显缩小，第一种子的大幅改善未稳定复现；语言遗忘与改写失败仍在。因此保留为可选实验，不作为已解决常识的方案。

2026-10-18：针对 [长预训练后的问答迁移](qa-pretraining-transfer-results.md) 中实际曝光不足的问题，加入可恢复的成轮采样。目标仍是正常常识、推理期学习、多输入和自主查询，不能以训练原题答对代替完整目标。

## 机制与固定方案

`ai.qa train --qa-sampling paired_epochs` 在每轮中为每个训练问题建立两个事件：有 support 的问题一次闭卷、一次带证据；没有 support 的问题两次闭卷。事件全体随机打乱后无放回读取，完整消耗再进入下一轮。默认 `iid` 路径保持原有随机抽题和随机模式。

该选项要求 `grounded-rate=0.5`，保留原随机路径的预期模式混合。它保证完整轮次的每题/模式覆盖，不保证部分轮次或每个 batch 的比例。模式计数的变化、顺序和重复间隔也是干预的一部分，不能将差异单独归因于最低覆盖。

checkpoint 保存事件排列、游标、轮次和独立 QA RNG，并校验采样策略及数据哈希。恢复不重新打乱剩余事件；默认检查点可照常加载和续训，拒绝在恢复时切换采样策略。242 项测试通过，包括每轮覆盖、缺支持文本、任意游标/跨轮边界恢复、损坏状态拒绝，以及真实 CPU 训练恢复后的权重和优化器状态完全一致。

候选从 `runs/edu-long74/checkpoint.pt` 初始化，保持上一轮长预训练臂的所有训练参数：seed 75、8,000 步、batch 8、lr 0.0002、FineWeb 回放 4×256、权重 0.5、256-token/6 头局部注意力。只改变采样策略。对照复用已审计的 `runs/qa-pretrain75-long/checkpoint.pt`；无需再次随机训练对照。

每臂 64,000 次问题曝光、8,192,000 个 FineWeb 回放目标 token。SciQ train 有 10,389 题，一轮 20,778 个事件；候选计划完整经过三轮，另有 1,666 次曝光。因此所有带证据的题至少三次闭卷、三次证据曝光；不代表事实已充分学会。

```bash
uv run --no-sync python -m ai.qa train \
  --init runs/edu-long74/checkpoint.pt --output runs/qa-coverage75-epochs \
  --steps 8000 --batch-size 8 --replay-batch-size 4 --seq-length 256 \
  --lr 0.0002 --replay-weight 0.5 --grounded-rate 0.5 --qa-sampling paired_epochs \
  --attention-window 256 --attention-heads 6 --seed 75 \
  --log-every 1000 --save-every 2000 --device cuda
```

## 固定评估与复核

复用同一评估脚本并标记 `--contrast sampling`；报告中的 `base` 是随机对照、`long` 是本轮均衡候选，是内部文件标签，不是新的预训练差异。训练原题 128、开发 256、验证 1,000，各闭卷/正确证据/乱序证据；历史 PIQA/HellaSwag 各 1,024，原/空/错配问题；四条常识问答及此前固定的两条训练事实原题和改写。没有新增评测标签梯度或中途按评测选步骤。

```bash
uv run --no-sync python scripts/evaluate_qa_pretraining_transfer.py \
  --base runs/qa-pretrain75-long/checkpoint.pt \
  --long runs/qa-coverage75-epochs/checkpoint.pt --contrast sampling \
  --output results/qa-coverage75
uv run --no-sync python scripts/audit_qa_pretraining_transfer.py \
  --report results/qa-coverage75/summary.json --output results/qa-coverage75/audit.json
```

审计将独立重建两套不同的问题轨迹及共享 FineWeb 轨迹，核对事件覆盖、RNG、实际源和参数/更新数；独立重载全部生成与候选分数，不完整重演参数优化。数据为历史公开验证，FineWeb 未做语义去污染，仅一个优化种子。


## 完成结果

候选正常完成 8,000 步，约 324.4 秒。与同一步数随机采样对照相比，原题拟合和 SciQ 验证均改善，但绝对泛化仍很弱，常识尚未达标。

| 自由生成 EM | 随机采样 | 均衡成轮采样 |
| --- | ---: | ---: |
| 训练闭卷（128） | 73.44% | 90.63% |
| 训练正确证据（120） | 77.50% | 95.83% |
| 训练乱序证据（120） | 57.50% | 75.00% |
| 开发闭卷（256） | 9.77% | 9.77% |
| 开发正确证据（227） | 12.33% | 13.22% |
| 验证闭卷（1,000） | 6.40% | 9.90% |
| 验证正确证据（887） | 10.03% | 14.09% |
| 验证乱序证据（887） | 5.30% | 8.79% |

验证闭卷候选独有正确 60、对照独有正确 25，配对精确 p=0.000187；正确证据 63/27，p=0.000188；乱序证据 53/22，p=0.000450。它支持本轮训练方案对 SciQ 回答的局部收益；多个探索性指标、一个种子、历史验证，p 值未作多重校正。乱序证据也改善，说明不能把全部收益归因于证据理解。正确证据相对乱序的绝对差距，随机为 4.74、均衡为 5.30 个百分点，仍需独立复现。

| 常识验证（各 1,024） | 随机采样 | 均衡成轮采样 |
| --- | ---: | ---: |
| PIQA 原始 / token 归一化 | 51.27% / 53.42% | 52.93% / 52.54% |
| PIQA 空上下文，原始 / token | 53.13% / 54.88% | 53.03% / 54.69% |
| PIQA 错配上下文，原始 / token | 52.34% / 55.86% | 52.25% / 52.54% |
| HellaSwag 原始 / token 归一化 | 25.00% / 26.17% | 24.41% / 26.66% |

四条基本常识探针两臂仍均未正确回答。均衡组对法国首都答 `stable`，对单独询问冰点答 `starches`，没有可靠常识提升证据。

### 训练覆盖修复与改写局限

水的沸点与冰点题 `train:138`：随机对照一次带证据、零次闭卷；均衡候选三次带证据、三次闭卷。候选原题正确输出 `100 degrees c and 0 degrees c` 并 EOS 停止，随机对照为 `freezing point`。这是实际覆盖修复后能拟合的一例，不是未见事实学习证据。

同一题的固定改写中，候选先输出两个正确数值，随后反复输出 `and 0 degrees c`，达到 32-token 上限也未停止，严格 EM 错误。这个输出既有知识恢复迹象，也有迁移后序列控制问题，不能笼统称完全不知数值。

冰比液态水少什么的题 `train:10697` 没有 support，成轮采样的两个事件都落在闭卷。随机和均衡实际都为七次闭卷，两者原题均答 `dense`；固定改写随机答 `water`、均衡答 `atmospheric`，均失败。因此训练覆盖只能解释一部分问题，语义迁移仍是独立缺口。

## 复核范围和后续

审计输出见 `results/qa-coverage75/audit.json`。独立重建候选的事件排列（不调用训练采样器）、完整轮次、游标、每题/模式计数和 RNG；随机对照使用原抽样算法重建。两臂 FineWeb、Torch CPU/CUDA RNG 一致，QA RNG 按设计不同，初始核心及新增注意力形状/配置一致。检查来源文件、优化器步数和问题来源隔离，未完整重演参数更新。

独立重载两臂各 3,852 条问答输出，共 7,704 条，并重算 PIQA 12,288、HellaSwag 24,576 个候选分数和 16 个定性探针，均完全一致。上述分数含模型与上下文条件的重复，不是独立题目数量。242 项测试通过。训练指标副本保留在 `results/qa-coverage75/epochs-training.json`。

均衡采样保持为可选策略，默认仍是旧路径。暂不替换观察会话核心：需先用另一种子复现，并检查语言保持、反馈适配和查询连接器。下一步应针对已学事实的问法迁移及答案终止，避免把原题拟合提高视为已实现常识。

### 更强预训练循环核心的来源探索

只读检查官方 [NX-AI/xlstm](https://github.com/NX-AI/xlstm) README，得到 [NX-AI/xLSTM-7b](https://huggingface.co/NX-AI/xLSTM-7b) 权重入口。README 声明 7B 参数、2.3T token 训练；这只是上游声明，不是本机能力验证，也不能从本轮小模型失败推断必须采用该模型。当前 HF 主站网络不可达、镜像模型 API 返回 403；GitHub API 可读，原始发现记录在 `results/pretrained-xlstm-discovery.json`。尚未下载权重、安装内核、验证许可适用范围或显存/量化可行性；这条备选路线不阻止本地实验继续。
