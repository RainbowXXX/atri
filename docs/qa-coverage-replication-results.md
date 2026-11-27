# 均衡问题覆盖：第二种子与学习保持

后续 [问题改写质量检查](question-rewrite-quality-results.md) 实际生成两轮提案，发现含义损坏并加入显式审核入口，尚未开展学生增广训练。

2026-10-18：复现 [均衡覆盖实验](qa-balanced-coverage-results.md)，并检查语言保持与推理期显式反馈适配。目标仍包括正常常识、推理期学习、多输入和自主向量观察；本轮不把局部问答收益当作整体达标。

## 预设方案

两个新训练臂都从相同 `runs/edu-long74/checkpoint.pt` 初始化，seed 改为 76，其余保持第一种子的配置：8,000 步、batch 8、AdamW lr 0.0002、clip 1、256-token/6 头局部注意力；SciQ 问题有支持文本时预期一半带证据；FineWeb 回放 4×256、loss 权重 0.5。每臂 64,000 次问题曝光和 8,192,000 个 FineWeb 回放目标 token。

随机臂 `iid` 与候选 `paired_epochs` 唯一主动配置差别是采样策略；后者还改变实际事件顺序、模式计数和重复间隔，不能单独归因最低覆盖。使用固定最后一步，不按验证最佳点选择。两个种子共享语言预训练初始化，只是独立的下游训练 seed，不是独立预训练复现。

```bash
uv run --no-sync python -m ai.qa train \
  --init runs/edu-long74/checkpoint.pt --output runs/qa-coverage76-iid \
  --steps 8000 --batch-size 8 --replay-batch-size 4 --seq-length 256 \
  --lr 0.0002 --replay-weight 0.5 --grounded-rate 0.5 --qa-sampling iid \
  --attention-window 256 --attention-heads 6 --seed 76 \
  --log-every 1000 --save-every 2000 --device cuda
```

候选改为 `--qa-sampling paired_epochs --output runs/qa-coverage76-epochs`。固定问答评估、历史 PIQA/HellaSwag 上下文消融和诊断题与第一种子完全相同：

```bash
uv run --no-sync python scripts/evaluate_qa_pretraining_transfer.py \
  --base runs/qa-coverage76-iid/checkpoint.pt \
  --long runs/qa-coverage76-epochs/checkpoint.pt --contrast sampling \
  --output results/qa-coverage76
uv run --no-sync python scripts/audit_qa_pretraining_transfer.py \
  --report results/qa-coverage76/summary.json --output results/qa-coverage76/audit.json
```

报告内部 `base` 是随机、`long` 是均衡，文件标签沿用旧评估脚本，不表示不同的预训练长度。

## 语言保持与推理期学习

对 seed 75/76 各两臂使用相同固定窗口（seed 77000、batch 8、长度 256、32 批）评估 FineWeb/FineWeb-Edu/TinyStories。教育文档另外运行 20 个会话、每会话六段的因果预测适配，评分先于更新，排除未消费的边界目标。

显式事实反馈使用 SciQ test 中答案最多两个空格分词的样本，以固定 seed 77000 抽取 16 条，分为两个独立八事实会话。所有模型收到相同事实与答案；这是明确交付的历史 test 标签，不是新保留集知识泛化。采用现有 rank32 循环输入适配器、lr 0.005、每条 20 步、回放容量 8，核心完全冻结。记录交付前后原问题和包装提示；包装仍是同一问题，不是语义改写。

适配器保存后清空反馈与观察记录再重算输出，确保生成来自参数学习。独立进程再次加载核心和适配器，重算全部语言 loss、预测适配与交付前/后输出。该路径没有迁移空间桥或查询策略，不能证明多输入在线学习已经统一。

```bash
uv run --no-sync python scripts/evaluate_qa_preservation.py run \
  --report results/qa-coverage75/summary.json \
  --output results/qa-coverage75-preservation.json --sessions runs/qa-coverage75-preservation
uv run --no-sync python scripts/evaluate_qa_preservation.py reload \
  --report results/qa-coverage75-preservation.json \
  --output results/qa-coverage75-preservation-reload.json
```

第二种子对应路径均将 `75` 改为 `76`，使用新的输出目录。数据依赖本地固定语料，公开验证已反复使用，FineWeb 未做语义去污染；重载一致性不代表正确性或常识达标。

## 第二种子结果：泛化收益明显缩小

两臂均完成预设 8,000 步，报告墙钟约 639 秒，两组并发运行。均衡组训练原题仍好于随机组，但 SciQ 验证收益不再可靠。

| 自由生成 EM | seed 75 随机 / 均衡 | seed 76 随机 / 均衡 |
| --- | ---: | ---: |
| 训练闭卷（128） | 73.44% / 90.63% | 77.34% / 82.03% |
| 训练正确证据（120） | 77.50% / 95.83% | 78.33% / 82.50% |
| 验证闭卷（1,000） | 6.40% / 9.90% | 8.20% / 8.60% |
| 验证正确证据（887） | 10.03% / 14.09% | 10.26% / 11.39% |
| 验证乱序证据（887） | 5.30% / 8.79% | 6.54% / 6.88% |

第二种子验证闭卷候选独有正确 40、对照独有正确 36，配对精确 p=0.731；正确证据 50/40，p=0.343；乱序证据 33/30，p=0.801。两个种子的方向一致，但第一种子的较大收益未稳定复现。不能把重复使用的 1,000 道验证题视为两个独立保留集；多个探索指标的 p 值未校正多重比较。

| 第二种子常识验证（各 1,024） | 随机 | 均衡 |
| --- | ---: | ---: |
| PIQA 原始 / token 归一化 | 52.34% / 52.83% | 53.71% / 52.25% |
| PIQA 空上下文，原始 / token | 53.42% / 51.66% | 53.52% / 52.64% |
| PIQA 错配上下文，原始 / token | 53.13% / 53.03% | 52.64% / 52.34% |
| HellaSwag 原始 / token 归一化 | 24.41% / 25.49% | 25.00% / 25.98% |

均衡组的四条基本常识回答仍错误，例如首都答 `taxonomy`、冰点答 `at temperatures above 0`、口渴行为答 `eat`、浮冰原因答 `ions`。这些指标没有正常常识证据，不能以原题拟合提高替代常识。

### 两条诊断事实

第二种子随机组正确回答了沸点/冰点原题及此前固定改写，均衡组原题只答 `100 degrees`、改写答 `freezing`。冰的原题随机答 `drought`、均衡答 `dense`；改写两组分别答 `rain`、`vapor`，均错误。这与第一种子冰点原题的结果不同，再次说明保证曝光并不保证拟合或稳定迁移。诊断只含两条训练事实，不能估计整体常识。

## 语言保持

相同验证窗口，loss 越低越好。训练前为共享语言初始化；不与不同窗口的旧报告直接比较。

| 模型 | FineWeb | FineWeb-Edu | TinyStories |
| --- | ---: | ---: | ---: |
| 问答训练前 | 4.02288 | 3.64254 | 3.79297 |
| seed 75 随机 | 4.12031 | 3.92832 | 3.86756 |
| seed 75 均衡 | 4.12523 | 3.93127 | 3.88047 |
| seed 76 随机 | 4.12468 | 3.92877 | 3.88262 |
| seed 76 均衡 | 4.13009 | 3.93050 | 3.87248 |

两种采样的语言损失相近，但相对于问答训练前都存在遗忘，尤其教育文本。第一种子均衡组在三类语料略差，第二种子故事略好，其余略差，没有全面保持收益。问答改善不能掩盖语言损伤。

## 推理期适配

| 教育文本因果预测 loss（先评分后更新） | 原模型 | 会话适配 |
| --- | ---: | ---: |
| seed 75 随机 | 3.88028 | 3.84878 |
| seed 75 均衡 | 3.87769 | 3.84621 |
| seed 76 随机 | 3.88037 | 3.84806 |
| seed 76 均衡 | 3.88931 | 3.85695 |

四模型都在每个明确交付的八事实会话中达到原题和包装提示 8/8，总计每模型 16/16；同一批事实跨模型重复使用，不是 64 条不同事实。每会话 160 步循环适配，核心逐参数不变。清空反馈/观察记录后参数输出一致，但这只验证这些会话的显式记忆，不是无标签学习、事实改写迁移、长期知识保持或多端口统一学习。

## 独立复核与结论

第二种子训练审计独立重建随机题/模式轨迹、候选完整三轮加 1,666 个事件、每题/模式计数和 FineWeb 回放，核对配置、权重来源、优化器步数以及 CPU/CUDA RNG；不完整重演训练参数更新。独立加载全部 7,704 条问答生成、PIQA 12,288 和 HellaSwag 24,576 个候选分数，以及 16 个定性输出。分数含上下文与模型重复，不是独立题目数量。

保持评估分别由新进程加载，复算全部语言 loss、20×6 段预测适配、两会话反馈前后输出，并清空反馈缓存再验证。训练前语言基线也由两个独立模型加载复算一致，保存在 `results/qa-coverage-pretrained-language.json`。242 项实现测试通过。

结果支持“均衡覆盖改善训练拟合”的局部信号，但验证收益不稳定；同时存在语言遗忘和改写失败，因此不替换观察会话核心，不将该策略设为默认。下一阶段应优先处理语义迁移和新知识学习的保持，而非继续把训练原题 EM 当作常识目标。完整目标仍未完成。

