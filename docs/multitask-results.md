# 多任务常识与知识泛化训练

## 训练前固定方案

此前问答训练主要优化 NQ、CommonsenseQA 或 SciQ 的短答案，PIQA/HellaSwag 只作迁移评测；训练题记忆明显高于隔离开发。此轮把五个监督来源放进同一训练器：NQ、CommonsenseQA、SciQ 保持答案交叉熵，PIQA 和 HellaSwag 使用完整候选续写的排序交叉熵。候选对两个候选任务反向传播；匹配对照执行相同前向、相同样本和 FineWeb 回放，但不对候选任务损失反向传播。两组的三类 QA 梯度、FineWeb 梯度和优化配置相同。这样可以检验物理常识/情境续写目标是否帮助迁移，而不把额外监督误报成单纯训练步数收益。

初始化固定为上一轮首词实验候选 `runs/answer-start/checkpoint.pt`，SHA256 在实际报告中记录。候选和对照均使用 seed 42、2,000 步、每任务 batch 2、FineWeb batch 2×128、AdamW lr 0.0001、FineWeb 权重 0.5。QA 任务损失等权平均；候选另加 `0.5 × (PIQA choice loss + HellaSwag choice loss)/2`。所有候选目标都使用正确训练标签；验证集只评估，不进入训练。

PIQA/HellaSwag 使用各自固定训练/内部 development 文件，按来源元数据和 JSONL 哈希校验。PIQA 目标最多 256 个 BPE，任一选项超限的记录会被过滤（不依赖正确标签）；HellaSwag 目标最多 160 个 BPE。HellaSwag 重复上下文及不同标签记录全部从训练中排除。SciQ 训练/开发/验证按支持来源隔离；各任务训练问题与所有任务 held-out 问题做精确规范化字符串隔离。FineWeb 使用既有 train/validation BPE 缓存。单种子、探索性实验，不能预设足够智能。

候选命令：

```bash
uv run --no-sync python -m ai.multitask \
  --init runs/answer-start/checkpoint.pt \
  --output runs/multitask-candidate --steps 2000 --batch-per-task 2 \
  --replay-batch-size 2 --seq-length 128 --lr 0.0001 --replay-weight 0.5 \
  --commonsense-weight 0.5 --choice-score-scale 5 --piqa-target 256 \
  --hellaswag-target 160 --supervise-commonsense --seed 42
```

对照去掉 `--supervise-commonsense`，输出为 `runs/multitask-control`。训练目录和结果目录必须为空；恢复时总步数增加但其余配置和输入哈希必须不变。

## 评估计划

本轮实际使用 data/fineweb-bpe 的 BPE token cache；FineWeb token loss 是回放与语言保留指标，而非智能指标。

保存后用完整 NQ/CommonsenseQA 自由生成（原问题、空问题、错配问题）、旧任务 train/development 探针、PIQA/HellaSwag 固定 validation、SciQ validation 和 FineWeb/TinyStories loss 评估。候选与对照均使用同一生成 batch 配置；`multitask_audit` 独立重算五个任务的 sampler、目标 token 计数和 FineWeb 窗口轨迹，并检查最终 RNG、参数形状、输入哈希和 held-out 隔离。

主要判断是候选相对对照在独立 development/validation 上是否同时提高 PIQA/HellaSwag 与自由短答案，而不是只降低训练损失。若只提高已见训练记录或损害 NQ/旧 QA，不替换规范核心。输入端查询向量、在线学习和缓存遗忘仍依靠各自的观察器/会话实验；多任务语言训练不能自动证明这些能力。

## 实际结果（2026-10-18）

候选与匹配对照均从 runs/answer-start/checkpoint.pt 开始，seed 42、2,000 步。候选额外反向传播 PIQA/HellaSwag 选择损失；对照执行同样前向和 FineWeb 回放但不反传这两个损失。训练目录分别为 runs/multitask-candidate/ 和 runs/multitask-control/。

内部 development（训练器固定前 256 条）中，候选/对照为：PIQA 58.43%/53.73%，HellaSwag 26.95%/22.66%；这些是训练使用的内部开发集，不是独立盲测。独立 1,024 条 PIQA 为 52.44%/52.83%，HellaSwag 为 28.81%/27.83%。候选没有同时改善两个外部任务。

完整闭卷验证结果如下：

| 数据 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| NQ-Open EM（3,610） | 3.88% | 4.16% | 4.38% |
| CommonsenseQA EM（1,221） | 2.70% | 2.38% | 2.46% |
| SciQ EM（1,000） | 0.20% | 0.60% | 0.70% |
| FineWeb validation loss | 4.208 | 4.259 | 4.236 |

SciQ 有证据 grounded EM 为候选 9.58%、对照 10.37%；这是显式提供证据的评测，不代表闭卷常识。固定自由生成仍出现错误或重复，例如候选把“冰变暖”答为 feeling cold，把法国首都答为 France。因此本轮不能宣称达到足够智能，也不替换规范核心。

训练、数据哈希、五个任务采样轨迹、FineWeb 窗口轨迹、参数形状和 CPU/CUDA RNG 的匹配审计通过：results/multitask/training-audit.json。每臂每任务抽样 4,000 次，FineWeb 回放 512,000 个目标 token。候选约 114 秒、对照约 89 秒；前向采样相同但反向计算不同，不是等计算量试验。PIQA 实际开发样本为过滤后的 255 条，HellaSwag 为 256 条。训练/评估使用包装提示与 EOS；外部 PIQA/HellaSwag 评测使用原续写提示且不添加 EOS，成绩不可直接与内部开发集比较。

NQ 配对胜/负 15/23，p=0.256；CommonsenseQA 4/5，p=1；PIQA token 归一化评分 49/53，p=0.767；HellaSwag 47/37，p=0.326。单种子、已反复查看的验证样本、未作多重比较校正，不存在可靠的新增常识监督收益证据。

30 份 NQ/CommonsenseQA 报告按记录批次重载通过；逐题抽查发现 1 条与批量生成不同的续写，已保存在 score-audit.json 中；SciQ 三个核心共 8,322 个生成结果全量重载通过；PIQA 九份报告各抽取 32 条、保留原批次邻居和补齐形状复算，HellaSwag 六份报告各抽取 16 条复算。三组 30 条固定生成和 6 项语言 loss 重载一致。分数子集核验不等同于全部选项分数重跑，批次改变也不保证浮点或贪心输出一致。

在线适配入口已改用实际 tokenizer 内容一致性校验，兼容不同训练器的哈希命名，仍拒绝不同词表。候选 20 个 FineWeb 会话的先评分后更新 loss 为 4.14583→4.12318，共享参数不变；见 results/multitask/online-candidate.json。它只验证会话预测适配，不证明自主观察或事实纠错。

复跑全部评测可使用 uv run --no-sync python scripts/evaluate_multitask.py --output results/multitask-new。新增检查点不覆盖 runs/edu-qa/checkpoint.pt。

选择任务的长度过滤现在检查所有候选选项；审计和训练使用相同规则。评估及额外分数审计脚本位于 scripts/evaluate_multitask.py 和 scripts/audit_multitask_scores.py。全量测试共 166 项通过。
