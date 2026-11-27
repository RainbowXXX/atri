# 问题上下文对比与问答回放

## 问题与实验设计

[两个优化种子的 PIQA 实验](physical-replication-results.md) 显示任务监督收益，但去掉问题后大部分收益仍然存在。继续增加同目标步骤没有证明可靠的上下文利用。本轮增加上下文对比目标，同时在两组中加入相同 SciQ 训练问题的短答案回放，尝试保护问答形式。

对真实问题和随机错配的训练问题，分别计算同一组选项的平均 token 对数似然。令 `m` 为正确选项分数减其他选项平均分数，新增目标为 `softplus(0.5 + 2 * (m_wrong - m_real))`。上下文无关的选项偏好在差分中抵消，梯度同时流经两个问题分支。错配问题不一定使原答案成为错误事实，所以目标没有给错配问题强加相反答案标签。该代理目标仍可能学到词汇关联或压低错配分支，必须通过独立问题评测判断收益。

错配问题仅从 PIQA **训练集**抽取，保证 token 化的问题前缀不同，保留原选项和标签。SciQ 回放仅读官方训练集，闭卷/证据格式各按 1/2 概率采样（无 support 的行会使用空 Evidence 字段）；内部 development 仅用于 loss 诊断。FineWeb 回放保持不变。未使用官方验证答案产生梯度。已有 FineWeb 预训练没有做完整基准去污染。

预设两组均从 `runs/edu-qa/checkpoint.pt` 初始化，seed 42、lr 0.0001、2,000 步；PIQA batch 4、排序 scale 2、排序权重 1、正确续写权重 0.1；FineWeb 4×256 token、权重 1；SciQ batch 2、权重 0.5。新增上下文权重为候选 1、对照 0。两组均计算错配分支，记录实际 PIQA、错配问题、FineWeb 和 SciQ 索引/格式轨迹哈希。四路采样器独立，以免增加分支改变原任务或网页采样。

本轮只有一个优化种子、较短的目标试验，不以最佳中途开发分数选模型。问答回放两组都有，因此两组间差异不能归因于问答回放；本轮没有独立消融估计问答回放自身的因果收益。测试加入选项偏好抵消、梯度方向和错配问题隔离检查，以及评测消融不改变选项/标签的检查。完整套件 103 项通过。

## 实际结果：上下文差距增加，正确回答未改善

两组已完成全部 2,000 步，各采样 8,000 个 PIQA 问题、4,000 个 SciQ 问题和 2,048,000 个 FineWeb token。覆盖 6,026/13,242 个不同 PIQA 训练问题（45.51%）。四项实际采样哈希、初始化和源文件哈希完全匹配，最终 FineWeb RNG 和 Torch CPU RNG 一致。

| 模型 | 前 128 条训练检查 | 内部 development | FineWeb loss | SciQ development 答案 loss |
| --- | ---: | ---: | ---: | ---: |
| 初始核心 | 53.125% | 53.516% | 4.1650 | 2.4549 |
| 上下文对比 | 64.844% | 53.125% | 4.1360 | 2.3637 |
| 零上下文权重对照 | 68.750% | 55.078% | 4.1202 | 2.3905 |

固定 1,024 题官方 PIQA validation 的 token 归一化结果：

| 模型 | 原问题 | 无问题 | 错配问题 |
| --- | ---: | ---: | ---: |
| 初始核心 | 54.785% | 53.516% | 53.027% |
| 上下文对比 | 55.273% | 53.906% | 53.320% |
| 对照 | 55.371% | 56.055% | 56.250% |

原问题候选相对对照修正 42、回退 43，p=1.0；无问题修正 24、回退 46，p=0.01153；错配问题修正 26、回退 56，p=0.00122。候选恢复真实问题相对错配修正 85、回退 65，p=0.1205；相对无问题修正 86、回退 72，p=0.3010，候选自身的正确上下文收益尚无充分证据。

相对对照，候选的“真实减错配”准确率差距增加 2.832 个百分点；按同题配对 10,000 次 bootstrap 的探索性 95% 区间为 +0.684 至 +4.980 个百分点。真实减无问题的差距增加 2.051 个百分点，区间为 -0.098 至 +4.199。固定 bootstrap seed 2026；错配问题被循环重复使用，可能引入跨题依赖，区间不能当作最终证明。这一交互主要来自无问题/错配成绩下降，原问题没有改善，不能把更大的消融差距等同于更强智能。

其他原问题评分也没有候选优势：总似然 53.809% / 54.395%，byte 归一化 56.445% / 56.836%，PMI 50.684% / 52.539%。HellaSwag token 为 25.781% / 26.367%，修正 18、回退 24，p=0.4408；总似然两组均 24.219%，没有迁移收益。

完整 SciQ validation 的自由回答：

| 模型 | 闭卷 EM（1,000 题） | 正确证据 EM（887 题） | 错配证据 EM（887 题） |
| --- | ---: | ---: | ---: |
| 初始核心 | 7.400% | 10.823% | 5.862% |
| 上下文对比 | 7.700% | 11.499% | 6.877% |
| 对照 | 8.600% | 11.725% | 7.328% |

候选相对对照有证据修正 10、回退 12，p=0.8318；闭卷修正 7、回退 16，p=0.09314。候选相对初始有证据修正 32、回退 26，p=0.5118，闭卷修正 27、回退 24，p=0.7798。整体数字保持但仍有逐题损伤，不能声称问答已经稳定保护。两组 EOS 停止率约 99.9%，形式保持也不等于回答正确。

相同的四个基础事实提示中，候选保留口渴回答 `water`，但法国首都仍答 `House of Representative`、摄氏冰点仍答 `temperature`、冰浮水面答 `starch`。对照将口渴答成 `gravity`。不能从单条保留夸大广泛常识。

本轮说明上下文目标可以改变消融行为，但这个配置没有提高真实问题、开放回答或迁移能力。没有将候选替换为新的默认核心；这不证明所有上下文目标或 LSTM 架构不可行。后续更需要正确问题改变答案的关系监督，以及联合常识/问答能力验证，而非优化消融差距本身。

## 结果核验与保存位置

独立进程重载每组原问题、无问题、错配问题各前 32 题，共 192 次评分，与原报告最大 token 分数差为 0，预测一致，评分期间参数未变。源文件、采样轨迹、检查点 2,000 步及替换问题 ID 顺序均核验。报告为 `results/context-seed42-audit.json`，保存上述逐题配对和 bootstrap 参数。

实际检查点及训练指标位于 `runs/piqa-context-seed42-{candidate,control}/`。PIQA 报告为 `results/piqa-context-seed42-{candidate,control}-{original,blank,shuffled}.json`；完整 SciQ 为 `results/qa-context-seed42-{candidate,control}.json`；问答配对为 `results/qa-context-seed42-paired.json` 和 `results/qa-context-seed42-vs-base.json`；迁移报告为 `results/hellaswag-context-seed42-{candidate,control}.json`；自由生成保存在 `results/generation-context-seed42.json`。

## 复现

```bash
uv run --no-sync python -m ai.train_semantics train \
  --data data/piqa-supervision --replay-data data/fineweb-bpe \
  --init runs/edu-qa/checkpoint.pt --output runs/piqa-context-new \
  --steps 2000 --seed 42 --lr 0.0001 --score-scale 2 --replay-weight 1 \
  --context-contrast --context-weight 1 --context-margin 0.5 \
  --qa-data data/sciq --qa-weight 0.5 --qa-batch-size 2 \
  --log-every 500 --save-every 2000 --eval-batches 10 --eval-every 1000
```

对照使用新目录，并将 `--context-weight` 改为 0。默认关闭上下文对比和问答回放，旧训练命令保持原目标。这个混合训练入口尚未支持恢复。

PIQA 评测新增 `--context-mode shuffled`，将每题问题换为评测顺序中的下一个问题（末尾循环），保留选项/标签并记录替换问题 ID；遇到相同相邻问题会拒绝评测。不是给错配问题提供新的真值，而是测原答案选择是否依赖正确问题。

```bash
uv run --no-sync python -m ai.benchmark_transfer evaluate \
  runs/piqa-context-new/checkpoint.pt --context-mode shuffled \
  --output results/piqa-context-new-shuffled.json
uv run --no-sync python -m ai.qa evaluate \
  runs/piqa-context-new/checkpoint.pt --examples 1000 \
  --output results/qa-context-new.json
```

原问题与无问题使用 `original` / `blank`。官方验证样本已多次查看，结果属于探索性诊断。旧观察器来源哈希不匹配这些新核心，本轮没有自动迁移或多输入实现。
