# 审核改写与重复原题：匹配续训

2026-10-18：在 [小教师改写质量检查](question-rewrite-quality-results.md) 后，完成全部示例轮候选的审核，并实际训练对照。目标仍是正常常识、推理期学习和查询驱动的不同输入观察；同事实改写的局部收益不代表整体达标。

## 来源与审核

原始 128 条提案来自固定 SciQ train 问题；SciQ 作者为 Johannes Welbl、Nelson F. Liu、Matt Gardner，许可 CC BY-NC 3.0。教师和采样来源见上一轮文档。本轮逐条判断全部 122 个格式通过项：54 条等价、43 条损坏、25 条不明确或源问题存疑。审核由 Codex 非盲完成，不是独立人工标注或语义正确性证明。

初次抽查中的第 18、21、32 项从等价改判为不明确：分别丢失调节分子种类要求、原始标签与题意可疑、反射分类关系不明确。另排除把虚粒子启发式泛化为违反能量守恒的问句、把双键视为所有顺反异构体必要条件的问句，以及缺少情境的沉积物运输题。拒绝这些定向增广项不等于清洗了既有核心或完整 SciQ 主训练集。

完整判断见 [决策记录](../results/rewrite78/review-decisions.json) 与 [绑定提案的审核文件](../results/rewrite78/full-review.json)。审核导出保留源答案/支持文本；构造定向回放时，两臂都显式清空支持文本，只做闭卷问答。输入编码仅使用 `question`，元数据中的原题不进入模型。

每条通过事实另写一种问法，共 54 条，保存于 [预先固定的第三问法](../results/rewrite78/heldout-questions.json)。这些问法在两臂训练前写好，不参与优化器、检查点选择或超参数选择；知识与答案本来就在训练集中，因此仅检验同事实问法迁移。作者与审核者都是 Codex，预训练文本重合未知；不把它当作独立自然分布测试集。

## 固定训练方案

共同起点为 `runs/qa-coverage76-epochs/checkpoint.pt`，SHA256 `500d99f31830855efeb7a442c17639f4a89f4af4b5d5e54655208bb76660ae85`。这是已完成 FineWeb-Edu 预训练及均衡 SciQ 问答训练的 384 宽、4 层 LSTM，带 256 窗口、6 头局部注意力。

两臂均重新创建 AdamW，lr 0.0001，训练 2,000 步；每步常规 SciQ batch 8，`paired_epochs`、有证据题两种模式成轮覆盖；定向闭卷回放 batch 4、loss 权重 0.5；FineWeb 回放 4×256、loss 权重 0.5。两臂仅定向回放问法不同：原题对照或审核通过的教师改写。定向采样是有放回随机抽取；两臂事实身份、顺序、目标答案 token 和更新次数完全匹配，问题输入长度可以不同。

每臂 16,000 次主问答曝光，8,000 次定向曝光，2,048,000 个 FineWeb 目标 token。定向答案目标 token（含 EOS）首种子每臂 40,425 个、第二种子每臂 40,657 个。保存最终步，不选择探测最佳点。首种子为 78，方案见 [plan78](../results/rewrite78/plan.json)；在看到首种子结果后决定用 seed 79 复现，数据、起点、训练步数与超参数不变，见 [plan79](../results/rewrite79/plan.json)。这是两个续训种子，共享预训练、问题和审核来源。

```bash
uv run --no-sync python scripts/prepare_reviewed_replay.py
uv run --no-sync python scripts/train_reviewed_replay.py
uv run --no-sync python scripts/train_reviewed_replay.py --plan results/rewrite79/plan.json
uv run --no-sync python scripts/evaluate_reviewed_replay.py run \
  --output results/rewrite78/evaluation.json
uv run --no-sync python scripts/evaluate_reviewed_replay.py run \
  --plan results/rewrite79/plan.json --output results/rewrite79/evaluation.json
```

上述准备和训练命令已经执行；输出要求全新路径，历史训练目录不覆盖。实际训练调用和配置保存在各运行目录及结果中的训练摘要。

## 首种子结果

| 54 条同事实问题 | 续训前 | 重复原题 | 改写训练 |
| --- | ---: | ---: | ---: |
| 原题 | 42/54 | 54/54 | 54/54 |
| 教师改写 | 16/54 | 31/54 | 54/54 |
| 第三问法 | 11/54 | 20/54 | 27/54 |

第三问法为 8 次改善、1 次退步，探索性双侧配对精确检验 p=0.0391，未做多重比较修正。有些改善只是参考答案形式更接近，例如 `ice cap`→`ice caps`；不能把全部 EM 改善解释为新增知识。确有从错误概念转为源答案的例子，例如长乘宽从 `wave properties` 变为 `area`，生命元素从 `oxygen` 变为 `carbon`。但过流开关的第三问法从正确的 `circuit breaker` 退化为 `current`。

| 首种子其他指标 | 续训前 | 重复原题 | 改写训练 |
| --- | ---: | ---: | ---: |
| SciQ 验证闭卷 EM（1,000 题） | 8.60% | 9.80% | 9.50% |
| 正确证据 EM（887 题） | 11.39% | 12.29% | 12.40% |
| 打乱证据 EM（887 题） | 6.88% | 8.12% | 8.57% |
| PIQA 原始候选总似然 | 53.71% | 52.73% | 52.64% |
| HellaSwag 原始候选总似然 | 25.00% | 24.71% | 24.71% |
| FineWeb 验证 loss | 4.13009 | 4.08047 | 4.08124 |
| FineWeb-Edu 验证 loss | 3.93050 | 3.88102 | 3.88180 |
| 故事文本验证 loss | 3.87248 | 3.83142 | 3.83117 |

PIQA/HellaSwag 均使用固定 1,024 题，并记录原题、空问题、打乱问题的 token 平均及总似然。改写臂 PIQA 空问题为 53.32%，高于正常问题 52.64%；没有可靠常识收益。两臂仍将法国首都回答为 `taxonomy`，口渴者的选择也答错，冰浮水的 `density` 只是相关名词，未说明关系。

本轮语言 loss 较续训前降低，但没有单独移除定向回放的控制，不能归因于改写；两臂语言 loss 几乎相同。也不代表修复了更早问答训练相对于预训练起点的语言遗忘。

## 第二种子复现

| seed 79 | 重复原题 | 改写训练 |
| --- | ---: | ---: |
| 同事实原题 | 54/54 | 54/54 |
| 教师改写 | 26/54 | 54/54 |
| 第三问法 | 26/54 | 30/54 |
| SciQ 验证闭卷 EM | 9.50% | 9.80% |
| 正确证据 EM | 11.50% | 12.97% |
| 打乱证据 EM | 6.99% | 7.44% |
| PIQA 原始候选总似然 | 53.42% | 53.42% |
| HellaSwag 原始候选总似然 | 24.41% | 24.02% |
| FineWeb loss | 4.08003 | 4.08097 |
| FineWeb-Edu loss | 3.88364 | 3.88402 |
| 故事文本 loss | 3.82717 | 3.82702 |

第三问法为 7 次改善、3 次退步，探索性配对 p=0.3438；两种子方向一致，但收益大小不稳定，第二种子没有显著差异。相同 54 条问题和同一起点不能当作 108 个独立事实样本合并检验。正确证据在第二种子为 14 改善、1 退步（p=0.000977），首种子仅 5 改善、4 退步；不能据此声称稳定的验证泛化收益。闭卷两种子分别差 -0.3 与 +0.3 个百分点。

第二种子仍将法国首都回答为 `taxonomy`，改写臂将口渴者该喝什么回答为 `antibiotic drugs`，将结冰温度回答为 `atmospheric pressure`。PIQA 改写臂空问题为 53.71%，高于正常问题 53.42%；正常常识仍未达到。

## 完整性核验

首种子的 [训练审计](../results/rewrite78/training-audit.json) 已独立重建采样、事实曝光和 RNG，检查初始/数据哈希、优化器步数、两臂标签及目标 token 匹配。它不重放全部优化器更新，也不证明人工审核语义正确。

[首种子评估](../results/rewrite78/evaluation.json) 及 [完整重载](../results/rewrite78/evaluation-reload.json) 覆盖共同起点与两臂：每核心 2,774 次 SciQ 回答、162 次同事实问法回答、四条常识探测、全部 PIQA/HellaSwag 候选分数及三种语言 loss 重新计算完全一致。每次评估确认核心权重未改变。

第二种子的 [训练审计](../results/rewrite79/training-audit.json)、[评估](../results/rewrite79/evaluation.json) 和 [完整重载](../results/rewrite79/evaluation-reload.json) 同样通过。两臂各有 8,000 次定向曝光，源问题及目标答案严格匹配；两个种子共享数据不冒充独立语料复现。

```bash
uv run --no-sync python scripts/audit_reviewed_replay_training.py \
  --output results/rewrite78/training-audit.json
uv run --no-sync python scripts/evaluate_reviewed_replay.py reload \
  --report results/rewrite78/evaluation.json --output results/rewrite78/evaluation-reload.json
uv run --no-sync python -m unittest discover -s tests
```

第二种子审计和重载使用相同脚本，加 `--plan results/rewrite79/plan.json` 并指定对应报告及全新输出路径。244 项测试通过；没有为可复用脚本添加只复述实现的测试，训练和评估正确性使用实际数据审计与独立重载验证。

## 推理期训练保持

四个续训核心另做相同历史反馈会话：固定 16 条 SciQ test 短答案，分为两个独立的八事实会话，不是连续保持 16 条。显式交付答案后，每事实更新 20 次，共每会话 160 次更新；rank 32 循环适配器、lr 0.005、回放容量 8，语言核心冻结。

四核心的原问题在反馈前均为 2/16，反馈后均为 16/16；包装原问题的格式也均为 16/16。保存、重新加载并清空显式反馈/观察记录后仍得到相同输出；回答来自参数适配后的生成，不通过反馈记录查答案。包装原问题不等于新的语义改写，这只能说明原有显式反馈适配路径仍可工作，不能说明监督得到的改写能力已迁移到推理期新知识。

另外在固定教育文本上，20 个独立 episode、每 episode 六个连续片段的因果预测适配，loss 如下。每片段先评分再更新，episode 间重置适配器，共享核心不更新。

| 核心 | 不适配 loss | 在线适配 loss |
| --- | ---: | ---: |
| 78 原题 | 3.83879 | 3.80944 |
| 78 改写 | 3.83984 | 3.81082 |
| 79 原题 | 3.83948 | 3.80989 |
| 79 改写 | 3.84027 | 3.81080 |

```bash
uv run --no-sync python scripts/evaluate_qa_preservation.py run \
  --report results/rewrite-replay-preservation-source.json \
  --output results/rewrite-replay-preservation.json --sessions runs/rewrite-replay-preservation
uv run --no-sync python scripts/evaluate_qa_preservation.py reload \
  --report results/rewrite-replay-preservation.json \
  --output results/rewrite-replay-preservation-reload.json
```

见 [保持评估](../results/rewrite-replay-preservation.json) 和 [重载复核](../results/rewrite-replay-preservation-reload.json)。核验包括所有核心参数不变且梯度为空、三种语料 loss、预测适配、反馈来源身份/标签、会话更新数及重载输出。测试标签是显式交付的历史反馈，不是留出知识泛化成绩。

## 对完整目标的判断

这次实际完成两种子、四臂共 8,000 次续训更新。审核改写使训练问法拟合充分，第三种问法在两种子都有有限改善，但仍有约一半失败，验证闭卷和常识没有稳定收益。当前问题是知识调用对措辞敏感、可信增广监督有限且原始监督也有噪声；没有证明 LSTM 整体不可行。

推理期显式反馈路径保持可用，尚未证明新反馈语义迁移；空间输入桥和查询策略仍绑定原有冻结核心，未迁移到本轮核心，也没有新增自然图像/音频验证。完整目标继续保持未完成。下一项有价值的实验应扩大经过核实、措辞更多样的监督，或做控制数据与计算预算的更大核心对照，并继续同时检查常识、保持和实际观察闭环。
