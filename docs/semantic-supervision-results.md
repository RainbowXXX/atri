# 续写监督、上下文差分与迁移检查

## 结论

本轮没有解决正常常识。官方训练集监督能提高训练样本上的选择正确率，但没有可靠地改善独立 HellaSwag 或 PIQA 验证表现；自由生成仍不能正确回答法国首都、冰点和口渴行为提示。不能把内部检查集提升、历史复制或在线 loss 的小幅降低当作完整目标完成。

已新增 `ai.train_semantics prepare/train`、PIQA 转移评估，以及 HellaSwag 的上下文差分评分。还完成了新核心的查询/指针读取重训和独立重载检查。本轮是实际修改、训练和失败诊断，不构成 LSTM 不可行的证明。

## 数据隔离

HellaSwag 使用 `Rowan/hellaswag` 固定 revision `218ec52e09a7e7462a5400043bb9a69a41d06b76` 的官方 train Parquet。读取完整官方 validation 的 10,042 条身份记录，仅使用 `ind/ctx/source_id` 排除交集，不读取其标签。排除验证交集或重复项共 3,598 条，再按来源哈希分组：`sha256(source_id) mod 10 == 0` 为内部 development，其余训练。内部 development 与官方 validation 是不同集合。

初始两轮使用随机 10,000 条训练记录、256 条 development；第三轮扩大为 30,000 条训练记录、512 条 development。训练/development 不共享来源，元数据保存实际文件哈希。官方 validation 从未用于监督更新或选择训练中的最佳步骤；各轮按指定步数取最终模型。不过后续方案调整时已看过前轮验证结果，属于探索性实验而非完全盲测。不同轮的训练量、目标、学习率、来源数量均有变化，因此不能单因素归因。

独立评估继续使用原来的随机 1,024 题 HellaSwag 样本，哈希 `ac0b749b522e65f7743a71d76f2183727f00715275ab29271613fb66e9323314`。PIQA 使用第三方 `baber/piqa` 的 Parquet 转存，固定 revision `142f6d7367fd9877f0fb3b5734ea6a545f54cdd1`，从 validation 的 1,838 题均匀打乱取 1,024 题；排除与监督训练上下文的完全重复，实际为 0 条。未训练 PIQA 标签，也没有与原始发布包逐条比对转存。两个基准均为有限样本，FineWeb 原始网页预训练未进行全面的基准去污染。

## 模型与目标

从现有 `runs/subword-4k/checkpoint.pt` 的 630 万参数 BPE LSTM 初始化，词表仍为 4,096。所有轮次都联合 FineWeb 下一词元回放及正确续写的语言 loss，不新增分类头。监督排序只计续写 token，不计上下文或右侧 padding；上下文仍参与循环计算并获得间接梯度。

前两轮对四个选项的平均条件 log probability 做交叉熵。第三轮使用 `mean_logp(ending | context) - mean_logp(ending | newline)`，让排序目标直接涉及上下文关联。代码称为 PMI，实际是以换行为基准的归一化似然差分，不是严格的互信息估计；训练时两项都保留梯度。

| 轮次 | 步数 | 排序尺度 | FineWeb 回放权重 | 学习率 | 其他 |
| --- | ---: | ---: | ---: | ---: | --- |
| first | 600 | 10 | 0.5 | 0.0001 | 条件似然 |
| balanced | 6,000 | 2 | 1 | 0.0002 | 条件似然 |
| pmi | 4,000 | 10 | 1 | 0.0002 | 差分、标签平滑 0.1、30K 来源样本 |

batch 均为 4 题，FineWeb 回放 batch 4 × 256 token，正确续写语言 loss 权重 0.1。训练截取至多 160 个上下文和 128 个续写 token；30K 训练中没有上下文截断、仅四个选项截断，development 没有截断。独立基准评分保留全部输入。

## 泛化结果

训练检查使用固定的前 128 条训练样本，不代表全训练集准确率。balanced 从 25.78% 升到 87.50%，256 条来源隔离 development 却从 26.17% 降到 23.44%，表现为明显过拟合。pmi 在其 512 条 development 从 24.80% 升到 29.69%，独立验证没有复现该提升。

| HellaSwag，1,024 题 | 总似然 | 字节归一化 | token 归一化 | 上下文差分 |
| --- | ---: | ---: | ---: | ---: |
| 原始 BPE 核心 | 24.90% | 25.78% | 25.98% | 25.29% |
| first | 24.61% | 27.34% | 26.95% | 未测 |
| balanced | 25.00% | 28.52% | 27.05% | 未测 |
| pmi | 24.41% | 27.44% | 26.86% | 25.39% |

随机基线为 25%。pmi 相对原始模型在差分评分下修正 163 题、变错 162 题，配对二项精确检验 p=1。balanced 的字节归一化有 +2.73 个百分点、未经多重比较校正的 p≈0.039，但训练使用的 token 归一化变化 p≈0.530，其他任务/自由生成也未支持广泛常识改善；不能择取该单一指标宣称成功。

将 pmi 模型的上下文换成另一题后，差分准确率为 26.76%，比真实上下文的 25.39% 略高，预测一致率 44.43%。这说明分数会响应上下文，却没有证据表明响应方向有益，不能把敏感性当作理解。

| PIQA，1,024 题 | 总似然 | token 归一化 | 差分 |
| --- | ---: | ---: | ---: |
| 原始 BPE 核心 | 53.13% | 53.61% | 51.76% |
| balanced | 54.79% | 52.15% | 未测 |
| pmi | 52.83% | 52.34% | 48.44% |

随机基线为 50%。balanced 的总似然变化配对 p≈0.187，token 归一化变差；没有可据以宣称迁移成功的稳定收益。三种固定事实/行为提示的生成结果保存在 `results/generation-semantics-*.json`，仍错误且重复。

## 在线学习与观察集成

pmi 核心的 FineWeb 固定验证窗口 loss 为 4.2741，初始化为 4.3101。严格因果的 50 文档在线评估为 4.3315 → 4.2978，仅用已消费 token 更新会话适配器，共享权重逐参数保持不变。两组窗口/文档不同，不应直接比较其 loss。

以 pmi 核心冻结语言参数，重训 400 个查询观察 episode，再训练 1,500 步指针读取；使用原有 6 个候选片段、2 个活动槽、16 token 前缀线索。独立重载后查询 Top-1 98.33%、活动集合命中 100%。观察器在线 loss 为 4.3347 → 4.3124。指针在 60 个验证 episode 中整段恢复 100%，关闭或打乱历史均为 0%；不相关历史读取门约 0.0078，但其 loss 4.2775 仍略高于无读取的 4.2716。

逐参数比较确认查询与指针训练保留了 pmi 语言核心的所有张量。新集成检查点为 `runs/semantics-pmi-pointer/checkpoint.pt`；旧模型没有覆盖。上述读取仍是原文前缀引导复制，没有学会语义改写问答，也没有接入持久学习驱逐或其他模态。单独的学习驱逐实验见 [学习遗忘](learned-forgetting.md)。

## 复现与限制

数据下载链接按固定 revision 生成，`prepare` 接受本地 Parquet，来源仍需核对。现有 `.venv` 用 `--no-sync` 保留 CUDA PyTorch。训练输出目录需为空；语义训练保存周期快照，但目前不支持续训，不应使用 FineWeb 的续训入口恢复此混合目标。

```bash
curl -fL --output data/benchmarks/hellaswag-train.parquet \
  'https://hf-mirror.com/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/train-00000-of-00001.parquet'
curl -fL --output data/benchmarks/hellaswag-validation.parquet \
  'https://hf-mirror.com/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet'
uv run --no-sync python -m ai.train_semantics prepare \
  --output data/hellaswag-new --examples 30000 --dev-examples 512
uv run --no-sync python -m ai.train_semantics train \
  --data data/hellaswag-new --output runs/semantics-new --steps 4000 \
  --score-mode pmi --score-scale 10 --label-smoothing 0.1 \
  --replay-weight 1 --lr 0.0002
uv run --no-sync python -m ai.benchmark_commonsense evaluate \
  runs/semantics-new/checkpoint.pt --data data/benchmarks/hellaswag-shuffled-1024.jsonl \
  --examples 1024 --pmi --output results/hellaswag-semantics-new.json
curl -fL --output data/benchmarks/piqa-validation.parquet \
  'https://hf-mirror.com/datasets/baber/piqa/resolve/142f6d7367fd9877f0fb3b5734ea6a545f54cdd1/piqa_validation.parquet'
uv run --no-sync python -m ai.benchmark_transfer prepare \
  --exclude-training data/hellaswag-new/train.jsonl --data data/benchmarks/piqa-new.jsonl
uv run --no-sync python -m ai.benchmark_transfer evaluate \
  runs/semantics-new/checkpoint.pt --data data/benchmarks/piqa-new.jsonl \
  --output results/piqa-semantics-new.json
```

观察/指针重训沿用 [子词实验](subword-results.md) 的命令，将 `--init` 替换成新核心及新观察器、并选新的输出路径即可。完整训练/评估报告在 `results/semantics-*.json`、`results/hellaswag-semantics-*.json` 和 `results/piqa-*.json`。

本轮 36 项测试通过，新增覆盖了来源隔离、验证标签不读取、续写/padding mask、选项排列一致性、差分抵消、梯度及训练/独立评分一致性。真实检查点的在线和读取能力另外通过独立评估验证，单元测试不作为常识能力证据。

后续需要针对事实和因果知识设计训练课程，在未见的表达、来源和任务上验证自由回答，并研究在线纠错及语义查询。仅通过这些选择题监督，没有达到正常常识；当前实验也不足以证明更丰富数据、知识蒸馏或不同规模的 LSTM 不可行。完整目标继续保持未完成。
