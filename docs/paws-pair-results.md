# PAWS 非等价监督与会话适用范围

2026-10-18：完成词元对齐比较器的域内校准，以及新增 PAWS 监督/零辅助梯度的两臂训练。PAWS 测试辨别能力改善，但科学问题改写迁移仍弱，并继续损坏一条原本正确的回答。实验组件不接入默认来源管线，正常常识、稳定推理期学习和完整目标仍未达成。

## 先排除阈值失配

上一轮 [词元对齐模型](pair-equivalence-results.md) 直接使用 QQP 开发阈值，在 32 个诊断改写上答对 11 个、相邻非等价请求误激活 6 次。本轮新增 `scripts/calibrate_pair_scope.py`，严格复用历史余弦校准的两个 SciQ development 会话、原问题、改写、困难负例与随机负例，而非重新挖更容易的负例。原问题按实际精确身份旁路处理，其余按最高比较 logit 搜索阈值，目标仍为正例召回、困难负例拒绝及随机负例拒绝的平均值。

旧比较器选出阈值 2.1821，开发正例召回仅 17/32（含 16 个必过原问题），两个负例群均全部拒绝。固定后在诊断上拒绝全部 32 个改写，答对 1/32、误激活 0/32。靠域内阈值保护旧答案会牺牲已有迁移，不能视作问题解决。这是看过此前诊断后追加的探索性对照，不是新独立最终测试。

## PAWS 数据与隔离

使用 Google PAWS-Wiki `labeled_final`，提供词汇高度相似但语义不同的人工标注句子对，也包含等价正例。来源为 [Google 数据集仓库](https://github.com/google-research-datasets/paws) 与 [Hugging Face 数据卡](https://huggingface.co/datasets/google-research-datasets/paws)，固定版本 `161ece9501cf0a11f3e48bd356eaa82de46d6a09`。Google 下载地址返回 403，改由 `hf-mirror.com` 获取同版本 Parquet，并逐文件核对 Hub LFS SHA256；未改用其他内容。

`ai.paws_pair prepare` 规范化大小写与空白，去除反向重复问题对，排除 QQP 已用训练题、全部官方 dev 问题文字、SciQ 各 split 问题及已有诊断改写文字。PAWS 全部可用官方 validation 句子也从训练中排除。最终训练 49,289 对，开发从 7,983 个可用 validation 对固定抽取 2,000 对。准备和训练没有读取 PAWS test；模型选择完成后才下载并评测 test。

评测进一步排除与已用 PAWS train/全部可用 validation、QQP train/development 相交的句子文字，并去重无序对，官方 8,000 个 test 对剩 7,972 对，正例 3,516；这是过滤后的官方 test 子集，不是完整官方排行榜成绩。文字隔离不是语义去污染。数据卡声明可用于任何用途并请求致谢 Google LLC；准备元数据保留来源、版本和哈希。

## 匹配训练

两臂均从上一轮保存的词元对齐模型初始化，结构、初始参数、数据和采样顺序相同，冻结核心 embedding，每步各抽 QQP 与 PAWS 32 对，分别均衡正负例：

| 设置 | 实际梯度目标 |
| --- | --- |
| 对照 | QQP loss + 0 × PAWS loss |
| 候选 | QQP loss + PAWS loss |

两臂均实际计算辅助前向和损失，训练 800 步、lr 0.0003、seed 42，318,881 个可训练参数，总参数 1,891,745。两臂各见 QQP 25,600 对次（17,953 个不同训练对），PAWS 25,600 对次（19,829 个不同训练对）。零乘数使对照没有 PAWS 梯度，不称为相同有效梯度工作量。

每 100 步对 QQP/PAWS 两个 2K 开发集分别搜索 F1 阈值，以两任务 F1 平均值选择检查点。候选选 800 步，对照选 500 步；实际训练预算相同，但最终比较的检查点更新次数不同。两臂均完整训练至 800 步，保存了全部开发历史；当前训练没有中途恢复入口。

## 固定评测结果

| 模型 | PAWS test accuracy | PAWS test F1 | TP / FP / FN |
| --- | ---: | ---: | --- |
| 训练前比较器 | 44.87% | 0.6101 | 3438 / 4317 / 78 |
| 继续训练对照 | 45.08% | 0.6104 | 3430 / 4292 / 86 |
| PAWS 监督候选 | 63.45% | 0.6607 | 2837 / 2235 / 679 |

全判负基线准确率为 55.90%。候选超过该基线，较匹配对照逐对修复 2,129、回退 665，证实本次监督在 PAWS 分布上有收益。不过仍有 2,235 个假阳性，不能称可靠语义判断；单种子且只在一个外部领域验证。

三个比较器再各自按前述相同 SciQ development 工作负载校准范围阈值，然后在固定历史会话生成：

| 范围模型 | 开发阈值（logit） | 改写正确 / 32 | 唯一预期匹配 / 32 | 相邻非等价误激活 / 32 |
| --- | ---: | ---: | ---: | ---: |
| 训练前比较器 | 2.1821 | 1 | 0 | 0 |
| 继续训练对照 | 1.6849 | 1 | 2 | 0 |
| PAWS 监督候选 | 0.6976 | 7 | 8 | 2 |
| 历史余弦来源门控 | 0.6605（余弦） | 12 | 14 | 3 |

候选比匹配对照多回答六题，但仍低于旧余弦门控，且两次误激活均改变输出。“有脊椎”仍匹配“没有脊椎”；“什么力把物体拉向地球”错配到电池问题，将冻结核心正确的 `gravity` 改成 `motion`。不能以相较宽松阈值的误激活减少，宣称旧知识安全已解决。

同一历史 5K QQP 样本上，候选/对照 F1 为 0.6661/0.6584，均低于历史余弦基线 0.6743。这个 QQP 样本和 SciQ 自编诊断已经被此前实验查看，属于重复探索，不再作为新独立测试；检查点与阈值仍只按开发数据选择。SciQ 当前目标按会话来源版本评分，原问题接受过显式标签反馈与合成修正，不代表自然科学常识成绩。

## 审计与复现

208 项测试通过。独立训练审计重新生成 800 步抽样轨迹、核对初始化和数据哈希、依据保存的开发历史重算选择步骤，确认两臂同参数量及 embedding 未变；没有重放全部优化器更新。独立进程重载三个模型，7,972 对 PAWS 分数/预测一致；三个域内校准比较器各自的 5,000 对 QQP 与 64 次生成诊断也重载一致。生成清空答案回放/审计存储，实际零来源正文读取，原问题输出及所有共享/适配器权重保持不变。

主要产物：

- 数据：`data/paws-pairs/metadata.json`，原 Parquet 位于 `data/benchmarks/paws/`。
- 检查点：`runs/paws-pair-matched-seed42/{candidate,control}/checkpoint.pt`；同目录上层 `protocol.json`、`metrics.json`。
- 测试与训练审计：`results/paws-pair-test-seed42.json`、`results/paws-pair-test-seed42-audit.json`、`results/paws-pair-training-audit.json`。
- 范围校准与迁移：`results/paws-scope-{candidate,control}-{calibration,transfer}.json` 及各自 `transfer-audit.json`。
- 训练前域内对照：`results/pair-scope-calibration-seed42.json`、`results/pair-scope-transfer-seed42.json` 及其审计。

已有固定版本 Parquet 后，使用不存在的输出目录：

```bash
uv run --no-sync python -m ai.paws_pair prepare --output data/my-paws
uv run --no-sync python -m ai.paws_pair train \
  --data data/my-paws --output runs/my-paws --device cuda
uv run --no-sync python scripts/evaluate_paws_pairs.py \
  --data data/my-paws --runs runs/my-paws --output results/my-paws-test.json --device cuda
uv run --no-sync python scripts/calibrate_pair_scope.py \
  --checkpoint runs/my-paws/candidate/checkpoint.pt \
  --output results/my-paws-scope.json --device cuda
uv run --no-sync python scripts/evaluate_pair_transfer.py \
  --checkpoint runs/my-paws/candidate/checkpoint.pt \
  --scope-calibration results/my-paws-scope.json \
  --output results/my-paws-transfer.json --device cuda
```

`evaluate_paws_pairs.py` 与 `evaluate_pair_transfer.py` 均支持 `--audit-report` 对原报告进行独立重载；`scripts/audit_paws_training.py --runs runs/my-paws --paws data/my-paws --output results/my-paws-training-audit.json` 验证轨迹与选择。Parquet 下载路径模板为 `https://hf-mirror.com/datasets/google-research-datasets/paws/resolve/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/{train,validation,test}-00000-of-00001.parquet`，本地分别命名为 `train.parquet`、`validation.parquet`、`test.parquet`。

本轮没有修改 FineWeb 生成核心。证据支持增加高词汇重叠的非等价监督，而不支持将这个监督模块视为已经具备正常常识。后续仍需检验关系辨别的领域迁移、更多训练覆盖与种子复现，并同时衡量适配器误用和真实改写召回。
