# 奖励查询与在线内容学习能否共存

2026-10-18：接通奖励训练的查询层与循环内容适配器，比较文本学习时是否保留实际观察包。两配置都学会了显式交付的文本原题，查询区域和精度保持正确；空间回答仍有损伤，包回放没有稳定改善。PIQA 接近随机，不能据此认定已有正常常识。

## 结构与实验边界

语言核心来自 FineWeb/FineWeb-Edu 预训练与 SciQ 训练，保持冻结。沿用 [奖励查询实验](bandit-query-results.md) 的 v1 策略：42 参数查询残差层已接受 600 步奖励更新，内容适配器尚未更新。配置 A 使用空间桥 63、策略 69、反馈种子 71；B 使用空间桥 64、策略 70、反馈种子 72。不是两个独立语言预训练种子。

每配置四个独立会话，每会话从同一策略重新加载。先用奖励学得的查询实际读取四个训练场景的包，两臂共享这些包。核验器只在包充分时交付从包解出的答案。两臂都先学习这些反馈，随后：

- `text_replay` 清空空间回放，保留已更新的内容权重和优化器，再学习八条 SciQ 反馈。
- `packet_replay` 保留这四个包，与相同八条文本反馈共同回放。

回放容量均为 12，每条反馈 20 步、学习率 0.005。两臂初始化、交付反馈与更新步数匹配，但回放条目数、梯度内容和计算量不同，不是等回放量对照。保存实际预览和返回包，不保存完整场景或旧 hidden。SciQ 使用 test 中的明确交付答案，结果衡量反馈记忆，不是保留集知识泛化。

文本更新之后，各臂再用 32 步、每步 32 次实际读取的标量奖励刷新查询。内容更新不改变查询参数，查询刷新不改变内容参数；两臂使用相同查询 RNG 和奖励轨迹。冻结问题状态负责控制，内容适配从观察包和回答阶段开始。

## 结果

每配置固定 128 个内容隔离空间请求，四个会话反复评估。因此下表的 512 次评估不是 512 个独立场景。初始空间回答、区域选择和精度选择均为 100%。

| 配置与文本学习后的指标 | 清空空间回放 | 保留实际包回放 |
| --- | ---: | ---: |
| A 空间回答 | 509/512（99.41%） | 495/512（96.68%） |
| B 空间回答 | 494/512（96.48%） | 492/512（96.09%） |
| A 文本原题 / 包装提示 | 32/32 / 32/32 | 32/32 / 32/32 |
| B 文本原题 / 包装提示 | 32/32 / 31/32 | 32/32 / 32/32 |
| A PIQA 原始候选似然均值 | 47.66% | 46.68% |
| B PIQA 原始候选似然均值 | 45.51% | 46.48% |

两臂各阶段的区域、精度选择均为 100%；平均返回标量 A 为 62.78125、B 为 59.265625，包含预览，不能当作实际算力或延迟成本。奖励刷新后上述离散指标全部不变。查询控制已经正确，继续刷新查询不能修复内容回答损伤。

PIQA 从历史 `piqa-shuffled-1024.jsonl` 固定抽取 128 题，两配置和全部阶段使用同一批题，标签仅评分。初始原始候选似然准确率为 59/128（46.09%），token 归一化 50%，byte 归一化 46.875%。报告保留三种评分及逐题分数；使用实际适配后的循环轨迹计算候选条件似然，不含 EOS。四会话均值不是扩充后的独立样本量，也不是新保留集。没有可靠常识收益证据。

## 复跑与复核

```bash
uv run --no-sync python -m ai.bandit_retention run \
  --output results/bandit-retention71.json --sessions runs/bandit-retention71
uv run --no-sync python -m ai.bandit_retention run \
  --bridge runs/spatial-language64/checkpoint.pt \
  --policy runs/bandit-query70/learned_v1.pt --seed 72 \
  --output results/bandit-retention72.json --sessions runs/bandit-retention72
uv run --no-sync python -m ai.bandit_retention reload \
  --report results/bandit-retention71.json --output results/bandit-retention71-reload.json
uv run --no-sync python -m ai.bandit_retention reload \
  --report results/bandit-retention72.json --output results/bandit-retention72-reload.json
uv run --no-sync python scripts/audit_bandit_retention.py \
  --reports results/bandit-retention71.json results/bandit-retention72.json \
  --output results/bandit-retention-audit.json
uv run --no-sync python -m unittest discover -s tests
```

命令要求新的输出路径。独立重载先清空反馈/已观察历史/查询反馈，再重算空间查询、生成与 PIQA 分数。审计重建场景、包、反馈答案、划分、成本、参数隔离、更新计数及奖励轨迹；相同两臂的每对奖励轨迹重演一份，不完整重演内容优化器训练。本次全部通过：64 个阶段独立重载，9,216 次空间/文本生成及 16,384 个 PIQA 候选分数完全一致，256 步奖励更新独立重演一致，236 项测试通过。候选分数数量包含重复阶段，不是独立基准样本数。审计结果见 `results/bandit-retention-audit.json`。

正常常识、自然视觉、多端口语义迁移、与学习驱逐的统一仍未完成。FineWeb 数据与预训练入口见 [训练说明](fineweb-training.md)；下一阶段应优先改善并独立评估语言核心的常识和上下文使用，而不是仅增加合成观察任务。
