# 问题向量选择观察位置与精度

2026-10-18：新增可训练的区域查询器，将短读从固定前缀改为问题选择的 64-token 窗口。在相同来源检索与读取器下，SciQ validation EM 从固定前缀的 39.68% 提升至 43.07%，交付量均为 48,271 个证据 token。不过训练前查询器选窗口已有 42.28%，本次区域训练的额外收益没有充分统计证据；重新训练的精度策略也未改善固定窗口。正常常识和完整智能目标仍未达成。

## 实现与训练信号

新增 `src/ai/window_observer.py` 和 `src/ai/window_precision.py`。它们复用 FineWeb/FineWeb-Edu 核心的冻结 BPE embedding、已有文档查询器及问题条件化 LSTM 跨度读取器。语言核心、文档检索器和读取器均未更新。区域查询器从文档查询器复制初始化，随后独立训练；没有替换原查询检查点。

```mermaid
flowchart LR
    Q[自然问题] --> D[冻结文档查询 LSTM]
    Q --> R[可训练区域查询 LSTM]
    D --> V[128 维来源向量 + 128 维区域向量 + 精度坐标]
    R --> V
    V --> S[文本来源：选文档与 64-token 窗口]
    S --> A[冻结 LSTM 跨度读取器]
    A --> P[精度策略：问题向量与短读统计]
    P -->|需要升级| F[同一来源最多 256 token 的完整重读]
    F --> A
```

区域编码器使用 RMSNorm、投影、双向 LSTM、注意力池化和归一化查询/证据头。文本在 ingest 时截断至 256 BPE token，以宽度 64、步长 32 切窗，并补齐覆盖末尾的最后一个窗口。所有窗口均在 ingest 时编码，运行时区域向量选择余弦分数最高的一窗。来源原文保留，交付包只包含选中原文、原始 BPE token 和重新定位的字符偏移；不会把未读前后文交给读取器。

训练使用 SciQ train 的答案跨度构造所有包含完整答案的正窗口，以文档内部多正例对比损失更新区域 LSTM 和两个投影头。9,329 个有支持文本的训练问题中，5,633 个同时满足答案可对齐且存在多个窗口；其余不参与该区域损失。范围与答案跨度最大长度沿用读取器的 256/96/24 token 限制。训练只优化区域组件，embedding 保持逐项不变。

运行查询只接收问题，来源只接收文本，不接收答案或目标来源。`observe(..., source=...)` 的强制来源参数只用于离线 oracle 诊断，以及升级时固定已选来源；真实首次观察使用文档向量自行检索。来源身份哈希检查 train/development/validation 不相交；训练会加载 validation 做来源隔离检查，但其答案不进入梯度、阈值或检查点选择。

## 区域训练与对照

初始化为 `runs/token-query-seed42/checkpoint.pt`；读取器为 `runs/span-edu-pilot/checkpoint.pt`。区域模型训练 1,000 步，batch 32，AdamW lr=0.0003，temperature=0.07，梯度裁剪 1，seed 42。每 100 步以 development 长文本可对齐子集的窗口召回选择检查点，选中第 300 步；没有按 validation 选择。

| development 指标 | 训练前 | 选中检查点 |
| --- | ---: | ---: |
| 637 个长文本可对齐问题的答案窗口召回 | 88.38% | 90.58% |
| 全部 1,052 题的正确来源窗口包含答案比例 | 81.84% | 83.17% |
| 实际检索后窗口读取 EM | 40.97% | 42.30% |

后续步数未持续改善，1,000 步的长文本窗口召回回落至 88.54%。训练轨迹保存在 `runs/window-query-seed42/metrics.json`。`initial_checkpoint.pt` 保留未经区域训练的控制模型；本次运行在训练后从原始查询检查点重建该控制，权重与初始化一致，后续训练入口会直接保存它。

## validation 的真实读取结果

保留全部 887 个有支持文本的问题，拒答计错。文档检索 Top-1 始终为 64.04%，各模式逐题选中同一来源；只改变读取位置或长度。打乱控制只循环错配区域查询向量，保留原文档查询、原问题及读取器。官方 test 未使用；同一个 validation 已用于多轮历史研究，以下为探索性结果。

| 读取方式 | EM | F1 | 证据 token | 非前缀读取题数 |
| --- | ---: | ---: | ---: | ---: |
| 固定前 64 token | 39.68% | 45.25% | 48,271 | 0 |
| 未训练区域查询选择窗口 | 42.28% | 48.02% | 48,271 | 285 |
| 训练后区域查询选择窗口 | 43.07% | 48.82% | 48,271 | 265 |
| 错配区域向量 | 33.82% | 38.88% | 48,271 | 354 |
| 单次完整读取，最多 256 token | 46.34% | 52.22% | 95,520 | 0 |

训练后窗口相对前缀修正 45 题、损伤 15 题，净增 30 题。相对训练前窗口修正 15 题、损伤 8 题，净增 7 题，双侧配对二项检验 p=0.210；不能把窗口位置选择的全部收益归因于此次训练。相对错配区域向量修正 100 题、损伤 18 题，说明当前结果依赖正确问题与区域的关联，但不证明跨域或改写泛化。检验未作多重比较校正，且只有一个区域训练种子。

报告为 `results/window-query-seed42-{init,trained}-{dev,validation}.json`，包含每题答案、来源、窗口起止和计费。固定前缀与完整读取的所有答案、来源及交付量复现旧 `results/token-query-seed42.json`，原基线未漂移。

## 重新训练精度策略

旧前缀精度策略不兼容新窗口分布。新入口重新生成 `data/sciq-window-precision-seed42`，每个 split 都缓存实际检索与正确来源 oracle 的短读/完整读取反事实。策略接收拼接后的 256 维问题查询和 11 项短读统计，监督目标仍为两种读取的 EM 差；没有完整读特征进入决策输入。

训练 1,000 步，batch 64，AdamW lr=0.001，seed 42；阈值和检查点只按 development 实际检索的 `EM - 0.1 × 读取量 / 单次完整读取量` 选择，选中第 100 步。development 升级 9 题、净修正 2 题，但这一收益未迁移到 validation。

| validation 策略 | EM | 升级题数 | 证据 token | 预设效用 |
| --- | ---: | ---: | ---: | ---: |
| 固定问题窗口 | 43.07% | 0 | 48,271 | 0.380130 |
| 新精度策略 | 43.07% | 7 | 49,781 | 0.378549 |
| 单次完整读取 | 46.34% | 无初次短读 | 95,520 | 0.363360 |

7 次升级全部为两种读取都错误，没有修正或损伤答案，只增加 1,510 token。成本匹配的随机升级解析期望效用为 0.379134，略高于该策略；这是期望对照，不是实际运行。固定来源上共有 37 个可被完整读修正、8 个会被完整读损伤的问题，说明仍有选择空间，但该策略没有学会可靠识别。

`AdaptiveWindowQA.answer(question)` 先真实短读、计算策略，再仅在升级时真实重读；`answer_fine` 是独立完整读取基线。审计执行时粗读诊断复用自适应第一次读取，不重复计费。实际运行报告 `results/window-precision-seed42-runtime.json` 与缓存评价 `results/window-precision-seed42-cached.json` 的全部 887 题答案、动作、EM/F1 和计费一致。

## 成本与验证边界

validation 的来源文档索引编码 103,378 token，区域索引额外编码 173,626 token，总计 277,004。固定前缀/完整读取本身不需要区域索引。正文交付量只有完整读取的 50.53%，不能据此宣称总计算、IO 或延迟减半：额外区域索引和问题编码均有成本，当前没有有界区域索引或缓存集成。

193 项测试通过。新增测试覆盖区域标签对齐、真实循环参数梯度、冻结 embedding、Unicode/byte-level BPE 偏移、包内前后文隔离、检查点恢复，以及精度策略在完整读之前决策和升级重复计费。

`scripts/audit_window_observer.py` 核验 887 题独立逐题重载、1,781 次真实来源调用和 145,301 个交付 token（自适应 49,781 加独立完整基线 95,520）。查询、区域、读取器和精度策略权重均未变；批量缓存与逐题策略分数的最大差为 0.0000108，动作完全相同。结果见 `results/window-observer-audit.json`。

这仍是外部证据的检索与跨度提取。它没有改善或验证闭卷常识，没有把新知识写入语言核心，也未将新区域源接入版本化反馈、学习驱逐或图像/音频输入。FineWeb 提供已有预训练基础，本轮区域/精度监督来自 SciQ（CC BY-NC 3.0）；不能称为纯 FineWeb 自主学会观察。下一步应优先验证未复用来源上的区域泛化、窗口边界上下文损失和来源错误判断，再决定是否扩大训练。

## 复现

使用新输出目录，保留已安装 CUDA PyTorch：

```bash
uv run --no-sync python -m ai.window_observer train \
  --init runs/token-query-seed42/checkpoint.pt --data data/sciq \
  --output runs/window-query-new --steps 1000 --eval-every 100 \
  --batch-size 32 --lr .0003 --seed 42 --window 64 --stride 32
uv run --no-sync python -m ai.window_observer evaluate \
  runs/window-query-new/checkpoint.pt --split development \
  --output results/window-query-new-dev.json
uv run --no-sync python -m ai.window_observer evaluate \
  runs/window-query-new/checkpoint.pt --split validation \
  --output results/window-query-new-validation.json
uv run --no-sync python -m ai.window_precision prepare \
  --query runs/token-query-seed42/checkpoint.pt --region runs/window-query-new/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt --output data/window-precision-new
uv run --no-sync python -m ai.precision_observer train \
  --cache data/window-precision-new --output runs/window-precision-new \
  --steps 1000 --eval-every 100 --cost-weight .1 --selection-mode learned --seed 42
uv run --no-sync python -m ai.precision_observer evaluate \
  runs/window-precision-new/checkpoint.pt --cache data/window-precision-new \
  --output results/window-precision-new-cached.json
uv run --no-sync python -m ai.window_precision runtime \
  --query runs/token-query-seed42/checkpoint.pt --region runs/window-query-new/checkpoint.pt \
  --reader runs/span-edu-pilot/checkpoint.pt --policy runs/window-precision-new/checkpoint.pt \
  --output results/window-precision-new-runtime.json
uv run --no-sync python scripts/audit_window_observer.py
```

最后一条默认审计本机已保存的 seed 42 报告。审计新运行时传入 `--trained`、`--initial`、`--runtime`、`--cached`、`--cache` 和 `--output`，并先用同一 evaluate 命令评测新运行的 `initial_checkpoint.pt`。
