# 更多文本与训练预算的候选方案

当前阻塞状态：连续三轮实际核实，交互GPU应用PID364398仍存活，GPU剩余约2.1GiB，预定资源测试无法可靠执行；新训练尚未开始。目标暂记资源阻塞，未完成、也未证明架构不可行。[实际观察](../results/diverse82/resource-block-observation.json) 记录当时显存和PID。三个后台等待进程仍保留；应用退出后自动衔接资源测试、训练及评分，不需重新启动。此记录是该时刻快照，之后状态须检查真实进程和新产物。

2026-10-18：这是后续候选的 [绑定数据设计](../results/diverse82/design.json)，不是已启动训练或已取得能力。当前容量问答两臂均已结束，原有自动评分及反馈保持流程仍在执行。整体目标仍为常识、推理期学习、不同输入端及自主查询观察，尚未完成。

后续状态：[容量问答及保持已全部完成](capacity-qa-results.md)，首次保持重载OOM修复并成功恢复。首个排队资源测试按规则拒绝未完成检查，日志 `/tmp/diverse82-resource-probe.log` 保留。现已重新排队等待实际存活的交互GPU应用PID364398退出，再检查恢复后的完整证据并运行，日志 `/tmp/diverse82-resource-probe-recovery.log`。不停止其他应用，也不将排队说成已测量或已训练。

## 已实际启动的衔接进程

原资源测试等待 shell PID366013 仍存活；新增训练启动器 PID366616 和最终评分等待进程 PID366781 已启动，分别记录在 `/tmp/diverse82-launch.log`、`/tmp/diverse82-assess.log`。训练启动器等待原资源测试 shell 结束，不重复运行资源测试，然后验证完整报告与数据/代码身份，并按固定规则生成 `results/diverse82/plan.json`，交给现有训练器执行。任一步失败则记入 `launch-execution.json` 并停止；不覆盖历史、不自动重启或缩小模型。

当前 `launch-execution.json` 的真实状态为 `waiting_probe`，正式计划、训练目录和评分目录尚未创建。各进程须通过实际 PID/工具会话继续核实，不能仅凭文件判断存活。不要重复启动这些进程。

启动器完成固定训练后会运行扩展的 BF16/大缓存采样审计。最终评分等待进程要求训练和采样审计成功，才创建新评分目录；随后两次独立加载最终核心，计算全部固定旧语料loss、PIQA/HellaSwag候选分数、自由生成、上下文/预测适配，以及新语料相同seed74、32批8×256窗口loss，要求输出完全一致。它不启动下游问答或迁移观察连接器。

```bash
# 以下展示已运行的入口；不要重复执行。
uv run --no-sync python scripts/run_diverse_pretraining.py --wait-probe-pid 366013
uv run --no-sync python scripts/assess_diverse_pretraining.py --wait-launcher-pid 366616
```

260项测试通过，[入口验证记录](../results/diverse82/pipeline-entry-verification.json) 绑定脚本和日志，包括直接CLI导入及缺少资源报告/训练未完成时拒绝、固定吞吐选择规则、FP16假冒BF16、无效计时和内存余量错误。首次直接CLI曾暴露 `scripts` 包导入错误，已修正并通过真实CLI拒绝检查；原入口失败日志保留。通过这些检查不表示全规模资源测试、训练或能力已经通过。

## 为什么准备这个候选

7,138 万参数核心目前从头训练约 6,554 万目标 token，没有正常常识证据，不能认为已经充分训练。现有 [独立新分片](fineweb-expansion-and-overlap.md) 提供过滤后 2.718 亿训练 token，约为旧训练缓存的 4.9 倍，并已完成全量 token、来源、划分与排除审计。

候选从头初始化同样宽 1,024、八层、BPE4096、7,138 万参数的残差 RMSNorm LSTM，无注意力/FFN，不继承旧模型权重。目标 1,073,741,824 个训练 token（约 10.74 亿），131,072 步，每步 8,192 个目标 token，seed 82，AdamW lr 0.0005，1,000 步预热及固定总 horizon 余弦衰减。采样是按文档选随机窗口，累计 token 不是独立 token 覆盖或完整轮数。

这是数据、训练量、精度、上下文长度一起改变的候选，用于检验实际能力是否推进，不是隔离某一因素的匹配因果实验。只评估固定最后一步，不按基准成绩挑选中间检查点。未来仍需下游知识调用及观察连接器训练；自回归预训练本身不教查询、观察精度或学习驱逐。

## 已排队的全规模资源测试

`probe_pretraining_precision.py` 会在现有 `finish_capacity_qa.py` 进程退出后启动，先要求全部实际训练审计、两次评分、反馈保持重载与语言保持报告通过且哈希相符。它不重新启动当前任务。等待中的独立 shell 会话已存在，不能重复启动；实际结果将写入 `results/diverse82-resource-probe.json`，日志为 `/tmp/diverse82-resource-probe.log`。

每个设置用全新 7,138 万参数模型，3 次预热及 20 次计时更新，比较：

| 精度 | batch | 序列长度 | 每步目标数 |
| --- | ---: | ---: | ---: |
| FP32 | 8 | 256 | 2,048 |
| BF16 | 8 | 256 | 2,048 |
| BF16 | 16 | 512 | 8,192 |
| BF16 | 8 | 1,024 | 8,192 |

检查真实 LSTM dtype、有限梯度、FP32 主权重及 Adam 状态，记录显存与吞吐。从通过检查、至少保留 1 GiB allocator 余量的两种 8,192-token 形状中选实测吞吐最高者，再物化固定训练方案。OOM 只记录该候选失败，不视为整个架构不可行。任何其他数值错误中止测试。当前资源测试尚未执行，不能声称 BF16 提速或大 batch 可用。

```bash
# 独立复跑需等 GPU 空闲，并使用新的输出文件；本次已排队。
uv run --no-sync python scripts/probe_pretraining_precision.py \
  --after-checks results/capacity81-qa/checks-execution.json \
  --output results/diverse82-resource-probe.json
```

测试使用随机 token，不用于报告语言能力，不保存训练模型；耗时估算应基于实际每步时间并另加评估/保存开销。长期数值稳定性仍需正式训练观察。

## 大缓存与精度审计

现有 `audit_capacity_pretraining.py` 已支持显式 `--max-data-bytes` 和 BF16 身份/主权重/Adam 状态核对。该上限约束缓存文件大小，实际 RAM 可更大。旧容量小核心的 [重新审计](../results/capacity80/small-audit-precision-compatible.json) 通过，窗口轨迹与历史完全一致；大缓存 BF16 检查仍需真实正式训练检查点。

新缓存准备、有限 13 词去重规则的覆盖缺口及词表历史见 [数据记录](fineweb-expansion-and-overlap.md)。不能把新候选称为严格语义去污染模型，也不能仅凭预测 loss 达标认定具有正常常识或完成完整目标。
