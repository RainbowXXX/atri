# 空间观察接入 FineWeb 语言 LSTM

后续已实现 [空间与文本的同一会话适配器](spatial-online-results.md)，实际接通推理期反馈与包版本失效；实验发现在线学习会严重损坏本页的空间查询能力。本文数字仍指不使用适配器的冻结基线，不能推广到在线更新后。

2026-10-18：已将合成空间端接到现有冻结语言核心。同一个 LSTM 的状态先生成查询，再接收查询实际选中的观察，最后通过原有共享词表输出文本。两个训练种子在同一批内容隔离请求上均答对 256/256。它验证受控信号的观察闭环，不能说明已具备自然视觉、正常常识或通用智能。

## 实现

入口为 `src/ai/spatial_language.py`。冻结 `runs/edu-qa/checkpoint.pt`（FineWeb/FineWeb-Edu 预训练后经 SciQ 问答训练；SHA256 `1bcb6cf55413d7af43101046313739ad203941f39c7388e49af5254f692e8ca1`），只训练 640,134 个连接参数，没有新增语言模型输出头。FineWeb 数据准备和预训练复现见 [数据训练](fineweb-training.md)。

```mermaid
flowchart LR
    P[标识预览 16 个数] --> E[可训练预览投影]
    E --> L[冻结语言 LSTM]
    Q[自然语言问题] --> L
    L --> H[查询头 6 维]
    H --> S[实际空间端口：区域与精度]
    S --> C[粗读或细读投影]
    C --> R[延续同一语言 LSTM 状态]
    R --> T[原词表逐词元生成文本]
```

四格中随机排列四个对象，每格有一个常量 bit 和一个零均值棋盘相位 bit。预览只包含对象标识，不能包含答案属性；问题例如 `Question: What is the detail bit of object 3?\nObserve:`。问题经原分词器编码，左侧用空格词元补足至少 32 个词元，训练与单例评估一致。预览投影通过单个换行词元的 embedding offset 注入语言核心，然后输入问题。问题末尾隐藏状态生成四维区域分数与二维精度分数。

端口以 argmax 离散选择实际区域，返回粗读的 6 个均值或细读的 96 个数，带来源、版本与区域。观察投影通过一个换行词元注入**延续的问题循环状态及注意力缓存**，再输入 `\nAnswer:`，使用原有全词表头贪心生成，最多 8 个词元，遇 EOS 停止。生成过程不传答案标签、不限制为两个候选词；文本 strip 后与 `zero` / `one` 精确比较。

训练仍是明确监督：区域 CE + 必要精度 CE + 答案词元 CE，答案含 EOS。训练用正确区域裁剪，细节任务总用细读，粗任务轮换粗/细读；查询不通过 argmax 反传，也没有用奖励自行发现最小精度。评估才由学习查询实际调用端口。连接投影使用两层 MLP；没有独立的控制 LSTM 或二分类答案头。

`language.py` 的 cuDNN 训练前向条件已扩展：输入或传入 h/c 需要梯度时启用可微前向，并在 finally 中恢复模块模式。这允许梯度穿过冻结 LSTM 的 embedding offset 和后续状态；冻结参数仍无梯度，也不更新。

## 真实训练与评估

两种子 63/64 各训练 1,000 步，batch 32、AdamW、lr 0.001、梯度裁剪 1，均保存最后一步，不按测试分数选择。分别覆盖 4,884 / 4,883 个训练场景。场景完整内容码经 SHA256 分组，test 为五组中的一组，同一场景的所有问题保持同组。评估固定 seed 63002，共 256 次请求、232 个独特场景、253 个独特“场景/对象/任务”组合；不将重复请求当成独立场景。

| 同一训练模型的读取干预 | seed 63 文本 EM | seed 64 文本 EM | 平均返回标量 |
| --- | ---: | ---: | ---: |
| 学习区域 + 学习精度 | 100.00% | 100.00% | 68.05 |
| 学习区域 + 固定细读 | 100.00% | 100.00% | 112 |
| 学习区域 + 固定粗读 | 70.31% | 70.31% | 22 |
| 错读下一格 | 49.61% | 49.61% | 68.05 |
| 读取后清空观察值 | 22.66% | 41.80% | 68.05 |

两种子的学习区域/精度均为 100%；125 个粗任务和 131 个细任务分别全对。固定粗读的粗任务全对，但细任务仅 55/131。按需读取相对固定细读少返回 39.24% 标量，计算为 `1 - 68.0546875 / 112`。成本包含每次 16 数标识预览和实际包，清空干预仍按实际读取收费。该计数不是 FLOPs、传感器访问、时延或内存节省；没有单独训练固定策略基线。

清空观察后可自由生成 `plasma` 等原语言词汇，不能简单理解为随机二分类。干预显示观察是这个任务成功回答的必要条件，但没有证明 FineWeb 预训练比随机核心更优，也没有测试问题改写、未见对象类型、自然 RGB 图像或音频。

报告和逐次读取轨迹位于 `results/spatial-language{63,64}.json`，独立进程重载为对应的 `-reload.json`。初始连接参数的评估另存 `results/spatial-language63-initial.json`：同一 256 次请求文本 EM 为 0%，区域正确率 23.44%，默认均选细读。检查点位于 `runs/spatial-language{63,64}/checkpoint.pt`，只保存连接参数、初始参数、优化器、来源核心哈希、配置、训练场景集合与历史，加载时拒绝不匹配核心。

## 复现

```bash
uv run --no-sync python -m ai.spatial_language train \
  --core runs/edu-qa/checkpoint.pt --output runs/spatial-language-new \
  --steps 1000 --batch 32 --seed 63 --device cuda
uv run --no-sync python -m ai.spatial_language evaluate \
  --core runs/edu-qa/checkpoint.pt \
  --checkpoint runs/spatial-language-new/checkpoint.pt \
  --output results/spatial-language-new.json --examples 256 --seed 63002
```

输出目录/报告必须是新路径。将 evaluate 的输出换成 `results/spatial-language-new-reload.json` 再运行即可独立重载复核；加 `--initial` 评估保存的未训练连接参数。

```bash
uv run --no-sync python scripts/audit_spatial_language.py \
  --reports results/spatial-language63.json results/spatial-language64.json \
  --output results/spatial-language-audit.json
uv run --no-sync python -m unittest discover -s tests
```

两种子的独立重载共 2,560 条读取/生成记录完全一致，`results/spatial-language-audit.json` 审计通过。审计重建所有训练采样场景及测试场景，独立从源信号符号/相位解答案，核对来源、版本、查询、精度、成本、划分、分数、检查点哈希、参数变化、优化器步数以及重载全部查询/生成记录。它没有逐步重放所有优化器更新。225 项测试通过，包括 CPU/CUDA 上冻结核心的跨状态梯度、模式恢复、batch/单例查询一致、预览不泄漏属性、观察改变 h/c 与注意力缓存、连接参数保存重载。

本页冻结实验不包含会话反馈更新。后续 [共享适配实验](spatial-online-results.md) 已接通空间包反馈、来源版本回放和文本更新，但出现跨输入遗忘，尚未稳定保留本页能力。[学习驱逐](learned-forgetting.md) 仍未与该空间反馈路径统一训练。
