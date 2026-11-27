# 子词表示与集成读取实验

## 目标与变化

完整目标仍包括正常常识、推理时学习、多输入端和自主查询观察。本轮检验较长有效上下文能否帮助常识，同时避免只升级语言核心却丢失既有的读取机制。没有达到完整目标。

使用 `tokenizers` 的字节级 BPE，词表 4096、训练集拟合、完整 byte alphabet、独立 EOS。训练文本仍是 FineWeb 的 18,117 篇训练文档，验证 1,883 篇。验证文档和 HellaSwag 都不参与词表训练。训练集约 1,541 万 token，原文 5,157 万字节，平均约 3.35 字节/token；这个平均值不是每个随机窗口实际覆盖量。

630 万参数、宽度 384、4 层 LSTM，batch 8、序列 256，训练 4,000 步、累计 819 万 token。验证 token loss 从 8.394 降到 4.317，token perplexity 74.94。子词与字节 loss/perplexity 不直接比较。这次同时改变了表示、模型规模和训练预算，并非单因素归因实验。

词表和预分词文档缓存在 `data/fineweb-bpe/`；检查点嵌入 tokenizer JSON，续训校验缓存和词表哈希。数据准备、断点恢复、评分、生成都支持新词表，旧字节检查点仍以 257 词表加载。

## 常识仍未达标

同一份随机 1,024 题 HellaSwag 样本：总续写似然 24.90%、字节归一化 25.78%、子词归一化 25.98%，随机基线 25%。结果在 `results/hellaswag-subword-4k.json`。换用 BPE 在这次预算下没有常识改善证据，不能由此证明更长期训练或 LSTM 本身不可行。

三个固定提示的自由生成保存在 `results/generation-subword-4k.json`，仍有错误事实和重复。例如法国首都问题没有正确续写，不能视为正常常识。下一阶段需要与语义/知识监督结合，并在未用于监督的数据上验证；只恢复历史原文并不等于理解它。

## 集成观察与复制

语言核心冻结，额外训练 400 个观察 episode，查询 Top-1 从 13.3% 到 98.3%，活动集合命中 100%。逐参数检查确认冻结核心未变化。模型和 tokenizer 在 `runs/subword-observer/checkpoint.pt`。独立重载评估在 `results/subword-observer-evaluated.json`，避免训练过程中的随机状态影响复现。

随后在同一核心上训练 1,500 步 pointer，相关/不相关历史各约 50%。仍用 6 个候选片段、2 个活动槽、前 16 token 线索，自由生成后 48 token；不是语义改写查询。结果在 `results/subword-pointer-evaluated.json`：

| 条件 | 自由生成 token 准确率 | 整段完全恢复 | token loss | 详细读取门 |
| --- | --- | --- | --- | --- |
| 有相关历史 | 98.99% | 98.33% | 0.0213 | 0.9987 |
| 关闭历史 | 1.49% | 0% | 4.3841 | 0 |
| 打乱历史映射 | 1.15% | 0% | 10.5886 | 0.9987 |
| 没有相关历史 | 1.56% | 0% | 4.3245 | 0.0093 |
| 同一不相关任务关闭读取 | 1.56% | 0% | 4.3158 | 0 |

每组 60 个验证 episode、2,880 个生成 token。与字节实验不同单位、不同原文长度，不用数值直接排名。无相关历史时虽基本关门，仍比关闭读取损失略高；不能宣称已经解决全部无关记忆干扰。语言/查询核心在 pointer 训练中保持不变。

## 推理时学习的因果修正

本轮发现之前块级在线更新使用了块末尾的下一 token 标签；它虽没有用于该块先行评分，却属于下一块尚未消费的内容。已修正为仅训练 `logits[:, :-1]` 对应的已读目标，并加入边界标签改变不影响更新梯度的测试。历史在线结果不能当成严格因果更新的证据。

首轮 BPE 训练进程在修正前已启动，其 `results/subword-4k-training.json` 中 online 字段是旧评估，已明确标注，不能用于当前结论。独立重载后的严格评估 `results/subword-4k-online.json` 在 50 个文档 episode 上，基础 loss 4.3626，在线 loss 4.3294。每文档重置适配器，评分在更新前，冻结共享参数逐个不变。这是小幅文本预测收益，尚不证明长期学习、正确知识吸收或纠错能力。

子词观察器的重载评估也使用修正后的更新：无适配 4.3679，在线 4.3453。RNG fork 现在同时保护 CPU/CUDA 状态，适配器在 fork 内初始化；测试确认重复评估一致且不改调用方 CPU RNG。评估结果的单位已改为 token，旧字段 `scored_bytes` 对子词模型为 null。

## 复现

```bash
uv run --no-sync python -m ai.subword prepare \
  --data data/fineweb-20k --output data/fineweb-bpe-new
uv run --no-sync python -m ai.subword train \
  --data data/fineweb-bpe-new --output runs/subword-new --steps 4000
uv run --no-sync python -m ai.subword online \
  runs/subword-new/checkpoint.pt --data data/fineweb-bpe-new \
  --output results/subword-new-online.json
uv run --no-sync python -m ai.train_observer \
  --data data/fineweb-bpe-new --init runs/subword-new/checkpoint.pt \
  --output runs/subword-observer-new --steps 400 --freeze-core \
  --eval-episodes 60 --lr 0.0003 --max-data-bytes 128000000
uv run --no-sync python -m ai.train_pointer \
  --data data/fineweb-bpe-new --init runs/subword-observer-new/checkpoint.pt \
  --output runs/subword-pointer-new --steps 1500 --eval-episodes 60 \
  --max-data-bytes 128000000
uv run --no-sync python -m ai.evaluate_memory \
  runs/subword-pointer-new/checkpoint.pt --data data/fineweb-bpe-new \
  --output results/subword-pointer-new-evaluated.json
```

本阶段 26 项测试通过，包括新词表 Unicode roundtrip、仅训练集拟合、续训一致性、边界标签隔离、独立检查点评估与旧字节读取测试。后续已增加独立的 [学习驱逐](learned-forgetting.md) 和 [续写监督/迁移评估](semantic-supervision-results.md)，但语义查询、驱逐与文本读取的集成、真实图像/音频端及广泛常识仍未完成。
