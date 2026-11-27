# 科学问答训练与有界注意力 LSTM

## 结果与目标状态

本轮实际实现、训练并评估了短答案问答模型，以及带有界局部注意力的残差 LSTM。科学问答的部分验证指标有所改善，但仍明显过拟合，正常常识、可靠自由回答、语义观察和多模态输入尚未达标。不能用四选一正确率或历史恢复率替代完整目标。

完整 SciQ 验证集上，注意力模型闭卷自由回答完全正确率为 **5.30%**，带证据为 **8.34%**；同起点、同样额外训练步数的原架构对照分别为 **4.00% / 4.74%**。原文前缀观察和因果在线适配仍有效，但这些机制测试不证明常识。

## 数据与隔离

使用 Johannes Welbl、Nelson F. Liu、Matt Gardner 发布的 SciQ 原始数据包，科学考试题包含问题、正确短答案、三个干扰答案及多数题目的支持段落。数据许可为 **CC BY-NC 3.0**，原始许可保存在 `data/sciq/LICENSE.txt`。本轮是本地研究实验。

来源为 `https://ai2-public-datasets.s3.amazonaws.com/sciq/SciQ.zip`，固定 S3 version ID `6zAtBb48r3YNJxt4ZpImXzWSu4Ut1ROV`；SHA-256 为 `7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c`。`prepare` 必须校验该哈希，不解压任意 ZIP 路径，只读取指定 JSON 和许可文件。

官方 train 原有 11,679 题，validation/test 各 1,000 题。排除与官方 validation/test 重复的问题、非空支持段落及重复训练问题，共 105 条。剩余 train 按支持段落哈希分组，空证据时按问题分组，10% 为 development，得到 10,389 条训练、1,185 条 development。实测确认训练/development 来源隔离，二者与官方 held-out 问题/非空证据没有交集。不同段落或问题仍可能涉及相同科学知识点，不能宣称语义知识完全隔离。

官方 test 没有评测或训练；validation 用于训练后评估，后续设计已见过前轮结果，因此本轮是探索性实验。FineWeb 预训练仍使用原有 20K 网页/BPE 缓存，没有做针对这些基准的全面去污染。

## 问答监督

新增 `python -m ai.qa prepare/train/evaluate`。训练在闭卷 `Question: ... Answer:` 与带 `Evidence:` 的问题之间混合，比例约各 50%，空证据问题只走闭卷分支。监督仅覆盖正确答案和 EOS；问题、证据和 padding 不参与答案 loss，但仍通过循环计算/注意力影响预测。

同时回放 FineWeb 下一词元训练，权重 0.5。batch 8 题，回放 batch 4 × 256 token，学习率 0.0002。证据最多 256 token，问题最多 96 token；答案上限 64 token，超限报错，不默默截断答案。评估自由生成最多 32 token，遇 EOS 终止，推理输入不包含正确答案或候选项。

第一轮从 `runs/subword-4k/checkpoint.pt` 训练 4,000 步，检查点为 `runs/qa-first/checkpoint.pt`。它主要学会了短答案形态和停止：256 题验证闭卷 EM 0.78%，226 题有证据 EM 1.77%，而 EOS 停止率为 100%。这没有解决问题理解或知识泛化。

## 新架构

`LSTMLanguageModel` 增加可选局部注意力：

```text
token embedding -> RMSNorm + residual LSTM layers
                -> bounded causal MultiheadAttention + residual
                -> RMSNorm -> tied language head
```

使用 PyTorch `nn.MultiheadAttention`，窗口 256、6 个头；LSTM 仍是主要循环核心。注意力输出投影以零初始化，迁移旧权重时初始 logits 完全不变。模型参数由 6,305,664 增至 6,897,408。它是 LSTM/局部注意力混合原型，不是 xLSTM 论文复现。

增量状态在 LSTM 层状态之外保留至多 255 个历史特征和当前控制向量。缓存使用独立存储，避免切片视图保留整段输入。未来 token 被屏蔽；整段、分块和逐步路径兼容。观察器从注意力后的控制向量产生查询，查询/指针读取共享同一语言特征计算，所有加载和保存入口记录窗口/头数。旧检查点默认窗口 0，保持原结构。

该窗口限制可见范围和持久缓存，不等于优化了实际吞吐：训练仍使用稠密带状 mask，增量过程仍重新投影缓存。文本 archive 仍扫描历史，未解决外部观察成本或持久驱逐集成。

## 受控比较

从同一个 `qa-first` 再分别训练 4,000 步：`runs/qa-continued/` 保留原结构，`runs/qa-attention/` 加局部注意力。两组训练/回放样本轨迹与超参数一致，均重建优化器。它们累计经历 8,000 步问答训练；第一轮和第二轮重置采样种子，因此第二轮重复第一轮的采样轨迹。没有做等参数的非注意力对照或多种子复现，不能把提升单因素归因。

完整官方 validation 共 1,000 题，887 题有证据。EM 使用小写、空白/标点规范化，保留负号和小数；F1 为规范化词的多重集重叠，不覆盖所有同义词。四选一是独立的平均答案 token log probability（含 EOS）评分，候选顺序按固定种子打乱；不影响此前的自由生成，也不同于所有官方评测模板。

| 模型/条件 | 闭卷 EM，1000 题 | 闭卷 EM，同一证据子集 | 正确证据 EM，887 题 | 打乱证据 EM，887 题 |
| --- | ---: | ---: | ---: | ---: |
| 原架构继续训练 | 4.00% | 3.95% | 4.74% | 3.04% |
| 加局部注意力 | 5.30% | 5.41% | 8.34% | 4.17% |

注意力相对对照，闭卷修正 26 题、变错 13 题，配对二项精确检验 p≈0.053；有证据时修正 44 题、变错 12 题，p≈0.000021。后者有明确的本样本收益，但绝对能力仍很低，不能宣称正常常识。测试集未用于这里的比较。

四选一闭卷/正确证据准确率分别为 48.40% / 53.10%，原架构为 46.60% / 49.27%，随机为 25%。有证据自由回答 F1 为 10.85%，低于可用水平。注意力模型在固定 128 条训练样本上的闭卷 EM 达 63.28%，带证据 EM 60%，与验证差距很大，仍以记忆训练样本为主。

固定 FineWeb 窗口 token loss：初始化参考 4.3101，第一次问答训练后 4.3287，继续原架构后 4.3685，加入注意力后 4.3616。数据、词表、窗口 seed=43、batch=4、长度=256、20 批保持一致。科学问答收益伴随小幅语言预测退化。

独立常识迁移检查：注意力核心 HellaSwag 总似然 24.02%、token 归一化 26.66%；PIQA 总似然 53.61%、token 归一化 53.42%。这些没有稳定地改善已有基线。首都、冰点、口渴和浮冰问题的自由回答仍错误，例如法国首都被回答为 “the nuclear envelope”。结果见 `results/generation-qa-attention.json`，正常常识要求仍不满足。

## 在线与观察复评

冻结新语言核心和注意力参数，重训 400 个观察 episode 和 1,500 步指针读取。独立重载后，60 个前缀线索检索 episode 的 Top-1 为 100%，活动集合命中 100%。指针的自由生成 token 准确率 98.30%，整段恢复 96.67%；关闭或打乱历史，整段恢复均为 0%。这些是原文前缀复制，不是 SciQ 语义查询。

指针的相关/不相关读取门均值约 0.9982 / 0.0050；不相关历史 loss 4.3723，关闭读取为 4.3692，仍有少量干扰。没有因读取模型能复制旧文本而宣称它理解事实。

新集成检查点为 `runs/qa-attention-pointer/checkpoint.pt`，保留模型 tokenizer 和注意力配置。逐参数比较确认观察/指针训练没有改变新语言核心的任何张量，包括注意力模块。旧检查点均保留。

50 文档严格因果在线适配：4.4157 → 4.3840，共享参数不变。观察器独立复评为 4.4236 → 4.4029。更新只用已消费的目标，适配器每文档重置；这些小幅预测收益不证明长期知识学习、稳定纠错或智能。

## 复现

输出目录需为空，使用当前 CUDA 环境的 `--no-sync`。语义问答支持严格续训：同时恢复 QA 采样、FineWeb 采样、优化器和 Torch RNG，校验数据哈希、损失/输入配置及注意力结构；`--steps` 是该阶段总目标步数。新架构从旧核心初始化是新阶段，不是断点续训。

```bash
curl -fL --output data/benchmarks/sciq.zip \
  'https://ai2-public-datasets.s3.amazonaws.com/sciq/SciQ.zip?versionId=6zAtBb48r3YNJxt4ZpImXzWSu4Ut1ROV'
uv run --no-sync python -m ai.qa prepare --output data/sciq-new
uv run --no-sync python -m ai.qa train \
  --data data/sciq-new --output runs/qa-new --steps 4000
uv run --no-sync python -m ai.qa train \
  --data data/sciq-new --init runs/qa-new/checkpoint.pt \
  --attention-window 256 --attention-heads 6 --output runs/qa-attention-new --steps 4000
uv run --no-sync python -m ai.qa evaluate \
  runs/qa-attention-new/checkpoint.pt --data data/sciq-new \
  --examples 1000 --multiple-choice --replay-data data/fineweb-bpe \
  --output results/qa-attention-new.json
uv run --no-sync python -m ai.qa train \
  --data data/sciq-new --init runs/qa-new/checkpoint.pt \
  --attention-window 256 --attention-heads 6 \
  --resume runs/qa-attention-new/latest.pt --steps 5000 --output runs/qa-resumed-new
```

继续训练时必须保持原配置，包括初始核心、输入长度、采样比例、batch 和学习率。旧的无注意力 QA 检查点也已真实续训一个步骤验证兼容性，报告在 `runs/qa-legacy-resume-smoke/`，不作为模型能力实验。

43 项测试通过，新增覆盖答案/EOS mask、数值评分、padding、严格续训、注意力因果性、增量一致性、实际缓存存储大小、零初始化迁移和指针检查点加载。GPU 训练/独立评估是额外的真实验证；CPU 连续/分段训练权重完全一致，不保证跨硬件位级一致。

## 未完成要求

- 正常常识：自由回答和跨任务基准仍不足，科学域监督无法替代广泛常识；当前仅验证英文。
- 推理学习：已有因果会话适配，尚无稳定事实纠错、长期记忆与知识保留证据。
- 输入端与观察：接口可扩展，但没有真实视觉/音频实现，也未验证自然语言语义查询、观察时机和实际精度成本。
- 学习遗忘：独立缓存驱逐实验仍未与问答/文本读取集成，局部注意力的固定窗口不等于学习驱逐。

下一步需要加强语言/语义基础和可迁移知识训练，例如使用更丰富的教育数据或验证过的教师表示，同时建立跨表达的事实与因果检查。当前证据支持继续研究，不支持宣布完整目标达成，也不足以证明 LSTM 不可行。
