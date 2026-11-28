# Atri-40B：面向 40B+ 扩展的混合循环 + 主动观察统一骨干设计

> 历史原型（残差 LSTM 与外挂观察/阅读/在线适配模块）已归档于 Git 初始提交 `2eb49b0`，旧实现目录 `src/`、`tests/`、`scripts/` 已清理，本文档定义新一代可平滑扩展至 40B→120B+ 的统一骨干架构。

---

## 1. 核心设计原则

1. **用 2D 矩阵态线性循环替代标量/向量态 LSTM**：保留 $O(1)$ 推理显存与流式状态推进，同时获得 $d_k \times d_v$ 矩阵级记忆容量、chunkwise Tensor Core 并行、以及 head-local 张量并行友好性。
2. **用 3:1 交错混合（Gated DeltaNet + GQA）替代顶层单层滑窗**：75% 层负责线性时间压缩与**键-值精准覆写（Delta Rule）**，25% 层负责高精度跨距离检索、verbatim 抽取与多跳推理。
3. **用细粒度稀疏 MoE 承载 40B+ 世界知识**：将“序列状态路由”与“大规模事实/常识存储”解耦；同等 40B 知识容量下，单 token 训练算力仅为 Dense 40B 的 ~1/7.6，推理吞吐显著更高，且可沿专家并行（EP）继续扩至 120B+。
4. **主动观察、多模态输入与版本化工作集原生内聚**：彻底消灭独立的 `TokenQuery`、`SpanReader`、`ObservationGate`、`SpatialObserver` 与 `embedding_offset` 补丁；所有模态与观察证据通过统一 `inputs_embeds` token 流进入同一骨干，所有观察动作与驱逐打分直接由骨干顶层表征驱动。
5. **动态事实与参数解耦**：即时纠错、版本失效与语义改写泛化由**版本化 Working Set + Gated DeltaNet 覆写状态**承担（零权重污染、零推理期反向传播）；必要时直接持久化每会话 **35.1 MiB 的循环状态快照**作为会话级快权重。

---

## 2. 总体架构与数据流

```text
  多模态外部源 (Immutable EventLog: Text / Image / Audio / Sensor, 带 source_id + version)
         │                                                              ▲
         │ 仅按需读取选定源与精度 (Coarse / Fine / Recheck)                │ query_vec, action, precision
         ▼                                                              │
  ┌─────────────────────────────────────────────────────────────────────┴───────┐
  │                        Modality Projectors (统一投影到 R^D)                  │
  │  Text Emb (V=131,072) │ Vision Patch/ViT Proj │ Audio/Sensor Proj │ Meta Emb│
  └───────────────────────────────────────┬─────────────────────────────────────┘
                                          ▼  inputs_embeds [B, T, D]
                        (结构化边界: <|obs_start|> meta payload <|obs_end|>)
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                 Atri-40B 统一骨干 (44 层 = 11 × Macro-Block)                 │
  │                                                                             │
  │   Layer 0:      Pre-RMSNorm -> Gated DeltaNet -> Pre-RMSNorm -> Dense SwiGLU│
  │   Layer 1..2:   Pre-RMSNorm -> Gated DeltaNet -> Pre-RMSNorm -> Sparse MoE  │
  │   Layer 3:      Pre-RMSNorm -> Gated GQA(RoPE)-> Pre-RMSNorm -> Sparse MoE  │
  │   ... (重复 3:1 模式至 Layer 43, 其中 Layer 3,7,11,...,43 为 GQA 层)         │
  │                                                                             │
  │   状态对象 HybridCache (显式 dataclass):                                     │
  │     - delta_states[33]: 每层 [B, H_v, d_k, d_v] BF16 矩阵态 + conv4 缓冲     │
  │     - kv_cache[11]:     每层 [B, H_kv, T, d_head] BF16 K/V 缓存             │
  │     - working_set:      有界 K 槽 <source_id, version, precision, summary>   │
  └──────────────────────────┬──────────────────────────────┬───────────────────┘
                             ▼  final_norm(h)               ▼  在控制位 <|ctrl|>
                   ┌──────────────────┐          ┌─────────────────────────────┐
                   │ Untied LM Head   │          │   Native Observer Heads     │
                   │ Linear(D -> V)   │          │ - Query Head (D -> 512, L2) │
                   └──────────────────┘          │ - Action/Precision Head (8) │
                                                 │ - Slot Eviction Scorer      │
                                                 └─────────────────────────────┘
```

---

## 3. 详细层结构设计

### 3.1 线性循环层：Gated DeltaNet（33 层，占 75%）
每层维护头内局部的 2D 矩阵关联记忆 $S_t^{(h)} \in \mathbb{R}^{d_k \times d_v}$，执行带衰减与精准覆写的 Delta Rule 更新：

$$
S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad
o_t = \text{RMSNorm}_h\!\left(S_t^\top q_t\right) \odot \text{SiLU}(g_t)
$$

- **物理意义**：
  - $\alpha_t \in (0, 1)$：数据依赖的指数衰减门（软遗忘过期信息）；
  - $(I - \beta_t k_t k_t^\top)$：**先擦除旧键 $k_t$ 对应的历史值，再写入新值 $v_t$**，原生支持流式事实更新与纠错；
  - $\text{ShortConv1d}(k=4)$ 施加于 $Q, K, V$ 投影后，增强局部 n-gram 与位置敏感性；
  - $Q, K$ 均做 **L2 归一化**，保证 $(I - \beta k k^\top)$ 谱半径严格有界，40B 深层训练不爆炸；
  - 采用 **非对称 Value 扩展**（$H_k=16, d_k=128 \to 2048$；$H_v=32, d_v=128 \to 4096$，每 2 个 V 头共享 1 组 Q/K），在不显著增加计算量的前提下使每层状态容量翻倍。
- **工程特性**：
  - 训练期采用 chunkwise WY 并行（`chunk_size = 64`，兼容 `flash-linear-attention` Triton 内核），算术强度打满 Tensor Core；
  - 支持 `cu_seqlens` 在文档 `<|eos|>` 处**零开销硬重置状态**，实现 0% padding 的 Document Packing；
  - 循环在 head 内部闭合，Megatron TP 下每层仅需标准 2 次 All-Reduce（无时间步内通信）。

### 3.2 交错注意力层：Gated GQA + RoPE + QK-Norm（11 层，占 25%，索引 3, 7, ..., 43）
- **GQA 配置**：$H_q = 24$，$H_{kv} = 4$（6:1 分组），$d_{\text{head}} = 128$；
- **稳定性强化**：
  - **QK-Norm**：对每个头的 $Q, K$ 施加 RMSNorm，消除深层 40B 注意力 logit 尖峰；
  - **输出门控（Gated Attention）**：$\text{out} = W_O\!\left(\text{SDPA}(Q, K, V) \odot \sigma(W_g x)\right)$，有效缓解 Attention Sink 并提升长上下文外推稳定性；
  - **RoPE**：基础频率 $\theta = 10^6$，预留 YaRN 扩展至 128K–256K；
- **上下文窗口策略**：
  - 方案默认 11 层全部为 Global GQA（因为总 KV 仅 **22 KiB/token**，128K 上下文也仅 **2.75 GiB**）；
  - 若面向 1M 超长流式会话，可将其中 8 层切换为 $W=8192$ 滑动窗口，仅保留第 15、27、43 层为 Global Attention，KV 进一步压降至 **6 KiB/token**。

### 3.3 知识存储层：Layer 0 Dense + Layer 1–43 细粒度 Sparse MoE
- **Layer 0 使用 Dense SwiGLU**（$d_{\text{ff}} = 6{,}144$，与 MoE 层单 token 激活宽度严格对齐），避免底层词嵌入特征分布不稳定导致路由塌缩。
- **Layer 1–43 使用 Fine-Grained MoE**：
  - **128 个路由专家**（$d_{\text{exp}} = 768$），每 token 激活 **Top-6**；
  - **1 个常驻共享专家**（$d_{\text{shared}} = 1{,}536$，等价于 2 个细粒度专家），捕捉跨领域通用语法与控制流；
  - 单 token 激活等效 FFN 宽度：$6 \times 768 + 1{,}536 = 6{,}144$（$2 \times D$）；
  - **负载均衡**：采用 **Auxiliary-Loss-Free Balancing**（DeepSeek-V3 风格动态 router bias 调节 + 极小序列级平衡项 $\alpha=10^{-4}$），避免大辅助损失伤害语言建模质量；
  - **全部维度严格 128 对齐**（`3072 / 1536 / 768 / 128`），完美契合 FP8/BF16 Grouped GEMM 与 Tensor Core。

### 3.4 原生主动观察与版本化工作集接口（仅 3.44M 额外参数）
所有控制头直接挂载在骨干顶层 `final_norm(h)` 上，不引入额外独立编码器：
1. **统一控制协议**：词表预留专用控制 token：`<|ctrl|>`、`<|obs_start|>`、`<|obs_end|>`、`<|src_meta|>`、`<|stale|>`、`<|eos|>`。
2. **Query Head**：`Linear(3072 -> 512, bias=False)` + L2 Norm，在 `<|ctrl|>` 位置输出 512 维统一检索向量（可对文本索引、图像区域坐标/特征、外部知识库发起查询）。
3. **Action & Precision Head**：`Linear(3072 -> 8)`，输出联合决策：`{CONTINUE, READ_COARSE, READ_FINE, RECHECK_STALE, EVICT, ANSWER, ...}`。
4. **Eviction Scorer**：轻量双线性/MLP 打分器 `MLP([h_ctrl (3072), slot_summary (512), log1p(age), log1p(freq), precision, is_stale] -> 512 -> 1)`，复用了 40B 主干对当前任务目标的深层理解，替代独立 `EvictionPolicy`。
5. **版本化 Working Set（外部有界缓存）**：
   - 固定容量 $K$ 槽，保存 `<source_id, version, precision, summary_512d, payload_tokens_or_embeds>`；
   - EventLog 发布新版本时，确定性标脏/驱逐对应 `source_id` 的旧槽，并在下一次 `<|obs_start|>` 读入新版本；
   - **证据读取**：取回的观察包直接以 `<|obs_start|> [meta] [payload] <|obs_end|>` 喂入骨干，由 33 层 Gated DeltaNet 吸收覆写 + 11 层 GQA 精确提取，彻底取代 `SpanReader`。

---

## 4. 核心维度配比与参数量明细

### 4.1 主方案（Atri-40B-MoE）vs 备选方案（Atri-40B-Dense）

| 配置项 | **Atri-40B-MoE（主推荐）** | **Atri-40B-Dense（对照备选）** |
| --- | --- | --- |
| 隐藏维度 $D$ | `3,072` | `6,144` |
| 总层数 $L$（DeltaNet : GQA = 3:1） | `44`（33 DN + 11 GQA） | `60`（45 DN + 15 GQA） |
| 词表 $V$（中英代码 BPE，解绑 Head） | `131,072` | `131,072` |
| DeltaNet 头配置 $(H_k \times d_k,\; H_v \times d_v)$ | `16×128 / 32×128` | `32×128 / 64×128` |
| GQA 头配置 $(H_q / H_{kv} \times d_{\text{head}})$ | `24 / 4 × 128` | `48 / 8 × 128` |
| FFN / MoE 结构 | L0 Dense `6,144`；L1–43 `128e×768 (top-6)` + `1 shared×1536` | 全 60 层 Dense SwiGLU `24,576` ($4D$) |
| **总参数量** | **42.46 B** | **39.78 B** |
| — Embedding + Untied LM Head | 0.81 B (1.9%) | 1.61 B (4.0%) |
| — 序列混合层（DeltaNet + GQA） | 2.01 B（DN 33×50.6M + GQA 11×31.5M） | 10.99 B（DN 45×202.2M + GQA 15×125.8M） |
| — FFN / MoE 参数 | 39.64 B (93.4%) | 27.18 B (68.3%) |
| — 原生观察控制头 | 3.44 M (0.008%) | 6.61 M (0.017%) |
| **单 Token 激活参数（含 Head / 不含 Head）** | **4.93 B / 4.53 B**（稀疏度 **8.6×**） | **38.98 B / 38.17 B**（1.0×） |
| **DeltaNet 恒定循环态（BF16）** | **35.1 MiB / seq**（$O(1)$） | **95.6 MiB / seq**（$O(1)$） |
| **GQA KV Cache（BF16）** | **22.0 KiB / tok**（32K=`0.69 GiB`，128K=`2.75 GiB`） | **60.0 KiB / tok**（32K=`1.88 GiB`，128K=`7.50 GiB`） |

### 4.2 同构缩放阶梯（从本机 12GB 验证到 120B+）
所有尺寸共享**完全同一套代码、3:1 混合比例、muP 超参缩放律与 128 对齐约定**：

| 档位 | $D$ | $L$ (DN+GQA) | $V$ | MoE 配置（路由 + 共享） | 总参数 | 激活参数(含Head) | 训练状态(16B/p) | 定位 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **Atri-0.5B-MoE** | 768 | 12 (9+3) | 65,536 | `32e×384 (top-4) + 768` | **0.47 B** | **0.14 B** | **6.9 GiB** | **本机单卡 RTX 5070 12GB 端到端验证** |
| **Atri-10B-MoE** | 2,048 | 32 (24+8) | 131,072 | `64e×768 (top-6) + 1536` | **11.16 B** | **2.41 B** | **166.3 GiB** | 单机 8×H100 缩放律与观察闭环验证 |
| **Atri-40B-MoE** | 3,072 | 44 (33+11) | 131,072 | `128e×768 (top-6) + 1536` | **42.46 B** | **4.93 B** | **632.7 GiB** | **主力 40B 级统一骨干** |
| **Atri-120B-MoE** | 4,096 | 56 (42+14) | 131,072 | `128e×1280 (top-6) + 2560` | **118.70 B** | **12.63 B** | **1,768.8 GiB** | 后续向 100B+ 扩展目标 |

---

## 5. 显存与算力精确估算

### 5.1 推理显存估算（Atri-40B-MoE）

| 精度 | 纯权重显存 | + 128K 上下文状态（DN 35MB + KV 2.75GB） | 推荐最小部署卡型 |
| --- | ---: | ---: | --- |
| **BF16** | **79.1 GiB** | **81.9 GiB** | 2× 80GB H100/A100（或单卡 141GB H200） |
| **FP8 (W8A8)** | **39.5 GiB** | **42.3 GiB** | **单卡 80GB H100/A100**（余 ~37 GiB 支持高并发） |
| **INT4 (W4A16)** | **21.8 GiB** | **24.6 GiB** | **单卡 32GB RTX 5090 / 48GB L40S** |

> 对比：若会话只保留恒定 35.1 MiB DeltaNet 状态 + 8K 局部窗口 KV（0.17 GiB），并发 64 路会话的总状态显存仅 ~13 GiB，极大降低主动观察多轮交互的显存成本。

### 5.2 训练显存与并行切分（Atri-40B-MoE，BF16 混合精度 + FP32 主权重/AdamW）
- **总状态显存（16 bytes/param：BF16 权重 2B + BF16 梯度 2B + FP32 主权重 4B + Adam $m,v$ 8B）**：**632.7 GiB**。
- **推荐并行拓扑**：`EP = 8`（每张卡放 16 个路由专家，节点内 NVLink All-to-All）+ `FSDP2`（跨节点分片非专家与优化器状态）+ `TP = 1`（3072 宽度无需跨卡 TP，极大减少通信）+ **选择性激活重算**（重算 MoE 激活与 Attention，保留 DeltaNet chunk 边界）+ **Chunked Fused Cross-Entropy**（避免 `[B, T, 131072]` FP32 logit 峰值）。
- **单卡显存分布（序列长 `4096`，每卡 `micro_batch = 2`）**：
  - **32× H100 80GB（4 节点，最小可行集群）**：模型/优化器状态 `19.8 GiB` + 激活与通信缓冲 `~16 GiB` + CUDA/PyTorch 运行时 `~4 GiB` ≈ **40 GiB / 卡**（余量充足）。
  - **64× H100 80GB（8 节点，推荐主力集群）**：模型/优化器状态 `9.9 GiB` + 激活与通信缓冲 `~16 GiB` + 运行时 `~4 GiB` ≈ **30 GiB / 卡**，可直接开到 `seq_len = 8192` 或更大 micro-batch。

### 5.3 预训练算力与耗时估算（H100 SXM 80GB，BF16 峰值 989 TFLOPs）
假设实际 MFU：MoE 按保守 **38%**（375 TFLOPs/卡，考虑 All-to-All 通信），Dense 按 **48%**（475 TFLOPs/卡）；序列长度 $T = 4{,}096$：

| 指标 | **Atri-40B-MoE (42.5B / A4.9B)** | **Atri-40B-Dense (39.8B)** | MoE 节省倍数 |
| --- | ---: | ---: | ---: |
| 单 Token 训练算力（Fwd+Bwd） | **31.2 GFLOPs** | **238.4 GFLOPs** | **7.6×** |
| **1T Tokens**（验证/早期可用） | **23,138 H100-hrs**（64 卡约 **15.1 天**） | 139,411 H100-hrs（64 卡约 90.8 天） | **6.0×** |
| **4T Tokens**（强通用能力基线） | **92,552 H100-hrs**（128 卡约 **30.1 天**） | 557,645 H100-hrs（128 卡约 181.5 天） | **6.0×** |
| **10T Tokens**（充分过训前沿水准） | **231,381 H100-hrs**（256 卡约 **37.7 天**） | 1,394,112 H100-hrs（256 卡约 226.9 天） | **6.0×** |

> 注：若在 H100/B200 上启用 **FP8 训练**（Grouped GEMM + Linear 层 FP8，DeltaNet 状态更新与 Norm/Router 保持 FP32/BF16），实际吞吐还可再提升约 **1.35×–1.6×**。

---

## 6. 40B 级训练配方与防踩坑清单

1. **初始化与稳定性**：
   - 嵌入层 `std = 0.02`，线性层 `std = 0.02`（或按 muP 随 `1/sqrt(D)` 缩放）；
   - 所有残差分支输出投影（DeltaNet `W_o`、GQA `W_o`、FFN/Expert `W_down`）按 `0.02 / sqrt(2 * L)` 缩放初始化（**不要零初始化 `W_down`**）；
   - DeltaNet 衰减门 $\alpha_t$ 偏置按对数均匀时间尺度初始化（对应有效记忆窗口 $2 \sim 2048$ 步），步长 $\beta_t$ 初始偏置为负（保守写入）；
   - **分组 Weight Decay**：2D 矩阵 `wd = 0.1`，所有 `RMSNorm` 权重、`conv1d`、bias、router bias 与 `embedding` 设为 `wd = 0.0`；AdamW 用 `betas = (0.9, 0.95), eps = 1e-8`。
2. **数据与序列管线**：
   - `uint32` memory-mapped 二进制分片（绝不将全量语料以 `int64` list 加载进 RAM）；
   - 无 padding 的 **Document Packing**，向内核传入 `cu_seqlens` 在 `<|eos|>` 处隔离 Attention 并清零 DeltaNet 状态；
   - **两阶段训练课程**：
     - **Stage 1（通用预训练，~85% 预算）**：纯多语言/代码/科学/推理文本自回归 + 长上下文退火（4K → 32K → 128K）；
     - **Stage 2（主动观察与版本纠错后训练，~15% 预算）**：冻结或低学习率微调主干，接入合成与真实多源 EventLog（文本+图像区域），用轨迹监督 + 带读取成本奖励的 RL（GRPO/REINFORCE）联合训练 Query Head、Action/Precision Head 与 Eviction Scorer。
3. **代码模块边界（建议的新仓库结构）**：
   - `src/atri/config.py`：`AtriConfig`（单一真相源，包含 `0.5B / 10B / 40B / 120B` 预设）
   - `src/atri/cache.py`：显式 `@dataclass class HybridCache` 与 `WorkingSet`
   - `src/atri/layers/`：`deltanet.py`、`gqa.py`、`moe.py`、`observer_heads.py`
   - `src/atri/model.py`：统一的 `AtriForCausalLM`（原生支持 `input_ids` / `inputs_embeds`、`cu_seqlens`、观察步进）
   - `src/atri/data/`：mmap 分片读取与无 padding Document Packer
   - `src/atri/train/`：FSDP2 + EP + Fused CE + Distributed Checkpoint 训练器
