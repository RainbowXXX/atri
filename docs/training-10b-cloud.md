# Atri-10B / 40B-MoE 云端分布式训练基建指南（Runpod）

本文档说明如何使用 `src/atri` 的分布式训练基建（**Meta 初始化 + 2D FSDP2/EP 并行 + Grouped GEMM + FLA `cu_seqlens` + DCP 分布式断点续训 + HF 流式分片**）在 Runpod 多卡 Pod 或 Instant Cluster 上训练 `10b-moe` 及以上规模的模型。

---

## 1. 基建模块总览

| 模块 | 职责 |
| --- | --- |
| `src/atri/layers/moe.py` | 原生 CUDA BF16 `F.grouped_mm` 专家计算 + 可微 `all_to_all_single` 专家并行（EP）+ 梯度精确按 `1/ep_size` 对齐 |
| `src/atri/layers/deltanet.py` | `doc_ids_to_cu_seqlens` 向量化转换，将带 `<|eos|>` 文档隔离的 packed 序列直接派发给 `flash-linear-attention` Triton 内核 |
| `src/atri/distributed.py` | `torchrun` 环境与 1D/2D `DeviceMesh` (`dp × ep`) 初始化、零内存 Meta 构图 + FSDP2 分片 + 精确全局梯度裁剪 + 分片显存估算 |
| `src/atri/checkpoint.py` | PyTorch DCP 分布式并行保存/恢复（支持 `ep=1` 跨卡数重分片、`ep>1` 共享/专家分目录无冲突保存）、原子 `latest.json` 与 `--keep-last` 滚动清理 |
| `src/atri/data/packed.py` | 按 rank 严格互斥的顺序窗口流（`sequential`）与随机采样（`random`），附带可精确续训的 `state_dict()` |
| `src/atri/data/hf_shards.py` | `prepare-hf` 命令：流式拉取 HuggingFace 语料并直接写入持久化卷上的 `uint32` mmap 分片 |
| `deploy/runpod/` | 容器一键初始化脚本 `setup_pod.sh`、单机 8 卡启动器 `launch_10b_8x.sh`、多机 Instant Cluster 启动器 `launch_multinode.sh` |

---

## 2. 训练前先做显存规划（`probe`）

```bash
# 10B-MoE 在单机 8×H100 (EP=1 纯 FSDP2 或 EP=8)
python3 -m atri.train probe --preset 10b-moe --world-size 8 --ep-size 8 --batch-size 2 --seq-len 4096 --grad-ckpt

# 40B-MoE 在 4×8=32 卡 H100 Instant Cluster (EP=8 机内 NVLink + FSDP2 跨机)
python3 -m atri.train probe --preset 40b-moe --world-size 32 --ep-size 8 --batch-size 2 --seq-len 4096 --grad-ckpt
```

**并行策略建议**：
- **单机 8 卡训练 `10b-moe`**（64 个路由专家）：
  - `EP_SIZE=1`（纯 FSDP2）：最简配置，checkpoint 支持任意卡数重分片恢复（例如 8 卡存、4 卡/16 卡续训）。
  - `EP_SIZE=8`（机内 NVLink 专家并行）：每卡仅存 8 个本地专家，避免每步 All-Gather 专家权重，高 batch 时通信更省。
- **多机集群训练 `40b-moe`**（128 个路由专家，32–64 卡）：
  - 始终保持 `EP_SIZE=8`（把高带宽 All-to-All 锁在单机 8 卡 NVLink 内），跨节点由 FSDP2 (`dp_mesh`) 自动分片优化器与权重状态。

---

## 3. Runpod MCP + `exec-pod` 上云标准流程

1. **创建持久化存储**：通过 Runpod MCP 创建 Network Volume（同区挂载到 `/workspace`）或 Global Volume，用于保存 `data/` 分片与 `runs/` checkpoint（Pod 销毁不丢数据）。
2. **拉起算力**：
   - `10b-moe`：创建 8× `NVIDIA H100 80GB HBM3` 或 8× `NVIDIA H200` / `A100-SXM4-80GB` Pod（固定 `minCudaVersion: "12.8"`，镜像选用官方 `runpod/pytorch` CUDA 12.8+ 标签，挂载卷到 `/workspace`）。
   - `40b-moe`：创建多节点 Instant Cluster（4–8 节点 × 8 卡）。
3. **通过 `exec-pod` 初始化环境**：
   ```bash
   git clone <your-repo-url> /workspace/atri
   bash /workspace/atri/deploy/runpod/setup_pod.sh /workspace/atri
   ```
4. **在云端流式构建语料分片**（直接落盘到卷上，无需本地上传）：
   ```bash
   nohup python3 -m atri.train prepare-hf \
     --dataset HuggingFaceFW/fineweb-edu \
     --config sample-10BT \
     --tokenizer Qwen/Qwen2.5-0.5B \
     --output /workspace/data/fineweb-edu-10bt \
     --train-tokens 5000000000 \
     --val-tokens 20000000 \
     > /tmp/prepare_hf.log 2>&1 &
   ```
5. **后台启动训练并随时续训**：
   ```bash
   nohup env \
     DATA_DIR=/workspace/data/fineweb-edu-10bt \
     RUN_DIR=/workspace/runs/atri-10b-v1 \
     EP_SIZE=8 STEPS=20000 BATCH_SIZE=2 GRAD_ACCUM=4 SEQ_LEN=4096 \
     bash /workspace/atri/deploy/runpod/launch_10b_8x.sh \
     > /workspace/runs/atri-10b-v1.log 2>&1 &
   ```
   - 任何时候中断后，只需保持相同 `RUN_DIR` 和 `RESUME=auto` 即可从 `checkpoints/latest.json` 精确恢复权重、AdamW 状态、步数与每卡数据游标。
   - 若开启 `WANDB_API_KEY`（推荐用 Runpod Account Secret 注入）并附加 `EXTRA_ARGS="--wandb-project atri-10b"`，可实时查看全集群曲线。
