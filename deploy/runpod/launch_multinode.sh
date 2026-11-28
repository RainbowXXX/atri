#!/usr/bin/env bash
# Multi-node launcher for Runpod Instant Clusters (e.g. 4x8=32 H100s for Atri-40B-MoE, or 2x8=16 for 10B-MoE).
# Run on every node (Runpod Instant Clusters expose MASTER_ADDR / NODE_RANK / NNODES or set explicitly):
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 PRESET=40b-moe EP_SIZE=8 \
#   DATA_DIR=/workspace/data/shards RUN_DIR=/workspace/runs/atri-40b \
#   bash deploy/runpod/launch_multinode.sh
set -euo pipefail

NNODES="${NNODES:?Set NNODES (total cluster nodes)}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK (0..NNODES-1)}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR (node 0 private IP)}"
MASTER_PORT="${MASTER_PORT:-29500}"
NPROC="${NPROC:-8}"

PRESET="${PRESET:-40b-moe}"
EP_SIZE="${EP_SIZE:-8}"             # Keep EP within NVLink node (8 GPUs/node); FSDP2 shards across nodes
DATA_DIR="${DATA_DIR:-/workspace/data/shards}"
RUN_DIR="${RUN_DIR:-/workspace/runs/atri-${PRESET}}"
STEPS="${STEPS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEQ_LEN="${SEQ_LEN:-4096}"
LR="${LR:-2.5e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
SAVE_EVERY="${SAVE_EVERY:-500}"
LOG_EVERY="${LOG_EVERY:-10}"
EVAL_EVERY="${EVAL_EVERY:-250}"
RESUME="${RESUME:-auto}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# On InfiniBand / RoCE clusters, NCCL auto-detects IB; set NCCL_SOCKET_IFNAME if needed.

WORLD_SIZE=$((NNODES * NPROC))
echo "[atri-cluster] preset=${PRESET} nodes=${NNODES} rank=${NODE_RANK} world=${WORLD_SIZE} ep=${EP_SIZE}"
echo "[atri-cluster] global tokens/step = $((WORLD_SIZE * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN))"

torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m atri.train train \
  --preset "${PRESET}" \
  --data "${DATA_DIR}" \
  --output "${RUN_DIR}" \
  --steps "${STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --seq-len "${SEQ_LEN}" \
  --lr "${LR}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --ep-size "${EP_SIZE}" \
  --precision bf16 \
  --grad-ckpt \
  --log-every "${LOG_EVERY}" \
  --eval-every "${EVAL_EVERY}" \
  --save-every "${SAVE_EVERY}" \
  --keep-last 3 \
  --resume "${RESUME}" \
  ${EXTRA_ARGS}
