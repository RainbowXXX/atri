#!/usr/bin/env bash
# Single-node 8-GPU (H100/H200/A100-80GB) launcher for Atri-10B-MoE with FSDP2 + EP + DCP resume.
# Example:
#   DATA_DIR=/workspace/data/fineweb-edu-10b RUN_DIR=/workspace/runs/atri-10b-v1 \
#   EP_SIZE=8 STEPS=20000 bash deploy/runpod/launch_10b_8x.sh
set -euo pipefail

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"
PRESET="${PRESET:-10b-moe}"
EP_SIZE="${EP_SIZE:-1}"             # Use 1 (pure FSDP2) or 8 (EP=8 on 8x NVLink GPUs)
DATA_DIR="${DATA_DIR:-/workspace/data/shards}"
RUN_DIR="${RUN_DIR:-/workspace/runs/atri-${PRESET}}"
STEPS="${STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEQ_LEN="${SEQ_LEN:-4096}"
LR="${LR:-3e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
SAVE_EVERY="${SAVE_EVERY:-500}"
LOG_EVERY="${LOG_EVERY:-10}"
EVAL_EVERY="${EVAL_EVERY:-200}"
RESUME="${RESUME:-auto}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Disable Hopper NVLink SHARP multicast by default on single-node H100/H200 containers (avoids _REDUCE_SCATTER_BASE hangs)
# and disable host IB/RoCE probing for pure single-node NVLink communication.
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
# On non-NVLink PCIe multi-GPU hosts (e.g. A40/L40S), set PCIE_SAFE_NCCL=1 if P2P hangs.
if [[ "${PCIE_SAFE_NCCL:-0}" == "1" ]]; then
  export NCCL_P2P_DISABLE=1
  export NCCL_IB_DISABLE=1
fi

mkdir -p "${RUN_DIR}"

echo "[atri-launch] preset=${PRESET} gpus=${NPROC} ep=${EP_SIZE} seq=${SEQ_LEN} mb=${BATCH_SIZE} ga=${GRAD_ACCUM}"
echo "[atri-launch] global tokens/step = $((NPROC * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN))"

torchrun \
  --standalone \
  --nproc_per_node="${NPROC}" \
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
