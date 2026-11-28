#!/usr/bin/env bash
# Bootstrap a Runpod CUDA 12.8+ PyTorch Pod / Instant Cluster node for Atri 10B-MoE+ training.
# Usage (via `exec-pod` or SSH):
#   bash deploy/runpod/setup_pod.sh [/workspace/atri]
set -euo pipefail

REPO_DIR="${1:-/workspace/atri}"
echo "[atri-setup] Bootstrapping environment in ${REPO_DIR}"

python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPUs:', torch.cuda.device_count())"

# Install editable package + data/observability deps without downgrading container PyTorch
pip install --no-deps -e "${REPO_DIR}"
pip install --upgrade datasets tokenizers safetensors wandb

# Install flash-linear-attention (Triton Gated DeltaNet kernels) + Triton >= 3.9 for Hopper/Blackwell
if [[ "${INSTALL_FLA:-1}" == "1" ]]; then
  echo "[atri-setup] Installing Triton >= 3.9.0 + flash-linear-attention (optional; falls back cleanly to PyTorch if skipped)"
  pip install -q -U "triton>=3.9.0" einops transformers \
    && pip install -q --no-deps "git+https://github.com/fla-org/flash-linear-attention.git" \
    || echo "[atri-setup] WARN: flash-linear-attention install failed; Atri will run on exact PyTorch WY kernels"
fi

python3 -c "
import torch, triton, atri
from atri.layers.deltanet import _fla_chunk_gdr
from atri.layers.moe import _check_grouped_mm_supported
print('[atri-setup] Ready:', atri.__file__, '| Triton:', triton.__version__)
print('[atri-setup] SM90 grouped_mm:', _check_grouped_mm_supported(torch.device('cuda')) if torch.cuda.is_available() else False, '| FLA Triton:', _fla_chunk_gdr is not None)
"
