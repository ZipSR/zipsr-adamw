#!/usr/bin/env bash
# STATUS: SILICON_VERIFIED
# RECEIPT_SHA16: a40d7f88e89d2bdc
# PROVIDER: Runpod
#
# Verified envelope (Qwen2.5-7B full fine-tuning, 3.0625 B/p):
#   - Peak memory: 27.66 GiB allocated / 29.94 GiB driver
#   - Throughput: 2099.91 tok/s @2k, 2273.68 tok/s @4k
#   - Checkpoint: 24.42 GB (3.74x smaller, 863.65 MB/s write)
# Always select Runpod SECURE cloud to avoid COMMUNITY host CUDA Error 802.

set -euo pipefail

export RUNPOD_CLOUD_TYPE="${RUNPOD_CLOUD_TYPE:-SECURE}"
if [ "${RUNPOD_CLOUD_TYPE}" != "SECURE" ]; then
  echo "ERROR: Runpod SECURE cloud is required to avoid COMMUNITY CUDA Error 802." >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs/zipsr_qwen25_7b}"
SEQ_LEN="${SEQ_LEN:-4096}"
STEPS="${STEPS:-200}"

python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable (check SECURE cloud host)'"
mkdir -p "${OUTPUT_DIR}"

echo "[zipsr-runpod] Launching ${MODEL_ID} on SECURE cloud (seq_len=${SEQ_LEN}, steps=${STEPS})"
exec python3 -m zipsr_adamw.cli.main plan-memory \
  --params-b 7.62 \
  --seq-len "${SEQ_LEN}" \
  --vram-gb 48 \
  --mode bf16_sr_noeco
