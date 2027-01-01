#!/usr/bin/env bash
# STATUS: SILICON_VERIFIED
# RECEIPT_SHA16: ee2e1621522e4fc5, 6c28c8da8df9e231
# PROVIDER: Hot Aisle (ROCm AMD Instinct MI300X 192GB)
#
# Verified silicon envelope (MI300X 192GB, USD 2.99/hr):
#   - Single-GPU 32B masterless full-FT: 169.0805 GiB driver peak (6c28c8da8df9e231)
#   - DeepSpeed ZeRO-3 zero-offload 32B: 179.68 GiB (179.6841 < 191.69 GiB) (ee2e1621522e4fc5)
#     REQUIREMENT: ZeRO-3 32B zero-offload requires grad_accum_dtype="bf16" / allow_bf16_grads=True
#     and DS_BUILD_OPS=0 (zero DeepSpeed C++/HIP JIT compilation).

set -euo pipefail

export DS_BUILD_OPS=0
export DS_SKIP_CUDA_CHECK=1
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-32B}"
GRAD_ACCUM_DTYPE="${GRAD_ACCUM_DTYPE:-bf16}"
ALLOW_BF16_GRADS="${ALLOW_BF16_GRADS:-1}"

if [ "${DS_BUILD_OPS}" != "0" ]; then
  echo "ERROR: DS_BUILD_OPS=0 is mandatory on ROCm MI300X to bypass broken JIT ops." >&2
  exit 1
fi
if [ "${GRAD_ACCUM_DTYPE}" != "bf16" ] || [ "${ALLOW_BF16_GRADS}" != "1" ]; then
  echo "ERROR: 32B ZeRO-3 zero-offload requires grad_accum_dtype=bf16 and allow_bf16_grads=True." >&2
  exit 1
fi

echo "[zipsr-mi300x] DS_BUILD_OPS=${DS_BUILD_OPS} model=${MODEL_ID} grad_accum_dtype=${GRAD_ACCUM_DTYPE}"
exec python3 -m zipsr_adamw.cli.main plan-memory \
  --params-b 32.76 \
  --seq-len 2048 \
  --vram-gb 192 \
  --mode bf16_sr_noeco
