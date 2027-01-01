#!/usr/bin/env bash
# STATUS: SILICON_VERIFIED
# RECEIPT_SHA16: 7886d6ade5dcea9c
# PROVIDER: Blackwell sm_120 (Colab G4 RTX PRO 6000 / Vast Blackwell)
#
# Verified sm_120 silicon envelope (7886d6ade5dcea9c):
#   - Default pretraining mode: bf16_sr_noeco (3.0625 B/p masterless persistent state)
#   - Split-MXFP8 status: EXPERIMENTAL_SFT_RLVR_PREFERRED (explicit opt-in only;
#     NOT default for from-scratch pretraining).

set -euo pipefail

export ZIPSR_WEIGHT_MODE="${ZIPSR_WEIGHT_MODE:-bf16_sr_noeco}"
export ZIPSR_SPLIT_MXFP8_TIER="EXPERIMENTAL_SFT_RLVR_PREFERRED"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ "${ZIPSR_WEIGHT_MODE}" = "split_mxfp8" ] && [ "${ZIPSR_ALLOW_EXPERIMENTAL_SPLIT_MXFP8:-0}" != "1" ]; then
  echo "ERROR: Split-MXFP8 is EXPERIMENTAL_SFT_RLVR_PREFERRED; set ZIPSR_ALLOW_EXPERIMENTAL_SPLIT_MXFP8=1 to opt in." >&2
  exit 1
fi

echo "[zipsr-blackwell-sm120] mode=${ZIPSR_WEIGHT_MODE} (default 3.0625 B/p)"
exec python3 -m zipsr_adamw.cli.main plan-memory \
  --params-b 7.62 \
  --seq-len 4096 \
  --vram-gb 96 \
  --mode "${ZIPSR_WEIGHT_MODE}"
