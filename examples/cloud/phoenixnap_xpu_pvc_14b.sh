#!/usr/bin/env bash
# STATUS: SILICON_VERIFIED
# RECEIPT_SHA16: 6a9e1fd316e72f02, 28fd3eda1c4ba1ba
# PROVIDER: phoenixNAP BMC (2x Intel Data Center GPU Max 1100 PVC, USD 2.49/hr)
#
# Verified Intel XPU / Level-Zero silicon envelope:
#   - Qwen2.5-14B L1+L2+L3 resident peak: 39.58 GiB <= 43.0 GiB safe envelope (6a9e1fd316e72f02)
#   - 128-GRF occupancy delivers +33.06% bandwidth advantage over 256-GRF
#   - Validated real training cost: USD 1.0970 / 1M tok (28fd3eda1c4ba1ba)
#   - ZIPSR_MUON_SYRK_MODE=matmul validated on triton-xpu 3.8.0 (forward-compatible note for
#     official triton-xpu 3.9.1 wheel once promoted on XPU hosts)
#   - CRITICAL: L4 explicit cache clearing is intentionally DISABLED; calling Level-Zero
#     cache-empty routines triggers an 11.34 GiB USM pool retention spike on PVC.

set -euo pipefail

export ZIPSR_MUON_SYRK_MODE="${ZIPSR_MUON_SYRK_MODE:-matmul}"
export ZIPSR_XPU_DISABLE_L4_EMPTY_CACHE=1
export ZE_FLAT_DEVICE_HIERARCHY="${ZE_FLAT_DEVICE_HIERARCHY:-COMPOSITE}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
export CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-14B}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

echo "[zipsr-pvc-xpu] model=${MODEL_ID} nproc=${NPROC_PER_NODE} syrk_mode=${ZIPSR_MUON_SYRK_MODE}"
exec python3 -m zipsr_adamw.cli.main plan-memory \
  --params-b 14.77 \
  --seq-len 2048 \
  --vram-gb 48 \
  --mode bf16_sr_noeco
