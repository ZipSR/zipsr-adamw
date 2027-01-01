#!/usr/bin/env bash
# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD
# SDK_VERSION: lambda-cloud-api-v1
# PROVIDER: Lambda Cloud
#
# Drafted against the public Lambda Cloud OpenAPI v1 specification.
# Canonical production endpoint: POST https://cloud.lambda.com/api/v1/instance-operations/launch
# Constraints verified from OpenAPI v1:
#   - ssh_key_names must contain exactly 1 registered SSH key name
#   - quantity is absent from the current launch schema (each call launches 1 instance)
#   - Live cloud provisioning is NOT executed by CI; operator supplies LAMBDA_API_KEY.

set -euo pipefail

PAYLOAD_FILE="${1:-examples/cloud/lambda_launch_payload.example.json}"
DRY_RUN="${DRY_RUN:-1}"
LAUNCH_URL="https://cloud.lambda.com/api/v1/instance-operations/launch"
TYPES_URL="https://cloud.lambda.com/api/v1/instance-types"

if [ ! -f "${PAYLOAD_FILE}" ]; then
  echo "ERROR: Launch payload not found: ${PAYLOAD_FILE}" >&2
  exit 1
fi

if [ "${DRY_RUN}" = "1" ]; then
  echo "[zipsr-lambda] DRY_RUN=1 (no API request issued)."
  echo "[zipsr-lambda] Inspect availability: GET ${TYPES_URL}"
  echo "[zipsr-lambda] Launch endpoint:      POST ${LAUNCH_URL}"
  echo "[zipsr-lambda] Payload file:         ${PAYLOAD_FILE}"
  exit 0
fi

: "${LAMBDA_API_KEY:?Set LAMBDA_API_KEY in environment before setting DRY_RUN=0}"

curl -sS -X POST "${LAUNCH_URL}" \
  -H "Authorization: Bearer ${LAMBDA_API_KEY}" \
  -H "Content-Type: application/json" \
  --data "@${PAYLOAD_FILE}"
