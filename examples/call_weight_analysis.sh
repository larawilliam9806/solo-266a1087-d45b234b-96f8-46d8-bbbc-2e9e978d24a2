#!/usr/bin/env bash
# Call the POST /v1/weight-change-analysis endpoint with the curated example
# batch (3 retained records x 8 proposed weight patch sets).
#
# Usage:
#   ./examples/call_weight_analysis.sh
#   BASE_URL=http://127.0.0.1:8000 ./examples/call_weight_analysis.sh | python3 -m json.tool
#
# Start the service first with:  docker compose up --build
# (or locally: uvicorn app.main:app --host 0.0.0.0 --port 8000)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
PAYLOAD="${PAYLOAD:-${SCRIPT_DIR}/weight_change_analysis.json}"

curl -sS --fail-with-body -X POST "${BASE_URL}/v1/weight-change-analysis" \
  -H 'Content-Type: application/json' \
  --data-binary @"${PAYLOAD}"
echo
