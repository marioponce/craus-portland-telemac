#!/usr/bin/env bash
# Run a TELEMAC-2D case directly from the local installation.
# This bundle is intentionally container-free so the reproduction path stays
# explicit and easy to verify.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

CASE_DIR=${1:?Usage: $0 CASE_DIR CASE_FILE [telemac args...]}
CASE_FILE=${2:?Usage: $0 CASE_DIR CASE_FILE [telemac args...]}
shift 2

if ! command -v telemac2d.py >/dev/null 2>&1; then
  echo "telemac2d.py not found on PATH. Activate your TELEMAC install first." >&2
  exit 2
fi

# Accept either a relative repo path or an absolute case directory.
case_path=$CASE_DIR
if [[ "$CASE_DIR" != /* ]]; then
  case_path="$PROJECT_ROOT/$CASE_DIR"
fi

cd "$case_path"
NCSIZE=${NCSIZE:-1}
# Forward any extra TELEMAC arguments unchanged.
telemac2d.py "$CASE_FILE" --ncsize="$NCSIZE" "$@"
