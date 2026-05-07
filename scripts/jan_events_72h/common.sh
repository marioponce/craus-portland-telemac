#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}
# Default output root for the 72-hour January events bundle.
EXP_ROOT=${EXP_ROOT:-"$PROJECT_ROOT/outputs/jan_events_72h"}
LOG_ROOT=${LOG_ROOT:-"$EXP_ROOT/logs"}

mkdir -p "$LOG_ROOT"

# Timestamp helper used in local logs.
timestamp() {
  date +"%Y%m%d_%H%M%S"
}

# Run a command and mirror its output to a timestamped log file.
run_logged() {
  local stage="$1"
  shift
  local log="$LOG_ROOT/${stage}_$(timestamp).log"
  echo "Logging to: $log"
  (
    cd "$PROJECT_ROOT"
    echo "stage=$stage"
    echo "project_root=$PROJECT_ROOT"
    echo "exp_root=$EXP_ROOT"
    echo "+ $*"
    "$@"
  ) 2>&1 | tee "$log"
}

# Validate that an input exists either relative to the repo root or as an
# absolute path.
require_file() {
  local path="$1"
  if [[ ! -e "$PROJECT_ROOT/$path" && ! -e "$path" ]]; then
    echo "ERROR: required input not found: $path" >&2
    exit 2
  fi
}

# Run the local Python interpreter for case preparation.
telemac_python() {
  python "$@"
}
