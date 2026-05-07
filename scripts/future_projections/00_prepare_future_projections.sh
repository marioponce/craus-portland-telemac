#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

# Required raw inputs for the future-projections bundle.
require_file "data/raw/roi/node_id_surge_gate"
require_file "data/raw/roi/node_id_wall"
require_file "data/raw/roi/node_id_porous_bw"
require_file "data/raw/roi/node_id_outflow"
require_file "data/raw/roi/node_id_val"
require_file "data/raw/manning_n_portland.tif"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_noaa_20240113c4_sp.cas"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_ev_20240113c4.lqd"

# Build the case manifest and per-scenario TELEMAC steering files.
run_logged "prepare_future_projections" \
  telemac_python scripts/future_projections/build_future_projections_cases.py \
    --exp-root "$EXP_ROOT" \
    --manning-raster "${FUTURE_PROJECTIONS_MANNING_RASTER:-data/raw/manning_n_portland.tif}" \
    --manning-fallback-n "${FUTURE_PROJECTIONS_MANNING_FALLBACK_N:-0.03}" \
    --crest-elevation-ft "${FUTURE_PROJECTIONS_CREST_FT:-11.0}" \
    --manning-n-porous "${FUTURE_PROJECTIONS_MANNING_N_POROUS:-0.08}"

echo "Prepared future_projections at: $EXP_ROOT"
