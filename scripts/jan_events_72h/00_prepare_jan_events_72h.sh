#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

# Required raw inputs for the 72-hour January bundle.
require_file "data/raw/roi/node_id_surge_gate"
require_file "data/raw/roi/node_id_wall"
require_file "data/raw/roi/node_id_porous_bw"
require_file "data/raw/roi/node_id_outflow"
require_file "data/raw/roi/node_id_val"
require_file "data/raw/manning_n_portland.tif"
require_file "data/processed/noaa/portland_8418150_20240112_20240114T12_navd88.csv"
require_file "data/processed/noaa/portland_8418150_20240113_20240115_navd88.csv"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_noaa_20240113c4_sp.cas"

# Build the case manifest and per-scenario TELEMAC steering files.
run_logged "prepare_jan_events_72h" \
  telemac_python scripts/jan_events_72h/build_jan_events_72h_cases.py \
    --exp-root "$EXP_ROOT" \
    --manning-raster "${JAN_EVENTS_72H_MANNING_RASTER:-data/raw/manning_n_portland.tif}" \
    --manning-fallback-n "${JAN_EVENTS_72H_MANNING_FALLBACK_N:-0.03}" \
    --crest-elevation-ft "${JAN_EVENTS_72H_CREST_FT:-11.0}" \
    --manning-n-porous "${JAN_EVENTS_72H_MANNING_N_POROUS:-0.08}"

echo "Prepared jan_events_72h at: $EXP_ROOT"
