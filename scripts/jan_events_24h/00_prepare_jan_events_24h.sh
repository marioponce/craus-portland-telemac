#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

# Required raw inputs for the January 24-hour event bundle.
require_file "data/raw/roi/node_id_surge_gate"
require_file "data/raw/roi/node_id_wall"
require_file "data/raw/roi/node_id_porous_bw"
require_file "data/raw/roi/node_id_outflow"
require_file "data/raw/roi/node_id_val"
require_file "data/raw/manning_n_portland.tif"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_noaa_20240113c4_sp.cas"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_ev_20240113c4.lqd"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_noaa_20240110c4_sp.cas"
require_file "telemac/cases/portland_2m_eastdeep_navd88/p2wet_d30_ev_20240110c4.lqd"

# Build the case manifest and per-scenario TELEMAC steering files.
run_logged "prepare_jan_events_24h" \
  telemac_python scripts/jan_events_24h/build_jan_events_24h_cases.py \
    --exp-root "$EXP_ROOT" \
    --manning-raster "${JAN_EVENTS_24H_MANNING_RASTER:-data/raw/manning_n_portland.tif}" \
    --manning-fallback-n "${JAN_EVENTS_24H_MANNING_FALLBACK_N:-0.03}" \
    --crest-elevation-ft "${JAN_EVENTS_24H_CREST_FT:-11.0}" \
    --manning-n-porous "${JAN_EVENTS_24H_MANNING_N_POROUS:-0.08}"

echo "Prepared jan_events_24h at: $EXP_ROOT"
