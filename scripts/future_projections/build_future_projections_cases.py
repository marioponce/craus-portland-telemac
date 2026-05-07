#!/usr/bin/env python3
"""Prepare the future-projections experiment with spatial Manning.

This wrapper fixes the experiment identity and mode for the shared builder so
the bundle stays small and reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_r2m_d30_nodeid_experiment import main as shared_main  # noqa: E402


if __name__ == "__main__":
    sys.argv.extend(["--exp-id", "future_projections", "--manning-mode", "spatial", "--mode", "future_slr"])
    shared_main()
