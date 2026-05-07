#!/usr/bin/env python3
"""Prepare the 24-hour January events experiment with spatial Manning.

This wrapper keeps the command line short while delegating the actual case
construction to the shared node-id experiment builder.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_r2m_d30_nodeid_experiment import main as shared_main  # noqa: E402


if __name__ == "__main__":
    sys.argv.extend(["--exp-id", "jan_events_24h", "--manning-mode", "spatial", "--mode", "events24"])
    shared_main()
