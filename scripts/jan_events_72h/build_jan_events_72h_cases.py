#!/usr/bin/env python3
"""Prepare the 72-hour January events experiment with spatial Manning.

The heavy lifting lives in the shared node-id experiment builder; this wrapper
just pins the experiment identifier and forcing mode.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_r2m_d30_nodeid_experiment import main as shared_main  # noqa: E402


if __name__ == "__main__":
    sys.argv.extend(["--exp-id", "jan_events_72h", "--manning-mode", "spatial", "--mode", "continuous72"])
    shared_main()
