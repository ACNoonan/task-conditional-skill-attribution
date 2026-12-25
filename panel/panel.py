"""Claims 1-3 (Sections 3-4): 4-model panel analysis from the 36,480 raw Phase 2 rollouts.

    uv run --with numpy python panel/panel.py

Recomputes all 28 pre-registered preconditions (Table 1), ladder accuracies and L-CTRL
length rulers (Table 2), proportion/logit composition curvature and Arm 2 OLS extrapolation
(Table 3), and Arm 2 variance decomposition / E2p vs E4 noise calibration (Table 4)
strictly from data/rollouts_sa10_*.jsonl without opening Phase 1 screening files.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_sa10  # noqa: E402


def main() -> None:
    run_sa10.phase_analyse()


if __name__ == "__main__":
    main()
