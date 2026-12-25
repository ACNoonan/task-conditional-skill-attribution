"""Claim 1 (Section 2): Analytic & simulation audit of masking-based skill attribution.

    uv run --with numpy python audit/audit.py

Runs the 2,000-library simulation across ICC in {0.00, 0.25, 0.50, 0.75, 1.00} verifying:
  - ASSAY Eq. 2 per-cell sigma_eps matches Table 9 within 0.0046 across all 4 rows
  - H >= 0.40 flags 99.97%-99.98% of skills across the entire ICC grid
  - |C_bar(j)| < 0.10 erroneously retires 25.2% of skills with true effect 0.15
  - Mask count K dominates task count M for ICC recovery (900 rollouts under 1/4 bound
    vs 360 rollouts under the 2.64x variance deflation measured on 24 OSS-Fuzz logs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import run_sa07  # noqa: E402


def main() -> None:
    run_sa07.main()
    repriced = json.loads((DATA / "result_sa07_repriced.json").read_text())
    print("\n" + "=" * 72)
    print("  REPRICED DESIGN BUDGET (2.64x variance deflation on 24 OSS-Fuzz logs)")
    print("=" * 72)
    m = repriced["measured"]
    print(f"  mean p_i(1-p_i) = {m['mean_p1mp']:.4f}  "
          f"(pooled p(1-p) = {m['pooled_p1mp']:.4f}, deflation = {m['deflation_variance']:.2f}x)")
    print(f"  cheapest >=80% interior coverage under 1/4 bound : {repriced['cheapest_bound']}")
    print(f"  cheapest >=80% interior coverage under realistic : {repriced['cheapest_realistic']}")
    for k, row in repriced["design_table"].items():
        b, r = row["bound"], row["realistic"]
        print(f"    {k:10s} ({row['rollouts']:4d} rollouts) | "
              f"1/4 bound cov={b['coverage']:.3f} | realistic cov={r['coverage']:.3f}")


if __name__ == "__main__":
    main()
