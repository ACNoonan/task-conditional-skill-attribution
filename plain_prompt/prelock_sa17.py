"""SA-17 committed pre-lock power & full verdict-tree simulation ($0, SA-15 records only).

Estimates:
  1. Single-contrast power P(95% scenario-bootstrap lower bound > 0) at n = 59 across real SA-15
     paired difference vectors (resampling the 60-scenario source with replacement for spread
     uncertainty) and parametric normal draws (SD = 16, 22, 28 pp).
  2. Full verdict-tree operating characteristics under the hardened §4 rules (EQUIV_MARGIN_PP = 8.0,
     S2 length gate, qwen4-dropped guard) across true worlds: full generic (GEN=15, FULL=15),
     partial generic (GEN=12/10/7.5, FULL=15), length-only (GEN=LCTRL6=FULL=15), one-model-only
     (qwen4 only), and null (all 0).

Run:  ../../.venv/bin/python prelock_sa17.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
PAIRS = {
    "sa15_full_minus_baseplus": ("FULL", "BASEPLUS"),
    "sa15_full_minus_lctrl": ("FULL", "LCTRL"),
    "sa15_baseplus_minus_bare": ("BASEPLUS", "BARE"),
}
N_SCEN = 59
TRIALS = 2000
BOOT_DRAWS = 1000
EFFECTS = [0.0, 0.03, 0.05, 0.08, 0.10, 0.15]
PARAMETRIC_SDS = [0.16, 0.22, 0.28]
EQUIV_MARGIN = 0.08
SEED = 20261228


def sa15_diffs(rows: list[dict], scen_ids: list[str], a: str, b: str) -> np.ndarray:
    by = {}
    for r in rows:
        if not r.get("ok"):
            continue
        k = (r["slug"], r["scenario_id"], r["arm"])
        by.setdefault(k, []).append(float(r["tgc"]))
    out = []
    for s in scen_ids:
        per = [np.mean(by[(m, s, a)]) - np.mean(by[(m, s, b)]) for m in SLUGS]
        out.append(float(np.mean(per)))
    return np.asarray(out, dtype=float)


def empirical_power(src: np.ndarray, d: float, rng: np.random.Generator, n: int = N_SCEN) -> float:
    hits = 0
    for _ in range(TRIALS):
        pop = rng.choice(src, len(src), replace=True)
        x = rng.choice(pop - pop.mean(), n, replace=True) + d
        lo = np.percentile(x[rng.integers(0, n, size=(BOOT_DRAWS, n))].mean(axis=1), 2.5)
        hits += int(lo > 0.0)
    return round(hits / TRIALS, 4)


def parametric_power(sd: float, d: float, rng: np.random.Generator, n: int = N_SCEN) -> float:
    hits = 0
    for _ in range(TRIALS):
        x = rng.normal(d, sd, size=n)
        lo = np.percentile(x[rng.integers(0, n, size=(BOOT_DRAWS, n))].mean(axis=1), 2.5)
        hits += int(lo > 0.0)
    return round(hits / TRIALS, 4)


def simulate_verdict_tree(
    arm_deltas: dict[str, list[float]],
    sd_pooled: float,
    rng: np.random.Generator,
    n_trials: int = 1500,
    n: int = N_SCEN,
) -> dict[str, float]:
    """Fast normal-approximation simulation of the exact §4 verdict tree across 4 models.

    arm_deltas: arm -> [delta_qwen4, delta_gpt6, delta_haiku55, delta_gemma4] relative to BASEPLUS.
    Independent per-model per-arm scenario noise scaled so paired pooled contrast has SD = sd_pooled.
    """
    # Paired contrast of 2 arms averaged across 4 models has variance = (2 * sigma_arm^2) / 4 = sigma_arm^2 / 2
    sigma_arm = sd_pooled * np.sqrt(2.0)
    arms = ["BASEPLUS", "GEN_TEXT", "GEN_SKILL", "LCTRL6", "FULL"]
    mu = np.array([arm_deltas[a] for a in arms], dtype=float)  # (5, 4)
    z = 1.959963984540054
    counts: collections.Counter[str] = collections.Counter()
    for _ in range(n_trials):
        # y shape: (5 arms, 4 models, n scenarios)
        y = mu[:, :, None] + rng.normal(0.0, sigma_arm, size=(5, 4, n))
        # Paired differences: (4, n)
        d_R = y[4] - y[0]    # FULL - BASEPLUS
        d_T1 = y[1] - y[0]   # GEN_TEXT - BASEPLUS
        d_T2 = y[4] - y[1]   # FULL - GEN_TEXT
        d_S2 = y[2] - y[3]   # GEN_SKILL - LCTRL6

        def ci(mat, idx=slice(None)):
            v = mat[idx].mean(axis=0)
            m = float(v.mean())
            se = float(v.std(ddof=1)) / np.sqrt(n)
            return m - z * se, m + z * se

        r_lo, _ = ci(d_R)
        t1_lo, _ = ci(d_T1)
        t1_nq_lo, _ = ci(d_T1, slice(1, 4))
        t2_lo, t2_hi = ci(d_T2)
        t2_nq_lo, _ = ci(d_T2, slice(1, 4))
        s2_lo, _ = ci(d_S2)

        if r_lo <= 0.0:
            v = "NOT-REPLICATED"
        elif t2_lo > 0.0:
            v = "LIBRARY-BEYOND-TEXT" if t2_nq_lo > 0.0 else "LIBRARY-BEYOND-TEXT-ONE-MODEL"
        elif t1_lo > 0.0:
            if s2_lo <= 0.0:
                v = "LENGTH-OR-WRAPPER"
            elif t2_hi <= EQUIV_MARGIN:
                v = "PROMPT-TEXT" if t1_nq_lo > 0.0 else "PROMPT-TEXT-ONE-MODEL"
            else:
                v = "PARTIAL-OR-UNBOUNDED"
        else:
            v = "UNRESOLVED"
        counts[v] += 1
    return {k: round(v / n_trials, 4) for k, v in sorted(counts.items())}


def main() -> None:
    sub15 = json.loads((DATA_DIR / "sa15_substrate.json").read_text())
    scen15 = [t["scenario_id"] for t in sub15["scored_pool"]]
    rows15 = [json.loads(l) for l in (DATA_DIR / "rollouts_sa15.jsonl").read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(SEED)

    res: dict = {
        "seed": SEED,
        "n_scenarios": N_SCEN,
        "trials": TRIALS,
        "boot_draws": BOOT_DRAWS,
        "equiv_margin_pp": int(round(100 * EQUIV_MARGIN)),
        "effects_pp": [int(round(100 * e)) for e in EFFECTS],
        "empirical_from_sa15": {},
        "parametric_normal_bootstrap": {},
        "verdict_tree_operating_characteristics": {},
    }

    for name, (a, b) in PAIRS.items():
        dvec = sa15_diffs(rows15, scen15, a, b)
        sd_boot = [rng.choice(dvec, len(dvec), replace=True).std(ddof=1) for _ in range(4000)]
        res["empirical_from_sa15"][name] = {
            "source_n": len(dvec),
            "mean_pp": round(100.0 * float(dvec.mean()), 2),
            "sd_pp": round(100.0 * float(dvec.std(ddof=1)), 2),
            "sd_95_upper_pp": round(100.0 * float(np.percentile(sd_boot, 97.5)), 2),
            "pass_rate_by_true_effect_pp": {f"{int(round(100 * e))}": empirical_power(dvec, e, rng) for e in EFFECTS},
        }
        print(name, res["empirical_from_sa15"][name], flush=True)

    for sd in PARAMETRIC_SDS:
        key = f"sd_{int(round(100 * sd))}pp"
        res["parametric_normal_bootstrap"][key] = {
            "sd_pp": int(round(100 * sd)),
            "pass_rate_by_true_effect_pp": {f"{int(round(100 * e))}": parametric_power(sd, e, rng) for e in EFFECTS},
        }
        print(key, res["parametric_normal_bootstrap"][key], flush=True)

    worlds = {
        "all_generic_15pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.15]*4, "GEN_SKILL": [0.15]*4, "LCTRL6": [0]*4, "FULL": [0.15]*4},
        "partial_12_of_15pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.12]*4, "GEN_SKILL": [0.12]*4, "LCTRL6": [0]*4, "FULL": [0.15]*4},
        "partial_10_of_15pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.10]*4, "GEN_SKILL": [0.10]*4, "LCTRL6": [0]*4, "FULL": [0.15]*4},
        "partial_7p5_of_15pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.075]*4, "GEN_SKILL": [0.075]*4, "LCTRL6": [0]*4, "FULL": [0.15]*4},
        "library_beyond_text_10pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.05]*4, "GEN_SKILL": [0.05]*4, "LCTRL6": [0]*4, "FULL": [0.15]*4},
        "length_only_15pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.15]*4, "GEN_SKILL": [0.15]*4, "LCTRL6": [0.15]*4, "FULL": [0.15]*4},
        "qwen4_only_45pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0.45, 0, 0, 0], "GEN_SKILL": [0.45, 0, 0, 0], "LCTRL6": [0]*4, "FULL": [0.45, 0, 0, 0]},
        "pure_null_0pp": {"BASEPLUS": [0]*4, "GEN_TEXT": [0]*4, "GEN_SKILL": [0]*4, "LCTRL6": [0]*4, "FULL": [0]*4},
    }
    for sd in (0.175, 0.22):
        sk = f"sd_{str(round(100 * sd, 1)).replace('.', 'p')}pp"
        res["verdict_tree_operating_characteristics"][sk] = {}
        for wname, deltas in worlds.items():
            oc = simulate_verdict_tree(deltas, sd, rng, n_trials=2000)
            res["verdict_tree_operating_characteristics"][sk][wname] = oc
            print(f"OC[{sk}] {wname}: {oc}", flush=True)

    import sys
    if "--write" in sys.argv:
        out_path = DATA_DIR / "prelock_sa17.json"
        out_path.write_text(json.dumps(res, indent=1) + "\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
