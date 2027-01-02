#!/usr/bin/env python
"""SA-13 mask designs: a fresh 48-run orthogonal array for every (model, log).

The base is the 48 x 48 Hadamard matrix from the Paley construction on GF(47), normalised so its
first column is all +1. The other 47 columns are balanced (24 on, 24 off) and pairwise orthogonal.
For each (model, log) the 47 columns are permuted, each is sign-flipped at random and the 48 rows
are shuffled, all from a seed derived from the card seed, the model slug and the log id (redrawn
until every prompt carries 9 to 23 real columns, about 70% of draws). The first
32 permuted columns are the 32 SA-10 columns, in SA-10's column order. The last 15 are never shown
to a model: they are the placebo columns for precondition P3.

Run this file to check every design (P1) and print the digest that the card pins.
"""
from __future__ import annotations

import hashlib

import numpy as np

SEED = 20261228
Q = 47
N_RUNS = 48
N_REAL = 32
N_PLACEBO = Q - N_REAL
# Every prompt carries between 9 and 23 of the 32 real columns (SA-10's masks carried 10 to 23).
# Draws outside the range are redrawn. The range is symmetric about 16, so flipping every sign maps
# an accepted design to an accepted design and each column's sign stays uniform.
ROW_ON_MIN, ROW_ON_MAX = 9, 23


def paley48() -> np.ndarray:
    """48 x 47 matrix of +-1: the Paley-I Hadamard matrix of order 48 with its constant column removed."""
    residues = {(x * x) % Q for x in range(1, Q)}
    chi = np.array([0] + [1 if a in residues else -1 for a in range(1, Q)])
    jac = np.array([[chi[(j - i) % Q] for j in range(Q)] for i in range(Q)])     # skew: jac.T == -jac
    S = np.zeros((Q + 1, Q + 1), dtype=int)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = jac
    H = S + np.eye(Q + 1, dtype=int)
    H = H * H[:, [0]]                 # make the first column all +1
    return H[:, 1:]


_BASE = paley48()


def seed_for(slug: str, task_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"SA-13|{SEED}|{slug}|{task_id}".encode()).digest()[:8], "big")


def design_for(slug: str, task_id: str) -> np.ndarray:
    """(48, 47) array of 0/1. Columns 0..31 are the real columns, 32..46 the placebo columns."""
    rng = np.random.default_rng(seed_for(slug, task_id))
    while True:
        cols = rng.permutation(Q)
        signs = rng.choice([-1, 1], size=Q)
        rows = rng.permutation(N_RUNS)
        D = ((_BASE[rows][:, cols] * signs + 1) // 2).astype(int)
        on = D[:, :N_REAL].sum(axis=1)
        if ROW_ON_MIN <= on.min() and on.max() <= ROW_ON_MAX:
            return D


def check_design(D: np.ndarray) -> dict:
    """P1. Exact: every column on in 24 runs, every pair of columns uncorrelated."""
    s = 2 * D - 1
    gram = s.T @ s
    off = gram - np.diag(np.diag(gram))
    return {"on_min": int(D.sum(axis=0).min()), "on_max": int(D.sum(axis=0).max()),
            "max_abs_offdiag": int(np.abs(off).max()),
            "row_on_min": int(D[:, :N_REAL].sum(axis=1).min()), "row_on_max": int(D[:, :N_REAL].sum(axis=1).max())}


PINNED_DIGEST = "cff51ad90d697e2cb803cdb05c858cfa97c090e1d8be0d4ad40a729706d4f995"


def n_distinct_modulo_row_order(designs: list[np.ndarray]) -> int:
    """Number of different arrays once row order is ignored. Shuffling the rows of one array
    changes its bytes and not its aliasing, so byte-distinct designs can still be one design."""
    return len({b"".join(sorted(r.tobytes() for r in D.astype(np.uint8))) for D in designs})


def mask_tag(skill_ids: list[str]) -> str:
    """Short hash of the skills a prompt carries. It goes in every rollout's cache key, so a cached
    record can only be read back as the prompt it was."""
    return hashlib.sha256(",".join(skill_ids).encode()).hexdigest()[:10]


def digest(slugs: list[str], task_ids: list[str]) -> str:
    h = hashlib.sha256()
    for s in slugs:
        for t in task_ids:
            h.update(design_for(s, t).astype(np.uint8).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    import json
    from pathlib import Path

    sub = json.loads((Path(__file__).resolve().parent.parent / "data" / "sa10_substrate.json").read_text())
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    ids = [t["id"] for t in sub["tasks"]]
    checks = [check_design(design_for(s, t)) for s in slugs for t in ids]
    agg = {k: (min(c[k] for c in checks), max(c[k] for c in checks)) for k in checks[0]}
    distinct = len({design_for(s, t).tobytes() for s in slugs for t in ids})
    print(json.dumps({"n_designs": len(checks), "distinct_designs": distinct, "ranges": agg,
                      "digest": digest(slugs, ids)}, indent=1))
