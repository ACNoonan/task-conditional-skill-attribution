"""SA-11 Frozen Pre-Registered Statistical Scorer (locked BEFORE Phases 2-3b complete).

    .venv/bin/python experiments/skill-attribution/analyse_sa11.py

Reads ONLY committed/cached SA-11 artifacts (`sa11_skills.json`, `sa11_substrate.json`,
`rollouts_sa11_p1.jsonl`, `rollouts_sa11_p2.jsonl`, `rollouts_sa11_p3.jsonl`,
`rollouts_sa11_p3b.jsonl`) and emits `experiments/skill-attribution/result_sa11.json`.

All statistical functions are pure and independently unit-tested against synthetic null and
planted-signal fixtures in `tests/test_sa11_scorer.py` (including negative-control checks
showing every precondition P0-P7 can fail).
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_sa11 as R  # noqa: E402
from run_sa07 import icc_from, varcomp  # noqa: E402

OUT_RESULT = HERE / "result_sa11.json"

CORE_SLUGS = R.CORE_SLUGS
STRONG_SLUGS = R.STRONG_SLUGS
BOOT_DRAWS = 5000
NULL_DRAWS = 1000
SEED = 20261225
NULL_BAR = 0.13
TOKEN_PARITY_LO = 0.94
TOKEN_PARITY_HI = 1.06


# ----------------------------------------------------------------------------- Statistical primitives

def _clip_logit(p: float, eps: float = 1e-3) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def fit_curvature_1d(sizes: list[int], ys: np.ndarray) -> tuple[float, float]:
    """Fit a(x) = a0 + b*x + c*x*(x-1) where x = s/max(sizes) on proportion and logit scales.

    Returns (c_prop, c_logit). Negative c = concave (saturating); positive c = convex (superadditive).
    """
    smax = float(max(sizes))
    xs = np.array([s / smax for s in sizes], dtype=float)
    D = np.column_stack([np.ones_like(xs), xs, xs * (xs - 1.0)])
    coef_p, *_ = np.linalg.lstsq(D, ys, rcond=None)
    yl = np.array([_clip_logit(float(v)) for v in ys], dtype=float)
    coef_l, *_ = np.linalg.lstsq(D, yl, rcond=None)
    return float(coef_p[2]), float(coef_l[2])


def scenario_boot_mean_diff(
    a_by_scen: dict[str, float],
    b_by_scen: dict[str, float],
    n_draws: int = BOOT_DRAWS,
    seed: int = SEED,
) -> dict:
    """Paired scenario-clustered bootstrap of mean(a_i - b_i) over shared scenarios."""
    shared = sorted(set(a_by_scen) & set(b_by_scen))
    if not shared:
        return {"n": 0, "mean": float("nan"), "ci95": [float("nan"), float("nan")], "se": float("nan")}
    diffs = np.array([a_by_scen[s] - b_by_scen[s] for s in shared], dtype=float)
    m = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_draws, m))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": m,
        "mean": round(float(diffs.mean()), 6),
        "se": round(float(np.std(diffs, ddof=1) / math.sqrt(m)) if m > 1 else 0.0, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def exact_mcnemar_paired(pairs: list[tuple[int, int]]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes (b_outcome, a_outcome).

    rescued = (0 -> 1), broken = (1 -> 0).
    """
    rescued = sum(1 for b, a in pairs if b == 0 and a == 1)
    broken = sum(1 for b, a in pairs if b == 1 and a == 0)
    both1 = sum(1 for b, a in pairs if b == 1 and a == 1)
    both0 = sum(1 for b, a in pairs if b == 0 and a == 0)
    n_disc = rescued + broken
    if n_disc == 0:
        pval = 1.0
    else:
        k = min(rescued, broken)
        # Two-sided exact binomial(n_disc, 0.5) tail
        tail = sum(math.comb(n_disc, j) for j in range(0, k + 1)) / (2.0 ** n_disc)
        pval = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(pairs),
        "rescued": rescued,
        "broken": broken,
        "retained_pass": both1,
        "residual_fail": both0,
        "net": rescued - broken,
        "p_mcnemar": round(float(pval), 6),
    }


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-averaged Spearman rank correlation (no scipy dependency)."""
    def rankdata(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=float)
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks
    return pearson_r(rankdata(np.asarray(x, dtype=float).ravel()),
                     rankdata(np.asarray(y, dtype=float).ravel()))


def compute_C_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Given X (K, L) binary mask matrix and Y (K, M) outcomes, return C (L, M)."""
    K, L = X.shape
    M = Y.shape[1]
    C = np.zeros((L, M), dtype=float)
    for j in range(L):
        pos = X[:, j] == 1
        neg = ~pos
        C[j, :] = Y[pos, :].mean(axis=0) - Y[neg, :].mean(axis=0)
    return C


def analyse_arm2_matrix(
    X: np.ndarray,
    Y: np.ndarray,
    skill_ids: list[str],
    strata_map: dict[str, str],
    n_null: int = NULL_DRAWS,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    """Full Arm 2 two-way decomposition, E1/E2/E2p/E4 noise calibration, ICC, and planted-null audit."""
    K, L = X.shape
    M = Y.shape[1]
    if L != len(skill_ids):
        raise ValueError(f"X width {L} != len(skill_ids) {len(skill_ids)}")
    C_all = compute_C_matrix(X, Y)

    real_idx = [j for j, sid in enumerate(skill_ids) if strata_map.get(sid) != "control"]
    null_idx = [j for j, sid in enumerate(skill_ids) if strata_map.get(sid) == "control"]
    C_real = C_all[real_idx, :]
    C_null = C_all[null_idx, :]
    real_ids = [skill_ids[j] for j in real_idx]
    null_ids = [skill_ids[j] for j in null_idx]
    X_real = X[:, real_idx]

    # Exact mask factor (1/K+ + 1/K-) = 4/K for balanced f=0.5
    k_pos = X_real.sum(axis=0)
    k_neg = K - k_pos
    mask_factor = float(np.mean(1.0 / k_pos + 1.0 / k_neg))

    p_task = Y.mean(axis=0)  # (M,)
    p_bar = float(Y.mean())

    var_e1 = 0.25 * mask_factor
    var_e2 = p_bar * (1.0 - p_bar) * mask_factor
    var_e2p = float(np.mean(p_task * (1.0 - p_task))) * mask_factor

    # Design-calibrated arbiter E4: simulate exact X_real with Y_{m,i} ~ Bernoulli(p_task[i])
    rng = np.random.default_rng(seed)
    null_ms_res = np.empty(n_null, dtype=float)
    null_sa2 = np.empty(n_null, dtype=float)
    null_var_c = np.empty(n_null, dtype=float)
    J_r = len(real_idx)
    for d in range(n_null):
        Yn = rng.binomial(1, p_task[None, :], size=(K, M)).astype(float)
        Cn = compute_C_matrix(X_real, Yn)
        row = Cn.mean(axis=1, keepdims=True)
        col = Cn.mean(axis=0, keepdims=True)
        gr = Cn.mean()
        res = Cn - row - col + gr
        ms_r = float((res ** 2).sum() / ((J_r - 1) * (M - 1)))
        ms_a = float((M * ((row - gr) ** 2).sum()) / (J_r - 1))
        null_ms_res[d] = ms_r
        null_sa2[d] = max((ms_a - ms_r) / M, 0.0)
        null_var_c[d] = float(np.var(Cn, ddof=1))

    var_e4 = float(null_ms_res.mean())
    null_sa2_mean = float(null_sa2.mean())
    null_sa2_sd = float(null_sa2.std(ddof=1)) or 1e-12
    var_c_real = float(np.var(C_real, ddof=1))
    var_c_null = float(np.var(C_null, ddof=1)) if C_null.size > 1 else float("nan")

    def decomp_for(C_sub: np.ndarray, noise_var: float) -> dict:
        sa2, sg2, sb2 = varcomp(C_sub[None, :, :], math.sqrt(max(noise_var, 0.0)))
        icc_val = float(icc_from(sa2, sg2)[0])
        # Also compute untruncated sg2 to expose negative over-subtraction
        row = C_sub.mean(axis=1, keepdims=True)
        col = C_sub.mean(axis=0, keepdims=True)
        gr = C_sub.mean()
        J_s, M_s = C_sub.shape
        ms_r = float(((C_sub - row - col + gr) ** 2).sum() / ((J_s - 1) * (M_s - 1)))
        return {
            "sa2": round(float(sa2[0]), 6),
            "sg2": round(float(sg2[0]), 6),
            "sg2_untruncated": round(float(ms_r - noise_var), 6),
            "sb2": round(float(sb2[0]), 6),
            "icc": None if math.isnan(icc_val) else round(icc_val, 4),
        }

    # Scenario-clustered bootstrap CI for ICC(E4) and ICC(E2p)
    icc_boot_e4 = []
    icc_boot_e2p = []
    for _ in range(n_boot):
        cols = rng.integers(0, M, size=M)
        Cb = C_real[:, cols]
        pb = p_task[cols]
        v2p_b = float(np.mean(pb * (1.0 - pb))) * mask_factor
        # Scale E4 proportionally to per-task variance in the resampled scenarios
        scale = (v2p_b / var_e2p) if var_e2p > 0 else 1.0
        sa_b, sg_b, _ = varcomp(Cb[None, :, :], math.sqrt(max(var_e4 * scale, 0.0)))
        v_e4 = float(icc_from(sa_b, sg_b)[0])
        if not math.isnan(v_e4):
            icc_boot_e4.append(v_e4)
        sa_b2, sg_b2, _ = varcomp(Cb[None, :, :], math.sqrt(max(v2p_b, 0.0)))
        v_e2p = float(icc_from(sa_b2, sg_b2)[0])
        if not math.isnan(v_e2p):
            icc_boot_e2p.append(v_e2p)

    ci_e4 = [round(float(x), 4) for x in np.percentile(icc_boot_e4, [2.5, 97.5])] if icc_boot_e4 else [None, None]
    ci_e2p = [round(float(x), 4) for x in np.percentile(icc_boot_e2p, [2.5, 97.5])] if icc_boot_e2p else [None, None]

    # Overall and per-stratum decomposition + signed means
    obs_all_e4 = decomp_for(C_real, var_e4)
    sa2_z = (obs_all_e4["sa2"] - null_sa2_mean) / null_sa2_sd
    var_ratio = var_c_real / var_e4 if var_e4 > 0 else float("nan")

    se_skill_mean = math.sqrt(var_e4 / M) if M > 0 else float("nan")
    per_skill = []
    for j, sid in enumerate(real_ids):
        row_j = C_real[j, :]
        mc = float(row_j.mean())
        per_skill.append({
            "id": sid,
            "stratum": strata_map[sid],
            "mean_C": round(mc, 4),
            "z": round(mc / se_skill_mean, 2) if se_skill_mean > 0 else 0.0,
            "min_C": round(float(row_j.min()), 4),
            "max_C": round(float(row_j.max()), 4),
            "H_range": round(float(row_j.max() - row_j.min()), 4),
            "sd_across_tasks": round(float(row_j.std(ddof=1)), 4),
        })

    by_stratum = {}
    for st in ("procedural", "specific"):
        s_idx = [j for j, sid in enumerate(real_ids) if strata_map[sid] == st]
        Cs = C_real[s_idx, :]
        mc = float(Cs.mean())
        se_st = math.sqrt(var_e4 / (len(s_idx) * M))
        by_stratum[st] = {
            "n_skills": len(s_idx),
            "mean_C": round(mc, 4),
            "z": round(mc / se_st, 2) if se_st > 0 else 0.0,
            "E1": decomp_for(Cs, var_e1),
            "E2p": decomp_for(Cs, var_e2p),
            "E4": decomp_for(Cs, var_e4),
        }

    planted_nulls_out = []
    for j, sid in enumerate(null_ids):
        mc = float(C_null[j, :].mean())
        planted_nulls_out.append({
            "id": sid,
            "mean_C": round(mc, 4),
            "abs_mean_C": round(abs(mc), 4),
            "passes_P2": bool(abs(mc) <= NULL_BAR),
        })

    # Arm 2 Gate A1 / A2 / A3
    if var_ratio > 1.15 and sa2_z >= 2.0:
        a_gate = "A1-MEASURABLE-PARTS"
    elif var_ratio > 1.15:
        a_gate = "A2-CONDITIONAL-ONLY"
    else:
        a_gate = "A3-NO-MEASURABLE-STRUCTURE"

    return {
        "K": K,
        "M": M,
        "n_real_skills": J_r,
        "noise_models": {
            "E1_eq2_bound": {"var": round(var_e1, 6), "ratio_to_E4": round(var_e1 / var_e4, 3) if var_e4 > 0 else None},
            "E2_pooled": {"var": round(var_e2, 6), "ratio_to_E4": round(var_e2 / var_e4, 3) if var_e4 > 0 else None},
            "E2p_plugin": {"var": round(var_e2p, 6), "ratio_to_E4": round(var_e2p / var_e4, 3) if var_e4 > 0 else None},
            "E4_mc_arbiter": {"var": round(var_e4, 6), "ratio_to_E4": 1.0},
            "planted_null_var": {"var": round(var_c_null, 6), "ratio_to_E4": round(var_c_null / var_e4, 3) if (var_e4 > 0 and not math.isnan(var_c_null)) else None},
        },
        "icc_all": {
            "E1": decomp_for(C_real, var_e1),
            "E2p": {**decomp_for(C_real, var_e2p), "ci95_scen_boot": ci_e2p},
            "E4": {**obs_all_e4, "ci95_scen_boot": ci_e4},
        },
        "var_C_real": round(var_c_real, 6),
        "var_C_real_over_E4": round(var_ratio, 4),
        "sigma_alpha2_z_vs_E4": round(float(sa2_z), 2),
        "gate": a_gate,
        "by_stratum": by_stratum,
        "planted_nulls": planted_nulls_out,
        "per_skill": sorted(per_skill, key=lambda d: -d["mean_C"]),
        "C_real_matrix": np.round(C_real, 5).tolist(),
    }


def split_half_reliability(X_real: np.ndarray, Y: np.ndarray, n_splits: int = 200, seed: int = SEED) -> dict:
    """Spearman-Brown split-half reliability r_self of C_real skill means & cells inside K masks."""
    K = X_real.shape[0]
    rng = np.random.default_rng(seed)
    r_means = []
    r_cells = []
    for _ in range(n_splits):
        perm = rng.permutation(K)
        h1, h2 = perm[: K // 2], perm[K // 2 :]
        # Skip degenerate splits where any skill is all-0 or all-1 in either half
        s1 = X_real[h1].sum(axis=0)
        s2 = X_real[h2].sum(axis=0)
        if np.any(s1 == 0) or np.any(s1 == len(h1)) or np.any(s2 == 0) or np.any(s2 == len(h2)):
            continue
        C1 = compute_C_matrix(X_real[h1], Y[h1])
        C2 = compute_C_matrix(X_real[h2], Y[h2])
        rm = pearson_r(C1.mean(axis=1), C2.mean(axis=1))
        rc = pearson_r(C1, C2)
        if not math.isnan(rm):
            r_means.append(rm)
        if not math.isnan(rc):
            r_cells.append(rc)

    def sb(r_half: float) -> float:
        if math.isnan(r_half) or r_half <= 0:
            return 0.0
        return float((2.0 * r_half) / (1.0 + r_half))

    rm_h = float(np.mean(r_means)) if r_means else float("nan")
    rc_h = float(np.mean(r_cells)) if r_cells else float("nan")
    return {
        "n_valid_splits": len(r_means),
        "r_half_means": round(rm_h, 4) if not math.isnan(rm_h) else None,
        "r_self_means_SB": round(sb(rm_h), 4),
        "r_half_cells": round(rc_h, 4) if not math.isnan(rc_h) else None,
        "r_self_cells_SB": round(sb(rc_h), 4),
    }


# ----------------------------------------------------------------------------- Preconditions P0-P7

def check_preconditions(
    sub: dict,
    skills_data: dict,
    p1_cache: dict[str, dict],
    p2_cache: dict[str, dict],
    p3_cache: dict[str, dict],
    p3b_cache: dict[str, dict],
    arm2_by_model: dict[str, dict],
    train_scen_ids: set[str] | None = None,
) -> list[dict]:
    """Evaluate all 8 pre-registered preconditions P0-P7 with explicit failure modes."""
    pre = []

    # P0: coverage & SAP-04 error check
    all_rows = list(p1_cache.values()) + list(p2_cache.values()) + list(p3_cache.values()) + list(p3b_cache.values())
    bad_rows = [r for r in all_rows if (not r.get("ok")) or ("error" in r) or r.get("FAILED")]
    planned = {
        "p1": len(CORE_SLUGS) * (len(sub["ladder_chains"]) * len(sub["ladder_sizes"]) + 3 + 2 + 3) * len(sub["attr_pool"]),
        "p2": len(CORE_SLUGS) * (len(sub["arm2_masks"]) * len(sub["attr_pool"]) + len(sub["reliability_masks"]) * len(sub["reliability_task_ids"])),
        "p3": len(CORE_SLUGS) * 8 * 2 * len(sub["holdout_normal"]),
        "p3b": (2 + 1) * 6 * len(sub["strong_l3_pool"]),
    }
    got = {"p1": len(p1_cache), "p2": len(p2_cache), "p3": len(p3_cache), "p3b": len(p3b_cache)}
    tot_planned = sum(planned.values())
    tot_got = sum(got.values())
    cov = tot_got / tot_planned if tot_planned else 0.0
    pre.append({
        "id": "P0",
        "passed": bool(len(bad_rows) == 0 and cov >= 0.99),
        "would_fail_if": "Any error/FAILED record exists in live caches (SAP-04) or coverage < 99%",
        "observed": {"coverage": round(cov, 5), "got": got, "planned": planned, "error_records": len(bad_rows)},
    })

    # P1: zero scenario leakage across splits
    attr_s = {t["scenario_id"] for t in sub["attr_pool"]}
    hold_s = {t["scenario_id"] for t in sub["holdout_normal"]}
    strong_s = {t["scenario_id"] for t in sub["strong_l3_pool"]}
    ov_ah = len(attr_s & hold_s)
    ov_as = len(attr_s & strong_s)
    ov_train = 0
    if train_scen_ids is not None:
        ov_train = len((attr_s | hold_s | strong_s) & train_scen_ids)
    pre.append({
        "id": "P1",
        "passed": bool(ov_ah == 0 and ov_as == 0 and ov_train == 0),
        "would_fail_if": "Any scenario_id appears in both train/attr_pool and holdout_normal/strong_l3_pool",
        "observed": {"attr_x_holdout": ov_ah, "attr_x_strong": ov_as, "any_x_train": ov_train},
    })

    # P2: planted-null calibration (|mean_C| <= 0.13 on every model)
    p2_obs = {}
    p2_ok = bool(arm2_by_model)
    for slug, a2 in arm2_by_model.items():
        mx = max((pn["abs_mean_C"] for pn in a2["planted_nulls"]), default=9.9)
        p2_obs[slug] = round(mx, 4)
        if mx > NULL_BAR:
            p2_ok = False
    pre.append({
        "id": "P2",
        "passed": p2_ok,
        "would_fail_if": f"Any planted-null skill has |mean_i C[j,i]| > {NULL_BAR} on any core model",
        "observed": p2_obs,
    })

    # P3: independent scenario unit (1 task per scenario_id in every split)
    p3_ok = (
        len(attr_s) == len(sub["attr_pool"])
        and len(hold_s) == len(sub["holdout_normal"])
        and len(strong_s) == len(sub["strong_l3_pool"])
    )
    pre.append({
        "id": "P3",
        "passed": p3_ok,
        "would_fail_if": "Any split contains >1 task sharing the same AppWorld scenario_id",
        "observed": {
            "attr": f"{len(attr_s)}/{len(sub['attr_pool'])}",
            "holdout": f"{len(hold_s)}/{len(sub['holdout_normal'])}",
            "strong_l3": f"{len(strong_s)}/{len(sub['strong_l3_pool'])}",
        },
    })

    # P4: Arm 2 mask balance (12/24) & low coherence (max |r| <= 0.25)
    X = np.array(sub["arm2_masks"], dtype=int)
    col_sums = X.sum(axis=0)
    bal_ok = bool(np.all(col_sums == X.shape[0] // 2))
    Cmat = np.corrcoef(X.T)
    np.fill_diagonal(Cmat, 0.0)
    max_r = float(np.abs(Cmat).max())
    pre.append({
        "id": "P4",
        "passed": bool(bal_ok and max_r <= 0.25 + 1e-9),
        "would_fail_if": "Any Arm 2 column is unbalanced (!= 12/24) or pairwise |r| > 0.25",
        "observed": {"min_col_sum": int(col_sums.min()), "max_col_sum": int(col_sums.max()), "max_abs_r": round(max_r, 4)},
    })

    # P5: L-CTRL turn-1 token parity in [0.94, 1.06] across all 4 core models
    p5_ratios = {}
    p5_ok = True
    for slug in CORE_SLUGS:
        f_pts = [r["turn1_prompt_tokens"] for r in p1_cache.values() if r["slug"] == slug and r["arm"] == "LADDER_s16" and r.get("turn1_prompt_tokens", 0) > 0]
        c_pts = [r["turn1_prompt_tokens"] for r in p1_cache.values() if r["slug"] == slug and r["arm"] == "LCTRL_16" and r.get("turn1_prompt_tokens", 0) > 0]
        if not f_pts or not c_pts:
            p5_ratios[slug] = None
            p5_ok = False
        else:
            ratio = float(np.mean(c_pts) / np.mean(f_pts))
            p5_ratios[slug] = round(ratio, 4)
            if not (TOKEN_PARITY_LO <= ratio <= TOKEN_PARITY_HI):
                p5_ok = False
    pre.append({
        "id": "P5",
        "passed": p5_ok,
        "would_fail_if": f"LCTRL_16 / FULL_16 turn-1 prompt token ratio falls outside [{TOKEN_PARITY_LO}, {TOKEN_PARITY_HI}]",
        "observed": p5_ratios,
    })

    # P6: Prefix nesting in Arm 1 chains + order randomization in Arm 2/3
    nest_ok = True
    for ch in sub["ladder_chains"]:
        ord16 = ch["skill_order"]
        if len(ord16) != 16 or len(set(ord16)) != 16:
            nest_ok = False
    # Verify actual skill order varies across reps in Phase 3 FULL_16
    p3_orders = {tuple(r["skill_ids"]) for r in p3_cache.values() if r["arm"] == "FULL_16"}
    shuf_ok = (len(p3_orders) >= 2) if p3_cache else True
    pre.append({
        "id": "P6",
        "passed": bool(nest_ok and shuf_ok),
        "would_fail_if": "Any ladder chain fails strict 16-skill permutation nesting or Phase 3 skill order is unshuffled",
        "observed": {"chains_valid": nest_ok, "unique_p3_full16_orders": len(p3_orders)},
    })

    # P7: Zero router leakage (verify Phase 3 CAUSAL_SELF_6 skill sets match Phase-2-only router output)
    p7_checked = 0
    p7_mismatches = 0
    if p2_cache and p3_cache:
        try:
            routers = {slug: R.compute_attr_matrix_and_router(sub, p2_cache, slug) for slug in CORE_SLUGS}
            hold_by_tid = {t["task_id"]: t for t in sub["holdout_normal"]}
            for r in p3_cache.values():
                if r["arm"] == "CAUSAL_SELF_6":
                    t = hold_by_tid[r["task_id"]]
                    want = set(R.route_task_causal(t["instruction"], routers[r["slug"]], R.ROUTING_K))
                    got_set = set(r["skill_ids"])
                    p7_checked += 1
                    if want != got_set:
                        p7_mismatches += 1
        except Exception:
            p7_mismatches = -1
    pre.append({
        "id": "P7",
        "passed": bool(p7_mismatches == 0 and (p7_checked > 0 or not p3_cache)),
        "would_fail_if": "Any Phase 3 CAUSAL_SELF_6 skill subset disagrees with deterministic Phase-2-only router",
        "observed": {"checked": p7_checked, "mismatches": p7_mismatches},
    })
    return pre


# ----------------------------------------------------------------------------- Main full analysis

def summarize_arm_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    n = len(rows)
    solves = sum(r["tgc"] for r in rows)
    cost_tot = sum(r["cost_usd"] for r in rows)
    out = {
        "n": n,
        "tgc": round(solves / n, 4),
        "apr": round(sum(r["assertion_pass_rate"] for r in rows) / n, 4),
        "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "mean_exec_errors": round(sum(r["exec_errors"] for r in rows) / n, 2),
        "premature_stop_rate": round(sum(1 for r in rows if r.get("premature_stop")) / n, 4),
        "completed_api_rate": round(sum(1 for r in rows if r.get("completed_via_api")) / n, 4),
        "mean_cost_usd": round(cost_tot / n, 5),
        "total_cost_usd": round(cost_tot, 4),
        "cost_per_solve_usd": round(cost_tot / solves, 5) if solves > 0 else None,
    }
    if any(r.get("mode") == "ON_DEMAND" for r in rows):
        out["mean_unique_loaded"] = round(sum(len(set(r.get("loaded_skills", []))) for r in rows) / n, 2)
    return out


def analyse_all(
    sub: dict,
    skills_data: dict,
    p1_cache: dict[str, dict],
    p2_cache: dict[str, dict],
    p3_cache: dict[str, dict],
    p3b_cache: dict[str, dict],
    train_scen_ids: set[str] | None = None,
) -> dict:
    strata_map = {}
    for grp in ("real_skills", "planted_nulls"):
        for s in skills_data[grp]:
            strata_map[s["id"]] = s["stratum"]

    # ---------------- Phase 1: Nested Ladder, L-CTRL, ONDEMAND
    p1_out = {"by_model": {}, "panel_pooled": {}}
    sizes = sub["ladder_sizes"]
    attr_scens = [t["scenario_id"] for t in sub["attr_pool"]]

    panel_p1_by_arm_scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for slug in CORE_SLUGS:
        mrows = [r for r in p1_cache.values() if r["slug"] == slug]
        if not mrows:
            continue
        by_arm = defaultdict(list)
        by_arm_scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in mrows:
            by_arm[r["arm"]].append(r)
            by_arm_scen[r["arm"]][r["scenario_id"]].append(float(r["tgc"]))
            panel_p1_by_arm_scen[r["arm"]][r["scenario_id"]].append(float(r["tgc"]))

        arm_means = {a: {sc: float(np.mean(vs)) for sc, vs in sc_map.items()} for a, sc_map in by_arm_scen.items()}

        # Scenario-clustered bootstrap curvature
        rng = np.random.default_rng(SEED + hash(slug) % 10000)
        sc_ok = [sc for sc in attr_scens if all(sc in arm_means.get(f"LADDER_s{s}", {}) for s in sizes)]
        cp_obs = cl_obs = peak_drop_obs = float("nan")
        cp_ci = cl_ci = peak_ci = [None, None]
        if sc_ok:
            mat = np.array([[arm_means[f"LADDER_s{s}"][sc] for s in sizes] for sc in sc_ok], dtype=float)
            ys_obs = mat.mean(axis=0)
            cp_obs, cl_obs = fit_curvature_1d(sizes, ys_obs)
            peak_drop_obs = float(max(ys_obs[2], ys_obs[3]) - ys_obs[4])
            cp_b, cl_b, pk_b = [], [], []
            m_s = len(sc_ok)
            for _ in range(BOOT_DRAWS):
                idx = rng.integers(0, m_s, size=m_s)
                yb = mat[idx].mean(axis=0)
                cp_i, cl_i = fit_curvature_1d(sizes, yb)
                cp_b.append(cp_i)
                cl_b.append(cl_i)
                pk_b.append(float(max(yb[2], yb[3]) - yb[4]))
            cp_ci = [round(float(x), 4) for x in np.percentile(cp_b, [2.5, 97.5])]
            cl_ci = [round(float(x), 4) for x in np.percentile(cl_b, [2.5, 97.5])]
            peak_ci = [round(float(x), 4) for x in np.percentile(pk_b, [2.5, 97.5])]

        d_raw = scenario_boot_mean_diff(arm_means.get("LADDER_s16", {}), arm_means.get("LADDER_s0", {}), seed=SEED + 1)
        d_adj = scenario_boot_mean_diff(arm_means.get("LADDER_s16", {}), arm_means.get("LCTRL_16", {}), seed=SEED + 2)
        d_len = scenario_boot_mean_diff(arm_means.get("LCTRL_16", {}), arm_means.get("LADDER_s0", {}), seed=SEED + 3)
        d_od = scenario_boot_mean_diff(arm_means.get("LADDER_s16", {}), arm_means.get("ONDEMAND_16", {}), seed=SEED + 4)

        # Gates G1-G4b and OD1-OD2
        if not d_adj.get("excludes_zero") or d_adj["mean"] <= 0:
            g_gate = "G1-NO-CONTENT-EFFECT"
        elif peak_ci[0] is not None and peak_ci[0] > 0 and peak_drop_obs > 0.05:
            g_gate = "G4b-INVERTED-U-DEGRADATION"
        elif cp_ci[0] is not None and cp_ci[0] > 0 and cl_ci[0] > 0:
            g_gate = "G2-SKILLS-COMPOSE"
        elif cp_ci[1] is not None and cp_ci[1] < 0 and cl_ci[1] < 0:
            g_gate = "G4-SATURATING"
        else:
            g_gate = "G3-ADDITIVE"
        od_gate = "OD1-OD-COLLAPSE" if (d_od.get("excludes_zero") and d_od["mean"] > 0) else "OD2-OD-PARITY"

        # Difficulty breakdown
        by_diff = {}
        for d in (1, 2, 3):
            by_diff[f"L{d}"] = {
                arm: summarize_arm_rows([r for r in grp if r["difficulty"] == d])
                for arm, grp in sorted(by_arm.items())
            }

        p1_out["by_model"][slug] = {
            "arms": {a: summarize_arm_rows(grp) for a, grp in sorted(by_arm.items())},
            "delta_raw": d_raw,
            "delta_adj": d_adj,
            "delta_len": d_len,
            "delta_full_minus_ondemand": d_od,
            "curvature": {
                "c_prop": round(cp_obs, 4) if not math.isnan(cp_obs) else None,
                "c_prop_ci95": cp_ci,
                "c_logit": round(cl_obs, 4) if not math.isnan(cl_obs) else None,
                "c_logit_ci95": cl_ci,
                "peak_drop_s8_12_minus_s16": round(peak_drop_obs, 4) if not math.isnan(peak_drop_obs) else None,
                "peak_drop_ci95": peak_ci,
            },
            "ladder_gate": g_gate,
            "ondemand_gate": od_gate,
            "by_difficulty": by_diff,
        }

    # Panel-pooled Phase 1 (averaging across core models per scenario, then scenario-clustering!)
    if panel_p1_by_arm_scen:
        pm = {a: {sc: float(np.mean(vs)) for sc, vs in sc_map.items()} for a, sc_map in panel_p1_by_arm_scen.items()}
        p1_out["panel_pooled"] = {
            "delta_raw": scenario_boot_mean_diff(pm.get("LADDER_s16", {}), pm.get("LADDER_s0", {}), seed=SEED + 11),
            "delta_adj": scenario_boot_mean_diff(pm.get("LADDER_s16", {}), pm.get("LCTRL_16", {}), seed=SEED + 12),
            "delta_len": scenario_boot_mean_diff(pm.get("LCTRL_16", {}), pm.get("LADDER_s0", {}), seed=SEED + 13),
            "delta_full_minus_ondemand": scenario_boot_mean_diff(pm.get("LADDER_s16", {}), pm.get("ONDEMAND_16", {}), seed=SEED + 14),
        }

    # ---------------- Phase 2: Arm 2 Calibration, ICC, Reliability & Cross-Family Transfer
    p2_out = {"by_model": {}, "cross_family_transfer": {}}
    X_full = np.array(sub["arm2_masks"], dtype=int)
    X_rel = np.array(sub["reliability_masks"], dtype=int)
    skill_ids = sub["arm2_skill_ids"]
    attr_tids = [t["task_id"] for t in sub["attr_pool"]]
    rel_tids = list(sub["reliability_task_ids"])
    rel_col_idx = [attr_tids.index(tid) for tid in rel_tids]

    C_real_by_model = {}
    r_self_by_model = {}
    for slug in CORE_SLUGS:
        K, M = X_full.shape[0], len(attr_tids)
        Y = np.full((K, M), np.nan)
        for m_idx in range(K):
            for i, tid in enumerate(attr_tids):
                rec = p2_cache.get(f"p2_{slug}_m{m_idx:02d}_{tid}")
                if rec is not None:
                    Y[m_idx, i] = rec["tgc"]
        if np.isnan(Y).any():
            continue
        a2 = analyse_arm2_matrix(X_full, Y, skill_ids, strata_map, n_null=NULL_DRAWS, n_boot=2000, seed=SEED + 20)
        C_real = np.array(a2["C_real_matrix"], dtype=float)
        C_real_by_model[slug] = C_real

        # Split-half reliability inside K=24 + external 8-mask replicate correlation on 15 tasks
        sh = split_half_reliability(X_full[:, :16], Y, n_splits=200, seed=SEED + 30)
        Yr = np.full((X_rel.shape[0], len(rel_tids)), np.nan)
        for rm_idx in range(X_rel.shape[0]):
            for i, tid in enumerate(rel_tids):
                rec = p2_cache.get(f"p2_{slug}_rel{rm_idx:02d}_{tid}")
                if rec is not None:
                    Yr[rm_idx, i] = rec["tgc"]
        ext_rel = {}
        if not np.isnan(Yr).any():
            C_ext = compute_C_matrix(X_rel[:, :16], Yr)
            C_main_sub = C_real[:, rel_col_idx]
            ext_rel = {
                "r_ext_means_15": round(pearson_r(C_main_sub.mean(axis=1), C_ext.mean(axis=1)), 4),
                "r_ext_cells_240": round(pearson_r(C_main_sub, C_ext), 4),
            }
        a2["reliability"] = {**sh, **ext_rel}
        r_self_by_model[slug] = sh
        p2_out["by_model"][slug] = a2

    # Pairwise cross-family transfer + reliability disattenuation + sign-flip rates
    done_p2 = sorted(C_real_by_model.keys())
    for i in range(len(done_p2)):
        for j in range(i + 1, len(done_p2)):
            s1, s2 = done_p2[i], done_p2[j]
            C1, C2 = C_real_by_model[s1], C_real_by_model[s2]
            m1, m2 = C1.mean(axis=1), C2.mean(axis=1)
            rm = pearson_r(m1, m2)
            sm = spearman_r(m1, m2)
            rc = pearson_r(C1, C2)
            rs1_m, rs2_m = r_self_by_model[s1]["r_self_means_SB"], r_self_by_model[s2]["r_self_means_SB"]
            rs1_c, rs2_c = r_self_by_model[s1]["r_self_cells_SB"], r_self_by_model[s2]["r_self_cells_SB"]
            denom_m = math.sqrt(rs1_m * rs2_m) if (rs1_m > 0 and rs2_m > 0) else float("nan")
            denom_c = math.sqrt(rs1_c * rs2_c) if (rs1_c > 0 and rs2_c > 0) else float("nan")
            # Sign-flip rate among skills where either model has |mean_C| >= 0.03
            active_mask = (np.abs(m1) >= 0.03) | (np.abs(m2) >= 0.03)
            flips = int(np.sum((m1[active_mask] * m2[active_mask]) < 0))
            n_act = int(np.sum(active_mask))
            p2_out["cross_family_transfer"][f"{s1}_vs_{s2}"] = {
                "r_means": round(rm, 4),
                "spearman_means": round(sm, 4),
                "r_means_disattenuated": round(rm / denom_m, 4) if (not math.isnan(denom_m) and denom_m > 0) else None,
                "r_cells": round(rc, 4),
                "r_cells_disattenuated": round(rc / denom_c, 4) if (not math.isnan(denom_c) and denom_c > 0) else None,
                "sign_flips_active_skills": f"{flips}/{n_act}",
                "sign_flip_rate": round(flips / n_act, 4) if n_act > 0 else 0.0,
            }

    # ---------------- Phase 3: Live Held-Out Routing Tournament (M_test=45 unseen test_normal)
    p3_out = {"by_model": {}, "panel_pooled": {}, "bet_SA11_C1": {}}
    p3_arms = ["BARE", "LCTRL_16", "FULL_16", "ONDEMAND_16", "GLOBAL_TOP_6", "EMBED_ROUTED_6", "CAUSAL_SELF_6", "CAUSAL_PROXY_6"]
    panel_p3_arm_scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for slug in CORE_SLUGS:
        mrows = [r for r in p3_cache.values() if r["slug"] == slug]
        if not mrows:
            continue
        by_arm = defaultdict(list)
        by_arm_scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        by_arm_rep_task: dict[tuple[str, str, str], int] = {}
        for r in mrows:
            by_arm[r["arm"]].append(r)
            by_arm_scen[r["arm"]][r["scenario_id"]].append(float(r["tgc"]))
            panel_p3_arm_scen[r["arm"]][r["scenario_id"]].append(float(r["tgc"]))
            by_arm_rep_task[(r["arm"], r["sub_id"], r["task_id"])] = r["tgc"]

        arm_means = {a: {sc: float(np.mean(vs)) for sc, vs in sc_map.items()} for a, sc_map in by_arm_scen.items()}

        def contrast(arm_a: str, arm_b: str, s_off: int) -> dict:
            boot = scenario_boot_mean_diff(arm_means.get(arm_a, {}), arm_means.get(arm_b, {}), seed=SEED + s_off)
            pairs = []
            for rep in ("r0", "r1"):
                for t in sub["holdout_normal"]:
                    kb = (arm_b, rep, t["task_id"])
                    ka = (arm_a, rep, t["task_id"])
                    if kb in by_arm_rep_task and ka in by_arm_rep_task:
                        pairs.append((by_arm_rep_task[kb], by_arm_rep_task[ka]))
            return {"boot": boot, "mcnemar": exact_mcnemar_paired(pairs)}

        c_self_vs_full = contrast("CAUSAL_SELF_6", "FULL_16", 301)
        c_self_vs_embed = contrast("CAUSAL_SELF_6", "EMBED_ROUTED_6", 302)
        c_self_vs_glob = contrast("CAUSAL_SELF_6", "GLOBAL_TOP_6", 303)
        c_self_vs_od = contrast("CAUSAL_SELF_6", "ONDEMAND_16", 304)
        c_proxy_vs_full = contrast("CAUSAL_PROXY_6", "FULL_16", 305)
        c_proxy_vs_self = contrast("CAUSAL_PROXY_6", "CAUSAL_SELF_6", 306)
        c_full_vs_lctrl = contrast("FULL_16", "LCTRL_16", 307)
        c_embed_vs_full = contrast("EMBED_ROUTED_6", "FULL_16", 308)

        # Routing gate R1-R4
        b_sf = c_self_vs_full["boot"]
        b_se = c_self_vs_embed["boot"]
        if b_sf.get("excludes_zero") and b_sf["mean"] > 0 and b_se.get("excludes_zero") and b_se["mean"] > 0:
            r_gate = "R1-CAUSAL-BEATS-ALL"
        elif b_sf.get("excludes_zero") and b_sf["mean"] < 0:
            r_gate = "R4-FULL-BEATS-ROUTED"
        elif b_se["mean"] <= 0:
            r_gate = "R3-EMBED-SUFFICES"
        else:
            r_gate = "R2-ROUTED-MATCHES-FULL-CHEAPER"

        by_diff = {}
        for d in (1, 2, 3):
            by_diff[f"L{d}"] = {a: summarize_arm_rows([r for r in by_arm.get(a, []) if r["difficulty"] == d]) for a in p3_arms if a in by_arm}

        p3_out["by_model"][slug] = {
            "arms": {a: summarize_arm_rows(by_arm[a]) for a in p3_arms if a in by_arm},
            "contrasts": {
                "CAUSAL_SELF_6_minus_FULL_16": c_self_vs_full,
                "CAUSAL_SELF_6_minus_EMBED_ROUTED_6": c_self_vs_embed,
                "CAUSAL_SELF_6_minus_GLOBAL_TOP_6": c_self_vs_glob,
                "CAUSAL_SELF_6_minus_ONDEMAND_16": c_self_vs_od,
                "CAUSAL_PROXY_6_minus_FULL_16": c_proxy_vs_full,
                "CAUSAL_PROXY_6_minus_CAUSAL_SELF_6": c_proxy_vs_self,
                "FULL_16_minus_LCTRL_16": c_full_vs_lctrl,
                "EMBED_ROUTED_6_minus_FULL_16": c_embed_vs_full,
            },
            "routing_gate": r_gate,
            "by_difficulty": by_diff,
        }

    if panel_p3_arm_scen:
        pm3 = {a: {sc: float(np.mean(vs)) for sc, vs in sc_map.items()} for a, sc_map in panel_p3_arm_scen.items()}
        c1_boot = scenario_boot_mean_diff(pm3.get("CAUSAL_SELF_6", {}), pm3.get("FULL_16", {}), seed=SEED + 400)
        p3_out["panel_pooled"] = {
            "arm_tgc": {a: round(float(np.mean(list(pm3[a].values()))), 4) for a in p3_arms if a in pm3},
            "CAUSAL_SELF_6_minus_FULL_16": c1_boot,
            "CAUSAL_SELF_6_minus_EMBED_ROUTED_6": scenario_boot_mean_diff(pm3.get("CAUSAL_SELF_6", {}), pm3.get("EMBED_ROUTED_6", {}), seed=SEED + 401),
            "CAUSAL_SELF_6_minus_GLOBAL_TOP_6": scenario_boot_mean_diff(pm3.get("CAUSAL_SELF_6", {}), pm3.get("GLOBAL_TOP_6", {}), seed=SEED + 402),
            "CAUSAL_SELF_6_minus_ONDEMAND_16": scenario_boot_mean_diff(pm3.get("CAUSAL_SELF_6", {}), pm3.get("ONDEMAND_16", {}), seed=SEED + 403),
            "CAUSAL_PROXY_6_minus_FULL_16": scenario_boot_mean_diff(pm3.get("CAUSAL_PROXY_6", {}), pm3.get("FULL_16", {}), seed=SEED + 404),
            "FULL_16_minus_LCTRL_16": scenario_boot_mean_diff(pm3.get("FULL_16", {}), pm3.get("LCTRL_16", {}), seed=SEED + 405),
        }
        obs_pp = round(c1_boot["mean"] * 100.0, 2) if not math.isnan(c1_boot["mean"]) else None
        p3_out["bet_SA11_C1"] = {
            "estimand": "4-model core panel mean TGC difference (CAUSAL_SELF_6 - FULL_16) in pp on 45 unseen test_normal scenarios",
            "observed_pp": obs_pp,
            "ci95_pp": [round(x * 100.0, 2) for x in c1_boot["ci95"]] if obs_pp is not None else None,
            "adam_bet_pp": 5.0,
            "claude_bet_pp": -1.5,
        }

    # ---------------- Phase 3b: Strong-Target Hard L3 (18 test_normal L3 + 12 test_challenge OOD)
    p3b_out = {"by_model": {}}
    p3b_arms = ["BARE", "LCTRL_16", "FULL_16", "ONDEMAND_16", "EMBED_ROUTED_6", "CAUSAL_PROXY_6"]
    for slug in STRONG_SLUGS:
        mrows = [r for r in p3b_cache.values() if r["slug"] == slug]
        if not mrows:
            continue
        by_arm = defaultdict(list)
        by_arm_scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in mrows:
            by_arm[r["arm"]].append(r)
            by_arm_scen[r["arm"]][r["scenario_id"]].append(float(r["tgc"]))
        arm_means = {a: {sc: float(np.mean(vs)) for sc, vs in sc_map.items()} for a, sc_map in by_arm_scen.items()}

        in_dist = {a: summarize_arm_rows([r for r in by_arm.get(a, []) if r["origin_split"] == "test_normal"]) for a in p3b_arms if a in by_arm}
        ood = {a: summarize_arm_rows([r for r in by_arm.get(a, []) if r["origin_split"] == "test_challenge"]) for a in p3b_arms if a in by_arm}
        p3b_out["by_model"][slug] = {
            "overall_30": {a: summarize_arm_rows(by_arm[a]) for a in p3b_arms if a in by_arm},
            "in_dist_test_normal_L3_18": in_dist,
            "ood_test_challenge_L3_12": ood,
            "contrasts_overall_30": {
                "FULL_16_minus_LCTRL_16": scenario_boot_mean_diff(arm_means.get("FULL_16", {}), arm_means.get("LCTRL_16", {}), seed=SEED + 501),
                "FULL_16_minus_BARE": scenario_boot_mean_diff(arm_means.get("FULL_16", {}), arm_means.get("BARE", {}), seed=SEED + 502),
                "CAUSAL_PROXY_6_minus_FULL_16": scenario_boot_mean_diff(arm_means.get("CAUSAL_PROXY_6", {}), arm_means.get("FULL_16", {}), seed=SEED + 503),
                "CAUSAL_PROXY_6_minus_BARE": scenario_boot_mean_diff(arm_means.get("CAUSAL_PROXY_6", {}), arm_means.get("BARE", {}), seed=SEED + 504),
                "EMBED_ROUTED_6_minus_BARE": scenario_boot_mean_diff(arm_means.get("EMBED_ROUTED_6", {}), arm_means.get("BARE", {}), seed=SEED + 505),
                "ONDEMAND_16_minus_FULL_16": scenario_boot_mean_diff(arm_means.get("ONDEMAND_16", {}), arm_means.get("FULL_16", {}), seed=SEED + 506),
            },
        }

    pre = check_preconditions(sub, skills_data, p1_cache, p2_cache, p3_cache, p3b_cache, p2_out["by_model"], train_scen_ids)
    tot_cost = sum(
        sum(r["cost_usd"] for r in c.values())
        for c in (p1_cache, p2_cache, p3_cache, p3b_cache)
    )
    return {
        "experiment": "SA-11",
        "total_episodes": len(p1_cache) + len(p2_cache) + len(p3_cache) + len(p3b_cache),
        "total_cost_usd": round(tot_cost, 4),
        "preconditions": pre,
        "preconditions_passed": sum(1 for p in pre if p["passed"]),
        "preconditions_total": len(pre),
        "phase1": p1_out,
        "phase2": p2_out,
        "phase3": p3_out,
        "phase3b": p3b_out,
    }


def main() -> None:
    sub = json.loads(R.SUBSTRATE_PATH.read_text())
    skills_data = json.loads(R.SKILLS_PATH.read_text())
    from appworld import load_task_ids, update_root
    update_root(str(R.APPWORLD_ROOT))
    train_scens = {t.split("_")[0] for t in load_task_ids("train")}

    res = analyse_all(
        sub=sub,
        skills_data=skills_data,
        p1_cache=R.load_cache(R.CACHE_P1),
        p2_cache=R.load_cache(R.CACHE_P2),
        p3_cache=R.load_cache(R.CACHE_P3),
        p3b_cache=R.load_cache(R.CACHE_P3B),
        train_scen_ids=train_scens,
    )
    OUT_RESULT.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Wrote {OUT_RESULT} | episodes={res['total_episodes']} | cost=${res['total_cost_usd']:.2f} | preconditions={res['preconditions_passed']}/{res['preconditions_total']}")
    for p in res["preconditions"]:
        print(f"  {p['id']}: {'PASS' if p['passed'] else 'FAIL'} | {p['observed']}")
    if res["phase3"].get("bet_SA11_C1"):
        print("SA-11-C1:", res["phase3"]["bet_SA11_C1"])


if __name__ == "__main__":
    main()
