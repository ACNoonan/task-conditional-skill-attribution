"""Five-Check Evaluation Audit Battery for Agent Skill Libraries (pure stdlib + numpy).

Audits five recurring evaluation confounds observed across 82,428 clean rollouts:
  1. Noise-floor calibration (E1 worst-case vs E2p per-task plug-in vs E4 Monte Carlo null)
  2. Shared-mask placebo audit (cross-model correlation on phantom +/-1 columns not in any prompt)
  3. Answer / label leakage screen (exact substring hits + cell-level attribution decomposition)
  4. Covariate balance & exact paired randomization inference (Mahalanobis/SMD balance + sign-flip test)
  5. Selective-inference winner's-curse interval (correlated Wilson winner CI)
     and on-demand skill-load collapse check.

Zero `assert` statements for runtime validation (safe under `python -O`).

Run replay on all committed rollouts ($0):
    uv run --with numpy python skill_audit/skill_audit.py --replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA_DIR = ROOT / "data"
PLAIN_PROMPT_DIR = ROOT / "plain_prompt"
if str(PLAIN_PROMPT_DIR) not in sys.path:
    sys.path.insert(0, str(PLAIN_PROMPT_DIR))


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def double_centre(C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=float)
    _require(C.ndim == 2, f"Expected 2D matrix, got shape {C.shape}")
    return C - C.mean(axis=1, keepdims=True) - C.mean(axis=0, keepdims=True) + C.mean()


def attribution_cells(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute C[j, i] = mean(Y_i | X_j=1) - mean(Y_i | X_j=0).

    Y: (M, K) binary outcomes (tasks x masks), X: (K, J) binary mask matrix (masks x skills).
    Returns C of shape (J, M).
    """
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    _require(Y.ndim == 2 and X.ndim == 2, f"Expected 2D Y and X, got {Y.shape}, {X.shape}")
    _require(Y.shape[1] == X.shape[0], f"Mask count mismatch: Y has {Y.shape[1]}, X has {X.shape[0]}")
    n_on = X.sum(axis=0)
    n_off = (1.0 - X).sum(axis=0)
    _require(bool(np.all(n_on > 0) and np.all(n_off > 0)), "Degenerate mask column with 0 on or 0 off runs")
    return (X.T @ Y.T) / n_on[:, None] - ((1.0 - X).T @ Y.T) / n_off[:, None]


# ----------------------------------------------------------------------------- Check 1: Noise floor
def check_noise_calibration(
    Y: np.ndarray,
    X: np.ndarray,
    n_mc: int = 400,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Compare E1 (worst-case 1/4), E2 (pooled p_bar), E2p (per-task plug-in), and E4 (MC null).

    Y: (M, K) outcomes, X: (K, J) binary mask design (or (M, K, J) per-task design).
    """
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    _require(Y.ndim == 2, f"Y must be (M, K), got {Y.shape}")
    M, K = Y.shape
    per_task_design = X.ndim == 3
    if per_task_design:
        _require(X.shape[0] == M and X.shape[1] == K, f"X shape {X.shape} incompatible with Y {Y.shape}")
        J = X.shape[2]
        n_on = X.sum(axis=1)
        n_off = K - n_on
        _require(bool(np.all(n_on > 0) and np.all(n_off > 0)), "Degenerate per-task mask column")
        pair = float(np.mean(1.0 / n_on + 1.0 / n_off))
        C = np.empty((J, M), dtype=float)
        for i in range(M):
            C[:, i] = attribution_cells(Y[i : i + 1], X[i])[:, 0]
    else:
        _require(X.ndim == 2 and X.shape[0] == K, f"X shape {X.shape} incompatible with Y {Y.shape}")
        J = X.shape[1]
        n_on = X.sum(axis=0)
        n_off = K - n_on
        _require(bool(np.all(n_on > 0) and np.all(n_off > 0)), "Degenerate mask column")
        pair = float(np.mean(1.0 / n_on + 1.0 / n_off))
        C = attribution_cells(Y, X)

    p_task = Y.mean(axis=1)
    p_bar = float(Y.mean())
    var_e1 = 0.25 * pair
    var_e2 = p_bar * (1.0 - p_bar) * pair
    var_e2p = float(np.mean(p_task * (1.0 - p_task))) * pair

    # Monte Carlo Bernoulli null E4 preserving each task's marginal rate p_task[i]
    rng = np.random.default_rng(seed)
    null_ms = np.empty(n_mc, dtype=float)
    denom = max((J - 1) * (M - 1), 1)
    if per_task_design:
        # Precompute weight tensors W[i, j, k] = X[i, k, j]/n_on[i,j] - (1-X[i,k,j])/n_off[i,j]
        W = X.transpose(0, 2, 1) / n_on[:, :, None] - (1.0 - X).transpose(0, 2, 1) / n_off[:, :, None]
        for b in range(n_mc):
            Y0 = (rng.random((M, K)) < p_task[:, None]).astype(float)
            C0 = np.einsum("ijk,ik->ji", W, Y0)
            null_ms[b] = float((double_centre(C0) ** 2).sum() / denom)
    else:
        W = X.T / n_on[:, None] - (1.0 - X).T / n_off[:, None]  # (J, K)
        for b in range(n_mc):
            Y0 = (rng.random((M, K)) < p_task[:, None]).astype(float)
            C0 = W @ Y0.T
            null_ms[b] = float((double_centre(C0) ** 2).sum() / denom)

    var_e4 = float(null_ms.mean())
    resid = double_centre(C)
    ms_res = float((resid ** 2).sum() / denom)
    ratio_e1_e4 = (var_e1 / var_e4) if var_e4 > 0 else float("nan")
    ratio_e2_e4 = (var_e2 / var_e4) if var_e4 > 0 else float("nan")
    ratio_e2p_e4 = (var_e2p / var_e4) if var_e4 > 0 else float("nan")
    sigma_gamma2_e2p = max(ms_res - var_e2p, 0.0)
    sigma_gamma2_e1 = max(ms_res - var_e1, 0.0)
    flags = []
    if var_e4 > 0 and ratio_e1_e4 > 1.25:
        flags.append("E1_NOISE_INFLATION")
    if var_e4 > 0 and ratio_e2_e4 > 1.25:
        flags.append("E2_POOLED_RATE_BIAS")
    if var_e2p > 0 and ms_res <= 1.05 * var_e2p:
        flags.append("HETEROGENEITY_AT_NOISE_FLOOR")
    return {
        "n_tasks": M,
        "n_masks": K,
        "n_skills": J,
        "p_bar": round(p_bar, 4),
        "var_e1": round(var_e1, 6),
        "var_e2": round(var_e2, 6),
        "var_e2p": round(var_e2p, 6),
        "var_e4_mc": round(var_e4, 6),
        "ratio_e1_to_e4": round(ratio_e1_e4, 4),
        "ratio_e2_to_e4": round(ratio_e2_e4, 4),
        "ratio_e2p_to_e4": round(ratio_e2p_e4, 4),
        "ms_res_observed": round(ms_res, 6),
        "sigma_gamma2_e1": round(sigma_gamma2_e1, 6),
        "sigma_gamma2_e2p": round(sigma_gamma2_e2p, 6),
        "flags": flags,
    }


# ----------------------------------------------------------------------------- Check 2: Shared masks
def _mean_pairwise_r(Cs: list[np.ndarray]) -> float:
    _require(len(Cs) >= 2, "Need at least 2 models for cross-model correlation")
    zs = []
    for C in Cs:
        v = double_centre(C).ravel()
        nrm = float(np.linalg.norm(v))
        if nrm == 0.0:
            return float("nan")
        zs.append(v / nrm)
    pairs = list(combinations(range(len(zs)), 2))
    return float(np.mean([float(zs[a] @ zs[b]) for a, b in pairs]))


def check_shared_mask_placebo(
    Y: np.ndarray,
    X: np.ndarray,
    n_placebo: int = 500,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Audit whether models/tasks share a mask matrix and whether phantom columns correlate across models.

    Y: (n_models, M, K) binary outcomes.
    X: (n_models, M, K, J) or (K, J) binary mask matrices.
    """
    Y = np.asarray(Y, dtype=float)
    _require(Y.ndim == 3, f"Y must be (n_models, M, K), got {Y.shape}")
    n_models, M, K = Y.shape
    _require(n_models >= 2, "Need at least 2 models")
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        _require(X.shape[0] == K, f"X shape {X.shape} incompatible with K={K}")
        J = X.shape[1]
        X4 = np.broadcast_to(X[None, None, :, :], (n_models, M, K, J)).copy()
    else:
        _require(X.ndim == 4 and X.shape[:3] == (n_models, M, K), f"X shape {X.shape} incompatible with Y {Y.shape}")
        J = X.shape[3]
        X4 = X

    shared_across_models = bool(np.all(X4 == X4[0:1, :, :, :]))
    shared_across_tasks = bool(np.all(X4 == X4[:, 0:1, :, :]))
    one_matrix_for_all = shared_across_models and shared_across_tasks

    real_Cs = []
    for m in range(n_models):
        Cm = np.empty((J, M), dtype=float)
        for i in range(M):
            Cm[:, i] = attribution_cells(Y[m, i : i + 1], X4[m, i])[:, 0]
        real_Cs.append(Cm)
    real_r = _mean_pairwise_r(real_Cs)

    rng = np.random.default_rng(seed)
    half = K // 2
    _require(K >= 4 and K % 2 == 0, f"Even K >= 4 required for balanced +/-1 placebo columns, got K={K}")
    base_col = np.array([1.0] * half + [-1.0] * (K - half), dtype=float)

    pl_shared = np.empty(n_placebo, dtype=float)
    pl_broken = np.empty(n_placebo, dtype=float)
    for b in range(n_placebo):
        P = np.stack([rng.permutation(base_col) for _ in range(J)], axis=1)  # (K, J)
        # Apply SAME placebo columns to each model's actual mask-indexed outcomes
        Cs_p = [(P.T @ Y[m].T) / half for m in range(n_models)]
        pl_shared[b] = _mean_pairwise_r(Cs_p)
        # Break mask sharing: independently permute K order per (model, task)
        Cs_b = []
        for m in range(n_models):
            Yp = np.stack([Y[m, i, rng.permutation(K)] for i in range(M)], axis=0)
            Cs_b.append((P.T @ Yp.T) / half)
        pl_broken[b] = _mean_pairwise_r(Cs_b)

    def _summ(v: np.ndarray) -> dict[str, float]:
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        return {"mean": round(float(np.nanmean(v)), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}

    ps = _summ(pl_shared)
    pb = _summ(pl_broken)
    share_ge_real = float(np.nanmean(pl_shared >= real_r))
    flags = []
    if shared_across_models:
        flags.append("SHARED_MASK_ACROSS_MODELS")
    if ps["ci95_lo"] > 0.02:
        flags.append("PLACEBO_CROSS_MODEL_CORRELATION_POSITIVE")
    if share_ge_real >= 0.05 and ps["ci95_lo"] > 0.02:
        flags.append("REAL_INDISTINGUISHABLE_FROM_SHARED_MASK_PLACEBO")
    return {
        "n_models": n_models,
        "n_tasks": M,
        "n_masks": K,
        "n_skills": J,
        "shared_across_models": shared_across_models,
        "shared_across_tasks": shared_across_tasks,
        "one_matrix_for_all": one_matrix_for_all,
        "real_mean_pairwise_r": round(real_r, 4),
        "placebo_shared_masks_r": ps,
        "placebo_broken_sharing_r": pb,
        "share_placebo_ge_real": round(share_ge_real, 4),
        "flags": flags,
    }


# ----------------------------------------------------------------------------- Check 3: Label leakage
def check_label_leakage(
    skill_texts: list[str],
    task_answers: list[str | None],
    C_by_model: dict[str, np.ndarray] | None = None,
    min_answer_len: int = 3,
    n_boot: int = 1000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Screen skills for verbatim gold answer / label strings and decompose attribution cells."""
    _require(len(skill_texts) > 0, "skill_texts cannot be empty")
    _require(len(task_answers) > 0, "task_answers cannot be empty")
    J, M = len(skill_texts), len(task_answers)
    skills_lo = [s.lower() for s in skill_texts]

    non_null_tasks = 0
    match = np.zeros((J, M), dtype=bool)
    hit_examples: list[dict[str, Any]] = []
    for i, ans in enumerate(task_answers):
        if ans is None:
            continue
        ans_s = str(ans).strip()
        if len(ans_s) < min_answer_len:
            continue
        non_null_tasks += 1
        ans_lo = ans_s.lower()
        for j, st in enumerate(skills_lo):
            if ans_lo in st:
                match[j, i] = True
                if len(hit_examples) < 10:
                    hit_examples.append({"skill_idx": j, "task_idx": i, "answer": ans_s})

    n_skills_naming = int(match.any(axis=1).sum())
    n_tasks_named = int(match.any(axis=0).sum())
    n_cells_match = int(match.sum())
    out: dict[str, Any] = {
        "n_skills": J,
        "n_tasks": M,
        "n_tasks_with_non_null_answer": non_null_tasks,
        "skills_naming_any_answer": n_skills_naming,
        "tasks_named_by_any_skill": n_tasks_named,
        "matching_cells": n_cells_match,
        "total_cells": J * M,
        "hit_examples": hit_examples,
        "flags": ["LABEL_LEAK_DETECTED"] if n_cells_match > 0 else [],
    }

    if C_by_model is not None and len(C_by_model) >= 2:
        slugs = list(C_by_model.keys())
        Cs = [np.asarray(C_by_model[s], dtype=float) for s in slugs]
        for C in Cs:
            _require(C.shape == (J, M), f"Expected C shape {(J, M)}, got {C.shape}")
        pairs = list(combinations(range(len(Cs)), 2))

        def _masked_double_centre(C_sub: np.ndarray, k: np.ndarray) -> np.ndarray:
            """Zero-bleed double-centring over kept entries only (alternating row/col demean)."""
            Z = C_sub.astype(float).copy()
            Z[~k] = 0.0
            for _ in range(10):
                rc = k.sum(axis=1, keepdims=True)
                rm = np.where(rc > 0, (Z * k).sum(axis=1, keepdims=True) / np.maximum(rc, 1), 0.0)
                Z = np.where(k, Z - rm, 0.0)
                cc = k.sum(axis=0, keepdims=True)
                cm = np.where(cc > 0, (Z * k).sum(axis=0, keepdims=True) / np.maximum(cc, 1), 0.0)
                Z = np.where(k, Z - cm, 0.0)
            return Z

        def _masked_r(idx: np.ndarray, keep: np.ndarray | None) -> float:
            if keep is None:
                Xs = [double_centre(C[:, idx]) for C in Cs]
                k = np.ones_like(Xs[0], dtype=bool)
            else:
                k = keep[:, idx]
                Xs = [_masked_double_centre(C[:, idx], k) for C in Cs]
            if int(k.sum()) < 3:
                return float("nan")
            rs = []
            for a, b in pairs:
                va, vb = Xs[a][k], Xs[b][k]
                if np.std(va) == 0.0 or np.std(vb) == 0.0:
                    return float("nan")
                rs.append(float(np.corrcoef(va, vb)[0, 1]))
            return float(np.mean(rs))

        def _boot_r(task_idx: np.ndarray, keep: np.ndarray | None) -> dict[str, Any]:
            if len(task_idx) < 3:
                return {"est": None, "ci95_lo": None, "ci95_hi": None, "n_tasks": int(len(task_idx))}
            rng = np.random.default_rng(seed)
            est = _masked_r(task_idx, keep)
            vals = np.array([_masked_r(task_idx[rng.integers(0, len(task_idx), len(task_idx))], keep) for _ in range(n_boot)])
            lo, hi = np.nanpercentile(vals, [2.5, 97.5])
            return {"est": round(est, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "n_tasks": int(len(task_idx))}

        all_idx = np.arange(M)
        unleaked_idx = np.where(~match.any(axis=0))[0]
        leaked_idx = np.where(match.any(axis=0))[0]
        out["mean_r_all_cells"] = _boot_r(all_idx, None)
        out["mean_r_non_matching_cells"] = _boot_r(all_idx, ~match)
        out["mean_r_unleaked_tasks"] = _boot_r(unleaked_idx, None)
        out["mean_r_leaked_tasks"] = _boot_r(leaked_idx, None)
        if n_cells_match > 0 and n_cells_match < J * M:
            out["mean_cell_pp_match_vs_nonmatch"] = {
                s: [round(100.0 * float(C[match].mean()), 2), round(100.0 * float(C[~match].mean()), 2)]
                for s, C in zip(slugs, Cs)
            }
    return out


# ----------------------------------------------------------------------------- Check 4: Balance & Randomization
def check_covariate_balance(X_a: np.ndarray, X_b: np.ndarray, names: list[str] | None = None) -> dict[str, Any]:
    """Standardized mean differences (SMD) and Mahalanobis distance between two pools/arms."""
    X_a = np.asarray(X_a, dtype=float)
    X_b = np.asarray(X_b, dtype=float)
    _require(X_a.ndim == 2 and X_b.ndim == 2 and X_a.shape[1] == X_b.shape[1], "Mismatched covariate shapes")
    p = X_a.shape[1]
    names = names or [f"x{i}" for i in range(p)]
    _require(len(names) == p, "Length of names must match number of covariates")
    mu_a, mu_b = X_a.mean(axis=0), X_b.mean(axis=0)
    sd_pool = np.sqrt(0.5 * (X_a.var(axis=0, ddof=1) + X_b.var(axis=0, ddof=1)))
    smd = np.where(sd_pool > 1e-12, (mu_a - mu_b) / sd_pool, 0.0)
    # Regularized pooled covariance for Mahalanobis distance
    X_all = np.vstack([X_a, X_b])
    cov = np.cov(X_all, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov_reg = cov + 1e-6 * np.eye(p)
    diff = mu_a - mu_b
    d_mahal = float(np.sqrt(max(float(diff @ np.linalg.solve(cov_reg, diff)), 0.0)))
    max_abs_smd = float(np.max(np.abs(smd)))
    flags = ["POOL_COVARIATE_IMBALANCE"] if max_abs_smd > 0.25 else []
    return {
        "n_a": int(X_a.shape[0]),
        "n_b": int(X_b.shape[0]),
        "max_abs_smd": round(max_abs_smd, 4),
        "d_mahal": round(d_mahal, 4),
        "smd_by_feature": {n: round(float(v), 4) for n, v in zip(names, smd)},
        "flags": flags,
    }


def check_paired_randomization(
    diffs: np.ndarray,
    n_perm: int = 10_000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Exact (Monte Carlo) paired sign-flip Fisher randomization test + studentized p-value."""
    d = np.asarray(diffs, dtype=float)
    _require(d.ndim == 1 and len(d) >= 2, "diffs must be 1D with n >= 2")
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_two = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / (n_perm + 1))
    p_one_gt = float((1 + np.sum(perm_means >= obs - 1e-12)) / (n_perm + 1))
    # Paired bootstrap 95% CI
    idx = rng.integers(0, n, size=(n_perm, n))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n_units": n,
        "mean_pp": round(100.0 * obs, 2),
        "boot_ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "fisher_signflip_p_two_sided": round(p_two, 5),
        "fisher_signflip_p_one_sided_gt": round(p_one_gt, 5),
    }


# ----------------------------------------------------------------------------- Check 5: Selective CI + Load rate
def check_selective_winner(
    S: np.ndarray,
    k: int | None = None,
    alpha: float = 0.05,
    n_sim: int = 20_000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """ml-toolbox Tool 17 default: widened correlated Wilson CI + m-out-of-N winner bias check.

    S: (n_units, K) matrix of unit-level scores in [0, 1] (e.g., 0/1 task outcomes across K arms/skills).
    k: picked column index (defaults to argmax of column means).
    Pure stdlib + numpy (no scipy).
    """
    S = np.asarray(S, dtype=float)
    _require(S.ndim == 2 and S.shape[0] >= 4 and S.shape[1] >= 2, f"Expected (n>=4, K>=2), got {S.shape}")
    n, K = S.shape
    means = S.mean(axis=0)
    picked = int(np.argmax(means)) if k is None else int(k)
    _require(0 <= picked < K, f"Invalid picked index {picked} for K={K}")
    theta_k = float(means[picked])

    # Naive Wilson CI (ignores selection across K arms)
    nd = statistics.NormalDist()
    z_naive = nd.inv_cdf(1.0 - alpha / 2.0)
    z_bonf = nd.inv_cdf(1.0 - alpha / (2.0 * K))

    # Correlated max critical value (matching ml-toolbox si.wilson_winner_ci)
    Sigma = np.cov(S, rowvar=False, ddof=1) / n
    if Sigma.ndim == 0:
        Sigma = np.array([[float(Sigma)]])
    Sigma = Sigma + np.eye(K) / (12.0 * n * n)
    sd = np.sqrt(np.maximum(np.diag(Sigma), 1e-12))
    R = Sigma / np.outer(sd, sd)
    # Eigendecomposition clip for positive semi-definiteness
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    L = eigvecs * np.sqrt(eigvals)[None, :]
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n_sim, K)) @ L.T
    z_corr = float(np.quantile(np.max(np.abs(G), axis=1), 1.0 - alpha))

    def _wilson(p: float, z: float) -> list[float]:
        den = 1.0 + z * z / n
        mid = (p + z * z / (2.0 * n)) / den
        half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / den
        return [round(100.0 * max(0.0, mid - half), 2), round(100.0 * min(1.0, mid + half), 2)]

    # m-out-of-N bootstrap winner's curse bias estimate (arXiv:2611.22227, m = floor(N^0.9))
    m_sub = max(2, int(math.floor(n ** 0.9)))
    B = 2000
    idx = rng.integers(0, n, size=(B, m_sub))
    sub_means = S[idx].mean(axis=1)  # (B, K)
    win_b = np.argmax(sub_means, axis=1)
    bias_hat = math.sqrt(m_sub / n) * float(np.mean(sub_means[np.arange(B), win_b] - means[win_b]))

    ci_naive = _wilson(theta_k, z_naive)
    ci_corr = _wilson(theta_k, z_corr)
    ci_bonf = _wilson(theta_k, z_bonf)
    naive_w = max(ci_naive[1] - ci_naive[0], 1e-9)
    corr_w = ci_corr[1] - ci_corr[0]
    flags = []
    if bias_hat > 0.02:
        flags.append("WINNERS_CURSE_BIAS_GT_2PP")
    return {
        "n_units": n,
        "n_arms": K,
        "picked_index": picked,
        "picked_mean_pct": round(100.0 * theta_k, 2),
        "m_out_of_n_bias_pp": round(100.0 * bias_hat, 2),
        "debiased_mean_pct": round(100.0 * (theta_k - bias_hat), 2),
        "z_naive": round(z_naive, 4),
        "z_correlated": round(z_corr, 4),
        "z_bonferroni": round(z_bonf, 4),
        "ci95_naive_pct": ci_naive,
        "ci95_wilson_winner_pct": ci_corr,
        "ci95_wilson_bonf_pct": ci_bonf,
        "width_ratio_winner_to_naive": round(corr_w / naive_w, 3),
        "flags": flags,
    }


def check_load_rate(
    records: list[dict[str, Any]],
    group_keys: tuple[str, ...] = ("slug", "arm"),
    min_load_rate: float = 0.10,
) -> dict[str, Any]:
    """Check on-demand skill-invocation rates; flags cells below min_load_rate."""
    _require(len(records) > 0, "records cannot be empty")
    groups: dict[str, list[int]] = {}
    for r in records:
        gk = "|".join(str(r.get(k, "?")) for k in group_keys)
        if "n_skill_invocations" in r:
            n_loads = int(r["n_skill_invocations"])
        elif "loaded_skills" in r:
            n_loads = len(r["loaded_skills"] or [])
        else:
            raise ValueError("Record missing both 'n_skill_invocations' and 'loaded_skills'")
        groups.setdefault(gk, []).append(n_loads)

    by_group: dict[str, Any] = {}
    collapsed: list[str] = []
    for gk, vals in sorted(groups.items()):
        arr = np.asarray(vals, dtype=float)
        rate = float(np.mean(arr > 0))
        by_group[gk] = {
            "n_episodes": len(vals),
            "loaded_any_rate": round(rate, 4),
            "mean_loads": round(float(arr.mean()), 3),
            "zero_load_episodes": int(np.sum(arr == 0)),
        }
        if rate < min_load_rate:
            collapsed.append(gk)
    return {
        "by_group": by_group,
        "collapsed_groups": collapsed,
        "flags": ["ON_DEMAND_LOAD_COLLAPSE"] if collapsed else [],
    }


# ----------------------------------------------------------------------------- Full $0 Replay
def replay_all(lane_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Replay all 5 checks across committed rollouts in data/ at $0."""
    rel = "data/" if lane_dir.resolve() == DEFAULT_DATA_DIR.resolve() else lane_dir.name + "/"
    out: dict[str, Any] = {"lane_dir": rel}

    # --- 1. SA-10 (OSS-Fuzz, shared 48-mask design across 4 models x 80 tasks)
    sub10 = json.loads((lane_dir / "sa10_substrate.json").read_text())
    slugs10 = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    tasks10 = sub10["tasks"]
    tid_idx = {t["id"]: i for i, t in enumerate(tasks10)}
    M10, K10 = len(tasks10), len(sub10["arm2_masks"])
    cols10 = sub10["arm2_skills_by_model"][slugs10[0]]
    J10 = len(cols10)
    X10 = np.zeros((K10, J10), dtype=float)
    for k, on_list in enumerate(sub10["arm2_masks"]):
        for j in on_list:
            X10[k, j] = 1.0
    Y10 = np.zeros((len(slugs10), M10, K10), dtype=float)
    for mi, s in enumerate(slugs10):
        for line in (lane_dir / f"rollouts_sa10_{s}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r["key"].startswith("arm2|"):
                continue
            _, ks, tid = r["key"].split("|", 2)
            Y10[mi, tid_idx[tid], int(ks)] = float(r["y"])

    out["sa10_noise_by_model"] = {
        s: check_noise_calibration(Y10[mi], X10, n_mc=300, seed=100 + mi)
        for mi, s in enumerate(slugs10)
    }
    out["sa10_shared_mask_placebo"] = check_shared_mask_placebo(Y10, X10, n_placebo=500, seed=201)

    # --- 2. SA-11 (AppWorld Phase 1 load collapse, Phase 2 noise & shared-mask placebo, Phase 3 winner CI)
    sub11 = json.loads((lane_dir / "sa11_substrate.json").read_text())
    ids11 = sub11["arm2_skill_ids"]
    real11_idx = [j for j, sid in enumerate(ids11) if not sid.startswith("null-")]
    p2_rows = [json.loads(l) for l in (lane_dir / "rollouts_sa11_p2.jsonl").read_text().splitlines() if l.strip()]
    p2_rows = [r for r in p2_rows if r.get("ok") and r["arm"] == "ARM2_MASK" and r["sub_id"].startswith("m")]
    slugs11 = sorted({r["slug"] for r in p2_rows})
    scen11 = sorted({r["scenario_id"] for r in p2_rows})
    K11 = 24
    X11 = np.zeros((len(slugs11), len(scen11), K11, len(real11_idx)), dtype=float)
    Y11 = np.zeros((len(slugs11), len(scen11), K11), dtype=float)
    for r in p2_rows:
        mi, si, k = slugs11.index(r["slug"]), scen11.index(r["scenario_id"]), int(r["sub_id"][1:])
        if k >= K11:
            continue
        Y11[mi, si, k] = float(r["tgc"])
        sids = set(r["skill_ids"])
        X11[mi, si, k] = [1.0 if ids11[j] in sids else 0.0 for j in real11_idx]
    out["sa11_p2_noise_by_model"] = {
        s: check_noise_calibration(Y11[mi], X11[mi, 0], n_mc=300, seed=300 + mi)
        for mi, s in enumerate(slugs11)
    }
    out["sa11_p2_shared_mask_placebo"] = check_shared_mask_placebo(Y11, X11, n_placebo=500, seed=350)

    p1_rows = [json.loads(l) for l in (lane_dir / "rollouts_sa11_p1.jsonl").read_text().splitlines() if l.strip()]
    p1_od = [r for r in p1_rows if r.get("ok") and r["mode"] == "ON_DEMAND"]
    out["sa11_p1_ondemand_load"] = check_load_rate(p1_od, group_keys=("slug", "arm"))

    # --- 3. SA-13 (OSS-Fuzz, independent per-(model, task) 48-run orthogonal design + label-leak check)
    import design_sa13 as DS13
    import analyse_sa12 as A12

    cand13 = A12.candidates(cols10, True)
    Y13 = np.zeros((len(slugs10), M10, 48), dtype=float)
    X13 = np.zeros((len(slugs10), M10, 48, len(cand13)), dtype=float)
    for mi, s in enumerate(slugs10):
        skills_m = sub10["arm2_skills_by_model"][s]
        recs = [json.loads(l) for l in (lane_dir / f"rollouts_sa13_{s}.jsonl").read_text().splitlines() if l.strip()]
        table = {r["key"]: r for r in recs if r["key"].startswith("armA|")}
        for i, task in enumerate(tasks10):
            ds = DS13.design_for(s, task["id"])
            X13[mi, i] = ds[:, cand13]
            for k in range(48):
                ids = [skills_m[j]["id"] for j in np.flatnonzero(ds[k, :32])]
                tag = hashlib.sha256(",".join(ids).encode()).hexdigest()[:10]
                key = f"armA|{k}|{task['id']}|{tag}"
                Y13[mi, i, k] = float(table[key]["y"])
    out["sa13_independent_mask_placebo"] = check_shared_mask_placebo(Y13, X13, n_placebo=300, seed=401)
    C13_by_model = {}
    for mi, s in enumerate(slugs10):
        Cm = np.empty((len(cand13), M10), dtype=float)
        for i in range(M10):
            Cm[:, i] = attribution_cells(Y13[mi, i : i + 1], X13[mi, i])[:, 0]
        C13_by_model[s] = Cm
    out["sa13_label_leakage"] = check_label_leakage(
        [cols10[j]["text"] for j in cand13],
        [t["label"] for t in tasks10],
        C_by_model=C13_by_model,
        n_boot=1000,
        seed=402,
    )

    # --- 4. SA-15 (AppWorld 60 scenarios: paired randomization + selective winner CI across 6 arms)
    sub15 = json.loads((lane_dir / "sa15_substrate.json").read_text())
    p15_rows = [json.loads(l) for l in (lane_dir / "rollouts_sa15.jsonl").read_text().splitlines() if l.strip()]
    scen15 = [t["scenario_id"] for t in sub15["scored_pool"]]
    arms15 = ["BARE", "BASEPLUS", "LCTRL", "FULL", "APP_MATCH", "APP_MISMATCH"]
    slugs15 = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
    si15 = {s: i for i, s in enumerate(scen15)}
    ai15 = {a: i for i, a in enumerate(arms15)}
    mi15 = {m: i for i, m in enumerate(slugs15)}
    tot15 = np.zeros((len(slugs15), len(scen15), len(arms15)))
    cnt15 = np.zeros_like(tot15)
    for r in p15_rows:
        if r.get("ok") and r["scenario_id"] in si15 and r["arm"] in ai15 and r["slug"] in mi15:
            tot15[mi15[r["slug"]], si15[r["scenario_id"]], ai15[r["arm"]]] += float(r["tgc"])
            cnt15[mi15[r["slug"]], si15[r["scenario_id"]], ai15[r["arm"]]] += 1.0
    mean15 = tot15 / cnt15
    pooled15 = mean15.mean(axis=0)  # (60, 6)
    out["sa15_paired_randomization"] = {
        "FULL_minus_BASEPLUS": check_paired_randomization(pooled15[:, ai15["FULL"]] - pooled15[:, ai15["BASEPLUS"]], seed=501),
        "FULL_minus_LCTRL": check_paired_randomization(pooled15[:, ai15["FULL"]] - pooled15[:, ai15["LCTRL"]], seed=502),
        "APP_MATCH_minus_APP_MISMATCH": check_paired_randomization(pooled15[:, ai15["APP_MATCH"]] - pooled15[:, ai15["APP_MISMATCH"]], seed=503),
    }
    out["sa15_selective_winner_ci"] = check_selective_winner(pooled15, seed=504)
    out["sa15_selective_winner_arm"] = arms15[out["sa15_selective_winner_ci"]["picked_index"]]

    # --- 5. SA-16 loadcheck (SkillsBench swapped vs swapbody)
    lc_path = lane_dir / "rollouts_sa16_loadcheck.jsonl"
    if lc_path.exists():
        lc_rows = [json.loads(l) for l in lc_path.read_text().splitlines() if l.strip()]
        out["sa16_loadcheck"] = check_load_rate(lc_rows, group_keys=("model", "arm"))

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Five-check evaluation audit battery for agent skill libraries.")
    ap.add_argument("--replay", action="store_true", help="Replay all 5 checks across committed rollouts and write result_skill_audit.json")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=HERE / "result_skill_audit.json")
    args = ap.parse_args()
    if args.replay:
        res = replay_all(args.data_dir)
        args.out.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
