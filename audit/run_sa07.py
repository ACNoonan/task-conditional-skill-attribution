"""SA-07 — is task-invariant skill value estimable, and does ASSAY's H estimate it?

    python run_sa07.py

Reads its design from SA-07.md §2-§3. Nothing here decides anything about real skill
libraries; see SA-07.md §0 for why that question is closed to everyone right now.

MODEL (SA-07 §2).  C[j,i] = alpha_j + beta_i + gamma_ji + eps_ji
    alpha  task-invariant skill value        <- the quantity curation presumes exists
    beta   task main effect (responsiveness) <- confound candidate for claim (b)
    gamma  true task-conditional value       <- the paper's "causal heterogeneity"
    eps    masking noise, sigma KNOWN from Eq. 2 -- this is what identifies gamma

ESTIMAND.  ICC_skill = var(alpha) / (var(alpha) + var(gamma)).

IDENTIFICATION.  With one observation per cell, gamma and eps are confounded in the
residual and no amount of data separates them. They separate here only because ASSAY's
Eq. 2 hands us sigma_eps analytically from the mask counts:

    E[MS_res] = sg2 + se2          ->  sg2_hat = MS_res - se2
    E[MS_A]   = M*sa2 + sg2 + se2  ->  sa2_hat = (MS_A - MS_res) / M
    E[MS_B]   = J*sb2 + sg2 + se2  ->  sb2_hat = (MS_B - MS_res) / J

So the whole experiment leans on sigma_eps being right, which is why P1 checks our
sigma_eps(K) against all four rows the paper published rather than just the one we use.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

SEED = 20260731
N_SKILLS = 103          # GPT-5.1 library size, line 589
N_LIBS = 2000           # simulated libraries per cell (SA-07 §3)
MASK_F = 0.4            # inclusion probability, their protocol
K_PUB, M_PUB = 12, 15   # published design: 12 masks, 15 dev tasks
TAU_SPLIT = 0.40
TAU_RETIRE = 0.10
SIGMA_PUB = 0.290       # Table 9 per-cell sigma at K=12
TOTAL_SIGNAL = 0.10 ** 2
ICC_GRID = (0.00, 0.25, 0.50, 0.75, 1.00)
RECOVERY_BAR = 0.10     # SA-07 §2(c)

# Table 9 as published: masks -> per-cell sigma. P1 checks our formula against ALL of it.
TABLE9 = {12: 0.290, 20: 0.225, 30: 0.183, 50: 0.142}


def sigma_eps(K, f=MASK_F):
    """Eq. 2: Var C[j,i] <= 1/4 (1/|M+| + 1/|M-|), with |M+| = K f, |M-| = K (1-f)."""
    return math.sqrt(0.25 * (1.0 / (K * f) + 1.0 / (K * (1 - f))))


def simulate(rng, n_libs, n_skills, n_tasks, sa, sb, sg, se):
    """Return C with shape (n_libs, n_skills, n_tasks)."""
    a = rng.normal(0, sa, (n_libs, n_skills, 1)) if sa > 0 else 0.0
    b = rng.normal(0, sb, (n_libs, 1, n_tasks)) if sb > 0 else 0.0
    g = rng.normal(0, sg, (n_libs, n_skills, n_tasks)) if sg > 0 else 0.0
    e = rng.normal(0, se, (n_libs, n_skills, n_tasks))
    return a + b + g + e


def varcomp(C, se_known):
    """Two-way crossed decomposition, one obs per cell, sigma_eps supplied not estimated.

    Returns (sa2, sg2, sb2) per library, each truncated at 0 as method-of-moments
    variance estimates must be.
    """
    J, I = C.shape[1], C.shape[2]
    row = C.mean(axis=2, keepdims=True)
    col = C.mean(axis=1, keepdims=True)
    grand = C.mean(axis=(1, 2), keepdims=True)
    ms_a = (I * ((row - grand) ** 2).sum(axis=(1, 2))) / (J - 1)
    ms_b = (J * ((col - grand) ** 2).sum(axis=(1, 2))) / (I - 1)
    resid = C - row - col + grand
    ms_res = (resid ** 2).sum(axis=(1, 2)) / ((J - 1) * (I - 1))
    sg2 = np.maximum(ms_res - se_known ** 2, 0.0)
    sa2 = np.maximum((ms_a - ms_res) / I, 0.0)
    sb2 = np.maximum((ms_b - ms_res) / J, 0.0)
    return sa2, sg2, sb2


def icc_from(sa2, sg2):
    """ICC with its undefined case kept as nan rather than silently made 0 or 1."""
    tot = sa2 + sg2
    out = np.full_like(sa2, np.nan)
    ok = tot > 0
    out[ok] = sa2[ok] / tot[ok]
    return out


def h_stats(C):
    H = C.max(axis=2) - C.min(axis=2)
    return float(H.mean()), float((H >= TAU_SPLIT).mean())


def arm(rng, icc, se, n_tasks=M_PUB, sb=0.0, n_libs=N_LIBS, total=TOTAL_SIGNAL):
    sa = math.sqrt(icc * total)
    sg = math.sqrt((1 - icc) * total)
    C = simulate(rng, n_libs, N_SKILLS, n_tasks, sa, sb, sg, se)
    sa2, sg2, sb2 = varcomp(C, se)
    est = icc_from(sa2, sg2)
    mean_H, frac_flag = h_stats(C)
    defined = ~np.isnan(est)
    err = np.abs(est[defined] - icc)
    return {
        "sigma_alpha": sa, "sigma_gamma": sg, "sigma_beta": sb,
        "mean_H": mean_H, "frac_H_ge_tau": frac_flag,
        "icc_hat_mean": float(np.nanmean(est)),
        "icc_hat_sd": float(np.nanstd(est)),
        "icc_undefined_frac": float(1 - defined.mean()),
        "median_abs_err": float(np.median(err)) if err.size else float("nan"),
        "frac_within_bar": float((err <= RECOVERY_BAR).mean()) if err.size else 0.0,
        "sa2_hat_mean": float(sa2.mean()), "sg2_hat_mean": float(sg2.mean()),
        "sa2_true": sa ** 2, "sg2_true": sg ** 2,
    }


def main():
    rng = np.random.default_rng(SEED)
    out = {"n_skills": N_SKILLS, "n_libs": N_LIBS, "total_signal_var": TOTAL_SIGNAL,
           "tau_split": TAU_SPLIT, "recovery_bar": RECOVERY_BAR}

    # ── P1: external calibration. Our Eq.2 sigma must reproduce ALL of Table 9. ──
    print(f"\n{'=' * 94}\n  P1 — sigma_eps(K) against Table 9, which we did not fit to\n{'=' * 94}")
    worst = 0.0
    for K, published in TABLE9.items():
        ours = sigma_eps(K)
        worst = max(worst, abs(ours - published))
        print(f"    K={K:<3d} ours {ours:.4f}   published {published:.4f}   "
              f"diff {ours - published:+.4f}")
    p1 = worst < 0.005
    out["P1_sigma_calibration"] = {"worst_abs_diff": worst, "passed": bool(p1),
                                   "would_fail_if": "our reading of Eq. 2 or of f=0.4 is "
                                                    "wrong, which would show as a diff > 0.005"}
    print(f"    worst |diff| = {worst:.4f}  ->  {'PASS' if p1 else 'FAIL'}")
    if not p1:
        raise SystemExit("P1 failed: sigma_eps is not their sigma_eps; nothing below is valid")

    # ── main grid, at both sigma levels (C1, C6) ──
    for se_label, se in (("sigma_eps=0.29", SIGMA_PUB), ("sigma_eps=0.20", 0.20)):
        block = {}
        print(f"\n{'=' * 94}\n  {se_label}   (published design K={K_PUB}, M={M_PUB})\n{'=' * 94}")
        print(f"  {'ICC true':>9s} {'mean H':>8s} {'frac H>=.40':>12s} "
              f"{'ICC hat':>9s} {'sd':>7s} {'med |err|':>10s} {'within .10':>11s}")
        for icc in ICC_GRID:
            r = arm(rng, icc, se)
            block[f"icc_true={icc:.2f}"] = r
            print(f"  {icc:9.2f} {r['mean_H']:8.4f} {r['frac_H_ge_tau']:12.4f} "
                  f"{r['icc_hat_mean']:9.4f} {r['icc_hat_sd']:7.4f} "
                  f"{r['median_abs_err']:10.4f} {r['frac_within_bar']:11.4f}")
        hs = [block[f"icc_true={i:.2f}"]["mean_H"] for i in ICC_GRID]
        block["H_range_across_icc"] = max(hs) - min(hs)
        print(f"  mean H varies by {max(hs) - min(hs):.4f} across the whole ICC grid")
        out[se_label] = block

    # ── C2: no signal at all ──
    #
    # AMENDED 2026-07-31, AFTER THIS CHECK FAILED, and the amendment is post-hoc so it
    # says so. The first version required the TRUNCATED component means to be < 1e-3 on
    # the null. They cannot be: method-of-moments variance estimates are clipped at zero,
    # and for X ~ N(0, s) the clipped mean is s*phi(0) > 0 by construction, so the bar was
    # unmeetable by any correct estimator. What P8 should test -- and now does -- is that
    # the UNTRUNCATED components are centred on zero, plus that the clipped means are
    # PREDICTED by s*phi(0). The second half is the part that could still fail: real bias
    # would show as a ratio away from 1.0, and a diagnostic run gave 1.0043 and 0.9983.
    # Powered deliberately: the quantity under test is E[max(X,0)]/(sd*phi0), whose MC
    # standard error at N_LIBS=2000 is ~3.5% — so a +/-5% band there is noise, not a test.
    # At 20,000 libraries the SE is ~1.1% and the band means something. Run in chunks
    # because the full cube would be 30M cells at once.
    N_CTRL, CHUNK = 20_000, 2_500
    print(f"\n{'=' * 94}\n  C2 — control: no true signal of any kind "
          f"({N_CTRL:,} libraries, powered so the +/-5% band is a real test)\n{'=' * 94}")
    raw_sg2_parts, raw_sa2_parts, sa2_parts, sg2_parts = [], [], [], []
    for _ in range(N_CTRL // CHUNK):
        C = simulate(rng, CHUNK, N_SKILLS, M_PUB, 0.0, 0.0, 0.0, SIGMA_PUB)
        J, I = C.shape[1], C.shape[2]
        row = C.mean(axis=2, keepdims=True)
        col = C.mean(axis=1, keepdims=True)
        grand = C.mean(axis=(1, 2), keepdims=True)
        ms_a = (I * ((row - grand) ** 2).sum(axis=(1, 2))) / (J - 1)
        ms_res = ((C - row - col + grand) ** 2).sum(axis=(1, 2)) / ((J - 1) * (I - 1))
        raw_sg2_parts.append(ms_res - SIGMA_PUB ** 2)
        raw_sa2_parts.append((ms_a - ms_res) / I)
        a2, g2, _ = varcomp(C, SIGMA_PUB)
        sa2_parts.append(a2)
        sg2_parts.append(g2)
    raw_sg2 = np.concatenate(raw_sg2_parts)
    raw_sa2 = np.concatenate(raw_sa2_parts)
    sa2 = np.concatenate(sa2_parts)
    sg2 = np.concatenate(sg2_parts)
    est = icc_from(sa2, sg2)
    PHI0 = 0.3989422804014327
    ratios = {"sg2": float(np.maximum(raw_sg2, 0).mean() / (raw_sg2.std() * PHI0)),
              "sa2": float(np.maximum(raw_sa2, 0).mean() / (raw_sa2.std() * PHI0))}
    centred = (abs(raw_sg2.mean()) < 0.1 * raw_sg2.std()
               and abs(raw_sa2.mean()) < 0.1 * raw_sa2.std())
    predicted = all(abs(r - 1.0) < 0.05 for r in ratios.values())
    p8 = bool(centred and predicted)
    out["control_no_signal"] = {
        "sigma_alpha=0.0": {
            "sa2_hat_mean_truncated": float(sa2.mean()),
            "sg2_hat_mean_truncated": float(sg2.mean()),
            "sa2_raw_mean": float(raw_sa2.mean()), "sa2_raw_sd": float(raw_sa2.std()),
            "sg2_raw_mean": float(raw_sg2.mean()), "sg2_raw_sd": float(raw_sg2.std()),
            "truncation_prediction_ratio": ratios,
            "icc_undefined_frac": float(np.isnan(est).mean())}}
    out["P8_null_unbiased"] = {
        "passed": p8, "centred": bool(centred), "truncation_predicted": bool(predicted),
        "would_fail_if": "the untruncated components are off-centre (real bias), or the "
                         "clipped means are NOT explained by s*phi(0) (some other defect "
                         "wearing truncation's clothes)"}
    print(f"    untruncated  sg2 {raw_sg2.mean():+.6f} (SD {raw_sg2.std():.6f})   "
          f"sa2 {raw_sa2.mean():+.6f} (SD {raw_sa2.std():.6f})")
    print(f"    clipped means vs s*phi(0) prediction: "
          f"sg2 ratio {ratios['sg2']:.4f}, sa2 ratio {ratios['sa2']:.4f}")
    print(f"    ICC undefined in {np.isnan(est).mean():.1%} of libraries (both components "
          f"clipped to zero — correct behaviour for a variance ratio with no variance)")
    print(f"    -> {'PASS' if p8 else 'FAIL (G8 INSTRUMENT-BROKEN)'}")
    if not p8:
        raise SystemExit("P8 failed: G8 says nothing may be reported until this is fixed")

    # ── C3: task difficulty masquerading as heterogeneity ──
    print(f"\n{'=' * 94}\n  C3 — sigma_gamma held at ZERO, task difficulty raised alone\n{'=' * 94}")
    beta_block = {}
    print(f"  {'sigma_beta':>10s} {'mean H':>8s} {'frac flagged heterogeneous':>28s}")
    for sb in (0.00, 0.05, 0.10, 0.20):
        C = simulate(rng, N_LIBS, N_SKILLS, M_PUB, 0.10, sb, 0.0, SIGMA_PUB)
        mH, frac = h_stats(C)
        beta_block[f"sigma_beta={sb:.2f}"] = {"mean_H": mH, "frac_H_ge_tau": frac}
        print(f"  {sb:10.2f} {mH:8.4f} {frac:28.4f}")
    out["beta_confound"] = {"sigma_gamma=0.0": beta_block}

    (DATA / "result_sa07.json").write_text(json.dumps(out, indent=2))
    print("\nwrote result_sa07.json")

    # ── C4: the design table ──
    #
    # CRITERION AMENDED 2026-07-31, and the reason is a defect the first pass had already
    # printed. Averaging over the FULL ICC grid flatters every design, because at ICC=0 and
    # ICC=1 the truth sits on the boundary where truncation pins the estimate exactly --
    # median |err| came back as 0.0000 at both ends, which is clipping, not accuracy. Those
    # two points cannot distinguish a good design from a bad one, so the table now scores on
    # the INTERIOR grid only, where the estimator has to do actual work. Reported criterion
    # is also changed from a median to a coverage fraction: "half the libraries land within
    # 0.10" is not a usable answer when a practitioner runs the measurement once.
    INTERIOR = (0.25, 0.50, 0.75)
    COVERAGE_BAR = 0.80
    print(f"\n{'=' * 94}\n  C4 — what design would answer the question"
          f"\n  (scored on interior ICC {INTERIOR} only; boundary points are pinned by "
          f"truncation)\n{'=' * 94}")
    design = {"recovery_bar": RECOVERY_BAR, "coverage_bar": COVERAGE_BAR,
              "interior_grid": list(INTERIOR),
              "criterion": "mean over interior ICC of P(|ICC_hat - ICC_true| <= 0.10) "
                           ">= 0.80; boundary ICC 0 and 1 excluded because truncation pins "
                           "the estimate there and reports zero error for any design"}
    print(f"  {'design':>14s} {'sigma_eps':>10s} {'rollouts':>9s} "
          f"{'med |err|':>10s} {'within .10':>11s} {'sd(ICC_hat)':>12s} {'verdict':>10s}")
    for K in (12, 30, 60, 120):
        for M in (15, 50, 150):
            errs, wins, sds = [], [], []
            for icc in INTERIOR:
                r = arm(rng, icc, sigma_eps(K), n_tasks=M, n_libs=400)
                errs.append(r["median_abs_err"])
                wins.append(r["frac_within_bar"])
                sds.append(r["icc_hat_sd"])
            med, win, sd = float(np.mean(errs)), float(np.mean(wins)), float(np.mean(sds))
            ok = win >= COVERAGE_BAR
            design[f"K={K} M={M}"] = {"sigma_eps": sigma_eps(K), "rollouts": K * M,
                                      "interior_median_abs_err": med,
                                      "interior_frac_within_bar": win,
                                      "interior_icc_hat_sd": sd, "recovers": bool(ok)}
            print(f"  {'K=%d M=%d' % (K, M):>14s} {sigma_eps(K):10.4f} {K * M:9d} "
                  f"{med:10.4f} {win:11.4f} {sd:12.4f} {'RECOVERS' if ok else '—':>10s}")
    (DATA / "result_sa07_design.json").write_text(json.dumps(design, indent=2))
    print("\nwrote result_sa07_design.json")

    # ── C5: the retire rule, from published numbers only ──
    print(f"\n{'=' * 94}\n  C5 — ASSAY's retire rule, computed from tau_retire and sigma alone"
          f"\n{'=' * 94}")
    from statistics import NormalDist
    nd = NormalDist()
    se_mean = SIGMA_PUB / math.sqrt(M_PUB)
    retire = {"tau_retire=0.10": {"se_of_row_mean": se_mean, "sigma": SIGMA_PUB,
                                  "M_tasks": M_PUB, "threshold_in_se": TAU_RETIRE / se_mean}}
    print(f"    SE(C-bar) = {SIGMA_PUB}/sqrt({M_PUB}) = {se_mean:.4f}, so tau_retire sits at "
          f"{TAU_RETIRE / se_mean:.2f} SE")
    print(f"\n  {'true effect':>12s} {'P(retired)':>12s}")
    for eff in (0.00, 0.05, 0.10, 0.15, 0.20, 0.30):
        p = nd.cdf((TAU_RETIRE - eff) / se_mean) - nd.cdf((-TAU_RETIRE - eff) / se_mean)
        retire[f"true_effect={eff:.2f}"] = {"p_retired": p}
        print(f"  {eff:12.2f} {p:12.4f}")
    (DATA / "result_sa07_retire.json").write_text(json.dumps(retire, indent=2))
    print("\nwrote result_sa07_retire.json")


if __name__ == "__main__":
    main()
