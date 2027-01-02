"""Offline Version 3 verification suite ($0, no API calls):
  - All 82,428 clean rollouts across SA-10, SA-11, SA-13, SA-15, SA-16, SA-17 (0 errors)
  - Direct raw-JSONL golden verification of SA-10, SA-11, SA-13 label-vote, SA-15, and SA-17 (Pool A + Pool B)
  - All five skill_audit.py checks with positive detections and clean negative controls (incl. 10 tied arms)
  - Explicit `python -O` subprocess verification of `skill_audit.py --replay`
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "skill_audit"))
sys.path.insert(0, str(ROOT / "plain_prompt"))

import analyse_sa12 as A12
import analyse_sa15 as A15
import analyse_sa17 as A17
import design_sa13 as DS13
import skill_audit as SA


def test_total_clean_rollout_count_is_82428_with_zero_errors():
    files = {
        "sa10_main": [DATA / f"rollouts_sa10_{m}.jsonl" for m in ("gemma4", "gpt6luna", "haiku55", "qwen4")],
        "sa10_screen": [DATA / f"rollouts_sa10_screen_{m}.jsonl" for m in ("gemma4", "gpt6luna", "haiku55", "qwen4")],
        "sa11": [DATA / f"rollouts_sa11_{p}.jsonl" for p in ("p1", "p2", "p3", "p3b")],
        "sa13": [DATA / f"rollouts_sa13_{m}.jsonl" for m in ("gemma4", "gpt6luna", "haiku55", "qwen4")],
        "sa15_main": [DATA / "rollouts_sa15.jsonl"],
        "sa15_pilot": [DATA / "rollouts_sa15_pilot.jsonl"],
        "sa16_loadcheck": [DATA / "rollouts_sa16_loadcheck.jsonl"],
        "sa17_main": [DATA / "rollouts_sa17.jsonl"],
        "sa17_optb": [DATA / "rollouts_sa17_exploratory_sa15.jsonl"],
        "sa17_pilot": [DATA / "rollouts_sa17_pilot.jsonl"],
    }
    total = 0
    for flist in files.values():
        for fp in flist:
            assert fp.exists(), f"Missing rollout file: {fp.name}"
            for ln in fp.read_text().splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                assert rec.get("error") is None and not rec.get("FAILED"), f"Error record in {fp.name}"
                total += 1
    assert total == 82428


def test_raw_jsonl_golden_numbers_sa10_sa11_sa15():
    """Verify SA-10, SA-11, and SA-15 headline rates directly from raw JSONL rows (not stored JSON)."""
    # SA-10 haiku55 arm1 s=0 vs s=26 raw check
    h10 = [json.loads(l) for l in (DATA / "rollouts_sa10_haiku55.jsonl").read_text().splitlines() if l.strip()]
    s0 = [float(r["y"]) for r in h10 if r["key"].startswith("arm1|") and r["key"].split("|")[2] == "0"]
    s26 = [float(r["y"]) for r in h10 if r["key"].startswith("arm1|") and r["key"].split("|")[2] == "26"]
    assert len(s0) == 800 and len(s26) == 800
    assert np.mean(s26) - np.mean(s0) > 0.25

    # SA-11 P1 gemma4 on-demand load collapse directly from raw JSONL
    p1 = [json.loads(l) for l in (DATA / "rollouts_sa11_p1.jsonl").read_text().splitlines() if l.strip()]
    g_od = [r for r in p1 if r["slug"] == "gemma4" and r["mode"] == "ON_DEMAND"]
    assert len(g_od) == 90
    assert sum(1 for r in g_od if len(r.get("loaded_skills") or []) > 0) == 1

    # SA-15 scored directly from raw JSONL
    sub15 = json.loads((DATA / "sa15_substrate.json").read_text())
    rows15 = [json.loads(l) for l in (DATA / "rollouts_sa15.jsonl").read_text().splitlines() if l.strip()]
    res15 = A15.score(rows15, [t["scenario_id"] for t in sub15["scored_pool"]])
    assert res15["verdict"] == "LIBRARY-ADDS"
    assert res15["contrasts_pp"]["B2_full_minus_baseplus"]["pooled"][0] == 15.62
    assert res15["contrasts_pp"]["B3_match_minus_mismatch"]["pooled"][0] == -0.21


def test_sa13_input_blind_label_vote_tiebreak():
    """Verify the input-blind label-vote baseline on SA-13's exact orthogonal designs
    using the 15 induced skills' modal labels under both first-label tie-break
    (r = 0.578, placebo 0.000) and even tie-split (r = 0.783, placebo 0.034)."""
    sub = json.loads((DATA / "sa10_substrate.json").read_text())
    tasks = sub["tasks"]
    labels = sub["labels"]
    cols = sub["arm2_skills_by_model"]["haiku55"]
    cand = A12.candidates(cols, True)
    induced = [j for j in cand if cols[j]["stratum"] == "induced"]
    codes = [labels.index(cols[j]["source"]["modal_label"]) for j in induced]
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]

    for mode, expected_r, expected_p in (("first", 0.578, 0.000), ("even", 0.783, 0.034)):
        C_by = {}
        P_by = {}
        for s in slugs:
            Cm = np.zeros((len(cand), len(tasks)))
            Pm = np.zeros((15, len(tasks)))
            for i, t in enumerate(tasks):
                D = DS13.design_for(s, t["id"])
                truth_idx = labels.index(t["label"])
                y = np.zeros(48)
                for k in range(48):
                    counts = [0] * len(labels)
                    for pos, j in enumerate(induced):
                        if D[k, j]:
                            counts[codes[pos]] += 1
                    mx = max(counts)
                    if mode == "first":
                        pred = counts.index(mx)
                        y[k] = 1.0 if pred == truth_idx else 0.0
                    else:
                        winners = [idx for idx, c in enumerate(counts) if c == mx]
                        y[k] = (1.0 / len(winners)) if truth_idx in winners else 0.0
                eff = (2.0 * D - 1.0).T @ y / 24.0
                Cm[:, i] = eff[cand]
                Pm[:, i] = eff[32:]
            C_by[s] = SA.double_centre(Cm)
            P_by[s] = SA.double_centre(Pm)
        rs = [float(np.corrcoef(C_by[a].ravel(), C_by[b].ravel())[0, 1]) for idx, a in enumerate(slugs) for b in slugs[idx + 1 :]]
        ps = [float(np.corrcoef(P_by[a].ravel(), P_by[b].ravel())[0, 1]) for idx, a in enumerate(slugs) for b in slugs[idx + 1 :]]
        assert abs(np.mean(rs) - expected_r) < 0.002, f"mode={mode} got r={np.mean(rs):.4f}"
        assert abs(np.mean(ps) - expected_p) < 0.002, f"mode={mode} got p={np.mean(ps):.4f}"
    # Also verify the post-audit non-matching-cell drop (full-matrix DC: r = 0.133) directly from SA-13 raw rows
    C_real = {}
    match_mask = np.zeros((len(cand), len(tasks)), dtype=bool)
    for ci, j in enumerate(cand):
        txt = cols[j]["text"].lower()
        for i, t in enumerate(tasks):
            if t["label"].lower() in txt:
                match_mask[ci, i] = True
    assert int(match_mask.sum()) == 63
    for s in slugs:
        skills_m = sub["arm2_skills_by_model"][s]
        recs = {r["key"]: r for l in (DATA / f"rollouts_sa13_{s}.jsonl").read_text().splitlines() if l.strip() for r in [json.loads(l)] if r["key"].startswith("armA|")}
        Cm = np.zeros((len(cand), len(tasks)))
        for i, t in enumerate(tasks):
            D = DS13.design_for(s, t["id"])
            y = np.array([float(recs[f"armA|{k}|{t['id']}|{DS13.mask_tag([skills_m[j]['id'] for j in np.flatnonzero(D[k, :32])])}"]["y"]) for k in range(48)])
            Cm[:, i] = ((2.0 * D - 1.0).T @ y / 24.0)[cand]
        C_real[s] = SA.double_centre(Cm)
    nonmatch = ~match_mask
    r_nonmatch = [float(np.corrcoef(C_real[a][nonmatch], C_real[b][nonmatch])[0, 1]) for idx, a in enumerate(slugs) for b in slugs[idx + 1 :]]
    assert abs(np.mean(r_nonmatch) - 0.133) < 0.003, f"expected ~0.133, got {np.mean(r_nonmatch):.4f}"


def test_sa17_confirmatory_and_optb_reproduce_from_raw_jsonl():
    sub = json.loads((DATA / "sa17_substrate.json").read_text())
    rows_main = [json.loads(l) for l in (DATA / "rollouts_sa17.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows_main) == 2832
    res = A17.score(rows_main, [t["scenario_id"] for t in sub["scored_pool"]])
    assert res["verdict"] == "PROMPT-TEXT"
    assert all(res["preconditions"].values())
    assert res["contrasts_pp"]["R_full_minus_baseplus"]["pooled"][0] == 16.31
    assert res["contrasts_pp"]["T1_gentext_minus_baseplus"]["pooled"][0] == 14.41
    assert res["contrasts_pp"]["T2_full_minus_gentext"]["pooled"][0] == 1.91
    assert res["T2_full_minus_gentext_upper_bound_pp"] <= 8.0

    rows_optb = [json.loads(l) for l in (DATA / "rollouts_sa17_exploratory_sa15.jsonl").read_text().splitlines() if l.strip()]
    rows_sa15 = [json.loads(l) for l in (DATA / "rollouts_sa15.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows_optb) == 2400
    res_b = A17.score_exploratory_sa15(rows_optb, rows_sa15, [t["scenario_id"] for t in sub["exploratory_sa15_pool"]])
    comb = res_b["combined_2rep_with_sa15_base_full"]
    assert comb["verdict"] == "PARTIAL-OR-UNBOUNDED"
    assert comb["contrasts_pp"]["T1_gentext_minus_baseplus"]["pooled"][0] == 11.46
    assert comb["contrasts_pp"]["T2_full_minus_gentext"]["pooled_no_qwen4"][0] == 0.56
    assert comb["contrasts_pp"]["S5_full_minus_genskill"]["pooled_no_qwen4"][0] == 0.0


def test_skill_audit_all_five_checks_and_negative_controls():
    rng = np.random.default_rng(7)
    K, J, M = 24, 10, 30
    col = np.array([1.0] * (K // 2) + [0.0] * (K // 2))
    X = np.stack([rng.permutation(col) for _ in range(J)], axis=1)
    p_task = np.array([0.95] * (M // 2) + [0.05] * (M // 2))
    Y = (rng.random((M, K)) < p_task[:, None]).astype(float)

    # Check 1: noise calibration (heterogeneous p_i flags E1 inflation; homogeneous p_i = 0.50 negative control does not)
    c1 = SA.check_noise_calibration(Y, X, n_mc=200, seed=71)
    assert "E1_NOISE_INFLATION" in c1["flags"]
    assert 0.90 <= c1["ratio_e2p_to_e4"] <= 1.15
    Y_homog = (rng.random((M, K)) < 0.50).astype(float)
    c1_clean = SA.check_noise_calibration(Y_homog, X, n_mc=200, seed=710)
    assert "E1_NOISE_INFLATION" not in c1_clean["flags"]

    # Check 2: shared-mask placebo detects correlated task-specific mask responses;
    # non-tautological negative control uses the SAME strong task-specific signal under independent per-(model, task) masks
    latent = np.array([np.where(X[:, i % J] > 0.5, 0.90, 0.10) for i in range(M)])
    Y_shared = (rng.random((3, M, K)) < latent[None, :, :]).astype(float)
    c2_bad = SA.check_shared_mask_placebo(Y_shared, X, n_placebo=120, seed=72)
    assert "SHARED_MASK_ACROSS_MODELS" in c2_bad["flags"]
    assert c2_bad["placebo_shared_masks_r"]["mean"] > 0.15
    X_indep = np.stack([np.stack([np.stack([rng.permutation(col) for _ in range(J)], axis=1) for _ in range(M)]) for _ in range(3)])
    p_indep = np.array([[np.where(X_indep[m, i, :, i % J] > 0.5, 0.90, 0.10) for i in range(M)] for m in range(3)])
    Y_indep = (rng.random((3, M, K)) < p_indep).astype(float)
    c2_ok = SA.check_shared_mask_placebo(Y_indep, X_indep, n_placebo=80, seed=73)
    assert abs(c2_ok["placebo_shared_masks_r"]["mean"]) < 0.06

    # Check 3: label leakage (clean vs leaked)
    assert SA.check_label_leakage(["Use pagination."], ["heap-overflow"])["flags"] == []
    assert "LABEL_LEAK_DETECTED" in SA.check_label_leakage(["Watch for heap-overflow."], ["heap-overflow"])["flags"]

    # Check 4: covariate balance and paired randomization inference
    bal_ok = SA.check_covariate_balance(np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5], [1.2, 1.8]]),
                                         np.array([[1.1, 1.9], [1.9, 1.1], [1.4, 1.6], [1.3, 1.7]]))
    assert bal_ok["flags"] == []
    bal_bad = SA.check_covariate_balance(np.zeros((20, 2)), np.ones((20, 2)) * 5.0 + rng.normal(0, 0.1, (20, 2)))
    assert "POOL_COVARIATE_IMBALANCE" in bal_bad["flags"]
    ri_null = SA.check_paired_randomization(np.array([0.1, -0.1] * 20), n_perm=500, seed=74)
    ri_sig = SA.check_paired_randomization(np.full(30, 0.25), n_perm=500, seed=75)
    assert ri_null["fisher_signflip_p_two_sided"] > 0.20 and ri_sig["fisher_signflip_p_two_sided"] < 0.01

    # Check 5a: ten tied arms at p = 0.50, n = 60 flags >2 pp winner's curse bias & widens CI;
    # negative control with one clearly dominant arm does not trigger the winner's curse flag
    S_tied = rng.binomial(1, 0.50, size=(60, 10)).astype(float)
    w = SA.check_selective_winner(S_tied, seed=76)
    assert "WINNERS_CURSE_BIAS_GT_2PP" in w["flags"]
    assert w["m_out_of_n_bias_pp"] > 2.0
    assert w["width_ratio_winner_to_naive"] > 1.20
    S_clear = np.column_stack([rng.binomial(1, 0.95, size=60), rng.binomial(1, 0.25, size=(60, 9))]).astype(float)
    w_clean = SA.check_selective_winner(S_clear, seed=760)
    assert "WINNERS_CURSE_BIAS_GT_2PP" not in w_clean["flags"]

    # Check 5b: load collapse on SA-16 raw file
    lc = [json.loads(l) for l in (DATA / "rollouts_sa16_loadcheck.jsonl").read_text().splitlines() if l.strip()]
    res_lc = SA.check_load_rate(lc, group_keys=("model", "arm"))
    assert "ON_DEMAND_LOAD_COLLAPSE" in res_lc["flags"]
    assert set(res_lc["collapsed_groups"]) == {"gemma4|SWAPPED", "haiku55|SWAPPED"}


def test_skill_audit_replay_runs_under_python_O():
    """Confirm skill_audit.py runs cleanly under `python -O` and reproduces committed JSON."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-O", str(ROOT / "skill_audit" / "skill_audit.py"), "--replay", "--out", str(out_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0
        got = json.loads(out_path.read_text())
        exp = json.loads((ROOT / "skill_audit" / "result_skill_audit.json").read_text())
        assert got == exp
    finally:
        out_path.unlink(missing_ok=True)
