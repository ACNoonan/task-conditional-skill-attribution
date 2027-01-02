"""Offline Version 3 verification suite: checks all 82,428 rollouts, skill_audit negative controls,
and SA-17 confirmatory + Option B golden numbers from raw JSONL files ($0, no API calls)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "skill_audit"))
sys.path.insert(0, str(ROOT / "plain_prompt"))

import analyse_sa17 as A17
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
    for grp, flist in files.items():
        for fp in flist:
            assert fp.exists(), f"Missing rollout file: {fp.name}"
            for ln in fp.read_text().splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                # SA-16 records include explicit `"error": null`; all other caches omit error on ok rows
                assert rec.get("error") is None and not rec.get("FAILED"), f"Error record in {fp.name}"
                total += 1
    assert total == 82428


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


def test_skill_audit_core_checks_and_negative_controls():
    rng = np.random.default_rng(7)
    K, J, M = 24, 10, 30
    col = np.array([1.0] * (K // 2) + [0.0] * (K // 2))
    X = np.stack([rng.permutation(col) for _ in range(J)], axis=1)
    p_task = np.array([0.95] * (M // 2) + [0.05] * (M // 2))
    Y = (rng.random((M, K)) < p_task[:, None]).astype(float)
    c1 = SA.check_noise_calibration(Y, X, n_mc=200, seed=71)
    assert "E1_NOISE_INFLATION" in c1["flags"]
    assert 0.90 <= c1["ratio_e2p_to_e4"] <= 1.15

    # Check 3: clean vs leaked
    assert SA.check_label_leakage(["Use pagination."], ["heap-overflow"])["flags"] == []
    assert "LABEL_LEAK_DETECTED" in SA.check_label_leakage(["Watch for heap-overflow."], ["heap-overflow"])["flags"]

    # Check 5: load collapse on SA-16 raw file
    lc = [json.loads(l) for l in (DATA / "rollouts_sa16_loadcheck.jsonl").read_text().splitlines() if l.strip()]
    res_lc = SA.check_load_rate(lc, group_keys=("model", "arm"))
    assert "ON_DEMAND_LOAD_COLLAPSE" in res_lc["flags"]
    assert set(res_lc["collapsed_groups"]) == {"gemma4|SWAPPED", "haiku55|SWAPPED"}
