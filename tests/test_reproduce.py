"""Clean-checkout verification tests for Task-Conditional Skill Attribution.

    uv run --with numpy --with pytest pytest -q

Verifies rollout integrity (zero cached errors, exact rollout counts), split disjointness,
28/28 pre-registered preconditions, negative control on error-record refusal, and golden
headline numbers reported in paper/skill-attribution-paper.tex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "panel"))
import run_sa10 as S  # noqa: E402

SLUGS = ("haiku55", "gpt6luna", "qwen4", "gemma4")


def test_rollout_counts_and_zero_errors():
    total_p2 = 0
    total_p1 = 0
    for slug in SLUGS:
        p2_lines = (DATA / f"rollouts_sa10_{slug}.jsonl").read_text().splitlines()
        p1_lines = (DATA / f"rollouts_sa10_screen_{slug}.jsonl").read_text().splitlines()
        assert len(p2_lines) == 9120, f"{slug} Phase 2 expected 9120, got {len(p2_lines)}"
        assert len(p1_lines) == 604, f"{slug} Phase 1 expected 604, got {len(p1_lines)}"
        for raw in p2_lines + p1_lines:
            rec = json.loads(raw)
            assert "error" not in rec, f"cached error found in {slug}"
            assert not str(rec.get("raw", "")).startswith("FAILED:")
        total_p2 += len(p2_lines)
        total_p1 += len(p1_lines)
    assert total_p2 == 36480
    assert total_p1 == 2416
    assert total_p2 + total_p1 == 38896


def test_load_cache_refuses_error_record(tmp_path):
    """Negative control: load_cache must drop any record carrying an error/FAILED flag."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"key": "k_err", "y": 0, "error": "rate_limit"}) + "\n"
        + json.dumps({"key": "k_fail", "y": 0, "FAILED": True}) + "\n"
        + json.dumps({"key": "k_ok", "y": 1}) + "\n"
    )
    loaded = S.load_cache(bad)
    assert "k_err" not in loaded
    assert "k_fail" not in loaded
    assert loaded == {"k_ok": {"key": "k_ok", "y": 1}}


def test_split_disjointness_p3():
    sub = json.loads((DATA / "sa10_substrate.json").read_text())
    pilot = json.loads((DATA / "sa08_substrate.json").read_text())
    eval_ids = {t["id"] for t in sub["tasks"]}
    pilot_ids = {t["id"] for t in pilot["tasks"]}
    assert len(eval_ids) == 80
    assert len(eval_ids & pilot_ids) == 0
    assert all(S.split_of(tid) == "task_pool" for tid in eval_ids)
    for sk in sub["real_skills"]:
        members = set(sk["source"].get("member_ids") or [])
        assert len(members & eval_ids) == 0


def test_golden_headline_numbers():
    res = json.loads((DATA / "result_sa10.json").read_text())
    off = json.loads((DATA / "result_sa10_offline.json").read_text())
    sa7 = json.loads((DATA / "result_sa07.json").read_text())

    # 28/28 preconditions pass
    for p in ("P0", "P1", "P2", "P3", "P4", "P5", "P6"):
        assert res[f"{p}_passed"] is True

    # Claim 2: content lift and Haiku vs Gemma paired length-drift contrast
    assert abs(res["delta_adj"]["mean"] - 0.2840625) < 1e-9
    assert abs(res["by_model"]["haiku55"]["delta_len_26"]["mean"] - 0.06875) < 1e-9
    assert abs(res["by_model"]["gemma4"]["delta_len_26"]["mean"] - (-0.04875)) < 1e-9
    assert abs(off["audit_addenda"]["paired_dlen_haiku_minus_gemma"]["mean"] - 0.1175) < 1e-9

    # Claim 3: concave saturation on proportion and logit scales
    assert round(res["curvature_proportion"]["c"], 3) == -0.233
    assert round(res["curvature_logit"]["c"], 3) == -1.350

    # Claim 1: E1 over-subtraction, E2p exact match, calibrated ICC
    for slug in SLUGS:
        nm = res["noise_models"][slug]
        assert 2.00 <= nm["E1_eq2_bound"]["ratio_to_E4_var"] <= 3.80
        assert 0.99 <= nm["E2p_per_task_plugin"]["ratio_to_E4_var"] <= 1.01
        icc_e4 = res["icc_by_stratum"][slug]["all"]["E4"]["icc"]
        assert 0.025 <= icc_e4 <= 0.125
        assert res["icc_by_stratum"][slug]["all"]["E1"]["icc"] == 1.0

    # Section 2 H >= 0.40 saturation across ICC grid
    for k in ("0.00", "0.25", "0.50", "0.75", "1.00"):
        assert sa7["sigma_eps=0.29"][f"icc_true={k}"]["frac_H_ge_tau"] >= 0.999

    # Claim 4: cross-family transfer
    r_means = [v for v in res["cross_model"]["skill_mean_C_pearson"].values()]
    r_cells = [v for v in res["cross_model"]["cell_C_pearson"].values()]
    assert min(r_means) > 0.45 and max(r_means) > 0.78
    assert min(r_cells) > 0.35 and max(r_cells) > 0.55


def test_citation_cff_has_doi_and_repo():
    cff = (ROOT / "CITATION.cff").read_text()
    assert "10.5281/zenodo.25642556" in cff
    assert "10.5281/zenodo.25642555" in cff
    assert "https://github.com/ACNoonan/task-conditional-skill-attribution" in cff


def test_sa11_rollout_counts_zero_errors_and_preconditions():
    expected = {
        "rollouts_sa11_p1.jsonl": 2760,
        "rollouts_sa11_p2.jsonl": 3360,
        "rollouts_sa11_p3.jsonl": 2880,
        "rollouts_sa11_p3b.jsonl": 540,
    }
    total = 0
    for fname, count in expected.items():
        lines = (DATA / fname).read_text().splitlines()
        assert len(lines) == count, f"{fname} expected {count}, got {len(lines)}"
        for raw in lines:
            rec = json.loads(raw)
            assert rec.get("ok") is True, f"non-ok record in {fname}"
            assert "error" not in rec, f"error record in {fname}"
        total += len(lines)
    assert total == 9540

    res11 = json.loads((DATA / "result_sa11.json").read_text())
    assert res11["total_episodes"] == 9540
    assert res11["preconditions_passed"] == 8
    assert res11["preconditions_total"] == 8
    for p in res11["preconditions"]:
        assert p["passed"] is True, f"SA-11 precondition {p['id']} failed"


def test_sa11_golden_headline_numbers():
    res11 = json.loads((DATA / "result_sa11.json").read_text())

    # Phase 2: E2p matches E4 within 1.01-1.02x while E1 over-subtracts 1.36-1.44x and pins ICC=1.0
    for slug in SLUGS:
        p2 = res11["phase2"]["by_model"][slug]
        assert 1.35 <= p2["noise_models"]["E1_eq2_bound"]["ratio_to_E4"] <= 1.45
        assert 1.00 <= p2["noise_models"]["E2p_plugin"]["ratio_to_E4"] <= 1.02
        assert p2["icc_all"]["E1"]["icc"] == 1.0
        assert p2["by_stratum"]["procedural"]["z"] >= 2.90

    # Phase 3: live 8-arm held-out tournament (45 unseen test_normal scenarios)
    pooled = res11["phase3"]["panel_pooled"]
    assert round(pooled["arm_tgc"]["CAUSAL_SELF_6"] * 100, 1) == 51.4
    assert round(pooled["arm_tgc"]["FULL_16"] * 100, 1) == 50.3
    assert round(pooled["arm_tgc"]["EMBED_ROUTED_6"] * 100, 1) == 31.9
    assert round(pooled["arm_tgc"]["ONDEMAND_16"] * 100, 1) == 26.9
    assert round(pooled["CAUSAL_SELF_6_minus_EMBED_ROUTED_6"]["mean"] * 100, 2) == 19.44
    assert round(pooled["CAUSAL_SELF_6_minus_ONDEMAND_16"]["mean"] * 100, 2) == 24.44

    # Gemma 4 R1 win over Full-16 (+18.89 pp) and sign-flipped Qwen4 Proxy (+21.11 pp)
    g4 = res11["phase3"]["by_model"]["gemma4"]
    assert g4["routing_gate"] == "R1-CAUSAL-BEATS-ALL"
    assert round(g4["contrasts"]["CAUSAL_SELF_6_minus_FULL_16"]["boot"]["mean"] * 100, 2) == 18.89
    assert round(g4["contrasts"]["CAUSAL_PROXY_6_minus_CAUSAL_SELF_6"]["boot"]["mean"] * 100, 2) == -21.11

    # Phase 3b: frontier dual-mode on-demand contrast (Terra collapse vs Sonnet parity)
    terra = res11["phase3b"]["by_model"]["gpt61terra"]
    sonnet = res11["phase3b"]["by_model"]["sonnet56"]
    assert round(terra["overall_30"]["ONDEMAND_16"]["tgc"] * 100, 1) == 48.3
    assert round(terra["contrasts_overall_30"]["ONDEMAND_16_minus_FULL_16"]["mean"] * 100, 2) == -23.33
    assert round(sonnet["overall_30"]["ONDEMAND_16"]["tgc"] * 100, 1) == 90.0
