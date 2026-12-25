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
