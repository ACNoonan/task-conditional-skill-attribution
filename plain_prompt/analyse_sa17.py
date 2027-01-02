"""SA-17 scorer. Written and frozen before lock; reads rollouts_sa17.jsonl and sa17_substrate.json.

Fixes incorporated from blind second-family pre-flight (M1, M2, M6, m8, m10, m11):
  - Preconditions (all four gate VOID, matching SA-15):
      P0:  missing share < 2% per arm
      P0b: complete scenarios >= min(45, n_planned)
      P1:  BASE+ success in [10%, 85%] on at least 2 of 4 models
      P3:  LCTRL6 / GEN_SKILL first-turn tokens within +-6% on every model
  - Hardened verdict tree (SA-17.md §4):
      1. VOID if any of P0, P0b, P1, P3 fails
      2. NOT-REPLICATED if CI95 of FULL - BASEPLUS includes zero (lo <= 0)
         (also reports `gentext_positive_despite_nonreplication` for visibility)
      3. LIBRARY-BEYOND-TEXT if CI95 of FULL - GEN_TEXT is above zero (lo > 0) AND holds with
         qwen4 dropped (no-qwen4 lo > 0); LIBRARY-BEYOND-TEXT-ONE-MODEL if pooled lo > 0 only
      4. LENGTH-OR-WRAPPER if GEN_TEXT - BASEPLUS lo > 0 yet GEN_SKILL - LCTRL6 lo <= 0
      5. PROMPT-TEXT if GEN_TEXT - BASEPLUS lo > 0 AND GEN_SKILL - LCTRL6 lo > 0 AND
         FULL - GEN_TEXT pooled upper bound <= EQUIV_MARGIN_PP (8.0 pp) AND GEN_TEXT - BASEPLUS
         holds with qwen4 dropped (no-qwen4 lo > 0); PROMPT-TEXT-ONE-MODEL if GEN_TEXT - BASEPLUS
         crosses zero once qwen4 is dropped (note: no-qwen4 T2 upper bound is reported separately)
      6. PARTIAL-OR-UNBOUNDED if GEN_TEXT - BASEPLUS lo > 0 AND GEN_SKILL - LCTRL6 lo > 0, yet
         FULL - GEN_TEXT upper bound > EQUIV_MARGIN_PP (8.0 pp)
      7. UNRESOLVED otherwise.
  - Also provides `score_pilot(...)` with explicit pilot pass rules (`--pilot`).
  - Zero `assert` statements (safe under `python -O`).

Run:
  uv run --with numpy python plain_prompt/analyse_sa17.py --pilot
  uv run --with numpy python plain_prompt/analyse_sa17.py
  uv run --with numpy python plain_prompt/analyse_sa17.py --exploratory-sa15
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"
PREREG_DIR = ROOT / "preregistrations"
if str(ROOT / "skill_audit") not in sys.path:
    sys.path.insert(0, str(ROOT / "skill_audit"))

import skill_audit as SA
ARMS = ["BASEPLUS", "GEN_TEXT", "GEN_SKILL", "LCTRL6", "APP10", "FULL"]
ARMS_PILOT = ["GEN_TEXT", "GEN_SKILL", "LCTRL6", "APP10"]
SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
REPS = 2
DRAWS = 10_000
SEED = 20261228

P0_MAX_MISSING = 0.02
P1_BAND = (0.10, 0.85)
P3_TOKEN_TOL = 0.06
MIN_SCENARIOS = 45
EQUIV_MARGIN_PP = 8.0
PILOT_MAX_COST_USD = 1.50

CONTRASTS: dict[str, tuple[str, str]] = {
    "R_full_minus_baseplus": ("FULL", "BASEPLUS"),
    "T1_gentext_minus_baseplus": ("GEN_TEXT", "BASEPLUS"),
    "T2_full_minus_gentext": ("FULL", "GEN_TEXT"),
    "S1_genskill_minus_gentext": ("GEN_SKILL", "GEN_TEXT"),
    "S2_genskill_minus_lctrl6": ("GEN_SKILL", "LCTRL6"),
    "S3_lctrl6_minus_baseplus": ("LCTRL6", "BASEPLUS"),
    "S4_app10_minus_baseplus": ("APP10", "BASEPLUS"),
    "S5_full_minus_genskill": ("FULL", "GEN_SKILL"),
    "S6_full_minus_app10": ("FULL", "APP10"),
}


def cell_means(rows: list[dict], scenarios: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return mean[m, s, a] over repeats and count[m, s, a] of ok rows (deduplicated)."""
    si = {k: i for i, k in enumerate(scenarios)}
    mi = {k: i for i, k in enumerate(SLUGS)}
    ai = {k: i for i, k in enumerate(ARMS)}
    tot = np.zeros((len(SLUGS), len(scenarios), len(ARMS)), dtype=float)
    cnt = np.zeros_like(tot)
    seen: set[tuple[str, str, str, str]] = set()
    for r in rows:
        if not r.get("ok") or "error" in r:
            continue
        if r.get("scenario_id") not in si or r.get("slug") not in mi or r.get("arm") not in ai:
            continue
        key = (r["slug"], r["scenario_id"], r["arm"], str(r["sub_id"]))
        if key in seen:
            continue
        seen.add(key)
        tot[mi[r["slug"]], si[r["scenario_id"]], ai[r["arm"]]] += float(r["tgc"])
        cnt[mi[r["slug"]], si[r["scenario_id"]], ai[r["arm"]]] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / cnt, cnt


def boot_pp(d: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(d), size=(DRAWS, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return [round(100.0 * float(d.mean()), 2), round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)]


def _stop_cause(r: dict) -> str:
    if not r.get("ok") or "error" in r:
        return "error"
    if r.get("stop_cause"):
        return str(r["stop_cause"])
    if r.get("completed_via_api"):
        return "completed_via_api"
    if int(r.get("turns") or 0) >= 25:
        return "turn_cap"
    if r.get("last_finish_reason") == "length":
        return "length_truncated"
    if r.get("premature_stop"):
        return "premature_stop"
    return "turn_cap"


def score(
    rows: list[dict],
    scenarios: list[str],
    reps: int = REPS,
    error_rows: list[dict] | None = None,
) -> dict[str, Any]:
    mean, cnt = cell_means(rows, scenarios)
    planned = len(SLUGS) * len(scenarios) * reps
    missing = {a: round(1.0 - float(cnt[:, :, i].sum()) / planned, 4) for i, a in enumerate(ARMS)}

    complete_ms = (cnt == reps).all(axis=2)
    complete_s = complete_ms.all(axis=0)
    no_qwen_idx = [i for i, m in enumerate(SLUGS) if m != "qwen4"]
    complete_s_no_qwen = complete_ms[no_qwen_idx].all(axis=0)

    ai = {a: i for i, a in enumerate(ARMS)}
    base_by_model = {
        m: (round(float(mean[k, complete_ms[k], ai["BASEPLUS"]].mean()), 4) if complete_ms[k].any() else None)
        for k, m in enumerate(SLUGS)
    }

    scen_set = set(scenarios)
    tok_ratio: dict[str, float | None] = {}
    for m in SLUGS:
        t_lc = [
            r["turn1_prompt_tokens"]
            for r in rows
            if r.get("ok") and "error" not in r and r.get("slug") == m and r.get("arm") == "LCTRL6"
            and r.get("scenario_id") in scen_set and r.get("turn1_prompt_tokens")
        ]
        t_gs = [
            r["turn1_prompt_tokens"]
            for r in rows
            if r.get("ok") and "error" not in r and r.get("slug") == m and r.get("arm") == "GEN_SKILL"
            and r.get("scenario_id") in scen_set and r.get("turn1_prompt_tokens")
        ]
        tok_ratio[m] = round(float(np.mean(t_lc) / np.mean(t_gs)), 4) if (t_lc and t_gs) else None

    pre = {
        "P0_missing_under_2pct_every_arm": bool(max(missing.values()) < P0_MAX_MISSING),
        "P0b_enough_complete_scenarios": bool(int(complete_s.sum()) >= min(MIN_SCENARIOS, len(scenarios))),
        "P1_baseplus_in_band_on_2_of_4": bool(
            sum(v is not None and P1_BAND[0] <= v <= P1_BAND[1] for v in base_by_model.values()) >= 2
        ),
        "P3_lctrl6_tokens_within_6pct": bool(
            all(v is not None and abs(v - 1.0) <= P3_TOKEN_TOL for v in tok_ratio.values())
        ),
    }

    all_err = list(error_rows or []) + [r for r in rows if not r.get("ok") or "error" in r]
    arm_diag: dict[str, Any] = {}
    for a in ARMS:
        ok_rows = [
            r for r in rows
            if r.get("arm") == a and r.get("scenario_id") in scen_set and r.get("ok") and "error" not in r
        ]
        err_a = [r for r in all_err if r.get("arm") == a]
        causes: dict[str, int] = {
            "completed_via_api": 0,
            "premature_stop": 0,
            "length_truncated": 0,
            "turn_cap": 0,
            "error": len(err_a),
        }
        for r in ok_rows:
            c = _stop_cause(r)
            causes[c] = causes.get(c, 0) + 1
        arm_diag[a] = {
            "n_ok": len(ok_rows),
            "n_errors_logged": len(err_a),
            "mean_turns": round(float(np.mean([r["turns"] for r in ok_rows if "turns" in r])), 2) if any("turns" in r for r in ok_rows) else None,
            "mean_turn1_prompt_tokens": round(float(np.mean([r["turn1_prompt_tokens"] for r in ok_rows if "turn1_prompt_tokens" in r])), 1) if any("turn1_prompt_tokens" in r for r in ok_rows) else None,
            "mean_total_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in ok_rows if "prompt_tokens" in r])), 1) if any("prompt_tokens" in r for r in ok_rows) else None,
            "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in ok_rows if "completion_tokens" in r])), 1) if any("completion_tokens" in r for r in ok_rows) else None,
            "stop_causes": causes,
        }

    rng = np.random.default_rng(SEED)
    arm_success_pct = (
        {
            a: {
                **{m: round(100.0 * float(mean[k, complete_s, i].mean()), 2) for k, m in enumerate(SLUGS)},
                "pooled": round(100.0 * float(mean[:, complete_s, i].mean()), 2),
                "pooled_no_qwen4": round(100.0 * float(mean[no_qwen_idx][:, complete_s_no_qwen, i].mean()), 2)
                if complete_s_no_qwen.any()
                else None,
            }
            for i, a in enumerate(ARMS)
        }
        if complete_s.any()
        else {}
    )

    cons: dict[str, Any] = {}
    for ci_idx, (name, (a, b)) in enumerate(CONTRASTS.items()):
        d = mean[:, :, ai[a]] - mean[:, :, ai[b]]
        pooled_vec = d[:, complete_s].mean(axis=0) if complete_s.sum() > 1 else None
        no_qwen_vec = d[no_qwen_idx][:, complete_s_no_qwen].mean(axis=0) if complete_s_no_qwen.sum() > 1 else None
        pooled_ci = boot_pp(pooled_vec, rng) if pooled_vec is not None else None
        no_qwen_ci = boot_pp(no_qwen_vec, rng) if no_qwen_vec is not None else None
        fisher_p = (
            SA.check_paired_randomization(pooled_vec, n_perm=5000, seed=SEED + 100 + ci_idx)["fisher_signflip_p_two_sided"]
            if pooled_vec is not None
            else None
        )
        cons[name] = {
            "pooled": pooled_ci,
            "pooled_no_qwen4": no_qwen_ci,
            "fisher_signflip_p_two_sided": fisher_p,
            "by_model": {
                m: (boot_pp(d[k, complete_ms[k]], rng) if complete_ms[k].sum() > 1 else None)
                for k, m in enumerate(SLUGS)
            },
        }

    def _lo_gt0(cname: str, field: str = "pooled") -> bool:
        v = cons[cname][field]
        return v is not None and v[1] > 0.0

    t2_ci = cons["T2_full_minus_gentext"]["pooled"]
    t2_hi = t2_ci[2] if t2_ci is not None else None
    t2_bounded = t2_hi is not None and t2_hi <= EQUIV_MARGIN_PP

    if not all(pre.values()):
        verdict = "VOID"
    elif not _lo_gt0("R_full_minus_baseplus"):
        verdict = "NOT-REPLICATED"
    elif _lo_gt0("T2_full_minus_gentext"):
        verdict = "LIBRARY-BEYOND-TEXT" if _lo_gt0("T2_full_minus_gentext", "pooled_no_qwen4") else "LIBRARY-BEYOND-TEXT-ONE-MODEL"
    elif _lo_gt0("T1_gentext_minus_baseplus"):
        if not _lo_gt0("S2_genskill_minus_lctrl6"):
            verdict = "LENGTH-OR-WRAPPER"
        elif t2_bounded:
            verdict = "PROMPT-TEXT" if _lo_gt0("T1_gentext_minus_baseplus", "pooled_no_qwen4") else "PROMPT-TEXT-ONE-MODEL"
        else:
            verdict = "PARTIAL-OR-UNBOUNDED"
    else:
        verdict = "UNRESOLVED"

    return {
        "n_scenarios_planned": len(scenarios),
        "n_scenarios_complete": int(complete_s.sum()),
        "n_scenarios_complete_no_qwen4": int(complete_s_no_qwen.sum()),
        "missing_share_by_arm": missing,
        "baseplus_success_by_model": base_by_model,
        "lctrl6_over_genskill_turn1_tokens": tok_ratio,
        "preconditions": pre,
        "equiv_margin_pp": EQUIV_MARGIN_PP,
        "arm_diagnostics": arm_diag,
        "arm_success_pct": arm_success_pct,
        "contrasts_pp": cons,
        "T2_full_minus_gentext_upper_bound_pp": t2_hi,
        "gentext_positive_despite_nonreplication": bool(
            verdict == "NOT-REPLICATED" and _lo_gt0("T1_gentext_minus_baseplus") and _lo_gt0("S2_genskill_minus_lctrl6")
        ),
        "verdict": verdict,
    }


def score_pilot(rows: list[dict], pilot_scenarios: list[str], error_rows: list[dict] | None = None) -> dict[str, Any]:
    """Explicit pass/fail gate for the 128-episode pre-lock pilot (4 new arms x 8 pilot scenarios x 4 models)."""
    scen_set = set(pilot_scenarios)
    planned_per_arm = len(SLUGS) * len(pilot_scenarios)
    ok_by_arm = {a: 0 for a in ARMS_PILOT}
    seen = set()
    cost = 0.0
    for r in rows:
        if not r.get("ok") or "error" in r:
            continue
        if r.get("scenario_id") not in scen_set or r.get("arm") not in ok_by_arm or r.get("slug") not in SLUGS:
            continue
        k = (r["slug"], r["scenario_id"], r["arm"], str(r.get("sub_id", "r0")))
        if k in seen:
            continue
        seen.add(k)
        ok_by_arm[r["arm"]] += 1
        cost += float(r.get("cost_usd", 0.0))
    for er in (error_rows or []):
        cost += float(er.get("cost_usd", 0.0))

    missing = {a: round(1.0 - ok_by_arm[a] / planned_per_arm, 4) for a in ARMS_PILOT}
    tok_ratio: dict[str, float | None] = {}
    for m in SLUGS:
        t_lc = [r["turn1_prompt_tokens"] for r in rows if r.get("ok") and r.get("slug") == m and r.get("arm") == "LCTRL6" and r.get("scenario_id") in scen_set and r.get("turn1_prompt_tokens")]
        t_gs = [r["turn1_prompt_tokens"] for r in rows if r.get("ok") and r.get("slug") == m and r.get("arm") == "GEN_SKILL" and r.get("scenario_id") in scen_set and r.get("turn1_prompt_tokens")]
        tok_ratio[m] = round(float(np.mean(t_lc) / np.mean(t_gs)), 4) if (t_lc and t_gs) else None

    gates = {
        "pilot_missing_under_2pct_every_arm": bool(max(missing.values()) < P0_MAX_MISSING),
        "pilot_lctrl6_tokens_within_6pct": bool(all(v is not None and abs(v - 1.0) <= P3_TOKEN_TOL for v in tok_ratio.values())),
        "pilot_cost_under_cap": bool(cost <= PILOT_MAX_COST_USD),
    }
    return {
        "n_pilot_scenarios": len(pilot_scenarios),
        "ok_by_arm": ok_by_arm,
        "missing_share_by_arm": missing,
        "lctrl6_over_genskill_turn1_tokens": tok_ratio,
        "total_cost_usd": round(cost, 4),
        "gates": gates,
        "pilot_passed": bool(all(gates.values())),
    }


def _check_card_locked(card_path: Path) -> None:
    head = card_path.read_text()[:600]
    if not re.search(r"^locked:\s*\d{4}-\d{2}-\d{2}", head, re.M):
        raise RuntimeError(f"Refusing to score main rollouts: {card_path.name} has no `locked: YYYY-MM-DD` header.")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def score_exploratory_sa15(
    exp_rows: list[dict],
    sa15_rows: list[dict],
    sa15_scenarios: list[str],
    error_rows: list[dict] | None = None,
) -> dict[str, Any]:
    """Score Option B exploratory add-on on SA-15's 60 scenarios (kept outside confirmatory verdict).

    Reports:
      1. Provider-drift check comparing fresh r0 BASEPLUS & FULL against SA-15's stored BASEPLUS & FULL.
      2. Combined 2-repeat exploratory score (SA-15 BASEPLUS/FULL + fresh 2-rep GEN_TEXT/GEN_SKILL/LCTRL6/APP10).
      3. Same-session fresh-only 1-repeat exploratory score (r0 across all 6 arms, zero provider drift).
    """
    sa15_bf = [r for r in sa15_rows if r.get("arm") in ("BASEPLUS", "FULL")]
    exp_new = [r for r in exp_rows if r.get("arm") in ARMS_PILOT]
    exp_r0 = [r for r in exp_rows if str(r.get("sub_id")) == "r0"]

    # Drift check: fresh r0 vs SA-15 2-rep mean per scenario for BASEPLUS and FULL
    scen_set = set(sa15_scenarios)
    si = {s: i for i, s in enumerate(sa15_scenarios)}
    mi = {m: i for i, m in enumerate(SLUGS)}

    def _mat(rows_in: list[dict], arm: str) -> tuple[np.ndarray, np.ndarray]:
        tot = np.zeros((len(SLUGS), len(sa15_scenarios)), dtype=float)
        cnt = np.zeros_like(tot)
        seen = set()
        for r in rows_in:
            if not r.get("ok") or "error" in r or r.get("arm") != arm:
                continue
            if r.get("scenario_id") not in scen_set or r.get("slug") not in mi:
                continue
            k = (r["slug"], r["scenario_id"], str(r.get("sub_id")))
            if k in seen:
                continue
            seen.add(k)
            tot[mi[r["slug"]], si[r["scenario_id"]]] += float(r["tgc"])
            cnt[mi[r["slug"]], si[r["scenario_id"]]] += 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            return tot / cnt, cnt

    rng = np.random.default_rng(SEED + 777)
    drift: dict[str, Any] = {}
    mats = {}
    for arm in ("BASEPLUS", "FULL"):
        m_old, c_old = _mat(sa15_bf, arm)
        m_new, c_new = _mat(exp_r0, arm)
        ok_s = ((c_old > 0) & (c_new > 0)).all(axis=0)
        mats[arm] = (m_old, m_new, ok_s)
        d = (m_new[:, ok_s] - m_old[:, ok_s]).mean(axis=0) if ok_s.sum() > 1 else None
        drift[f"{arm}_fresh_r0_minus_sa15"] = {
            "n_scenarios": int(ok_s.sum()),
            "pooled_pp": boot_pp(d, rng) if d is not None else None,
            "by_model_pp": {
                m: boot_pp(m_new[k, ok_s] - m_old[k, ok_s], rng) if ok_s.sum() > 1 else None
                for k, m in enumerate(SLUGS)
            },
        }
    ok_both = mats["BASEPLUS"][2] & mats["FULL"][2]
    if ok_both.sum() > 1:
        dd = ((mats["FULL"][1][:, ok_both] - mats["BASEPLUS"][1][:, ok_both]) - (mats["FULL"][0][:, ok_both] - mats["BASEPLUS"][0][:, ok_both])).mean(axis=0)
        drift["FULL_minus_BASEPLUS_fresh_r0_minus_sa15"] = {"n_scenarios": int(ok_both.sum()), "pooled_pp": boot_pp(dd, rng)}

    return {
        "label": "EXPLORATORY_OUTSIDE_CONFIRMATORY_VERDICT",
        "provider_drift_check": drift,
        "combined_2rep_with_sa15_base_full": score(sa15_bf + exp_new, sa15_scenarios, reps=2, error_rows=error_rows),
        "same_session_fresh_r0_only_1rep": score(exp_r0, sa15_scenarios, reps=1, error_rows=error_rows),
    }


def main() -> None:
    write_out = "--write" in sys.argv
    sub = json.loads((DATA_DIR / "sa17_substrate.json").read_text())
    if "--pilot" in sys.argv:
        rows = _load_jsonl(DATA_DIR / "rollouts_sa17_pilot.jsonl")
        errs = _load_jsonl(DATA_DIR / "errors_sa17_pilot.jsonl")
        res = score_pilot(rows, [t["scenario_id"] for t in sub["pilot_pool"]], error_rows=errs)
        if write_out:
            (DATA_DIR / "result_sa17_pilot.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        return

    if "--exploratory-sa15" in sys.argv:
        exp_rows = _load_jsonl(DATA_DIR / "rollouts_sa17_exploratory_sa15.jsonl")
        sa15_rows = _load_jsonl(DATA_DIR / "rollouts_sa15.jsonl")
        errs = _load_jsonl(DATA_DIR / "errors_sa17_exploratory_sa15.jsonl")
        res = score_exploratory_sa15(
            exp_rows, sa15_rows, [t["scenario_id"] for t in sub["exploratory_sa15_pool"]], error_rows=errs
        )
        if write_out:
            (DATA_DIR / "result_sa17_exploratory_sa15.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        return

    if "--allow-unlocked" not in sys.argv:
        _check_card_locked(PREREG_DIR / "SA-17.md")
    rollout_path = DATA_DIR / "rollouts_sa17.jsonl"
    if not rollout_path.exists():
        raise FileNotFoundError(f"Missing {rollout_path}")
    rows = _load_jsonl(rollout_path)
    errs = _load_jsonl(DATA_DIR / "errors_sa17_main.jsonl")
    res = score(rows, [t["scenario_id"] for t in sub["scored_pool"]], error_rows=errs)
    res["substrate_sha256"] = hashlib.sha256((DATA_DIR / "sa17_substrate.json").read_bytes()).hexdigest()
    if write_out:
        (DATA_DIR / "result_sa17.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
