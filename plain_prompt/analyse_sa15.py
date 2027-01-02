"""SA-15 scorer. Frozen before the main run; reads rollouts_sa15.jsonl and sa15_substrate.json.

Unit: the scenario. For a contrast a minus b, each model's scenario value is the mean over repeats of
arm a minus the mean over repeats of arm b; the pooled value averages the four models within the
scenario (models weighted equally). Interval: percentile 95% from a 10,000-draw bootstrap over
scenarios. A bar passes when the interval's lower end is above zero.

A (model, scenario) enters only if every planned cell of every arm is present for it (a failed
episode is never scored as a miss); a scenario enters the pooled value only if all four models do.

  uv run --with numpy python plain_prompt/analyse_sa15.py            # prints JSON (pass --write to overwrite data/result_sa15.json)
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
ARMS = ["BARE", "BASEPLUS", "LCTRL", "FULL", "APP_MATCH", "APP_MISMATCH"]
SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
REPS = 2
DRAWS = 10_000
SEED = 20261227
CONTRASTS = {  # name: (a, b)
    "B1_baseplus_minus_bare": ("BASEPLUS", "BARE"),
    "B2_full_minus_baseplus": ("FULL", "BASEPLUS"),
    "B3_match_minus_mismatch": ("APP_MATCH", "APP_MISMATCH"),
    "ruler_lctrl_minus_baseplus": ("LCTRL", "BASEPLUS"),
    "B2adj_full_minus_lctrl": ("FULL", "LCTRL"),
    "match_minus_baseplus": ("APP_MATCH", "BASEPLUS"),
    "mismatch_minus_baseplus": ("APP_MISMATCH", "BASEPLUS"),
    "full_minus_bare": ("FULL", "BARE"),
}
P0_MAX_MISSING = 0.02      # share of planned cells missing, per arm
P1_BAND = (0.10, 0.85)     # BASE+ success, on at least two of four models (qwen4 was 0 of 8 on the pilot)
P3_TOKEN_TOL = 0.06        # LCTRL first-turn tokens within 6% of FULL, per model
MIN_SCENARIOS = 45         # complete scenarios needed for any verdict


def cell_means(rows: list[dict], scenarios: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """mean[m, s, a] over repeats and count[m, s, a] of ok rows."""
    si, mi, ai = ({k: i for i, k in enumerate(v)} for v in (scenarios, SLUGS, ARMS))
    tot = np.zeros((len(SLUGS), len(scenarios), len(ARMS))); cnt = np.zeros_like(tot)
    seen = set()
    for r in rows:
        if not r.get("ok") or r["scenario_id"] not in si or r["slug"] not in mi or r["arm"] not in ai:
            continue
        key = (r["slug"], r["scenario_id"], r["arm"], r["sub_id"])
        if key in seen:
            continue
        seen.add(key)
        tot[mi[r["slug"]], si[r["scenario_id"]], ai[r["arm"]]] += r["tgc"]; cnt[mi[r["slug"]], si[r["scenario_id"]], ai[r["arm"]]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / cnt, cnt


def boot(d: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(d), (DRAWS, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return [round(100 * float(d.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]


def score(rows: list[dict], scenarios: list[str], reps: int = REPS, subsets: dict[str, list[str]] | None = None) -> dict:
    mean, cnt = cell_means(rows, scenarios)
    planned = len(SLUGS) * len(scenarios) * reps
    missing = {a: round(1 - float(cnt[:, :, i].sum()) / planned, 4) for i, a in enumerate(ARMS)}
    complete_ms = (cnt == reps).all(axis=2)                 # model x scenario
    complete_s = complete_ms.all(axis=0)                    # scenario, all four models
    out = {"n_scenarios_planned": len(scenarios), "n_scenarios_complete": int(complete_s.sum()), "missing_share_by_arm": missing}
    ai = {a: i for i, a in enumerate(ARMS)}
    base = {m: (round(float(mean[k, complete_ms[k], ai["BASEPLUS"]].mean()), 4) if complete_ms[k].any() else None) for k, m in enumerate(SLUGS)}
    tok = {}
    for k, m in enumerate(SLUGS):
        t = {a: [r["turn1_prompt_tokens"] for r in rows if r.get("ok") and r["slug"] == m and r["arm"] == a] for a in ("LCTRL", "FULL")}
        tok[m] = round(float(np.mean(t["LCTRL"]) / np.mean(t["FULL"])), 4) if t["LCTRL"] and t["FULL"] else None
    pre = {
        "P0_missing_under_2pct_every_arm": bool(max(missing.values()) < P0_MAX_MISSING),
        "P0b_enough_complete_scenarios": bool(complete_s.sum() >= min(MIN_SCENARIOS, len(scenarios))),
        "P1_baseplus_in_band_on_2_of_4": bool(sum(v is not None and P1_BAND[0] <= v <= P1_BAND[1] for v in base.values()) >= 2),
        "P3_lctrl_tokens_within_6pct": bool(all(v is not None and abs(v - 1) <= P3_TOKEN_TOL for v in tok.values())),
    }
    out.update({"baseplus_success_by_model": base, "lctrl_over_full_turn1_tokens": tok, "preconditions": pre})
    rng = np.random.default_rng(SEED)
    out["arm_success_pct"] = {a: {**{m: round(100 * float(mean[k, complete_s, i].mean()), 1) for k, m in enumerate(SLUGS)},
                                  "pooled": round(100 * float(mean[:, complete_s, i].mean()), 1)} for i, a in enumerate(ARMS)} if complete_s.any() else {}
    cons = {}
    for name, (a, b) in CONTRASTS.items():
        d = mean[:, :, ai[a]] - mean[:, :, ai[b]]
        cons[name] = {"pooled": boot(d[:, complete_s].mean(axis=0), rng) if complete_s.sum() > 1 else None,
                      "by_model": {m: (boot(d[k, complete_ms[k]], rng) if complete_ms[k].sum() > 1 else None) for k, m in enumerate(SLUGS)}}
    out["contrasts_pp"] = cons
    # Secondary readings, registered before the run and never part of the verdict: B3 on named scenario subsets.
    d3 = mean[:, :, ai["APP_MATCH"]] - mean[:, :, ai["APP_MISMATCH"]]
    out["B3_on_subsets_pp"] = {}
    for name, ids in (subsets or {}).items():
        keep = complete_s & np.isin(np.array(scenarios), ids)
        out["B3_on_subsets_pp"][name] = {"n": int(keep.sum()), "pooled": boot(d3[:, keep].mean(axis=0), rng) if keep.sum() > 1 else None}
    above = lambda n: cons[n]["pooled"] is not None and cons[n]["pooled"][1] > 0
    r = cons["ruler_lctrl_minus_baseplus"]["pooled"]
    out["ruler_excludes_zero"] = bool(r is not None and (r[1] > 0 or r[2] < 0))
    if not all(pre.values()):
        v = "VOID"
    elif not above("B1_baseplus_minus_bare"):
        v = "NO-EFFECT"
    elif above("B3_match_minus_mismatch"):
        v = "TASK-SPECIFIC"
    elif above("B2_full_minus_baseplus") and above("B2adj_full_minus_lctrl"):
        v = "LIBRARY-ADDS"
    else:
        v = "PROMPT-REPAIR"
    out["verdict"] = v
    return out


def main() -> None:
    write_out = "--write" in sys.argv
    sub = json.loads((DATA_DIR / "sa15_substrate.json").read_text())
    rows = [json.loads(l) for l in (DATA_DIR / "rollouts_sa15.jsonl").read_text().splitlines() if l.strip()]
    pool = sub["scored_pool"]
    single = sub["single_app_skills"]
    subsets = {"label_count_matches_gold_num_apps": [t["scenario_id"] for t in pool if t["label_count_matches"]],
               "has_non_phone_match_skill": [t["scenario_id"] for t in pool if any(single[j] != "phone" for j in t["app_match"])]}
    res = score(rows, [t["scenario_id"] for t in pool], subsets=subsets)
    res["substrate_sha256"] = __import__("hashlib").sha256((DATA_DIR / "sa15_substrate.json").read_bytes()).hexdigest()
    if write_out:
        (DATA_DIR / "result_sa15.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
