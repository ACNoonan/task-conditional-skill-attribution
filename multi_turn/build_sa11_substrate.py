"""Build SA-11 frozen disjoint AppWorld substrate, balanced masks, chains, TF-IDF router, and Monte Carlo power.

    .venv/bin/python experiments/skill-attribution/build_sa11_substrate.py

Produces:
  - experiments/skill-attribution/sa11_substrate.json
  - experiments/skill-attribution/result_sa11_power.json

Strict zero-leakage guarantees:
  - `train` (30 scenarios) was used ONLY to induce `sa11_skills.json` and is excluded here.
  - `attr_pool` (30 independent scenarios: all 19 `dev` + 11 seeded `test_normal` [4 L1, 4 L2, 3 L3])
    is strictly scenario-disjoint from `holdout_normal` (45 unseen `test_normal` scenarios [15 L1, 12 L2, 18 L3]).
  - `strong_l3_pool` (30 hard L3 scenarios: the 18 unseen L3 `test_normal` scenarios from `holdout_normal`
    + 12 seeded unseen L3 `test_challenge` scenarios for OOD unseen-app testing) is strictly disjoint from `attr_pool`.
  - Every split picks exactly 1 task per scenario (zero within-scenario clustering!).
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from appworld import load_task_ids, update_root

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
APPWORLD_ROOT = ROOT / ".venv" / "appworld_root"
SKILLS_PATH = HERE / "sa11_skills.json"
OUT_SUBSTRATE = HERE / "sa11_substrate.json"
OUT_POWER = HERE / "result_sa11_power.json"

SEED = 20261225
LADDER_SIZES = [0, 4, 8, 12, 16]
LADDER_CHAINS = 3
ARM2_K = 24
ARM2_F = 0.5
ARM2_MAX_R = 0.25
RELIABILITY_K = 8
RELIABILITY_M = 15
ROUTING_K = 6


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    # Also split snake_case identifiers into component words so "show_playlist_library" matches "playlist"
    out = []
    for t in toks:
        out.append(t)
        if "_" in t:
            out.extend(p for p in t.split("_") if len(p) >= 2)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "all", "are", "you",
        "your", "have", "any", "not", "before", "when", "into", "using", "only",
        "each", "use", "can", "will", "via", "apis", "api", "appworld", "access",
        "token", "access_token", "page_index", "call", "calling", "return", "list",
    }
    return [w for w in out if len(w) >= 2 and w not in stop]


def tfidf_route(instruction: str, real_skills: list[dict], k: int = ROUTING_K) -> list[str]:
    """Deterministic zero-shot TF-IDF cosine router (strongest cheap baseline, 0 attribution rollouts)."""
    docs = [tokenize(f"{s['id']} {s['description']} {s['body']}") for s in real_skills]
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    n_docs = len(docs)
    idf = {w: math.log((1 + n_docs) / (1 + c)) + 1.0 for w, c in df.items()}

    def vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        v = {w: (1.0 + math.log(c)) * idf.get(w, 1.0) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    qv = vec(tokenize(instruction))
    scored = []
    for s, d in zip(real_skills, docs):
        dv = vec(d)
        sim = sum(qv[w] * dv[w] for w in qv.keys() & dv.keys())
        scored.append((sim, s["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [sid for _, sid in scored[:k]]


def build_low_coherence_masks(n_masks: int, n_skills: int, max_r: float, seed: int) -> tuple[list[list[int]], float]:
    """Balanced columns (each skill present in exactly n_masks//2 masks) with pairwise |r| <= max_r."""
    if n_masks % 2 != 0:
        raise ValueError(f"n_masks must be even, got {n_masks}")
    rng = np.random.default_rng(seed)
    half = n_masks // 2
    # Start with balanced columns and greedy random search
    best_X = None
    best_max_r = 9.9
    for _ in range(400):
        cols = []
        ok = True
        for j in range(n_skills):
            found = False
            for _try in range(250):
                col = np.zeros(n_masks, dtype=int)
                col[rng.choice(n_masks, size=half, replace=False)] = 1
                if not cols:
                    cols.append(col)
                    found = True
                    break
                mat = np.column_stack(cols)
                # Since both col and mat cols have mean 0.5 and var 0.25:
                # corr = (col·c - half/2) / (n_masks/4)
                corrs = np.abs(((col - 0.5) @ (mat - 0.5)) / (n_masks * 0.25))
                if float(corrs.max()) <= max_r + 1e-12:
                    cols.append(col)
                    found = True
                    break
            if not found:
                ok = False
                break
        if ok:
            X = np.column_stack(cols)
            C = np.corrcoef(X.T)
            np.fill_diagonal(C, 0.0)
            mr = float(np.abs(C).max())
            if mr < best_max_r:
                best_max_r = mr
                best_X = X
                if mr <= max_r:
                    break
    if best_X is None or best_max_r > max_r + 1e-9:
        raise ValueError(f"Failed max_r={max_r}, got {best_max_r}")
    return best_X.tolist(), round(best_max_r, 4)


def run_power_sim() -> dict:
    """Offline Monte Carlo power simulation averaging over uncertainty in task spread & lift."""
    rng = np.random.default_rng(SEED + 999)
    n_draws = 2000

    # 1. Content lift Delta_adj (M=30 x 3 reps vs M=45 x 2 reps)
    power_delta = {}
    for label, M, reps, mu_lift in [
        ("attr_M30_r3_lift15pp", 30, 3, 0.15),
        ("attr_M30_r3_lift20pp", 30, 3, 0.20),
        ("holdout_M45_r2_lift12pp", 45, 2, 0.12),
        ("holdout_M45_r2_lift15pp", 45, 2, 0.15),
        ("strongL3_M30_r2_lift15pp", 30, 2, 0.15),
        ("strongL3_M30_r1_lift20pp", 30, 1, 0.20),
    ]:
        hits = 0
        for _ in range(n_draws):
            # Uncertainty in baseline spread & true effect around mu_lift
            sd_task = rng.uniform(0.25, 0.40)
            eff = rng.normal(mu_lift, 0.03)
            p0 = np.clip(rng.normal(0.35, sd_task, size=M), 0.02, 0.98)
            p1 = np.clip(p0 + rng.normal(eff, 0.12, size=M), 0.02, 0.98)
            y0 = rng.binomial(reps, p0) / reps
            y1 = rng.binomial(reps, p1) / reps
            d = y1 - y0
            se = np.std(d, ddof=1) / math.sqrt(M)
            if se > 0 and (d.mean() - 1.96 * se) > 0:
                hits += 1
        power_delta[label] = round(hits / n_draws, 4)

    # 2. Nested ladder curvature c_prop (M=30 x 3 chains, s in {0,4,8,12,16})
    # Curvature c = mean(y(4),y(8),y(12)) - linear_chord; concave saturation c < 0 (here we define
    # c_prop = 2*(mean_mid - 0.5*(y0+y16)) so concave saturation gives POSITIVE arch > 0, or
    # standard second-difference c = y16 - 2*y8 + y0 < 0 matching SA-10!)
    # Match SA-10 convention: c_prop = a(16) - 2*a(8) + a(0) < 0 means strictly concave (saturating)
    power_curv = {}
    for label, curve_drop in [("concave_sa10_strength_c=-0.20", -0.20), ("concave_moderate_c=-0.15", -0.15)]:
        hits = 0
        for _ in range(n_draws):
            M, chains = 30, 3
            p0 = np.clip(rng.normal(0.25, 0.20, size=M), 0.02, 0.85)
            gain = np.clip(rng.normal(0.35, 0.12, size=M), 0.05, 0.70)
            # Saturating curve: midpoint a(8) = a(0) + 0.5*gain - 0.5*curve_drop (so a16 - 2*a8 + a0 = curve_drop)
            p16 = np.clip(p0 + gain, 0.02, 0.98)
            p8 = np.clip(0.5 * (p0 + p16) - 0.5 * curve_drop, 0.02, 0.98)
            y0 = rng.binomial(chains, p0) / chains
            y8 = rng.binomial(chains, p8) / chains
            y16 = rng.binomial(chains, p16) / chains
            ci = y16 - 2.0 * y8 + y0
            se = np.std(ci, ddof=1) / math.sqrt(M)
            if se > 0 and (ci.mean() + 1.96 * se) < 0:
                hits += 1
        power_curv[label] = round(hits / n_draws, 4)

    # 3. Planted-null false-void rate under K=24, M=30 (2 planted nulls, threshold |mean_C| > bar)
    # Exact null SE of mean_i C[j,i] under K=24, M=30, p_i(1-p_i) <= 0.25:
    # Var(C[j,i]) <= 0.25 * (1/12 + 1/12) = 1/24 -> Var(mean_i C[j,i]) <= 1/(24*30) = 1/720 -> SE <= 0.0373
    # At bar = 0.13 (~3.5 SD worst-case, ~4.5 SD typical), 2-sided FWER across 2 nulls < 0.001!
    null_bar = 0.13
    null_voids = 0
    for _ in range(5000):
        p_task = np.clip(rng.beta(1.2, 1.2, size=30), 0.02, 0.98)
        # 2 independent null skills on 24 masks
        voided = False
        for _j in range(2):
            y_pos = rng.binomial(12, p_task) / 12.0
            y_neg = rng.binomial(12, p_task) / 12.0
            if abs(float(np.mean(y_pos - y_neg))) > null_bar:
                voided = True
        if voided:
            null_voids += 1
    fwer_2null = null_voids / 5000.0
    # Also across 4 models independently (FWER across 8 nulls):
    fwer_8null = 1.0 - (1.0 - fwer_2null) ** 4

    # 4. Arm 3 live routing contrast (M=45 x 2 reps)
    power_route = {}
    for label, delta_r in [("route_vs_ondemand_15pp", 0.15), ("route_vs_full_10pp", 0.10), ("route_vs_full_12pp", 0.12)]:
        hits = 0
        for _ in range(n_draws):
            M, reps = 45, 2
            p_base = np.clip(rng.normal(0.50, 0.28, size=M), 0.02, 0.98)
            p_alt = np.clip(p_base + rng.normal(delta_r, 0.10, size=M), 0.02, 0.98)
            y0 = rng.binomial(reps, p_base) / reps
            y1 = rng.binomial(reps, p_alt) / reps
            d = y1 - y0
            se = np.std(d, ddof=1) / math.sqrt(M)
            if se > 0 and (d.mean() - 1.96 * se) > 0:
                hits += 1
        power_route[label] = round(hits / n_draws, 4)

    return {
        "seed": SEED + 999,
        "n_draws": n_draws,
        "power_delta_adj": power_delta,
        "power_curvature": power_curv,
        "planted_null_gate": {
            "bar_abs_mean_C": null_bar,
            "per_model_2null_false_void_rate": round(fwer_2null, 5),
            "panel_4model_8null_false_void_rate": round(fwer_8null, 5),
        },
        "power_arm3_routing": power_route,
    }


def main() -> None:
    update_root(str(APPWORLD_ROOT))
    rng = random.Random(SEED)
    skills_data = json.loads(SKILLS_PATH.read_text())
    real_skills = skills_data["real_skills"]
    planted_nulls = skills_data["planted_nulls"]
    lctrl_skills = skills_data["lctrl_skills"]
    if not (len(real_skills) == 16 and len(planted_nulls) == 2 and len(lctrl_skills) == 16):
        raise ValueError("Unexpected skill counts in sa11_skills.json")

    def load_scenarios(split: str) -> list[dict]:
        """Return 1 deterministic task (`<scen>_1`) per unique scenario in `split`."""
        by_scen = {}
        for tid in load_task_ids(split):
            sc = tid.split("_")[0]
            if sc in by_scen:
                continue
            gt = APPWORLD_ROOT / "data" / "tasks" / tid / "ground_truth"
            spec = json.loads((APPWORLD_ROOT / "data" / "tasks" / tid / "specs.json").read_text())
            meta = json.loads((gt / "metadata.json").read_text())
            ans = json.loads((gt / "answer.json").read_text())
            by_scen[sc] = {
                "task_id": tid,
                "scenario_id": sc,
                "origin_split": split,
                "difficulty": int(meta["difficulty"]),
                "is_qa": ans is not None,
                "instruction": spec["instruction"],
                "embed_top6": tfidf_route(spec["instruction"], real_skills, k=ROUTING_K),
            }
        return [by_scen[sc] for sc in sorted(by_scen)]

    dev_scens = load_scenarios("dev")
    tn_scens = load_scenarios("test_normal")
    tc_scens = load_scenarios("test_challenge")
    train_scen_ids = {t.split("_")[0] for t in load_task_ids("train")}

    if len(dev_scens) != 19 or len(tn_scens) != 56 or len(tc_scens) != 139:
        raise ValueError(f"Unexpected split counts: dev={len(dev_scens)} tn={len(tn_scens)} tc={len(tc_scens)}")

    # Partition test_normal (56 scenarios) stratified by difficulty into:
    #   - 11 scenarios for attr_pool (4 L1, 4 L2, 3 L3)
    #   - 45 scenarios for holdout_normal (15 L1, 12 L2, 18 L3)
    tn_by_d = {1: [], 2: [], 3: []}
    for s in tn_scens:
        tn_by_d[s["difficulty"]].append(s)
    for d in (1, 2, 3):
        rng.shuffle(tn_by_d[d])

    tn_to_attr = tn_by_d[1][:4] + tn_by_d[2][:4] + tn_by_d[3][:3]
    holdout_normal = tn_by_d[1][4:] + tn_by_d[2][4:] + tn_by_d[3][3:]
    attr_pool = dev_scens + tn_to_attr

    # Strong L3 pool: all 18 unseen L3 scenarios from holdout_normal + 12 seeded L3 scenarios from test_challenge (OOD!)
    tc_l3 = [s for s in tc_scens if s["difficulty"] == 3]
    rng.shuffle(tc_l3)
    strong_l3_pool = [s for s in holdout_normal if s["difficulty"] == 3] + tc_l3[:12]

    # Hard disjointness assertions
    attr_ids = {s["scenario_id"] for s in attr_pool}
    hold_ids = {s["scenario_id"] for s in holdout_normal}
    strong_ids = {s["scenario_id"] for s in strong_l3_pool}
    if not (
        len(attr_pool) == 30 and len(attr_ids) == 30
        and len(holdout_normal) == 45 and len(hold_ids) == 45
        and len(strong_l3_pool) == 30 and len(strong_ids) == 30
        and not (attr_ids & train_scen_ids)
        and not (hold_ids & train_scen_ids)
        and not (strong_ids & train_scen_ids)
        and not (attr_ids & hold_ids)
        and not (attr_ids & strong_ids)
    ):
        raise ValueError("Pool size or disjointness check failed in build_sa11_substrate")

    # Reliability subset: 15 stratified scenarios inside attr_pool (all 19 dev + 11 tn -> pick 15 balanced)
    attr_by_d = {1: [], 2: [], 3: []}
    for s in attr_pool:
        attr_by_d[s["difficulty"]].append(s["task_id"])
    rel_tasks = attr_by_d[1][:6] + attr_by_d[2][:6] + attr_by_d[3][:3]
    if len(rel_tasks) != RELIABILITY_M:
        raise ValueError(f"Expected {RELIABILITY_M} reliability tasks, got {len(rel_tasks)}")

    # Nested prefix chains (3 permutations of 16 real skills, stratified so first 4 always include 1 tpl + 3 app)
    tpl_ids = [s["id"] for s in real_skills if s["stratum"] == "procedural"]
    app_ids = [s["id"] for s in real_skills if s["stratum"] == "specific"]
    chains = []
    for c_idx in range(LADDER_CHAINS):
        t_shuf = list(tpl_ids)
        a_shuf = list(app_ids)
        rng.shuffle(t_shuf)
        rng.shuffle(a_shuf)
        # Interleave 1 procedural + 3 specific in every 4-skill block so each ladder step mixes both strata!
        order = []
        for blk in range(4):
            chunk = [t_shuf[blk]] + a_shuf[blk * 3 : (blk + 1) * 3]
            rng.shuffle(chunk)
            order.extend(chunk)
        if len(order) != 16 or len(set(order)) != 16:
            raise ValueError("Ladder permutation must contain 16 unique skills")
        chains.append({"chain_id": c_idx, "skill_order": order})

    # Balanced low-coherence masking matrices
    arm2_skill_ids = [s["id"] for s in real_skills] + [s["id"] for s in planted_nulls]
    arm2_masks, arm2_max_r = build_low_coherence_masks(ARM2_K, len(arm2_skill_ids), ARM2_MAX_R, SEED + 101)
    rel_masks, rel_max_r = build_low_coherence_masks(RELIABILITY_K, len(arm2_skill_ids), 0.50, SEED + 202)

    substrate = {
        "version": "sa11-substrate-v1",
        "seed": SEED,
        "counts": {
            "attr_pool": len(attr_pool),
            "attr_from_dev": sum(1 for s in attr_pool if s["origin_split"] == "dev"),
            "attr_from_test_normal": sum(1 for s in attr_pool if s["origin_split"] == "test_normal"),
            "holdout_normal": len(holdout_normal),
            "strong_l3_pool": len(strong_l3_pool),
            "strong_l3_in_dist": sum(1 for s in strong_l3_pool if s["origin_split"] == "test_normal"),
            "strong_l3_ood_challenge": sum(1 for s in strong_l3_pool if s["origin_split"] == "test_challenge"),
            "reliability_tasks": len(rel_tasks),
        },
        "attr_pool": attr_pool,
        "holdout_normal": holdout_normal,
        "strong_l3_pool": strong_l3_pool,
        "reliability_task_ids": rel_tasks,
        "ladder_sizes": LADDER_SIZES,
        "ladder_chains": chains,
        "arm2_skill_ids": arm2_skill_ids,
        "arm2_masks": arm2_masks,
        "arm2_max_abs_r": arm2_max_r,
        "reliability_masks": rel_masks,
        "reliability_max_abs_r": rel_max_r,
    }
    OUT_SUBSTRATE.write_text(json.dumps(substrate, indent=2) + "\n")
    print(f"Wrote {OUT_SUBSTRATE} | counts={substrate['counts']} | arm2_max_r={arm2_max_r} | rel_max_r={rel_max_r}")

    power = run_power_sim()
    OUT_POWER.write_text(json.dumps(power, indent=2) + "\n")
    print(f"Wrote {OUT_POWER}")
    print(json.dumps(power, indent=2))


if __name__ == "__main__":
    main()
