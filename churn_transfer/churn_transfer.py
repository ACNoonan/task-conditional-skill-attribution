"""SA-10 $0 offline follow-up diagnostics on committed Phase 2 rollouts.

    uv run --with numpy python churn_transfer/churn_transfer.py

Reads ONLY committed Phase 2 caches (data/rollouts_sa10_*.jsonl), data/sa10_substrate.json,
and data/result_sa10.json (never opens Phase 1 screening caches). Computes:
  1. Skill-value concentration & per-task concentration (how many skills drive the gain).
  2. Churn audit (BACKTRACE 2607.27484): skills with near-zero mean_C that strongly help some
     tasks and hurt others, checked for cross-model reproducibility.
  3. Leave-one-model-out cheap-proxy curation: how well qwen4 ($0.68) ranks skills for
     haiku55 ($3.25), gpt6luna ($1.90), and gemma4 ($2.14).
  4. Length-control mechanism: how L-CTRL_26 shifts label distributions and flips tasks
     relative to bare s=0 on haiku55 (+6.88pp) vs gemma4 (-4.87pp).
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Tie-averaged ranks (matches scipy.stats.rankdata method='average')."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(a, dtype=float)
    s = a[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_tie_avg(a, b) -> float:
    ra, rb = rankdata_avg(a), rankdata_avg(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "panel"))
import run_sa10 as S  # noqa: E402


def main():
    sub = json.loads(S.SUBSTRATE_PATH.read_text())
    res = json.loads(S.RESULT_PATH.read_text())
    chains = json.loads(S.CHAINS_PATH.read_text())
    tasks = sub["tasks"]
    M = len(tasks)
    slugs = [m["slug"] for m in S.PANEL]
    masks = sub["arm2_masks"]
    K = len(masks)

    # Reconstruct C_real (26 x 80) and Arm 1 / Arm 1b predictions per model
    C_by = {}
    skills_26 = sub["real_skills"]
    arm1_s0, arm1_s26, arm1b_c26 = {}, {}, {}

    for slug in slugs:
        cache = S.load_cache(S.main_cache_path(slug))
        L = len(sub["arm2_skills_by_model"][slug])
        Y2 = np.zeros((K, M))
        for mi in range(K):
            for i, t in enumerate(tasks):
                Y2[mi, i] = cache[f"arm2|{mi}|{t['id']}"]["y"]
        C, _, _, _ = S.contribution_matrix(L, masks, Y2)
        C_by[slug] = C[:26]  # first 26 are identical real_skills across all 4 models

        arm1_s0[slug] = [[cache[f"arm1|{c}|0|{t['id']}"] for c in range(10)] for t in tasks]
        arm1_s26[slug] = [[cache[f"arm1|{c}|26|{t['id']}"] for c in range(10)] for t in tasks]
        arm1b_c26[slug] = [[cache[f"arm1b|26|{r}|{t['id']}"] for r in range(10)] for t in tasks]

    C_panel = np.mean([C_by[s] for s in slugs], axis=0)  # (26, 80)
    mean_c_panel = C_panel.mean(axis=1)  # (26,)

    out = {}

    # ------------------------------------------------------------------ 1. Concentration
    print("=" * 94)
    print("  1. SKILL CONCENTRATION & PER-TASK SPARSITY")
    print("=" * 94)
    order = np.argsort(-mean_c_panel)
    tot_pos = float(mean_c_panel[mean_c_panel > 0].sum())
    tot_net = float(mean_c_panel.sum())
    conc = {}
    for topk in (3, 5, 8, 10, 13, 18, 26):
        s_top = float(mean_c_panel[order[:topk]].sum())
        conc[f"top_{topk}"] = {
            "sum_mean_C": round(s_top, 4),
            "share_of_net": round(s_top / tot_net, 4),
            "share_of_positive": round(s_top / tot_pos, 4),
        }
        print(f"  top {topk:2d}/26 skills: sum(mean_C)={s_top:+.4f}  "
              f"({s_top/tot_net:6.1%} of net, {s_top/tot_pos:6.1%} of positive)")

    # Count significant individual skills per model (|z| >= 2)
    sig_counts = {}
    for slug in slugs:
        ps = res["by_model"][slug]["per_skill"]
        pos2 = [r["id"] for r in ps if r["z_null"] >= 2.0]
        neg2 = [r["id"] for r in ps if r["z_null"] <= -2.0]
        sig_counts[slug] = {"pos_z_ge_2": len(pos2), "neg_z_le_m2": len(neg2),
                            "pos_ids": pos2, "neg_ids": neg2}
        print(f"  [{slug:8s}] |z|>=2 skills: {len(pos2)} positive, {len(neg2)} negative "
              f"(neg: {neg2})")

    # Per-task concentration: on tasks that gain >= +15pp from s=0 to s=26, how many skills
    # have panel-mean C[j,i] >= +0.10?
    task_lift = np.mean([
        np.array([np.mean([r["y"] for r in arm1_s26[s][i]]) - np.mean([r["y"] for r in arm1_s0[s][i]])
                  for i in range(M)])
        for s in slugs
    ], axis=0)
    gainers = [i for i in range(M) if task_lift[i] >= 0.15]
    n_active_per_gainer = []
    top1_share_gt005 = []
    top1_share_gt0 = []
    for i in gainers:
        col = C_panel[:, i]
        pos05 = col[col > 0.05]
        pos0 = col[col > 0.0]
        n_active_per_gainer.append(int((col >= 0.10).sum()))
        if pos05.sum() > 0:
            top1_share_gt005.append(float(col.max() / pos05.sum()))
        if pos0.sum() > 0:
            top1_share_gt0.append(float(col.max() / pos0.sum()))
    print(f"\n  Tasks with panel lift >= +15pp: {len(gainers)}/80")
    print(f"    skills per task with C_panel[j,i] >= +0.10: "
          f"median={np.median(n_active_per_gainer):.1f}, mean={np.mean(n_active_per_gainer):.2f}, "
          f"hist={dict(sorted(Counter(n_active_per_gainer).items()))}")
    print(f"    top-1 skill share of positive C (>0): median={np.median(top1_share_gt0):.1%}, mean={np.mean(top1_share_gt0):.1%}")
    print(f"    top-1 skill share of positive C (>0.05): median={np.median(top1_share_gt005):.1%}, mean={np.mean(top1_share_gt005):.1%}")
    out["concentration"] = {
        "by_topk": conc,
        "sig_counts": sig_counts,
        "n_gainer_tasks_ge_15pp": len(gainers),
        "median_skills_ge_010_per_gainer": float(np.median(n_active_per_gainer)),
        "mean_skills_ge_010_per_gainer": float(np.mean(n_active_per_gainer)),
        "median_top1_share_gt0": float(np.median(top1_share_gt0)),
        "median_top1_share_on_gainers": float(np.median(top1_share_gt005)),
    }

    # ------------------------------------------------------------------ 2. Churn audit (BACKTRACE)
    print("\n" + "=" * 94)
    print("  2. CHURN AUDIT — DOES NET-ZERO MEAN_C HIDE REAL HELPFUL + HARMFUL FLIPS?")
    print("=" * 94)
    churn_rows = []
    for j, sk in enumerate(skills_26):
        c_row = C_panel[j]
        net = float(c_row.mean())
        abs_m = float(np.abs(c_row).mean())
        mx, mn = float(c_row.max()), float(c_row.min())
        n_help = int((c_row >= 0.10).sum())
        n_hurt = int((c_row <= -0.10).sum())
        # Cross-model agreement of this skill's task-profile C[j, .]
        corrs = []
        for a in range(len(slugs)):
            for b in range(a + 1, len(slugs)):
                r_ab = S.pearson(C_by[slugs[a]][j], C_by[slugs[b]][j])
                if not math.isnan(r_ab):
                    corrs.append(r_ab)
        mean_r = float(np.mean(corrs)) if corrs else 0.0
        churn_rows.append({
            "id": sk["id"], "stratum": sk["stratum"],
            "mean_C": round(net, 4), "mean_abs_C": round(abs_m, 4),
            "max_C": round(mx, 3), "min_C": round(mn, 3),
            "n_tasks_ge_p10": n_help, "n_tasks_le_m10": n_hurt,
            "cross_model_profile_r": round(mean_r, 3),
        })
    # Sort by churn (skills with both >=+0.10 and <=-0.10 tasks, or highest min/max spread)
    churn_sorted = sorted(churn_rows, key=lambda r: -(min(r["max_C"], -r["min_C"])))
    print(f"  {'skill':26s} {'stratum':10s} {'mean_C':>7s} {'max_C':>7s} {'min_C':>7s} "
          f"{'+#>=.1':>6s} {'-#<=-.1':>7s} {'xmod_r':>7s}")
    for r in churn_sorted[:12]:
        print(f"  {r['id']:26s} {r['stratum']:10s} {r['mean_C']:+7.4f} {r['max_C']:+7.3f} "
              f"{r['min_C']:+7.3f} {r['n_tasks_ge_p10']:6d} {r['n_tasks_le_m10']:7d} {r['cross_model_profile_r']:+7.3f}")

    # Oracle per-task routing ceiling vs global best subset on C_panel (descriptive, in-sample)
    # Wait: compute out-of-model (cross-model!) per-task routing: use 3 models' C[j,i] to pick
    # helpful skills (C > 0.05) on task i, evaluate on the HELD-OUT 4th model's C[j,i]!
    print("\n  Leave-one-model-out (out-of-family) routing vs global curation check:")
    lomo = {}
    for target in slugs:
        others = [s for s in slugs if s != target]
        C_proxy = np.mean([C_by[s] for s in others], axis=0)  # (26, 80) from OTHER 3 families
        C_tgt = C_by[target]
        # Global keep-all sum_j C_tgt[j, i] averaged over tasks
        full_sum = float(C_tgt.sum(axis=0).mean())
        # Global drop negative-proxy skills (proxy mean_C > 0)
        keep_global = C_proxy.mean(axis=1) > 0.0
        glob_sum = float(C_tgt[keep_global].sum(axis=0).mean())
        # Global top-13 by proxy mean_C
        top13 = np.argsort(-C_proxy.mean(axis=1))[:13]
        top13_sum = float(C_tgt[top13].sum(axis=0).mean())
        # Per-task routed: keep skills with C_proxy[j, i] > 0.03 on task i
        routed_mask = C_proxy > 0.03
        avg_k_routed = float(routed_mask.sum(axis=0).mean())
        routed_sum = float((C_tgt * routed_mask).sum(axis=0).mean())
        # Pure qwen4 ($0.68) as single cheap proxy (when target != qwen4)
        q_res = None
        if target != "qwen4":
            q_top13 = np.argsort(-C_by["qwen4"].mean(axis=1))[:13]
            q_bot13 = np.argsort(-C_by["qwen4"].mean(axis=1))[13:]
            q_keep = C_by["qwen4"].mean(axis=1) > 0.0
            q_routed = C_by["qwen4"] > 0.05
            q_res = {
                "top13_sum_C": round(float(C_tgt[q_top13].sum(axis=0).mean()), 4),
                "bot13_sum_C": round(float(C_tgt[q_bot13].sum(axis=0).mean()), 4),
                "top13_share_of_full": round(float(C_tgt[q_top13].sum(axis=0).mean()) / full_sum, 3),
                "drop_neg_n": int(q_keep.sum()),
                "drop_neg_sum_C": round(float(C_tgt[q_keep].sum(axis=0).mean()), 4),
                "routed_avg_k": round(float(q_routed.sum(axis=0).mean()), 2),
                "routed_sum_C": round(float((C_tgt * q_routed).sum(axis=0).mean()), 4),
            }
        lomo[target] = {
            "full_26_sum_C": round(full_sum, 4),
            "global_drop_neg_n": int(keep_global.sum()),
            "global_drop_neg_sum_C": round(glob_sum, 4),
            "global_top13_sum_C": round(top13_sum, 4),
            "global_top13_share": round(top13_sum / full_sum, 3),
            "per_task_routed_avg_k": round(avg_k_routed, 2),
            "per_task_routed_sum_C": round(routed_sum, 4),
            "per_task_routed_vs_full": round(routed_sum / full_sum, 3),
            "qwen4_single_proxy": q_res,
        }
        print(f"    target={target:8s}: full26={full_sum:+.4f} | 3-model global top13={top13_sum:+.4f} "
              f"({top13_sum/full_sum:.0%}) | 3-model per-task routed (avg {avg_k_routed:.1f} skills)={routed_sum:+.4f} "
              f"({routed_sum/full_sum:.0%} of full!)")
        if q_res:
            print(f"      qwen4-only ($0.68) proxy -> top13={q_res['top13_sum_C']:+.4f} ({q_res['top13_share_of_full']:.0%}), "
                  f"bot13={q_res['bot13_sum_C']:+.4f}, routed(avg {q_res['routed_avg_k']:.1f})={q_res['routed_sum_C']:+.4f}")

    out["churn"] = churn_rows
    out["leave_one_model_out_transfer"] = lomo

    # ------------------------------------------------------------------ 3. Length-control mechanism
    print("\n" + "=" * 94)
    print("  3. LENGTH-CONTROL MECHANISM (WHY L-CTRL HELPED HAIKU55 +6.9pp AND HURT GEMMA4 -4.9pp)")
    print("=" * 94)
    len_mech = {}
    for slug in slugs:
        p0 = Counter(r["pred"] for i in range(M) for r in arm1_s0[slug][i])
        pc = Counter(r["pred"] for i in range(M) for r in arm1b_c26[slug][i])
        p26 = Counter(r["pred"] for i in range(M) for r in arm1_s26[slug][i])
        # Per-task flip breakdown from s=0 to L-CTRL_26
        diffs = [
            np.mean([r["y"] for r in arm1b_c26[slug][i]]) - np.mean([r["y"] for r in arm1_s0[slug][i]])
            for i in range(M)
        ]
        # Top label shifts between s=0 and L-CTRL_26
        all_labs = set(p0) | set(pc)
        shifts = sorted([(pc[l] - p0[l], l, p0[l], pc[l]) for l in all_labs if l is not None], key=lambda x: -abs(x[0]))
        top_shifts = [(l, a, b, b - a) for _, l, a, b in shifts[:4]]
        # Which true labels gained/lost most under L-CTRL_26?
        by_true = defaultdict(list)
        for i, t in enumerate(tasks):
            by_true[t["label"]].append(diffs[i])
        true_shifts = sorted(
            [(sum(v), lab, len(v), float(np.mean(v))) for lab, v in by_true.items()],
            key=lambda x: -abs(x[0]),
        )[:3]
        len_mech[slug] = {
            "n_tasks_helped_ge_10pp": int(sum(d >= 0.10 for d in diffs)),
            "n_tasks_hurt_le_m10pp": int(sum(d <= -0.10 for d in diffs)),
            "nei_count_s0_ctrl_s26": [p0["Not enough information"], pc["Not enough information"], p26["Not enough information"]],
            "top_emitted_label_shifts": top_shifts,
            "top_true_label_acc_shifts": [(lab, n, round(m, 3)) for _, lab, n, m in true_shifts],
        }
        print(f"  [{slug:8s}] tasks >=+10pp: {len_mech[slug]['n_tasks_helped_ge_10pp']:2d}, "
              f"<=-10pp: {len_mech[slug]['n_tasks_hurt_le_m10pp']:2d} | "
              f"'Not enough info' emitted s0/ctrl/s26: {len_mech[slug]['nei_count_s0_ctrl_s26']}")
        print(f"    biggest emitted shifts (s0 -> L-CTRL_26): {top_shifts[:3]}")
        print(f"    biggest true-class acc shifts: {len_mech[slug]['top_true_label_acc_shifts']}")

    out["length_control_mechanism"] = len_mech

    # ------------------------------------------------------------------ 4. Audit checks
    # (a) Paired Haiku55 - Gemma4 length-drift contrast CI (M=80 task-clustered bootstrap)
    dlen_h = np.array([
        np.mean([r["y"] for r in arm1b_c26["haiku55"][i]]) - np.mean([r["y"] for r in arm1_s0["haiku55"][i]])
        for i in range(M)
    ])
    dlen_g = np.array([
        np.mean([r["y"] for r in arm1b_c26["gemma4"][i]]) - np.mean([r["y"] for r in arm1_s0["gemma4"][i]])
        for i in range(M)
    ])
    rng_a = np.random.default_rng(S.SEED + 555)
    paired_hg = S.task_cluster_ci(dlen_h - dlen_g, rng_a)

    # (b) Tie-averaged Spearman across models (bare s=0 and skill means)
    bare_sp, sk_sp = {}, {}
    a0_by = {s: np.array([np.mean([r["y"] for r in arm1_s0[s][i]]) for i in range(M)]) for s in slugs}
    for i in range(len(slugs)):
        for j in range(i + 1, len(slugs)):
            a, b = slugs[i], slugs[j]
            bare_sp[f"{a}_vs_{b}"] = round(spearman_tie_avg(a0_by[a], a0_by[b]), 4)
            sk_sp[f"{a}_vs_{b}"] = round(spearman_tie_avg(C_by[a].mean(axis=1), C_by[b].mean(axis=1)), 4)

    # (c) Task-clustered bootstrap 95% CIs on ICC(E4) (resampling M=80 tasks with noise rescaled
    #     by E2p_boot, avoiding duplicate-skill-row shrinkage that pins double-bootstrap at 1.0)
    icc_task_ci = {}
    pair_factor = 1.0 / 24.0 + 1.0 / 24.0
    for slug in slugs:
        cache = S.load_cache(S.main_cache_path(slug))
        Y2 = np.zeros((K, M))
        for mi in range(K):
            for i, t in enumerate(tasks):
                Y2[mi, i] = cache[f"arm2|{mi}|{t['id']}"]["y"]
        p_t = Y2.mean(axis=0)
        e4_ratio = res["by_model"][slug]["noise_models"]["E4_design_calibrated_null"]["var"] / (
            res["by_model"][slug]["noise_models"]["E2p_per_task_plugin"]["var"]
        )
        boots = []
        for _ in range(5000):
            ti = rng_a.integers(0, M, M)
            se_b = math.sqrt(float(np.mean(p_t[ti] * (1.0 - p_t[ti]))) * pair_factor * e4_ratio)
            r = S.icc_from(C_by[slug][:, ti], se_b)
            if r and r["icc"] is not None:
                boots.append(r["icc"])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        icc_task_ci[slug] = [round(float(lo), 4), round(float(hi), 4)]

    # (d) Exact per-arm USD spend for qwen4
    q_cache = S.load_cache(S.main_cache_path("qwen4"))
    q_arm_cost = {
        arm: round(sum(r["cost"] for k, r in q_cache.items() if k.startswith(arm + "|")), 4)
        for arm in ("arm1", "arm1b", "arm2")
    }

    out["audit_addenda"] = {
        "paired_dlen_haiku_minus_gemma": paired_hg,
        "bare_acc_spearman_tie_avg": bare_sp,
        "skill_mean_C_spearman_tie_avg": sk_sp,
        "icc_E4_task_boot_95ci": icc_task_ci,
        "qwen4_cost_by_arm_usd": q_arm_cost,
    }
    print("\n" + "=" * 94)
    print("  4. AUDIT ADDENDA (PAIRED LENGTH CONTRAST, TIE-AVG SPEARMAN, TASK-BOOT ICC CI)")
    print("=" * 94)
    print(f"  Haiku55 - Gemma4 Delta_len26: {paired_hg['mean']*100:+.2f}pp  "
          f"95% CI [{paired_hg['ci_boot'][0]*100:+.2f}, {paired_hg['ci_boot'][1]*100:+.2f}]")
    print(f"  Bare s=0 tie-avg Spearman: min={min(bare_sp.values()):+.4f}, max={max(bare_sp.values()):+.4f}")
    print(f"  Skill mean tie-avg Spearman: min={min(sk_sp.values()):+.4f}, max={max(sk_sp.values()):+.4f}")
    print(f"  Task-clustered ICC(E4) 95% CIs: {icc_task_ci}")
    print(f"  Qwen4 cost by arm: {q_arm_cost}")

    (DATA / "result_sa10_offline.json").write_text(json.dumps(out, indent=1))
    print("\nwrote result_sa10_offline.json")


if __name__ == "__main__":
    main()
