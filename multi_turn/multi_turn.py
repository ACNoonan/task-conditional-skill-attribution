"""Recompute all Study 2 (AppWorld multi-turn, SA-11) tables offline from raw JSONL caches.

    uv run --with numpy python multi_turn/multi_turn.py

Reads ONLY committed files under data/ (zero API calls, zero AppWorld install required)
and prints all Study 2 preconditions (P0-P7) and Phase 1 / Phase 2 / Phase 3 / Phase 3b
tables matching paper/skill-attribution-paper.tex (Tables 5-9).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "multi_turn"))
sys.path.insert(0, str(ROOT / "audit"))

import run_sa11 as R  # noqa: E402
import analyse_sa11 as A  # noqa: E402


def main() -> None:
    sub = json.loads((DATA / "sa11_substrate.json").read_text())
    skills_data = json.loads((DATA / "sa11_skills.json").read_text())
    train_scens = set(json.loads((DATA / "sa11_train_scenarios.json").read_text())["scenario_ids"])

    res = A.analyse_all(
        sub=sub,
        skills_data=skills_data,
        p1_cache=R.load_cache(DATA / "rollouts_sa11_p1.jsonl"),
        p2_cache=R.load_cache(DATA / "rollouts_sa11_p2.jsonl"),
        p3_cache=R.load_cache(DATA / "rollouts_sa11_p3.jsonl"),
        p3b_cache=R.load_cache(DATA / "rollouts_sa11_p3b.jsonl"),
        train_scen_ids=train_scens,
    )

    print(f"SA-11 offline recomputation | episodes={res['total_episodes']} | cost=${res['total_cost_usd']:.2f} | preconditions={res['preconditions_passed']}/{res['preconditions_total']}")
    print("\n=== Preconditions (Table 5) ===")
    for p in res["preconditions"]:
        print(f"  {p['id']}: {'PASS' if p['passed'] else 'FAIL'} | {p['observed']}")

    print("\n=== Phase 1: Always-On ladder, L-CTRL, On-Demand (Table 6, M_attr=30) ===")
    for m in R.CORE_SLUGS:
        v = res["phase1"]["by_model"][m]
        a = v["arms"]
        print(
            f"  {m:10s} | s0={a['LADDER_s0']['tgc']*100:4.1f}% s4={a['LADDER_s4']['tgc']*100:4.1f}% "
            f"s8={a['LADDER_s8']['tgc']*100:4.1f}% s12={a['LADDER_s12']['tgc']*100:4.1f}% "
            f"s16={a['LADDER_s16']['tgc']*100:4.1f}% | LC16={a['LCTRL_16']['tgc']*100:4.1f}% "
            f"| OD16={a['ONDEMAND_16']['tgc']*100:4.1f}% (ld={a['ONDEMAND_16']['mean_unique_loaded']:.2f}) "
            f"| d_adj={v['delta_adj']['mean']*100:+5.1f}pp {v['ladder_gate']}/{v['ondemand_gate']}"
        )

    print("\n=== Phase 2: Noise calibration & ICC_skill (Table 7, K=24, M_attr=30) ===")
    for m in R.CORE_SLUGS:
        v = res["phase2"]["by_model"][m]
        nm = v["noise_models"]
        st = v["by_stratum"]
        print(
            f"  {m:10s} | E1/E4={nm['E1_eq2_bound']['ratio_to_E4']:.3f}x E2p/E4={nm['E2p_plugin']['ratio_to_E4']:.3f}x "
            f"| ICC(E1)={v['icc_all']['E1']['icc']:.3f} ICC(E4)={v['icc_all']['E4']['icc']:.3f} "
            f"| Var/E4={v['var_C_real_over_E4']:.3f} sa2_z={v['sigma_alpha2_z_vs_E4']:+.2f} "
            f"| proc={st['procedural']['mean_C']:+.4f} (z={st['procedural']['z']:+.2f}) "
            f"spec={st['specific']['mean_C']:+.4f} (z={st['specific']['z']:+.2f}) | {v['gate']}"
        )

    print("\n=== Phase 3: Live 8-arm held-out tournament (Table 8, M_test=45 unseen test_normal) ===")
    pooled = res["phase3"]["panel_pooled"]
    print("  Pooled arm TGC:", {k: round(v * 100, 1) for k, v in pooled["arm_tgc"].items()})
    for cname in ("CAUSAL_SELF_6_minus_FULL_16", "CAUSAL_SELF_6_minus_EMBED_ROUTED_6",
                  "CAUSAL_SELF_6_minus_ONDEMAND_16", "FULL_16_minus_LCTRL_16"):
        c = pooled[cname]
        print(f"  Pooled {cname:36s}: {c['mean']*100:+6.2f}pp CI95={[round(x*100, 2) for x in c['ci95']]}")
    for m in R.CORE_SLUGS:
        v = res["phase3"]["by_model"][m]
        arms_str = " ".join(f"{a}={v['arms'][a]['tgc']*100:.1f}%" for a in ("BARE", "LCTRL_16", "ONDEMAND_16", "EMBED_ROUTED_6", "CAUSAL_PROXY_6", "FULL_16", "GLOBAL_TOP_6", "CAUSAL_SELF_6"))
        print(f"  {m:10s} ({v['routing_gate']}): {arms_str}")

    print("\n=== Phase 3b: Frontier L3 + OOD test_challenge (Table 9, 30 hard L3 scenarios) ===")
    for m in R.STRONG_SLUGS:
        v = res["phase3b"]["by_model"][m]
        for sec in ("overall_30", "in_dist_test_normal_L3_18", "ood_test_challenge_L3_12"):
            s = v[sec]
            print(
                f"  {m:10s} [{sec:24s}]: BARE={s['BARE']['tgc']*100:5.1f}% LC16={s['LCTRL_16']['tgc']*100:5.1f}% "
                f"FULL={s['FULL_16']['tgc']*100:5.1f}% OD={s['ONDEMAND_16']['tgc']*100:5.1f}% (ld={s['ONDEMAND_16']['mean_unique_loaded']:.2f}) "
                f"EMB={s['EMBED_ROUTED_6']['tgc']*100:5.1f}% PRX={s['CAUSAL_PROXY_6']['tgc']*100:5.1f}%"
            )


if __name__ == "__main__":
    main()
