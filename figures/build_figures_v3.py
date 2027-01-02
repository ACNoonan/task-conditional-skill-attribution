"""Generate publication-grade vector PDF figures for the Version 3 manuscript.

    uv run --with numpy --with matplotlib python figures/build_figures_v3.py

Reads ONLY committed experiment artifacts (skill_audit/result_skill_audit.json,
data/result_sa11.json, data/result_sa17.json, data/result_sa17_exploratory_sa15.json)
and writes vector PDFs + 200-DPI PNG previews into figures/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LANE = ROOT / "data"
AUDIT_PATH = ROOT / "skill_audit" / "result_skill_audit.json"
FIG_DIR = Path(__file__).resolve().parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_LABELS = {
    "qwen4": "Qwen4 35B",
    "gpt6luna": "GPT-6 Luna",
    "haiku55": "Haiku 5.5",
    "gemma4": "Gemma 4 31B",
}
C_BLUE = "#1f5a99"
C_TEAL = "#2a8a56"
C_RED = "#c44e52"
C_AMBER = "#d9822b"
C_PURPLE = "#7a5195"
C_GRAY = "#5c646d"


def save(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def fig1_noise_and_masks(audit: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Noise calibration Var / E4 across all 8 masking runs
    runs = []
    for s in ("haiku55", "gpt6luna", "qwen4", "gemma4"):
        d = audit["sa10_noise_by_model"][s]
        runs.append((f"SA-10\n{s}", d["ratio_e1_to_e4"], d["ratio_e2_to_e4"], d["ratio_e2p_to_e4"]))
    for s in ("haiku55", "gpt6luna", "qwen4", "gemma4"):
        d = audit["sa11_p2_noise_by_model"][s]
        runs.append((f"SA-11\n{s}", d["ratio_e1_to_e4"], d["ratio_e2_to_e4"], d["ratio_e2p_to_e4"]))

    x = np.arange(len(runs))
    w = 0.25
    ax1.bar(x - w, [r[1] for r in runs], width=w, color=C_RED, label=r"$E_1$ worst-case ($\frac{1}{4}$)")
    ax1.bar(x, [r[2] for r in runs], width=w, color=C_AMBER, label=r"$E_2$ pooled $\bar p(1-\bar p)$")
    ax1.bar(x + w, [r[3] for r in runs], width=w, color=C_TEAL, label=r"$E_{2p}$ per-task plug-in")
    ax1.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0, label="Exact MC null ($E_4 = 1.0$)")
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in runs], fontsize=7.3)
    ax1.set_ylabel("Estimated / exact null variance ratio")
    ax1.set_title("(a) Confound 1: Noise-floor inflation across 8 masking runs")
    ax1.set_ylim(0, 4.15)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Shared-mask placebo audit (SA-10 vs SA-11 vs SA-13)
    sa10 = audit["sa10_shared_mask_placebo"]
    sa11 = audit["sa11_p2_shared_mask_placebo"]
    sa13 = audit["sa13_independent_mask_placebo"]

    labels = [
        "SA-10 real\n(shared masks)",
        "SA-10 placebo\n(shared masks)",
        "SA-10 placebo\n(sharing broken)",
        "SA-11 P2 placebo\n(shared masks)",
        "SA-13 placebo\n(indep. designs)",
    ]
    means = [
        sa10["real_mean_pairwise_r"],
        sa10["placebo_shared_masks_r"]["mean"],
        sa10["placebo_broken_sharing_r"]["mean"],
        sa11["placebo_shared_masks_r"]["mean"],
        sa13["placebo_shared_masks_r"]["mean"],
    ]
    lo = [
        sa10["real_mean_pairwise_r"],
        sa10["placebo_shared_masks_r"]["ci95_lo"],
        sa10["placebo_broken_sharing_r"]["ci95_lo"],
        sa11["placebo_shared_masks_r"]["ci95_lo"],
        sa13["placebo_shared_masks_r"]["ci95_lo"],
    ]
    hi = [
        sa10["real_mean_pairwise_r"],
        sa10["placebo_shared_masks_r"]["ci95_hi"],
        sa10["placebo_broken_sharing_r"]["ci95_hi"],
        sa11["placebo_shared_masks_r"]["ci95_hi"],
        sa13["placebo_shared_masks_r"]["ci95_hi"],
    ]
    colors = [C_BLUE, C_RED, C_TEAL, C_AMBER, C_TEAL]
    y = np.arange(len(labels))[::-1]
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    for yi, m, l, h, c in zip(y, means, lo, hi, colors):
        ax2.barh(yi, m, height=0.55, color=c, alpha=0.88)
        if h > l:
            ax2.errorbar(m, yi, xerr=[[m - l], [h - m]], fmt="none", ecolor="#111111", capsize=3, linewidth=1.1)
        ax2.text(max(m, h) + 0.015, yi, f"{m:+.3f}", va="center", fontsize=7.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlabel("Mean pairwise cross-model correlation $r$")
    ax2.set_title("(b) Confound 2: Shared masks manufacture placebo $r$")
    ax2.set_xlim(-0.08, 0.62)

    fig.tight_layout()
    save(fig, "fig_v3_1_noise_and_masks")


def fig2_label_leakage(audit: dict) -> None:
    lk = audit["sa13_label_leakage"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.4), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Matching vs non-matching cell mean effect (pp)
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    x = np.arange(len(slugs))
    w = 0.34
    match_pp = [lk["mean_cell_pp_match_vs_nonmatch"][s][0] for s in slugs]
    non_pp = [lk["mean_cell_pp_match_vs_nonmatch"][s][1] for s in slugs]
    ax1.bar(x - w / 2, match_pp, width=w, color=C_RED, label="Skill names log's gold label (63 cells)")
    ax1.bar(x + w / 2, non_pp, width=w, color=C_GRAY, label="All other cells (1,457 cells)")
    ax1.axhline(0.0, color="#222222", linewidth=0.8)
    for i, (mp, npv) in enumerate(zip(match_pp, non_pp)):
        ax1.text(i - w / 2, mp + 0.7, f"+{mp:.1f}", ha="center", fontsize=7.6)
        ax1.text(i + w / 2, max(npv, 0) + 0.7, f"{npv:+.1f}", ha="center", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[s] for s in slugs], fontsize=7.8)
    ax1.set_ylabel("Mean attribution cell $C_{j,i}$ (pp)")
    ax1.set_title("(a) SA-13 cell lift concentrates in label-naming cells")
    ax1.set_ylim(-3, 36.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Cross-model r collapse under leakage audit
    items = [
        ("Input-blind label vote\n(never reads log)", 0.5776, None, None, C_PURPLE),
        ("All 1,520 cells\n(80 logs, raw)", lk["mean_r_all_cells"]["est"], lk["mean_r_all_cells"]["ci95_lo"], lk["mean_r_all_cells"]["ci95_hi"], C_BLUE),
        ("48 logs whose label\na skill names", lk["mean_r_leaked_tasks"]["est"], lk["mean_r_leaked_tasks"]["ci95_lo"], lk["mean_r_leaked_tasks"]["ci95_hi"], C_RED),
        ("32 logs whose label\nno skill names", lk["mean_r_unleaked_tasks"]["est"], lk["mean_r_unleaked_tasks"]["ci95_lo"], lk["mean_r_unleaked_tasks"]["ci95_hi"], C_AMBER),
        ("1,457 non-matching cells\n(zero-bleed masked DC)", lk["mean_r_non_matching_cells"]["est"], lk["mean_r_non_matching_cells"]["ci95_lo"], lk["mean_r_non_matching_cells"]["ci95_hi"], C_TEAL),
    ]
    y = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=0.8)
    for yi, (lbl, est, lo, hi, col) in zip(y, items):
        ax2.barh(yi, est, height=0.55, color=col, alpha=0.88)
        if lo is not None and hi is not None:
            ax2.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="none", ecolor="#111111", capsize=3, linewidth=1.1)
            ax2.text(hi + 0.015, yi, f"{est:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=7.4)
        else:
            ax2.text(est + 0.015, yi, f"{est:.3f} (placebo 0.000)", va="center", fontsize=7.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels([it[0] for it in items], fontsize=7.6)
    ax2.set_xlabel("Mean pairwise cross-model correlation $r$")
    ax2.set_title("(b) Confound 3: Label leakage survives independent masks")
    ax2.set_xlim(-0.02, 0.86)

    fig.tight_layout()
    save(fig, "fig_v3_2_label_leakage")


def fig3_sa17_decomposition(r17: dict, r17b: dict) -> None:
    b_comb = r17b["combined_2rep_with_sa15_base_full"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Arm success rates across Pool A (59 confirmatory) and Pool B (60 exploratory)
    arms = ["BASEPLUS", "LCTRL6", "APP10", "GEN_TEXT", "GEN_SKILL", "FULL"]
    arm_labels = ["BASE+", "LCTRL6", "APP10", "GEN-\nTEXT", "GEN-\nSKILL", "FULL"]
    x = np.arange(len(arms))
    w = 0.20
    a_all = [r17["arm_success_pct"][a]["pooled"] for a in arms]
    a_nq = [r17["arm_success_pct"][a]["pooled_no_qwen4"] for a in arms]
    b_all = [b_comb["arm_success_pct"][a]["pooled"] for a in arms]
    b_nq = [b_comb["arm_success_pct"][a]["pooled_no_qwen4"] for a in arms]

    ax1.bar(x - 1.5 * w, a_all, width=w, color=C_BLUE, label="Pool A (n=59 conf., 4 models)")
    ax1.bar(x - 0.5 * w, a_nq, width=w, color="#6ba3d6", label="Pool A (no qwen4)")
    ax1.bar(x + 0.5 * w, b_all, width=w, color=C_TEAL, label="Pool B (n=60 expl., 4 models)")
    ax1.bar(x + 1.5 * w, b_nq, width=w, color="#7dc99e", label="Pool B (no qwen4)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=7.8)
    ax1.set_ylabel("Task goal completion (%)")
    ax1.set_title("(a) SA-17 arm solve rates across both AppWorld pools")
    ax1.set_ylim(0, 54)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel B: Paired contrasts forest plot (Pool A vs Pool B, pooled & no-qwen4 for T2)
    clist = [
        ("R_full_minus_baseplus", "R: FULL − BASE+"),
        ("T1_gentext_minus_baseplus", "T1: GEN-TEXT − BASE+"),
        ("S2_genskill_minus_lctrl6", "S2: GEN-SKILL − LCTRL6"),
        ("T2_full_minus_gentext", "T2: FULL − GEN-TEXT"),
        ("S1_genskill_minus_gentext", "S1: GEN-SKILL − GEN-TEXT"),
        ("S3_lctrl6_minus_baseplus", "S3: LCTRL6 − BASE+"),
        ("S4_app10_minus_baseplus", "S4: APP10 − BASE+"),
        ("S5_full_minus_genskill", "S5: FULL − GEN-SKILL"),
    ]
    y = np.arange(len(clist))[::-1]
    ax2.axvspan(0.0, 8.0, color="#e8f3eb", alpha=0.65, zorder=0, label="Pre-reg 8 pp T2 equiv. margin")
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    ax2.axvline(8.0, color=C_TEAL, linestyle=":", linewidth=1.0)

    for yi, (ck, lbl) in zip(y, clist):
        pa = r17["contrasts_pp"][ck]["pooled"]
        pb = b_comb["contrasts_pp"][ck]["pooled"]
        ax2.errorbar(
            pa[0], yi + 0.16, xerr=[[pa[0] - pa[1]], [pa[2] - pa[0]]],
            fmt="o", color=C_BLUE, markersize=4.5, capsize=2.8, linewidth=1.3,
            label="Pool A confirmatory (n=59)" if yi == y[0] else None,
        )
        ax2.errorbar(
            pb[0], yi - 0.16, xerr=[[pb[0] - pb[1]], [pb[2] - pb[0]]],
            fmt="s", color=C_AMBER, markersize=4.2, capsize=2.8, linewidth=1.3,
            label="Pool B exploratory (n=60)" if yi == y[0] else None,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([c[1] for c in clist], fontsize=7.8)
    ax2.set_xlabel("Paired difference in TGC (percentage points, 95% scenario bootstrap CI)")
    ax2.set_title("(b) Confound 4: Six plain-prompt paragraphs carry most lift")
    ax2.set_xlim(-8, 25)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    save(fig, "fig_v3_3_appworld_decomposition")


def fig4_model_heterogeneity(r17: dict, r17b: dict) -> None:
    b_comb = r17b["combined_2rep_with_sa15_base_full"]
    slugs = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
    contrasts = [
        ("T1_gentext_minus_baseplus", "T1: GEN-TEXT − BASE+"),
        ("T2_full_minus_gentext", "T2: FULL − GEN-TEXT"),
        ("S1_genskill_minus_gentext", "S1: GEN-SKILL − GEN-TEXT"),
        ("S4_app10_minus_baseplus", "S4: APP10 − BASE+"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), sharey=True)
    for ax, (res, title) in zip(axes, [(r17, "(a) Pool A: 59 fresh off-library scenarios (confirmatory)"),
                                       (b_comb, "(b) Pool B: 60 SA-15 core-app scenarios (exploratory)")]):
        x = np.arange(len(contrasts))
        w = 0.19
        cols = [C_PURPLE, C_GRAY, C_BLUE, C_TEAL]
        ax.axhline(0.0, color="#222222", linestyle="--", linewidth=0.8)
        for mi, (s, col) in enumerate(zip(slugs, cols)):
            offs = (mi - 1.5) * w
            est = [res["contrasts_pp"][c[0]]["by_model"][s][0] for c in contrasts]
            lo = [res["contrasts_pp"][c[0]]["by_model"][s][1] for c in contrasts]
            hi = [res["contrasts_pp"][c[0]]["by_model"][s][2] for c in contrasts]
            yerr = [[e - l for e, l in zip(est, lo)], [h - e for e, h in zip(est, hi)]]
            ax.bar(x + offs, est, width=w, color=col, alpha=0.85, label=MODEL_LABELS[s])
            ax.errorbar(x + offs, est, yerr=yerr, fmt="none", ecolor="#111111", capsize=2.0, linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([c[1].split(": ")[1] for c in contrasts], fontsize=7.6)
        ax.set_title(title, fontsize=9.2)
        ax.set_ylim(-22, 46)
    axes[0].set_ylabel("Paired difference in TGC (pp, 95% CI)")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2, fontsize=7.2)

    fig.tight_layout()
    save(fig, "fig_v3_4_model_heterogeneity")


def fig5_ondemand_collapse(r11: dict, audit: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: SA-11 Phase 1 (core 4) + Phase 3b (strong 2) BARE vs ALWAYS_ON vs ON_DEMAND
    p1 = r11["phase1"]["by_model"]
    p3b = r11["phase3b"]["by_model"]
    models = ["qwen4", "gpt6luna", "haiku55", "gemma4", "gpt61terra", "sonnet56"]
    mlbls = ["Qwen4\n(P1)", "GPT-6 Luna\n(P1)", "Haiku 5.5\n(P1)", "Gemma 4\n(P1)", "GPT-6.1 Terra\n(P3b)", "Sonnet 5.6\n(P3b)"]
    bare, full, od, loads = [], [], [], []
    for m in models:
        if m in p1:
            arms = p1[m]["arms"]
            bare.append(100.0 * arms["LADDER_s0"]["tgc"])
            full.append(100.0 * arms["LADDER_s16"]["tgc"])
            od.append(100.0 * arms["ONDEMAND_16"]["tgc"])
            loads.append(arms["ONDEMAND_16"]["mean_unique_loaded"])
        else:
            arms = p3b[m]["overall_30"]
            bare.append(100.0 * arms["BARE"]["tgc"])
            full.append(100.0 * arms["FULL_16"]["tgc"])
            od.append(100.0 * arms["ONDEMAND_16"]["tgc"])
            loads.append(arms["ONDEMAND_16"]["mean_unique_loaded"])

    x = np.arange(len(models))
    w = 0.25
    ax1.bar(x - w, bare, width=w, color=C_GRAY, label="Bare")
    ax1.bar(x, full, width=w, color=C_BLUE, label="Always-on (FULL 16)")
    ax1.bar(x + w, od, width=w, color=C_RED, label="On-demand (load_skill)")
    for i, (o, ld) in enumerate(zip(od, loads)):
        ax1.text(i + w, o + 1.8, f"{ld:.1f} ld", ha="center", fontsize=6.8, color="#7a1c1f")
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls, fontsize=7.4)
    ax1.set_ylabel("Task goal completion (%)")
    ax1.set_title("(a) SA-11: On-demand collapses on 4/6 models (mean loads shown)")
    ax1.set_ylim(0, 102)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: SA-16 SkillsBench loadcheck (SWAPPED 0/6 vs SWAPBODY 5/6)
    lc = audit["sa16_loadcheck"]["by_group"]
    groups = ["haiku55|SWAPPED", "gemma4|SWAPPED", "haiku55|SWAPBODY", "gemma4|SWAPBODY"]
    glbls = ["Haiku 5.5\nSWAPPED", "Gemma 4\nSWAPPED", "Haiku 5.5\nSWAPBODY", "Gemma 4\nSWAPBODY"]
    rates = [100.0 * lc[g]["loaded_any_rate"] for g in groups]
    cols = [C_RED, C_RED, C_TEAL, C_TEAL]
    x2 = np.arange(len(groups))
    ax2.bar(x2, rates, width=0.52, color=cols, alpha=0.88)
    for i, r in enumerate(rates):
        ax2.text(i, r + 2.5, f"{r:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax2.axhline(10.0, color="#222222", linestyle="--", linewidth=0.8, label="10% load-collapse audit bar")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(glbls, fontsize=7.8)
    ax2.set_ylabel("Episodes invoking ≥1 skill (%)")
    ax2.set_title("(b) SA-16 SkillsBench: Whole-bundle swap loads 0%")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save(fig, "fig_v3_5_ondemand_collapse")


def main() -> None:
    global FIG_DIR
    ap = argparse.ArgumentParser(description="Build Version 3 figures.")
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR, help="Output directory for PDF/PNG figures")
    args = ap.parse_args()
    FIG_DIR = args.out_dir
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads(AUDIT_PATH.read_text())
    r11 = json.loads((LANE / "result_sa11.json").read_text())
    r17 = json.loads((LANE / "result_sa17.json").read_text())
    r17b = json.loads((LANE / "result_sa17_exploratory_sa15.json").read_text())

    fig1_noise_and_masks(audit)
    fig2_label_leakage(audit)
    fig3_sa17_decomposition(r17, r17b)
    fig4_model_heterogeneity(r17, r17b)
    fig5_ondemand_collapse(r11, audit)
    print("All 5 v3 figures built cleanly.")


if __name__ == "__main__":
    main()
