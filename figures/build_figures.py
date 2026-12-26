"""Generate publication-grade figures for the skill-attribution Zenodo paper.

    uv run --with numpy --with matplotlib python figures/build_figures.py

Reads ONLY committed experiment artifacts (result_sa10.json, result_sa10_offline.json,
sa10_substrate.json, rollouts_sa10_*.jsonl) and emits vector PDFs + 200-DPI PNG previews
into figures/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LANE = ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "panel"))
import run_sa10 as S  # noqa: E402

# Clean publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_LABELS = {
    "haiku55": "Claude Haiku 5.5",
    "gpt6luna": "GPT-6 Luna",
    "qwen4": "Qwen4 35B-A3B",
    "gemma4": "Gemma 4 31B",
}
COLORS = {
    "real": "#1f5a99",
    "ctrl": "#c44e52",
    "chord": "#7f7f7f",
    "e1": "#c44e52",
    "e2": "#dd8452",
    "e2p": "#2a8a56",
    "e4": "#1f5a99",
    "null": "#8c6bb1",
}


def save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def fig1_ladder_and_rulers(res: dict):
    """4-panel nested size ladder with L-CTRL length rulers and linear chords."""
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    sizes = [0, 6, 13, 20, 26]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), sharey=True)

    for ax, slug in zip(axes, slugs):
        r = res["by_model"][slug]
        ps = r["per_size"]
        ys = [ps[f"s={s}"]["accuracy"] * 100 for s in sizes]
        los = [ps[f"s={s}"]["ci_boot"][0] * 100 for s in sizes]
        his = [ps[f"s={s}"]["ci_boot"][1] * 100 for s in sizes]

        # Linear chord connecting s=0 and s=26 (visual reference for concavity)
        ax.plot([0, 26], [ys[0], ys[-1]], linestyle="--", color=COLORS["chord"],
                linewidth=1.0, alpha=0.8, label="Linear chord")

        # Real skill ladder
        ax.fill_between(sizes, los, his, color=COLORS["real"], alpha=0.14)
        ax.plot(sizes, ys, marker="o", markersize=5.0, linewidth=2.0,
                color=COLORS["real"], label="Real skills")

        # Token-matched irrelevant length control at s=13 and s=26
        c13 = ps["L-CTRL_13"]["accuracy"] * 100
        c26 = ps["L-CTRL_26"]["accuracy"] * 100
        c13_se = ps["L-CTRL_13"]["task_se"] * 100 * 1.96
        c26_se = ps["L-CTRL_26"]["task_se"] * 100 * 1.96
        ax.errorbar([13, 26], [c13, c26], yerr=[c13_se, c26_se],
                    fmt="s", markersize=5.2, color=COLORS["ctrl"],
                    capsize=3, linewidth=1.2, linestyle=":", label="Irrelevant L-CTRL")

        # Annotate Delta_adj and curvature gate cleanly (half-up rounding for consistency with Table 2)
        def r1(v: float) -> float:
            return math.floor(v * 10.0 + 0.5 + 1e-9) / 10.0 if v >= 0 else -math.floor(-v * 10.0 + 0.5 + 1e-9) / 10.0

        d_adj = r1(r["delta_adj"]["mean"] * 100)
        d_len = r1(r["delta_len_26"]["mean"] * 100)
        cp = r["curvature_proportion"]["c"]
        gate_short = "Saturating (c<0)" if "SATURATING" in r["ladder_gate"] else "Linear (c~0)"
        ax.set_title(MODEL_LABELS[slug], fontweight="bold", pad=6)
        ax.text(
            0.04, 0.96,
            f"$\\Delta_{{\\mathrm{{adj}}}}={d_adj:+.1f}$ pp\n"
            f"$\\Delta_{{\\mathrm{{len}}}}={d_len:+.1f}$ pp\n"
            f"$c={cp:+.2f}$ ({gate_short})",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.set_xticks(sizes)
        ax.set_xlabel("Skills in prompt ($s$)")
        ax.set_ylim(5, 68)

    axes[0].set_ylabel("Exact-match accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig1_ladder_rulers")


def fig2_noise_and_icc(res: dict):
    """Two-panel figure: (a) Noise variance ratios vs E4; (b) ICC under E1 vs E2p vs E4."""
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    names = [MODEL_LABELS[s] for s in slugs]
    x = np.arange(len(slugs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # Panel A: Variance ratio relative to design-calibrated null E4
    w = 0.19
    e1 = [res["by_model"][s]["noise_models"]["E1_eq2_bound"]["ratio_to_E4_var"] for s in slugs]
    e2 = [res["by_model"][s]["noise_models"]["E2_pooled_jensen"]["ratio_to_E4_var"] for s in slugs]
    e2p = [res["by_model"][s]["noise_models"]["E2p_per_task_plugin"]["ratio_to_E4_var"] for s in slugs]
    pnull = [res["by_model"][s]["noise_models"]["planted_null_ruler"]["ratio_to_E4_var"] for s in slugs]

    ax1.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0, label="Exact arbiter $E_4$ ($1.0\\times$)")
    ax1.bar(x - 1.5 * w, e1, width=w, color=COLORS["e1"], label="$E_1$: Eq. 2 bound ($1/4$)")
    ax1.bar(x - 0.5 * w, e2, width=w, color=COLORS["e2"], label="$E_2$: pooled $\\bar p(1-\\bar p)$")
    ax1.bar(x + 0.5 * w, e2p, width=w, color=COLORS["e2p"], label="$E_{2p}$: per-task plug-in (free)")
    ax1.bar(x + 1.5 * w, pnull, width=w, color=COLORS["null"], label="Planted-null empirical")
    for xi, v1, v2p, vpn in zip(x, e1, e2p, pnull):
        ax1.text(xi - 1.5 * w, v1 + 0.08, f"{v1:.2f}x", ha="center", va="bottom", fontsize=7.2, color=COLORS["e1"])
        y_lbl = max(v2p, vpn) + 0.10
        ax1.text(xi + 0.5 * w, y_lbl, f"{v2p:.2f}x", ha="center", va="bottom", fontsize=6.9, color=COLORS["e2p"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right")
    ax1.set_ylabel("Noise variance / $E_4$ null variance")
    ax1.set_ylim(0, 5.50)
    ax1.set_title("(a) Masking noise calibration ($E_1$ over-subtracts 2.0–3.8x)", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)

    # Panel B: Resulting ICC_all under E1 (pinned at 1.0) vs E2p vs E4
    w2 = 0.24
    icc_e1 = [res["by_model"][s]["icc_by_stratum"]["all"]["E1"]["icc"] for s in slugs]
    icc_e2p = [res["by_model"][s]["icc_by_stratum"]["all"]["E2p"]["icc"] for s in slugs]
    icc_e4 = [res["by_model"][s]["icc_by_stratum"]["all"]["E4"]["icc"] for s in slugs]

    ax2.bar(x - w2, icc_e1, width=w2, color=COLORS["e1"], label="Under $E_1$ (clipped at 1.0)")
    ax2.bar(x, icc_e2p, width=w2, color=COLORS["e2p"], label="Under $E_{2p}$ (per-task, free)")
    ax2.bar(x + w2, icc_e4, width=w2, color=COLORS["e4"], label="Under $E_4$ (MC arbiter)")
    for xi, v4 in zip(x, icc_e4):
        ax2.text(xi + 0.5 * w2, v4 + 0.03, f"{v4:.3f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["e4"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12, ha="right")
    ax2.set_ylabel("Estimated $\\mathrm{ICC}_{\\mathrm{skill}}$ (all 26 skills)")
    ax2.set_ylim(0, 1.32)
    ax2.set_title("(b) Degenerate $\\mathrm{ICC}(E_1)=1.0$ vs calibrated $\\mathrm{ICC}$", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_noise_icc")


def fig3_churn_and_transfer(res: dict, off: dict):
    """Two-panel figure: (a) Skill-level churn ranges [min_C, max_C] vs mean_C;
    (b) Cross-family correlation of skill C and out-of-family proxy routing vs full library."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Top 14 skills by total range (max_C - min_C), ordered by mean_C
    rows = off["churn"]
    top_spread = sorted(rows, key=lambda r: -(r["max_C"] - r["min_C"]))[:14]
    top_spread.sort(key=lambda r: r["mean_C"])

    y = np.arange(len(top_spread))
    st_color = {"curated": "#1f5a99", "induced": "#2a8a56", "procedural": "#c44e52"}
    ax1.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    for yi, r in enumerate(top_spread):
        col = st_color[r["stratum"]]
        ax1.plot([r["min_C"], r["max_C"]], [yi, yi], color=col, linewidth=2.0, alpha=0.75)
        ax1.scatter([r["min_C"], r["max_C"]], [yi, yi], color=col, s=18, zorder=3)
        ax1.scatter([r["mean_C"]], [yi], color="white", edgecolor=col, linewidth=1.6, s=38, zorder=4)
        ax1.text(r["max_C"] + 0.02, yi, f"r={r['cross_model_profile_r']:.2f}",
                 va="center", ha="left", fontsize=7.0, color="#444444")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["id"] for r in top_spread], fontsize=7.8)
    ax1.set_xlabel("Panel-mean causal effect $C_{j,i}$ across 80 tasks (min, mean, max)")
    ax1.set_xlim(-0.42, 1.09)
    ax1.set_title("(a) Global mean hides large cross-model task churn", fontweight="bold")
    # Custom legend for strata
    from matplotlib.lines import Line2D
    leg = [
        Line2D([0], [0], color=st_color["induced"], lw=2, label="Induced (disjoint)"),
        Line2D([0], [0], color=st_color["curated"], lw=2, label="Curated (Table 5)"),
        Line2D([0], [0], color=st_color["procedural"], lw=2, label="Procedural"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="w", markeredgecolor="#333",
               markersize=6, label="Global mean $C$"),
    ]
    ax1.legend(handles=leg, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    # Panel B: Leave-one-model-out proxy curation vs full 26-skill additive signal
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    lomo = off["leave_one_model_out_transfer"]
    x = np.arange(len(slugs))
    w = 0.25
    full = [lomo[s]["full_26_sum_C"] for s in slugs]
    top13 = [lomo[s]["global_top13_sum_C"] for s in slugs]
    routed = [lomo[s]["per_task_routed_sum_C"] for s in slugs]

    ax2.bar(x - w, full, width=w, color="#7f7f7f", label="Full 26 skills (26/task)")
    ax2.bar(x, top13, width=w, color=COLORS["real"], label="Out-of-family global top-13")
    ax2.bar(x + w, routed, width=w, color=COLORS["e2p"], label="Out-of-family routed (~6.3/task)")
    for xi, vf, vr in zip(x, full, routed):
        pct = lomo[slugs[int(xi)]]["per_task_routed_vs_full"] * 100
        ax2.text(xi + w, vr + 0.015, f"{pct:.0f}%", ha="center", va="bottom",
                 fontsize=7.6, color=COLORS["e2p"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[s] for s in slugs], rotation=12, ha="right")
    ax2.set_ylabel("Held-out additive signal $\\sum_j C_{\\mathrm{target}}[j,i]$")
    ax2.set_ylim(0, 0.78)
    ax2.set_title("(b) Cross-family proxy transfer (offline additive sum)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    fig.tight_layout(w_pad=1.5)
    save(fig, "fig3_churn_transfer")


def fig4_appworld_scaling_and_od(res11: dict):
    """4-panel AppWorld Phase 1 nested Always-On ladder with L-CTRL and On-Demand collapse."""
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    sizes = [0, 4, 8, 12, 16]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.15), sharey=True)

    for ax, slug in zip(axes, slugs):
        r = res11["phase1"]["by_model"][slug]
        arms = r["arms"]
        ys = [arms[f"LADDER_s{s}"]["tgc"] * 100 for s in sizes]

        # Linear chord connecting s=0 and s=16
        ax.plot([0, 16], [ys[0], ys[-1]], linestyle="--", color=COLORS["chord"],
                linewidth=1.0, alpha=0.8, label="Linear chord")

        # Always-On nested ladder
        ax.plot(sizes, ys, marker="o", markersize=5.2, linewidth=2.0,
                color=COLORS["real"], label="Always-On ladder")

        # Token-matched irrelevant length controls at s=8 and s=16
        lc8 = arms["LCTRL_8"]["tgc"] * 100
        lc16 = arms["LCTRL_16"]["tgc"] * 100
        ax.plot([8, 16], [lc8, lc16], marker="s", markersize=5.0, linestyle=":",
                linewidth=1.3, color=COLORS["ctrl"], label="Irrelevant L-CTRL")

        # On-Demand progressive disclosure at s=16
        od = arms["ONDEMAND_16"]["tgc"] * 100
        od_loaded = arms["ONDEMAND_16"]["mean_unique_loaded"]
        ax.scatter([16.0], [od], marker="D", s=46, color="#d97706", edgecolor="#78350f",
                   linewidth=0.9, zorder=5, label="On-Demand (load_skill)")
        # Explicit clean callout coordinates per model to guarantee zero overlap
        callout_xy = {
            "haiku55": (5.2, 7.5),
            "gpt6luna": (6.2, 10.5),
            "qwen4": (9.8, 39.5),
            "gemma4": (5.5, 4.5),
        }[slug]
        ax.annotate(
            f"OD: {od:.1f}%\n({od_loaded:.1f} loaded)",
            xy=(16.0, od), xytext=callout_xy,
            fontsize=6.9, color="#92400e", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.85, connectionstyle="arc3,rad=0.08"),
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.94),
        )

        d_adj = r["delta_adj"]["mean"] * 100
        d_od = r["delta_full_minus_ondemand"]["mean"] * 100
        od_tag = "OD collapse" if "COLLAPSE" in r["ondemand_gate"] else "OD parity"
        ax.set_title(MODEL_LABELS[slug], fontweight="bold", pad=6)
        ax.text(
            0.04, 0.96,
            f"$\\Delta_{{\\mathrm{{adj}}}}={d_adj:+.1f}$ pp\n"
            f"FULL$-$OD$={d_od:+.1f}$ pp\n"
            f"({od_tag})",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.set_xticks(sizes)
        ax.set_xlabel("Skills in prompt ($s$)")
        ax.set_ylim(0, 96)

    axes[0].set_ylabel("Task goal completion TGC (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig4_appworld_scaling_od")


def fig5_appworld_noise_and_inversion(res10: dict, res11: dict):
    """Two-panel figure: (a) Multi-turn noise variance ratios vs E4;
    (b) Single-turn vs multi-turn structural inversion (procedural vs specific z-scores + ICC)."""
    slugs = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
    names = [MODEL_LABELS[s] for s in slugs]
    x = np.arange(len(slugs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.65))

    # Panel A: Multi-turn masking noise calibration (Phase 2, K=24, M=30)
    w = 0.19
    e1 = [res11["phase2"]["by_model"][s]["noise_models"]["E1_eq2_bound"]["ratio_to_E4"] for s in slugs]
    e2 = [res11["phase2"]["by_model"][s]["noise_models"]["E2_pooled"]["ratio_to_E4"] for s in slugs]
    e2p = [res11["phase2"]["by_model"][s]["noise_models"]["E2p_plugin"]["ratio_to_E4"] for s in slugs]
    pnull = [res11["phase2"]["by_model"][s]["noise_models"]["planted_null_var"]["ratio_to_E4"] for s in slugs]

    ax1.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0, label="Exact arbiter $E_4$ ($1.0\\times$)")
    ax1.bar(x - 1.5 * w, e1, width=w, color=COLORS["e1"], label="$E_1$: Eq. 2 bound ($1/4$)")
    ax1.bar(x - 0.5 * w, e2, width=w, color=COLORS["e2"], label="$E_2$: pooled $\\bar p(1-\\bar p)$")
    ax1.bar(x + 0.5 * w, e2p, width=w, color=COLORS["e2p"], label="$E_{2p}$: per-task plug-in (free)")
    ax1.bar(x + 1.5 * w, pnull, width=w, color=COLORS["null"], label="Planted-null empirical")
    for xi, v1, v2p, vpn in zip(x, e1, e2p, pnull):
        ax1.text(xi - 1.5 * w, v1 + 0.03, f"{v1:.2f}x", ha="center", va="bottom", fontsize=7.0, color=COLORS["e1"])
        y_lbl = max(v2p, vpn) + 0.04 if vpn > v2p else v2p + 0.03
        ax1.text(xi + 0.5 * w, y_lbl, f"{v2p:.2f}x", ha="center", va="bottom", fontsize=7.0, color=COLORS["e2p"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right")
    ax1.set_ylabel("Noise variance / $E_4$ null variance")
    ax1.set_ylim(0, 1.98)
    ax1.set_title("(a) Multi-turn noise calibration ($E_{2p}$ matches $E_4$ 4/4)", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1)

    # Panel B: Single-turn (SA-10) vs Multi-turn (SA-11) procedural vs specific z-scores
    w2 = 0.20
    s10_spec = [res10["by_model"][s]["signed_mean_c_by_stratum"]["induced"]["z_null"] for s in slugs]
    s10_proc = [res10["by_model"][s]["signed_mean_c_by_stratum"]["procedural"]["z_null"] for s in slugs]
    s11_spec = [res11["phase2"]["by_model"][s]["by_stratum"]["specific"]["z"] for s in slugs]
    s11_proc = [res11["phase2"]["by_model"][s]["by_stratum"]["procedural"]["z"] for s in slugs]

    ax2.axhline(0.0, color="#222222", linewidth=0.8)
    ax2.axhline(2.0, color="#666666", linestyle=":", linewidth=0.9, label="$|z| = 2.0$ bar")
    ax2.axhline(-2.0, color="#666666", linestyle=":", linewidth=0.9)
    ax2.bar(x - 1.5 * w2, s10_spec, width=w2, color="#93c5fd", edgecolor=COLORS["real"], linewidth=0.7,
            label="Single-turn specific (induced)")
    ax2.bar(x - 0.5 * w2, s10_proc, width=w2, color="#fecaca", edgecolor=COLORS["e1"], linewidth=0.7,
            label="Single-turn procedural")
    ax2.bar(x + 0.5 * w2, s11_spec, width=w2, color=COLORS["real"],
            label="Multi-turn specific (app)")
    ax2.bar(x + 1.5 * w2, s11_proc, width=w2, color=COLORS["e1"],
            label="Multi-turn procedural (tpl)")
    for xi, z11s, z11p in zip(x, s11_spec, s11_proc):
        ax2.text(xi + 1.5 * w2, z11p + 0.22, f"{z11p:+.1f}", ha="center", va="bottom",
                 fontsize=7.0, color=COLORS["e1"], fontweight="bold")
        if z11s < 0:
            ax2.text(xi + 0.5 * w2, z11s - 0.25, f"{z11s:.1f}", ha="center", va="top",
                     fontsize=6.9, color=COLORS["real"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12, ha="right")
    ax2.set_ylabel("Stratum mean $C$ $z$-score (vs. $E_4$)")
    ax2.set_ylim(-3.3, 11.4)
    ax2.set_title("(b) Single-turn vs. multi-turn stratum inversion", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig5_appworld_noise_inversion")


def fig6_appworld_live_routing(res11: dict):
    """Two-panel figure: (a) Phase 3 live held-out 8-arm routing (45 unseen test_normal);
    (b) Phase 3b frontier strong-tier L3 + OOD (gpt-6.1-terra vs claude-sonnet-5.6)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.05), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Phase 3 live held-out tournament across 4 core models + pooled mean
    groups = ["Panel\nmean", "Haiku\n5.5", "GPT-6\nLuna", "Qwen4\n35B", "Gemma\n4 31B"]
    gkeys = ["pooled", "haiku55", "gpt6luna", "qwen4", "gemma4"]
    arms_show = [
        ("BARE", "Bare", "#9ca3af"),
        ("ONDEMAND_16", "On-Demand", "#d97706"),
        ("EMBED_ROUTED_6", "Embed-6 (TF-IDF)", "#c44e52"),
        ("FULL_16", "Full-16", "#64748b"),
        ("CAUSAL_PROXY_6", "Causal-Proxy-6", "#7c3aed"),
        ("CAUSAL_SELF_6", "Causal-Self-6", "#1f5a99"),
    ]
    x = np.arange(len(groups))
    w = 0.135
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(arms_show))

    for idx, (arm, lbl, col) in enumerate(arms_show):
        vals = []
        for gk in gkeys:
            if gk == "pooled":
                vals.append(res11["phase3"]["panel_pooled"]["arm_tgc"][arm] * 100)
            else:
                vals.append(res11["phase3"]["by_model"][gk]["arms"][arm]["tgc"] * 100)
        bars = ax1.bar(x + offsets[idx], vals, width=w, color=col, label=lbl, zorder=3)
        if arm == "CAUSAL_SELF_6":
            for xi, v in zip(x, vals):
                ax1.text(xi + offsets[idx], v + 1.4, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=7.0, color=col, fontweight="bold")
        elif arm == "EMBED_ROUTED_6":
            ax1.annotate(
                f"Embed: {vals[0]:.1f}%",
                xy=(x[0] + offsets[idx], vals[0]), xytext=(x[0] - 0.42, 62.0),
                fontsize=6.9, color=col, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.95),
            )

    # Highlight Gemma 4 R1 win (+18.9 pp over Full, +21.1 pp over Proxy)
    ax1.annotate(
        "R1 win: +18.9 pp vs Full,\n+21.1 pp vs Proxy",
        xy=(4 + offsets[-1], 48.9), xytext=(2.85, 67.5),
        fontsize=7.0, color="#1e3a8a", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1f5a99", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#eff6ff", edgecolor="#93c5fd", alpha=0.95),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.4)
    ax1.set_ylabel("Held-out TGC on 45 unseen scenarios (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Live held-out routing tournament (4 core models)", fontweight="bold")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0)

    # Panel B: Phase 3b frontier strong tier (30 hard L3: 18 test_normal + 12 OOD test_challenge)
    f_arms = [
        ("BARE", "Bare"),
        ("LCTRL_16", "L-CTRL"),
        ("FULL_16", "Full-16"),
        ("ONDEMAND_16", "On-Demand"),
        ("EMBED_ROUTED_6", "Embed-6"),
        ("CAUSAL_PROXY_6", "Proxy-6"),
    ]
    xf = np.arange(len(f_arms))
    wf = 0.34
    t_vals = [res11["phase3b"]["by_model"]["gpt61terra"]["overall_30"][a]["tgc"] * 100 for a, _ in f_arms]
    s_vals = [res11["phase3b"]["by_model"]["sonnet56"]["overall_30"][a]["tgc"] * 100 for a, _ in f_arms]
    t_od_load = res11["phase3b"]["by_model"]["gpt61terra"]["overall_30"]["ONDEMAND_16"]["mean_unique_loaded"]
    s_od_load = res11["phase3b"]["by_model"]["sonnet56"]["overall_30"]["ONDEMAND_16"]["mean_unique_loaded"]

    ax2.bar(xf - wf / 2, t_vals, width=wf, color="#1f5a99", label="GPT-6.1 Terra (n=60/arm)")
    ax2.bar(xf + wf / 2, s_vals, width=wf, color="#2a8a56", label="Claude Sonnet 5.6 (n=30/arm)")
    for xi, tv, sv in zip(xf, t_vals, s_vals):
        ax2.text(xi - wf / 2, tv + 1.3, f"{tv:.0f}", ha="center", va="bottom", fontsize=7.0, color="#1f5a99", fontweight="bold")
        ax2.text(xi + wf / 2, sv + 1.3, f"{sv:.0f}", ha="center", va="bottom", fontsize=7.0, color="#14532d", fontweight="bold")
    ax2.annotate(
        f"Collapse (-23.3 pp)\ndespite {t_od_load:.1f} loaded",
        xy=(3 - wf / 2, 48.3), xytext=(1.55, 22.0),
        fontsize=6.9, color="#991b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c44e52", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.95),
    )
    ax2.annotate(
        f"Parity ({s_od_load:.1f} loaded)",
        xy=(3 + wf / 2, 90.0), xytext=(3.15, 102.5),
        fontsize=6.8, color="#14532d", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2a8a56", lw=0.8),
    )
    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl for _, lbl in f_arms], rotation=20, ha="right", fontsize=8.0)
    ax2.set_ylabel("Hard L3 + OOD TGC (30 scenarios, %)")
    ax2.set_ylim(0, 126)
    ax2.set_title("(b) Frontier tier on 30 hard L3 + OOD tasks", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig6_appworld_live_routing")


def main():
    res = json.loads((LANE / "result_sa10.json").read_text())
    off = json.loads((LANE / "result_sa10_offline.json").read_text())
    res11 = json.loads((LANE / "result_sa11.json").read_text())
    fig1_ladder_and_rulers(res)
    fig2_noise_and_icc(res)
    fig3_churn_and_transfer(res, off)
    fig4_appworld_scaling_and_od(res11)
    fig5_appworld_noise_and_inversion(res, res11)
    fig6_appworld_live_routing(res11)


if __name__ == "__main__":
    main()
