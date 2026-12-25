"""Generate publication-grade figures for the Task-Conditional Skill Attribution paper.

    uv run --with numpy --with matplotlib python figures/build_figures.py

Reads ONLY committed experiment artifacts (data/result_sa10.json, data/result_sa10_offline.json,
data/sa10_substrate.json, data/rollouts_sa10_*.jsonl) and emits vector PDFs + 200-DPI PNG previews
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
DATA = ROOT / "data"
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


def main():
    res = json.loads((DATA / "result_sa10.json").read_text())
    off = json.loads((DATA / "result_sa10_offline.json").read_text())
    fig1_ladder_and_rulers(res)
    fig2_noise_and_icc(res)
    fig3_churn_and_transfer(res, off)


if __name__ == "__main__":
    main()
