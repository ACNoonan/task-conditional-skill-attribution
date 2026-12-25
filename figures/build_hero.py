#!/usr/bin/env python3
"""Generate the Zenodo preview hero image (2400x1260, 1.905:1) from SA-10 results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_PATH = ROOT / "data" / "result_sa10.json"
OUT_PNG = ROOT / "figures" / "01_hero.png"

MODELS = [
    ("haiku55", "Haiku 5.5"),
    ("gpt6luna", "GPT-6 Luna"),
    ("qwen4", "Qwen4 35B"),
    ("gemma4", "Gemma 4"),
]

NAVY = "#0f172a"
SLATE = "#475569"
MUTED = "#64748b"
BLUE = "#1d5fa7"
BLUE_LIGHT = "#93b4d8"
RED = "#c0392b"
RED_SOFT = "#e6b8b3"
GRID = "#e2e8f0"


def r1(v: float) -> float:
    import math
    return math.floor(v * 10.0 + 0.5 + 1e-9) / 10.0 if v >= 0 else -math.floor(-v * 10.0 + 0.5 + 1e-9) / 10.0


def main():
    data = json.loads(RES_PATH.read_text())
    labels = [lbl for _, lbl in MODELS]
    d_adj = [r1(data["by_model"][k]["delta_adj"]["mean"] * 100.0) for k, _ in MODELS]
    icc_e1 = [data["by_model"][k]["icc_by_stratum"]["all"]["E1"]["icc"] for k, _ in MODELS]
    icc_e2p = [data["by_model"][k]["icc_by_stratum"]["all"]["E2p"]["icc"] for k, _ in MODELS]
    panel_d_adj = sum(data["by_model"][k]["delta_adj"]["mean"] * 100.0 for k, _ in MODELS) / len(MODELS)
    icc_min = min(icc_e2p)
    icc_max = max(icc_e2p)
    tc_lo = round((1.0 - icc_max) * 100)
    tc_hi = round((1.0 - icc_min) * 100)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": SLATE,
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(12.0, 6.3), dpi=200, facecolor="white")

    # Left-side editorial copy
    fig.text(
        0.048, 0.885,
        "TASK-CONDITIONAL SKILL ATTRIBUTION",
        fontsize=12.0, fontweight="bold", color=BLUE,
        ha="left", va="top",
    )
    fig.text(
        0.048, 0.785,
        "An agent skill does not have\none value across tasks.",
        fontsize=23.5, fontweight="bold", color=NAVY,
        ha="left", va="top", linespacing=1.24,
    )
    fig.text(
        0.048, 0.545,
        f"Across 36,480 rollouts and four LLM families,\n"
        f"26 diagnostic skills beat token-matched irrelevant\n"
        f"rules by +{panel_d_adj:.1f} pp, yet {tc_lo}–{tc_hi}% of signal is task-specific.",
        fontsize=13.5, color=SLATE,
        ha="left", va="top", linespacing=1.48,
    )
    fig.text(
        0.048, 0.285,
        "Naive noise bounds pin estimated ICC at 1.00 everywhere.",
        fontsize=12.8, color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.048, 0.222,
        f"A free per-task plug-in recovers true ICC = {icc_min:.2f}–{icc_max:.2f}.",
        fontsize=13.0, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.048, 0.068,
        "Adam Noonan  ·  4 LLM families, 80 OSS-Fuzz tasks  ·  Preprint v1 (Dec 2026)",
        fontsize=10.2, color=MUTED, ha="left", va="bottom",
    )

    # Subtle vertical divider
    fig.add_artist(plt.Line2D([0.548, 0.548], [0.08, 0.90], color=GRID, linewidth=1.2))

    # Right top panel: Length-controlled content lift (Delta_adj)
    ax1 = fig.add_axes([0.620, 0.555, 0.340, 0.295])
    x = np.arange(len(labels))
    bars1 = ax1.bar(x, d_adj, width=0.50, color=BLUE, zorder=3)
    ax1.axhline(0, color=SLATE, linewidth=0.9, zorder=2)
    ax1.set_ylim(0, 41)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.6, color=NAVY)
    ax1.set_yticks([0, 15, 30])
    ax1.set_yticklabels(["0", "+15", "+30 pp"], fontsize=9.0, color=MUTED)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="x", length=0, pad=5)
    ax1.tick_params(axis="y", length=0, pad=6)
    ax1.set_title(
        "Real skills vs. token-matched irrelevant controls",
        fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=12,
    )
    for bar, val in zip(bars1, d_adj):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.3,
            f"+{val:.1f}",
            ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=NAVY,
        )

    # Right bottom panel: Naive E1 vs calibrated E2p ICC_skill
    ax2 = fig.add_axes([0.620, 0.140, 0.340, 0.280])
    w = 0.34
    b_e1 = ax2.bar(x - w / 2, icc_e1, width=w, color=RED_SOFT, edgecolor=RED, linewidth=0.9,
                   label=r"Naive ASSAY bound ($E_1$)", zorder=3)
    b_e2p = ax2.bar(x + w / 2, icc_e2p, width=w, color=BLUE,
                    label=r"Calibrated plug-in ($E_{2p}$)", zorder=3)
    ax2.set_ylim(0, 1.24)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.6, color=NAVY)
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=9.0, color=MUTED)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="x", length=0, pad=5)
    ax2.tick_params(axis="y", length=0, pad=6)
    ax2.set_title(
        r"Estimated task-invariant share ($\mathrm{ICC}_{\mathrm{skill}}$)",
        fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=12,
    )
    for bar in b_e1:
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, 1.03, "1.00",
            ha="center", va="bottom", fontsize=8.8, color=RED, fontweight="bold",
        )
    for bar, val in zip(b_e2p, icc_e2p):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, val + 0.04, f"{val:.2f}",
            ha="center", va="bottom", fontsize=9.6, color=BLUE, fontweight="bold",
        )
    ax2.legend(
        frameon=False, fontsize=8.8, loc="upper center",
        bbox_to_anchor=(0.5, -0.18), ncol=2,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
