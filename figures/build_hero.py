#!/usr/bin/env python3
"""Generate the Zenodo v2 preview hero image (2400x1260, 1.905:1) from SA-10 + SA-11 results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANE = ROOT / "data"
RES10_PATH = LANE / "result_sa10.json"
RES11_PATH = LANE / "result_sa11.json"
OUT_PNG = Path(__file__).resolve().parent / "01_hero.png"

NAVY = "#0f172a"
SLATE = "#475569"
MUTED = "#64748b"
BLUE = "#1d5fa7"
GREEN = "#1f7a4c"
AMBER = "#d97706"
RED = "#c0392b"
GRID = "#e2e8f0"


def main():
    res10 = json.loads(RES10_PATH.read_text())
    res11 = json.loads(RES11_PATH.read_text())

    pooled = res11["phase3"]["panel_pooled"]["arm_tgc"]
    d_embed = res11["phase3"]["panel_pooled"]["CAUSAL_SELF_6_minus_EMBED_ROUTED_6"]["mean"] * 100
    d_od = res11["phase3"]["panel_pooled"]["CAUSAL_SELF_6_minus_ONDEMAND_16"]["mean"] * 100
    total_rollouts = 36480 + 2416 + res11["total_episodes"]  # 48,436

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": SLATE,
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(12.0, 6.3), dpi=200, facecolor="white")

    # Left-side editorial copy
    fig.text(
        0.045, 0.895,
        "TASK-CONDITIONAL SKILL ATTRIBUTION  ·  V2",
        fontsize=11.5, fontweight="bold", color=BLUE,
        ha="left", va="top",
    )
    fig.text(
        0.045, 0.805,
        "Causal skill routing beats\nembeddings and on-demand\nloading live.",
        fontsize=22.5, fontweight="bold", color=NAVY,
        ha="left", va="top", linespacing=1.22,
    )
    fig.text(
        0.045, 0.495,
        f"Across {total_rollouts:,} clean rollouts, 6 models, 4 labs, and\n"
        f"2 benchmarks (single-turn OSS-Fuzz + multi-turn AppWorld),\n"
        f"calibrated causal routing beats lexical embeddings by +{d_embed:.1f} pp\n"
        f"and on-demand loading by +{d_od:.1f} pp on unseen scenarios.",
        fontsize=12.4, color=SLATE,
        ha="left", va="top", linespacing=1.46,
    )
    fig.text(
        0.045, 0.235,
        "Free E2p fixes ASSAY's 1.4–3.8x noise bias on 8/8 runs.",
        fontsize=12.0, color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.045, 0.172,
        "On-demand disclosure collapses on 4/6 models (incl. frontier).",
        fontsize=12.0, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.045, 0.062,
        "Adam Noonan  ·  OSS-Fuzz (38,896) + AppWorld (9,540)  ·  Preprint v2 (Dec 2026)",
        fontsize=9.8, color=MUTED, ha="left", va="bottom",
    )

    fig.add_artist(plt.Line2D([0.535, 0.535], [0.07, 0.91], color=GRID, linewidth=1.2))

    # Right top panel: Phase 3 live held-out routing pooled across 4 core models
    ax1 = fig.add_axes([0.585, 0.555, 0.375, 0.305])
    arms = [
        ("BARE", "Bare", "#94a3b8"),
        ("LCTRL_16", "L-CTRL", "#cbd5e1"),
        ("ONDEMAND_16", "On-Demand", AMBER),
        ("EMBED_ROUTED_6", "Embed-6", RED),
        ("FULL_16", "Full-16", "#475569"),
        ("CAUSAL_SELF_6", "Causal-6", BLUE),
    ]
    x1 = np.arange(len(arms))
    v1 = [pooled[k] * 100 for k, _, _ in arms]
    c1 = [col for _, _, col in arms]
    bars1 = ax1.bar(x1, v1, width=0.58, color=c1, zorder=3)
    ax1.set_ylim(0, 66)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=8.4, color=NAVY)
    ax1.set_yticks([0, 25, 50])
    ax1.set_yticklabels(["0", "25", "50%"], fontsize=8.5, color=MUTED)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID, zorder=0)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.tick_params(axis="both", length=0, pad=5)
    ax1.set_title(
        "AppWorld held-out TGC (4-model mean, 45 tasks)",
        fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=11,
    )
    for bar, val, (_, _, col) in zip(bars1, v1, arms):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=8.5,
            fontweight="bold" if col in (BLUE, RED, AMBER) else "normal",
            color=NAVY if col != RED else RED,
        )

    # Right bottom panel: Dual-mode On-Demand collapse across all 6 models (Full-16 vs On-Demand)
    ax2 = fig.add_axes([0.585, 0.135, 0.375, 0.285])
    m6 = [
        ("Haiku\n5.5", res11["phase3"]["by_model"]["haiku55"]["arms"]["FULL_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["haiku55"]["arms"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["haiku55"]["arms"]["ONDEMAND_16"]["mean_unique_loaded"]),
        ("Qwen4\n35B", res11["phase3"]["by_model"]["qwen4"]["arms"]["FULL_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["qwen4"]["arms"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["qwen4"]["arms"]["ONDEMAND_16"]["mean_unique_loaded"]),
        ("Gemma\n4", res11["phase3"]["by_model"]["gemma4"]["arms"]["FULL_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["gemma4"]["arms"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["gemma4"]["arms"]["ONDEMAND_16"]["mean_unique_loaded"]),
        ("GPT-6\nLuna", res11["phase3"]["by_model"]["gpt6luna"]["arms"]["FULL_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["gpt6luna"]["arms"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3"]["by_model"]["gpt6luna"]["arms"]["ONDEMAND_16"]["mean_unique_loaded"]),
        ("GPT-6.1\nTerra*", res11["phase3b"]["by_model"]["gpt61terra"]["overall_30"]["FULL_16"]["tgc"] * 100,
         res11["phase3b"]["by_model"]["gpt61terra"]["overall_30"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3b"]["by_model"]["gpt61terra"]["overall_30"]["ONDEMAND_16"]["mean_unique_loaded"]),
        ("Sonnet\n5.6*", res11["phase3b"]["by_model"]["sonnet56"]["overall_30"]["FULL_16"]["tgc"] * 100,
         res11["phase3b"]["by_model"]["sonnet56"]["overall_30"]["ONDEMAND_16"]["tgc"] * 100,
         res11["phase3b"]["by_model"]["sonnet56"]["overall_30"]["ONDEMAND_16"]["mean_unique_loaded"]),
    ]
    x2 = np.arange(len(m6))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, [r[1] for r in m6], width=w2, color=BLUE, label="Full-16 (always-on)", zorder=3)
    ax2.bar(x2 + w2 / 2, [r[2] for r in m6], width=w2, color=AMBER, label="On-Demand (load_skill; # loaded)", zorder=3)
    for xi, (_, vf, vo, ld) in enumerate(m6):
        ax2.text(xi + w2 / 2, vo + 2.2, f"{ld:.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#92400e", fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in m6], fontsize=7.9, color=NAVY)
    ax2.set_yticks([0, 50, 100])
    ax2.set_yticklabels(["0", "50", "100%"], fontsize=8.5, color=MUTED)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID, zorder=0)
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(axis="both", length=0, pad=4)
    ax2.set_title(
        "On-demand collapse across 6 models (*30 hard L3 + OOD)",
        fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=11,
    )
    ax2.legend(frameon=False, fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
