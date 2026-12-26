# Task-Conditional Skill Attribution

**Code, data, and full rollout archive for:**
*Task-Conditional Skill Attribution: Content Lift, Noise Calibration, On-Demand Collapse, and Live Causal Routing Across Single-Turn and Multi-Turn Agents* (Adam Noonan, 2026)

- **Zenodo Concept DOI (all versions):** [https://doi.org/10.5281/zenodo.25642555](https://doi.org/10.5281/zenodo.25642555)
- **Zenodo Preprint v2 (OSS-Fuzz + AppWorld):** [https://doi.org/10.5281/zenodo.25666531](https://doi.org/10.5281/zenodo.25666531)
- **Zenodo Preprint v1 (OSS-Fuzz only):** [https://doi.org/10.5281/zenodo.25642556](https://doi.org/10.5281/zenodo.25642556)
- **Paper PDF (Version 2 — OSS-Fuzz + AppWorld):** [`paper/skill-attribution-paper.pdf`](./paper/skill-attribution-paper.pdf)

---

## Summary of results

Across **48,436 clean rollouts** (zero API errors, **36/36 pre-registered preconditions passed**) spanning **six models from four labs and two capability tiers** (`claude-haiku-5.5`, `claude-sonnet-5.6`, `gpt-6-luna`, `gpt-6.1-terra`, `qwen4-35b-a3b`, `gemma-4-31b-it`) on two benchmarks:
- **Study 1 (Single-turn OSS-Fuzz build-log classification):** 36,480 Phase 2 + 2,416 discarded Phase 1 screening rollouts (80 unseen logs, 26 diagnostic skills, 28/28 preconditions).
- **Study 2 (Multi-turn AppWorld interactive Python-REPL coding):** 9,540 trajectories across 87 independent scenarios (16 `train`-induced skills, 6 models including 30 hard L3 + OOD `test_challenge` scenarios, 8/8 preconditions).

### Five headline findings

1. **Length-controlled content lift across both regimes (Tables 2 & 6, Figs. 1 & 4):** Real skill content beats token-matched irrelevant skill rulers (`L-CTRL`) on 4/4 core models in Study 1 (`+21.9` to `+30.9 pp`, panel `+28.41 pp [+21.03, +35.94]`) and Study 2 Phase 1 (`+18.9` to `+64.4 pp`, pooled `+35.0 pp`, cutting `$/solve` `2.6×–5.5×`; Phase 3 held-out panel `+25.83 pp [+19.44, +32.22]`), while `L-CTRL` exposes opposite-signed abstention drift (`+11.75 pp [+2.38, +21.62]` between Haiku 5.5 and Gemma 4).
2. **Scaling dissociation & dual-mode on-demand collapse (Tables 3, 6 & 9, Figs. 1, 4 & 6b):** Single-turn prompts saturate concavely (3/4 models, panel `c_prop = −0.233`), whereas multi-turn coding scales linearly (4/4 additive). On-demand progressive disclosure (`load_skill`) collapses on **4 of 6 models** via two separate mechanisms: mid-tier abandonment (`haiku55`, `qwen4`, `gemma4`) and frontier tool-call disruption (`gpt-6.1-terra` drops `−23.3 pp [−36.7, −11.7]` below `FULL_16` despite loading `6.77/16` skills, doubling `$/solve`), while `gpt-6-luna` and `claude-sonnet-5.6` (`90.0%`) match full injection.
3. **Free `E_2p` noise fix & single-turn vs. multi-turn structural inversion (Tables 4 & 7, Figs. 2 & 5):** ASSAY's worst-case `Var ≤ 1/4` bound over-subtracts variance by `1.36×–3.75×` on 8/8 masking runs and pins `ICC = 1.0000`. The free per-task plug-in `E_2p` matches Monte Carlo null calibration (`E_4`) to **`0.997×–1.014×`** on all 8/8 runs, revealing an inversion from single-turn domain-specific dominance (`ICC 0.029–0.117`, procedural null) to multi-turn procedural workflow dominance (`ICC 0.385–1.000`, procedural `z = +2.95..+6.62`).
4. **Live held-out causal routing beats embeddings and on-demand (Table 8, Fig. 6a):** On 45 unseen AppWorld `test_normal` scenarios, `CAUSAL_SELF_6` (`51.4%`) ties `FULL_16` (`50.3%`, `+1.11 pp [−4.72, +7.22]`) while beating zero-shot TF-IDF embedding routing (`31.9%`) by **`+19.44 pp [+12.22, +26.67]`** and on-demand loading (`26.9%`) by **`+24.44 pp [+19.44, +29.44]`**.
5. **Cross-family transfer & its live sign-flip boundary (Tables 7 & 8, Figs. 3 & 6a):** Skill values transfer when signs align (`r = 0.46–0.79` single-turn; multi-turn `r = 0.74–0.76` between Qwen4 and GPT-6 Luna / Haiku 5.5), yet fail live under model-specific sign flips: on Gemma 4, `app-01-auth-credentials` flips from `+0.183` (Qwen4) to `−0.097` (specific stratum `z = −2.08`), so `CAUSAL_SELF_6` (`48.9%`) beats both `FULL_16` (`30.0%`, `+18.89 pp`) and Qwen4 `CAUSAL_PROXY_6` (`27.8%`, **`+21.11 pp [+7.78, +34.44]`**, `p = 0.0034`).

---

## Reproduce everything offline ($0, ~45 seconds)

All **48,436** clean rollout records (`data/rollouts_sa10_*.jsonl` + `data/rollouts_sa11_p*.jsonl`), locked substrates, and committed outputs (`*_RESULTS.txt`) are included in this repository. Only `numpy`, `matplotlib`, and `pytest` are required (no API keys and no AppWorld installation required for offline verification).

```bash
# 1. Verify all 48,436 rollouts (0 errors, exact counts), 36/36 preconditions, and golden numbers
uv run --with numpy --with pytest pytest -q

# 2. Section 2: ASSAY simulation audit (H >= 0.40, tau_retire, K vs M budget)
uv run --with numpy python audit/audit.py

# 3. Study 1 (Section 3): recompute all OSS-Fuzz 4-model panel tables from raw Phase 2 rollouts
uv run --with numpy python panel/panel.py

# 4. Study 1 (Section 3.3): recompute churn, L-CTRL label shifts, and LOMO proxy transfer
uv run --with numpy python churn_transfer/churn_transfer.py

# 5. Study 2 (Section 4): recompute all AppWorld multi-turn tables (Phases 1-3b) from raw rollouts
uv run --with numpy python multi_turn/multi_turn.py

# 6. Rebuild all 6 paper figures + Zenodo v2 hero preview (vector PDF + PNG)
uv run --with numpy --with matplotlib python figures/build_figures.py
uv run --with numpy --with matplotlib python figures/build_hero.py

# 7. Rebuild the v2 paper PDF (requires pdflatex)
cd paper && pdflatex skill-attribution-paper.tex && pdflatex skill-attribution-paper.tex && pdflatex skill-attribution-paper.tex
```

Each claim directory holds its committed output (`audit/audit_RESULTS.txt`, `panel/panel_RESULTS.txt`, `churn_transfer/churn_transfer_RESULTS.txt`, `multi_turn/multi_turn_RESULTS.txt`) for direct diffing.

## Licence

MIT for all code, analysis, and text in this repository (see [`LICENSE`](./LICENSE)). The underlying OSS-Fuzz build-log corpus is Apache-2.0 from Nourry et al. (TOSEM 2025, `doi:10.1145/3688842`); AppWorld is Apache-2.0 from Trivedi et al. (ACL 2024, `arXiv:2407.18901`).
