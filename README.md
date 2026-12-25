# Task-Conditional Skill Attribution

**Code, data, and full rollout archive for:**
*Task-Conditional Skill Attribution: Content Lift, Length Rulers, Saturation, and Noise Calibration Across Four Language Model Families* (Adam Noonan, 2026)

- **Zenodo Preprint (v1):** [https://doi.org/10.5281/zenodo.25642556](https://doi.org/10.5281/zenodo.25642556) ([record](https://zenodo.org/records/25642556))
- **Zenodo Concept DOI (all versions):** [https://doi.org/10.5281/zenodo.25642555](https://doi.org/10.5281/zenodo.25642555)
- **Paper PDF:** [`paper/skill-attribution-paper.pdf`](./paper/skill-attribution-paper.pdf)

---

## Summary of results

Across **36,480 controlled Phase 2 rollouts** (plus 2,416 discarded Phase 1 screening rollouts, zero API failures, 28/28 pre-registered preconditions passed) on 80 unseen OSS-Fuzz failing build logs with 26 diagnostic skills across Anthropic `claude-haiku-5.5`, OpenAI `gpt-6-luna`, Qwen `qwen4-35b-a3b`, and Google `gemma-4-31b-it`:

1. **Content lift & length rulers (Table 2, Fig. 1):** Real skill content beats 26 token-matched irrelevant troubleshooting skills (`L-CTRL`) by **+21.9 to +30.9 pp** across all four labs (panel mean `+28.41 pp`, 95% CI `[+21.03, +35.94]`), while the irrelevant ruler exposes opposite-signed abstention shifts (`+6.88 pp [+0.50, +13.63]` on Haiku 5.5 vs `−4.88 pp [−10.38, +0.38]` on Gemma 4; paired contrast `+11.75 pp [+2.38, +21.62]`).
2. **Concave saturation over superadditivity (Table 3, Fig. 1):** Nested permutation prefix ladders (`s ∈ {0, 6, 13, 20, 26}`) are strictly concave on 3/4 models (panel `c_prop = −0.233 [−0.333, −0.137]`, `c_logit = −1.350 [−1.843, −0.893]`), linear on 1/4, and convex on 0/4, exposing how mid-curve OLS tangent extrapolation mimics superadditivity when intermediate ladder rungs are absent.
3. **Masking-noise calibration & free per-task plug-in `E_2p` (Table 4, Fig. 2):** ASSAY's Eq. 2 worst-case `Var ≤ 1/4` bound over-subtracts masking variance by **2.04×–3.75×**, pinning `ICC_skill = 1.0000` on all four models. Replacing `1/4` with the free per-task plug-in `E_2p = (1/M) Σ p̂_i(1 − p̂_i)` matches the Monte Carlo null arbiter (`E_4`) to **1.00×–1.01×** and recovers calibrated `ICC_skill ∈ [0.029, 0.117]`.
4. **Task-conditional churn & cross-family transfer (Section 5, Fig. 3):** `88%–97%` of real skill signal is task-conditional; skills near zero global mean hide cross-family reproducible help/hurt flips (e.g., `induced-04`: `+52.1 pp` on target logs vs down to `−21.9 pp` across 8 others, cross-model `r = 0.57`), yet skill effects transfer strongly across independent labs (`r = 0.46–0.79` on skill means; `r = 0.36–0.57` across all 2,080 cells).

All empirical claims apply to single-turn, in-context diagnostic classification under a fixed prompt harness; multi-turn agent trajectories and live routed rollouts remain open work.

---

## Reproduce everything offline ($0, ~30 seconds)

All **38,896** clean rollout records (`data/rollouts_sa10_*.jsonl`), locked substrates, and committed outputs (`*_RESULTS.txt`) are included in this repository. Only `numpy`, `matplotlib`, and `pytest` are required.

```bash
# 1. Verify rollout integrity (0 errors, exact counts), split disjointness, and golden numbers
uv run --with numpy --with pytest pytest -q

# 2. Claim 1 (Section 2): ASSAY simulation audit (H >= 0.40, tau_retire, K vs M budget)
uv run --with numpy python audit/audit.py

# 3. Claims 1–3 (Sections 3–4): recompute all 4-model panel tables from raw Phase 2 rollouts
uv run --with numpy python panel/panel.py

# 4. Claim 4 (Section 5): recompute churn, L-CTRL label shifts, and cross-family proxy transfer
uv run --with numpy python churn_transfer/churn_transfer.py

# 5. Rebuild all paper figures (vector PDF + PNG)
uv run --with numpy --with matplotlib python figures/build_figures.py

# 6. Rebuild the paper PDF (requires pdflatex)
cd paper && pdflatex skill-attribution-paper.tex && pdflatex skill-attribution-paper.tex
```

Each claim script has its committed output alongside it (`audit/audit_RESULTS.txt`, `panel/panel_RESULTS.txt`, `churn_transfer/churn_transfer_RESULTS.txt`) so you can diff your run directly against ours.

### Reconstructing the raw OSS-Fuzz build-log corpus (optional, ~1.5 GB)

The underlying 677 human-annotated OSS-Fuzz failing build logs are publicly released under Apache-2.0 by Nourry et al. (TOSEM 2025, `doi:10.1145/3688842`) and can be reconstructed verbatim:

```bash
python data/corpus/fetch_logs.py
```

## Licence

MIT for all code, analysis, and text in this repository (see [`LICENSE`](./LICENSE)). The underlying OSS-Fuzz build-log corpus and root-cause labels are Apache-2.0 from Nourry et al. (2025) (see [`data/corpus/ossfuzz-LICENSE`](./data/corpus/ossfuzz-LICENSE)).
