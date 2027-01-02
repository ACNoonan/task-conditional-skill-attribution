# What Agent Skill Libraries Actually Measure (Version 3)

**Code, five-check audit library, blind audit reports, and 82,428 clean rollout records for:**
*What Agent Skill Libraries Actually Measure: Five Evaluation Confounds, a Five-Check Audit Battery, and Plain-Prompt Baselines* (Adam Noonan, 2027)

- **Zenodo Concept DOI (all versions):** [https://doi.org/10.5281/zenodo.25642555](https://doi.org/10.5281/zenodo.25642555)
- **Zenodo Preprint v2 (superseded claims documented in v3 Table 1):** [https://doi.org/10.5281/zenodo.25666531](https://doi.org/10.5281/zenodo.25666531)
- **Zenodo Preprint v1 (OSS-Fuzz only):** [https://doi.org/10.5281/zenodo.25642556](https://doi.org/10.5281/zenodo.25642556)
- **Paper PDF (Version 3 — 82,428 rollouts):** [`paper/skill-attribution-paper.pdf`](./paper/skill-attribution-paper.pdf)

---

## Summary of Version 3

Version 3 transparently documents how blind cross-family audits and follow-up experiments (`SA-12`, `SA-13`, `SA-15`, `SA-16`, `SA-17`) overturned every task-specific attribution claim in Version 2 while confirming its aggregate library-versus-decoy lift and noise calibration fix, exposing **five evaluation confounds** across **82,428 clean rollouts** (`79,732` main experimental + `2,696` pilot/screen/loadcheck rollouts; six models from four labs; OSS-Fuzz, AppWorld, and SkillsBench):

1. **Noise-floor inflation & winner's curse (`skill_audit.py` Checks 1 & 5):** Worst-case `1/4` bounds (`E_1`) inflate masking noise `1.35×–3.73×` across all 8 masking runs; free per-task `E_2p` matches Monte Carlo `E_4` within `0.998×–1.013×`. Correlated Wilson winner intervals (`wilson_winner_ci`) and `m`-out-of-`N` bias estimates guard against post-selection inflation.
2. **Shared-mask cross-model artifacts (`skill_audit.py` Check 2):** Sharing one mask matrix manufactured phantom placebo correlation `r = 0.380 [0.341, 0.425]` on random columns absent from every prompt in `SA-10` (and fake `+8.15 pp` offline routing headroom in `SA-12`), whereas `SA-11` P2 showed `0.008 [-0.027, 0.041]`. Independent per-`(model, task)` orthogonal designs (`SA-13`) drove placebo correlation to `0.008 [-0.019, 0.035]`.
3. **Answer and label leakage (`skill_audit.py` Check 3):** In `SA-13`, 16/19 skills named gold OSS-Fuzz labels, an input-blind label-vote rule scored `r = 0.578` at `0.000` placebo, and removing the 63 matching cells dropped agreement from `0.437` to `0.133 [0.092, 0.191]` (blind audit) and `0.065 [0.020, 0.104]` (zero-bleed masked double-centring).
4. **Under-specified baselines, fixed-set routing, and plain-prompt baselines (`SA-11`, `SA-15`, `SA-17`):**
   - `SA-11` "causal routing" reduced to a constant template set (`CAUSAL_SELF_6 − GLOBAL_TOP_6 = +0.6 pp [-3.9, 5.3]`).
   - `SA-15` matched minus mismatched app skills was null (`-0.21 pp [-3.96, 3.75]`), while `FULL` still beat `BASE+` by `+15.62 pp [11.25, 20.00]`.
   - `SA-17` (5,232 fresh episodes, zero cached errors, blind Claude Opus audited on both pools): six AppWorld-specific instruction paragraphs as plain bullets (`GEN-TEXT`) added `+14.41 pp [8.05, 20.97]` (`+9.04 [1.41, 16.67]` without `qwen4`) on 59 fresh off-library scenarios (confirmatory verdict `PROMPT-TEXT`: `FULL − GEN-TEXT = +1.91 pp [-3.39, 7.42]` pooled, `+3.39 [-2.54, 9.89]` without `qwen4`, gains concentrated in Gmail tasks) and `+11.46 pp [7.08, 16.25]` (`+12.22 [6.94, 17.78]` without `qwen4`) on `SA-15`'s 60 core-app scenarios (exploratory `PARTIAL-OR-UNBOUNDED`: `FULL − GEN-TEXT = +4.17 [0.00, 8.33]` pooled driven by floored `qwen4`, `+0.56 [-5.00, 5.83]` without `qwen4`). Skill packaging (`GEN-SKILL − GEN-TEXT`) showed no pooled difference (`+1.48` and `+1.04 pp`).
5. **On-demand degradation & control-arm non-loading (`SA-11`, `SA-16`):** On-demand disclosure lowered success below always-on on 4/6 models in AppWorld (load collapse `<10%` on `gemma4`) and caused `0/6` loads on both models under whole-folder `SWAPPED` controls in SkillsBench (`5/6` under metadata-preserving `SWAPBODY`).

---

## Reproduce offline ($0)

```bash
# 1. Run full offline verification suite (all 82,428 rollouts, 0 errors, skill_audit checks, SA-17 golden numbers)
uv run --with numpy --with pytest pytest -q

# 2. Replay the five-check audit battery directly on committed rollouts (data/)
uv run --with numpy python skill_audit/skill_audit.py --replay --out /tmp/audit_check.json

# 3. Rebuild all 5 v3 figures (vector PDF + PNG)
uv run --with numpy --with matplotlib python figures/build_figures_v3.py
```

## Layout

- `skill_audit/` — Standalone five-check audit library (`skill_audit.py`) and committed `result_skill_audit.json`
- `plain_prompt/` — `SA-12`, `SA-13`, `SA-15`, and `SA-17` builders, runners, and frozen scorers
- `audits/` — Verbatim blind cross-family audit reports (`SA-11`, `SA-13`, `SA-15`, `SA-17` pre-flight/main/Option B, and v3 two-reviewer manuscript audit)
- `data/` — Locked substrates, result JSONs, and all 82,428 clean rollout records
- `figures/` — Vector PDF + PNG figure scripts and rendered figures
- `paper/` — Self-contained v3 LaTeX source and compiled 15-page PDF
- `tests/` — Clean-checkout offline verification tests

## Licence

MIT for all code, analysis, and text (see [`LICENSE`](./LICENSE)). OSS-Fuzz build-log corpus is Apache-2.0 (Nourry et al., TOSEM 2025); AppWorld is Apache-2.0 (Trivedi et al., ACL 2024).
