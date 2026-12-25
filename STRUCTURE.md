# Structure — task-conditional-skill-attribution

**Kind: artifact (public proof).**

## The one rule

> **Everything here runs for a stranger, from a clean checkout, with zero API calls required.**

This repository is the standalone public verification and reproduction package for the preprint
*Task-Conditional Skill Attribution: Content Lift, Length Rulers, Saturation, and Noise
Calibration Across Four Language Model Families* (Zenodo concept DOI
`10.5281/zenodo.25642555`).

## Layout (organized by claim)

```
audit/           Claim 1 (Section 2): analytic & simulation audit of ASSAY (H, tau_retire, K vs M)
                 audit.py + committed audit_RESULTS.txt
panel/           Claims 1–3 (Sections 3–4): 4-model panel analysis from raw Phase 2 rollouts
                 panel.py + run_sa10.py + committed panel_RESULTS.txt
churn_transfer/  Claim 4 (Section 5): task-level churn, concentration, L-CTRL mechanism, LOMO transfer
                 churn_transfer.py + committed churn_transfer_RESULTS.txt
data/            Locked substrates, chains, result JSONs, all 38,896 clean rollout records,
                 and data/corpus/ (Apache-2.0 OSS-Fuzz corpus reconstruction script + manifest)
figures/         Vector PDF + PNG figure generator (build_figures.py, build_hero.py) and outputs
paper/           Self-contained LaTeX source and compiled PDF
tests/           Stranger-runnable rollout integrity and golden-number tests
```

Every claim directory pairs its executable Python script with its committed `*_RESULTS.txt`
output so a reader can re-run any analysis offline and diff their output against ours.
