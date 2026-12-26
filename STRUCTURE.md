# Structure — task-conditional-skill-attribution

**Kind: artifact (public proof).**

## The one rule

> **Everything here runs for a stranger, from a clean checkout, with zero API calls required.**

This repository is the standalone public verification and reproduction package for the preprint
*Task-Conditional Skill Attribution: Content Lift, Noise Calibration, On-Demand Collapse, and
Live Causal Routing Across Single-Turn and Multi-Turn Agents* (Version 2; Zenodo concept DOI
`10.5281/zenodo.25642555`).

## Layout (organized by claim)

```
audit/           Section 2: analytic & simulation audit of ASSAY (H, tau_retire, K vs M)
                 audit.py + run_sa07.py + committed audit_RESULTS.txt
panel/           Study 1 (Section 3): OSS-Fuzz 4-model panel tables from 36,480 raw rollouts
                 panel.py + run_sa10.py + committed panel_RESULTS.txt
churn_transfer/  Study 1 (Section 3.3): task-level churn, L-CTRL label shifts, LOMO transfer
                 churn_transfer.py + committed churn_transfer_RESULTS.txt
multi_turn/      Study 2 (Section 4): AppWorld 6-model multi-turn study from 9,540 raw rollouts
                 multi_turn.py + analyse_sa11.py + run_sa11.py + committed multi_turn_RESULTS.txt
data/            Locked substrates, skill libraries, result JSONs, all 48,436 clean rollout
                 records (38,896 OSS-Fuzz + 9,540 AppWorld), train scenario list, and
                 data/corpus/ (Apache-2.0 OSS-Fuzz reconstruction script + manifest)
figures/         Vector PDF + PNG figure generators (build_figures.py, build_hero.py) and
                 all 6 paper figures + 01_hero.png
paper/           Self-contained LaTeX source and compiled v2 PDF (17 pages)
tests/           Stranger-runnable rollout integrity, negative-control, and golden-number tests
```

Every claim directory pairs its executable Python script with its committed `*_RESULTS.txt`
output so a reader can re-run any analysis offline and diff their output against ours.
