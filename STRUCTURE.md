# Structure — task-conditional-skill-attribution

**Kind: artifact (public proof).**

## The one rule

> **Everything here runs for a stranger, from a clean checkout, with zero API calls required.**

This repository is the standalone public verification and reproduction package for the preprint
*What Agent Skill Libraries Actually Measure: Five Evaluation Confounds, a Five-Check Audit Battery,
and Plain-Prompt Baselines* (Version 3; Zenodo concept DOI `10.5281/zenodo.25642555`).

## Layout (organized by claim)

```
skill_audit/     Standalone five-check audit battery (skill_audit.py), result_skill_audit.json,
                 and committed skill_audit_RESULTS.txt
plain_prompt/    SA-12, SA-13, SA-15, SA-17 offline scorers + committed plain_prompt_RESULTS.txt
                 (plus archived live runners/substrate builders requiring OpenRouter/AppWorld)
preregistrations/ Sanitized pre-registration cards (SA-10.md through SA-17.md)
audits/          Verbatim blind cross-family audit reports (REPORT_SA*.md, PREFLIGHT_OPUS_SA17.md,
                 AUDIT_OPUS_SA17_{MAIN,OPTB}.md, MANUSCRIPT_AUDIT_OPUS_V3.md) + AUDIT_SA*.md summaries
audit/           Version 1/2 analytic & simulation audit of ASSAY (H, tau_retire, K vs M)
panel/           Study 1 (SA-10): OSS-Fuzz 4-model panel tables from 36,480 raw rollouts
churn_transfer/  Study 1 (SA-10): task-level churn, L-CTRL label shifts, LOMO transfer
multi_turn/      Study 2 (SA-11): AppWorld 6-model multi-turn study from 9,540 raw rollouts
data/            Locked substrates, skill libraries, result JSONs, all 82,428 clean rollout
                 records (79,732 main + 2,696 pilot/screen/loadcheck), and data/corpus/
figures/         Vector PDF + PNG figure generators (build_figures_v3.py, build_figures.py)
                 and rendered figures
paper/           Self-contained LaTeX source and compiled v3 PDF (17 pages)
tests/           Stranger-runnable rollout integrity, negative-control, and golden-number tests
```

Every offline analysis claim directory pairs its executable Python script(s) with committed
`*_RESULTS.txt` output so a reader can re-run every offline analysis at $0 and diff their
output against ours (note: `plain_prompt/analyse_sa13.py --stage final` exits non-zero by design
because `SA-13` was voided on `qwen4` P0; its `--stage a --unblind` pre-gate output is recorded in
`plain_prompt_RESULTS.txt`). Live runner and substrate-builder scripts (`run_*.py`,
`build_*_substrate.py`) are archived for provenance and require OpenRouter API access or an
AppWorld checkout to re-run.
