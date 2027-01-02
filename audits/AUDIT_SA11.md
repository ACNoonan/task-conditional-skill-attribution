# Audit of `SA-11`'s direct-run claims (2026-12-27)

**Auditor:** `openai/gpt-6.1-terra` through the personal OpenRouter key (fingerprint `359c716cc499`),
blind folder with the card's result section, the bet and the owner's name removed. It could not
rerun episodes. Its report is `REPORT.md`, its code `audit_analysis.py`, its numbers
`audit_results.txt`. Cost: $0.36 (key usage 187.835 before, 188.195 after). The agent's own $0
checks are in `../audit_sa11_shared/`.

## What holds

- **Records are complete.** 9,540 episodes, no duplicate or missing cells, no error rows scored as
  failures, held-out scenarios disjoint from the attribution scenarios.
- **Full library beats the length control**, Phase 1, all four core models: +64.4, +18.9, +36.7,
  +20.0 pp, pooled +35.0 [26.7, 43.3], n = 30 scenarios x 3 repeats. On the held-out 45 it is pooled
  +25.8 [19.4, 31.9], and `gpt6luna`'s interval crosses zero there (+1.1 [-7.8, 11.1]).
- **The self-routed six beat the TF-IDF six** on the held-out 45: pooled +19.4 [12.2, 26.7], and
  still [6.4, 33.3] after a Bonferroni adjustment over 215 contrasts.

## What does not mean what the card said

1. **"Causal routing beats similarity retrieval" is a fixed-set result.** The fixed top-six set
   beats TF-IDF by +18.9 [11.9, 26.1]. Self-routed minus fixed is +0.6 [-3.9, 5.3]. The self-routed
   set is the fixed set in 141 of 180 model-scenarios and differs by one skill in the other 39. The
   fitted task-specific weights are 0.047, 0.085, 0.000 and 0.045, so the router is almost a
   constant. `haiku55`'s weight is exactly zero and its 13 "routed" differences are floating-point
   tie-breaks at sixth place (the auditor could not reproduce 40 of its 90 recorded sets).
2. **The fixed set wins because of which procedural templates it carries.** Both winning arms send
   two or three of the four `tpl-` skills on every episode. TF-IDF sends none or one on 33 of 45
   scenarios. Where TF-IDF sends none it scores 20.8%, level with no skills at all (21.7%); where it
   sends two it scores 55.7%, level with the fixed set (`../audit_sa11_shared/template_count_check.json`,
   observational). A linear fit across the always-on arms gives `tpl-04` +24.7 pp [15.9, 33.2],
   `tpl-01` +16.5 [8.7, 24.2], `tpl-02` +1.8 [-6.5, 10.3], `tpl-03` -2.4 [-8.6, 4.5], and -1.3 pp
   [-2.2, -0.4] per app-specific skill.
3. **`tpl-04` states the harness's completion protocol and answer format.** Its text: a task is
   incomplete until `apis.supervisor.complete_task(...)` is called, and a question's answer must be
   passed as the exact concise value. The base prompt names `complete_task` and says nothing about
   the answer format. With `tpl-04` in the prompt, episodes that end through the API rise from
   55.4% to 71.4% (action tasks) and 71.1% to 88.4% (question tasks). So a large part of "skills
   help" on this substrate is "the base prompt left out a rule of the benchmark". No skill text
   contains a task's answer (auditor and agent both read all 16).
4. **App-specific skills show no gain on their own app.** Phase 2, 10 single-app skills, 83 of 300
   skill-scenario cells where the scenario uses the skill's app: -2.1, +2.0, -1.0, +0.6 pp by model,
   every interval crossing zero; match minus other, panel, -0.14 pp [-2.51, 2.35]
   (`../audit_sa11_shared/app_match_check.json`). The four templates gain +4.7 to +10.3 pp anywhere.
5. **"On-demand collapses" is model-dependent.** On-demand is below always-on on three of four
   models in Phase 1 and two of four on the held-out set. Against no skills it is worse on
   `haiku55` only (-17.8 [-28.9, -7.8]) and better on `qwen4` and `gpt6luna`. `gemma4` loaded no
   skill in 86 of 90 episodes, so its on-demand arm is close to a no-skills arm.
6. **"Strong models gain nothing" is not an equivalence.** Full minus bare: -8.3 [-21.7, 5.0]
   (`gpt61terra`), +3.3 [0.0, 10.0] (`sonnet56`, one repeat). 18 of the 30 strong-pool scenarios
   are also in the held-out 45.
7. **Scorer faults.** The `R2-ROUTED-MATCHES-FULL-CHEAPER` label is assigned without checking the
   card's lower-cost condition (`gpt6luna`: $0.00686 per solve routed against $0.00646 full). The
   on-demand label reads a contrast that is not significant as parity. The McNemar calculation
   treats repeats as independent.

## What the data supports today

On AppWorld, with these 16 skills and four small models, the lift over a bare prompt comes from two
generic instructions, one of which states the benchmark's completion and answer-format rule.
App-specific skills add nothing we can detect, on their own app or elsewhere. A per-task router has
no task-conditional signal to use and reduces to a fixed set. Similarity retrieval loses because it
swaps the generic instructions for app-specific ones. All of the template findings were read after
the run from arms that were not randomised over templates, so they are leads. `SA-15` is the direct
test.
