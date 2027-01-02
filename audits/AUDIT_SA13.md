# Second-family audit of the SA-13 A1 agreement reading

One pass by `openai/gpt-6.1-terra` through OpenRouter (`opencode run --standalone --auto`) on
2026-12-27, on Adam's personal key, cost $0.33 by the credits endpoint. The auditor worked in a
blind folder: the locked card with the A1 readings, the bets and the outcome probabilities removed,
the scorer, the design script, the runner, the substrate, the choices and the raw rollouts. It was
not told any number. `BRIEF.md` is what it was given, `REPORT.md` is its report unedited, and the
`audit_*` files are its scripts and outputs. `label_check.py` and `label_check.json` are the
analyst's own check afterwards.

## Verdict

**The number holds. The reading of it does not.** The auditor reproduced mean raw r = 0.4365
[0.3231, 0.5272] from the rollouts with its own cell estimator, matched all 15,360 keys to rebuilt
designs, and reproduced the placebo (−0.003). Independent binary outcomes at the observed solve
rates give r within [−0.027, 0.029] (1,000 datasets), and two permutation nulls give p = 0.0002.

It then broke the interpretation. Sixteen of the 19 candidate skills contain an exact answer label
in their text. A classifier that never reads the log and votes for the label most often named by
the notes in the prompt gives mean r = **0.578** with a placebo of 0.000 on the same designs. So
separate designs and a quiet placebo do not separate "models agree on which skill helps which log"
from "every model is pushed toward a label that a note names".

## What the analyst checked afterwards (`label_check.py`)

Reran `audit_vote_null.py`: 0.5776, confirmed. Then split the 1,520 cells by whether the skill's
text names the log's own label (63 cells do, across 48 of the 80 logs).

| Reading | Mean raw r [95% log bootstrap] |
|---|---|
| All cells | 0.437 [0.318, 0.525] |
| Cells where the skill does not name the log's label (1,457) | 0.133 [0.092, 0.191] |
| The 32 logs whose label no candidate names | 0.139 [0.043, 0.198] |
| The 48 logs whose label some candidate names | 0.491 [0.374, 0.582] |

Mean cell effect where the skill names the log's label: +18.2, +18.1, +27.8, +26.7 pp
(`haiku55`, `gpt6luna`, `qwen4`, `gemma4`). Everywhere else: +0.1, +0.2, −0.3, +0.1 pp.

The auditor's own versions agree: residual r after regressing out the label-match indicator 0.298;
after removing each skill's within-label mean 0.261; a within-label permutation null of 0.294
[0.261, 0.336] against the observed 0.437; four procedural skills alone 0.132 [0.006, 0.264].

The remaining 0.13 is not clean either. A note that names a wrong label can pull every model
toward the same wrong answer, which the vote classifier also does. No check here separates that
from understanding.

## The same effect in the six-skill arm (`label_in_six.py`, exploratory, unaudited)

| Arm | Share of (model, log) whose six include a skill naming the log's label | Accuracy when they do | Accuracy when they do not |
|---|---|---|---|
| `STATIC` | 38.4% | 79.7% | 20.4% |
| `TFIDF` | 51.2% | 84.7% | 9.9% |
| `BM25` | 51.2% | 81.2% | 10.8% |
| `ROUTED` | 44.1% | 83.0% | 13.9% |

320 (model, log) pairs an arm, `SA-13` Arm V rollouts, unparseable counted as wrong. Accuracy is
about 80% when the prompt holds a note that names the answer and 10 to 20% when it does not. The
arm contrasts mostly measure how often a selector puts such a note in the six. This is a split on
an observed property and not a randomised contrast: logs whose label some candidate names may also
be easier.

## Other findings

- **Noise-corrected r (0.74) is not trustworthy.** Split-half reliabilities within a model
  (0.09 to 0.16) are lower than the cross-model split-half correlation (0.24), which the
  correction's error model does not allow. The corrected placebo is undefined in 82% of draws.
- **Task-conditional share (94 to 99%) is not validated.** Under an independent-outcome null the
  95% lower bound of the zero skill-mean component is positive in 42 to 45% of 300 simulations.
  The joint false-report rate is low (1 to 3 of 300), which is why the pre-lock simulation did not
  show it. And the share is itself mostly the label effect above.
- Leaving out `induced-08` alone moves r from 0.437 to 0.311. Spearman on the centred cells is
  0.184. Dropping unparseable prompts gives 0.446.
- Not checked by anyone: the prompt text actually sent (keys carry a tag, not the prompt), new
  logs, new models.

## What can be said

"The four models' per-cell accuracy contrasts are positively correlated after removing skill and
log means (mean r 0.44 [0.32, 0.53], exploratory, on a voided card). Most of it comes from 63
cells in which the note names the log's answer label, worth +18 to +28 pp in every model; outside
those cells the correlation is 0.13 [0.09, 0.19]."

Not supported: that models agree on which skill helps which log in any sense beyond that, the
0.74 corrected value, and the 94 to 99% share as a statement about skills.

## Reach

This applies to every card on the `SA-10` substrate. The same 19 candidates were used in `SA-10`,
`SA-12` and `SA-13`, and the paper's Study 1 reads skill-by-log structure from them. A candidate
set that does not name answer labels is needed before any claim about task-conditional skill
effects. That is a new substrate, not a rerun.
