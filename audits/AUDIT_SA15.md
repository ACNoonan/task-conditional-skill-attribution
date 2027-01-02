# SA-15 audit: the locked verdict passes, but the library mechanism is unresolved

The card's rule gives **LIBRARY-ADDS**: all four gates pass, B1 and both B2 comparisons are above zero, and B3 is not. The FULL arm beats BASE+ by 15.62 percentage points (pp), 95% interval [11.46, 20.00], and beats the length control by 13.75 pp [9.38, 18.33]. Those are differences between the tested prompts on these scenarios and models; they do not establish that a skill library has value beyond a more complete ordinary prompt.

The strongest alternative explanation is prompt content. FULL alone contains four generic AppWorld templates, including pagination and safeguards that BASE+ does not state. All of that text could be put in an ordinary prompt. The study has no arm that does so and no template ablation. It cannot identify which text caused the gain. B3 shows no positive matched-versus-mismatched effect, but a floor model and imperfect app labels limit that negative reading.

## What was calculated

I independently read the 2,880 main records. All 60 scored scenarios have every arm, model and repeat. For each scenario and model, I averaged the two binary `tgc` scores within each arm, then subtracted the comparator arm from the treatment arm. The pooled scenario difference is the equal-weight mean of the four model differences. The estimate is the mean of those 60 scenario differences. This preserves pairing on task and keeps each model equally weighted, rather than treating 2,880 episodes as independent tasks.

For example, B2 uses 162 successful FULL episodes and 87 successful BASE+ episodes, each out of 480: 33.75% minus 18.125% = 15.625 pp, displayed as 15.62 pp. The estimates are equivalently obtained by averaging the four paired model differences within each scenario first; balance makes the arithmetic agree.

I drew 10,000 bootstrap samples of scenarios with replacement for each interval, retaining all models and repeats together for a sampled scenario. The reported 2.5th and 97.5th percentiles use linear interpolation. This estimates scenario-sampling uncertainty conditional on the fixed four models, two repeats and this task-selection process. It assumes scenarios can be treated as independent draws from a relevant task population. Shared scenario families or selection that does not represent the target population would narrow the interpretation. Sampling episodes separately would break the task pairing and is not the registered method. The intervals are not adjusted for multiple comparisons; model, subset and leave-one-model-out readings are diagnostic, not extra confirmatory tests.

`audit_analysis.py` uses the standard library and runs offline. Its independent bootstrap uses Python's random generator, so it is not bit-identical to NumPy's generator. I then ran the frozen scorer's **unchanged `score` and `cell_means` functions** under a small standard-library NumPy compatibility shim, replacing only its NumPy-dependent `boot` function with a separate standard-library bootstrap. All 40 full-pool point estimates match to the scorer's two-decimal rounding. The largest endpoint difference across those 40 intervals is 0.83 pp, consistent with different Monte Carlo draws on a discrete outcome; all pooled bar decisions agree. This is not an execution of the original NumPy bootstrap or a bit-for-bit reproduction of its endpoints. I also inspected the original bootstrap and verdict code directly (`analyse_sa15.py:39–109`).

## Results: percentage-point difference [95% interval]

Each full-pool column has 60 paired scenarios. Pooled uses the four named models equally. A positive value favors the first arm.

| Contrast | Pooled | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---:|---:|---:|---:|---:|
| B1: BASE+ − BARE | 8.33 [5.00, 12.08] | -1.67 [-4.17, 0.00] | 3.33 [-5.00, 12.50] | 25.00 [15.83, 35.00] | 6.67 [0.83, 12.50] |
| B2: FULL − BASE+ | 15.62 [11.46, 20.00] | 24.17 [15.00, 33.35] | 0.83 [-8.33, 10.00] | 20.00 [10.00, 30.00] | 17.50 [7.50, 27.50] |
| FULL − LCTRL, B2's adjusted comparison | 13.75 [9.38, 18.33] | 21.67 [13.33, 30.83] | 5.00 [-2.50, 12.50] | 18.33 [7.50, 29.17] | 10.00 [0.83, 19.17] |
| B3: MATCH − MISMATCH | -0.21 [-3.96, 3.75] | 0.00 [0.00, 0.00] | 1.67 [-5.83, 8.33] | -4.17 [-15.00, 6.67] | 1.67 [-6.67, 9.17] |
| LCTRL − BASE+, ruler | 1.88 [-1.46, 5.00] | 2.50 [0.00, 5.83] | -4.17 [-11.67, 2.50] | 1.67 [-6.67, 9.17] | 7.50 [1.67, 14.17] |
| MATCH − BASE+ | 0.83 [-2.50, 4.17] | 0.00 [0.00, 0.00] | -5.00 [-13.33, 3.33] | 1.67 [-8.33, 11.67] | 6.67 [-1.67, 15.00] |
| MISMATCH − BASE+ | 1.04 [-2.71, 4.79] | 0.00 [0.00, 0.00] | -6.67 [-15.00, 1.67] | 5.83 [-3.33, 15.83] | 5.00 [-2.50, 13.33] |
| FULL − BARE | 23.96 [19.17, 28.96] | 22.50 [13.33, 32.50] | 4.17 [-4.17, 11.67] | 45.00 [34.17, 55.83] | 24.17 [15.00, 34.17] |

The two preregistered B3 subsets are secondary. Equal label and gold app *counts* do not establish that the app identities match. All intervals below include zero.

| B3 subset | n scenarios | Pooled | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---:|---:|---:|---:|---:|---:|
| Label count equals `num_apps` | 41 | 0.30 [-3.96, 4.57] | 0.00 [0.00, 0.00] | 1.22 [-8.54, 9.76] | -3.66 [-15.85, 9.76] | 3.66 [-3.66, 10.98] |
| At least one non-phone matched skill | 34 | 1.84 [-3.68, 7.35] | 0.00 [0.00, 0.00] | 4.41 [-5.88, 13.24] | 2.94 [-11.76, 17.65] | 0.00 [-13.24, 13.24] |

Arm success percentages, in model order qwen4 / gpt6luna / haiku55 / gemma4, were: BARE 1.67 / 14.17 / 18.33 / 5.00; BASE+ 0 / 17.50 / 43.33 / 11.67; LCTRL 2.50 / 13.33 / 45.00 / 19.17; FULL 24.17 / 18.33 / 63.33 / 29.17; MATCH 0 / 12.50 / 45.00 / 18.33; MISMATCH 0 / 10.83 / 49.17 / 16.67.

## Gates and the scorer

- **P0 passes:** 0 missing planned cells in every arm, below 2%. **P0b passes:** all 60 scenarios are complete across all four models, above 45.
- **P1 passes:** BASE+ is in the inclusive 10–85% band on gpt6luna, haiku55 and gemma4, three of four. qwen4 is at 0%.
- **P3 passes:** LCTRL/FULL first-turn mean token ratios are 0.9762, 0.9583, 1.0494 and 0.9665, respectively, all within 6% of 1.
- B1's pooled lower interval is positive; B3's is not; both FULL − BASE+ and FULL − LCTRL have positive pooled lower intervals. Therefore the ordered rule in `SA-15.md:220–225` yields **LIBRARY-ADDS**. The pooled ruler interval includes zero; that does not prove the ruler has exactly zero effect.

The card says the floor gate was relaxed from three models to two after the pilot. The pilot records have BASE+ successes 0/8, 3/8, 6/8 and 3/8, as stated; the main records put three models in band, so the former three-model gate would also pass **this run**. The card also says the FULL − LCTRL requirement was added before lock; it passes. The supplied files do not contain an independent version history or timestamped lock proof, so I cannot verify when that addition was made or reconstruct other draft-to-lock changes. The printed substrate SHA-256 is `d855553e2d8cd1d9a175a10d2b28c7d0da8f0b13baf20222ec3040e39c9abc32`, matching the card's abbreviated hash.

Reading the scorer against the card found no discrepancy that changes this run's verdict. There are general edge cases worth fixing in a future scorer, not retroactively here:

1. `analyse_sa15.py:67–69,87–89` uses model-specific complete scenarios for individual-model contrasts, although the card says only scenarios complete on all four models enter. Here all 60 are complete for everyone.
2. It counts distinct `sub_id` values, not specifically the planned `r0` and `r1`, and ignores duplicate keys after the first successful row (`analyse_sa15.py:43–51`). A substituted repeat or conflicting duplicate could evade or distort checks. Here every planned key is present exactly once and no duplicate job IDs exist.
3. The scorer uses `min(45, planned scenarios)` for P0b, rather than an unconditional 45 (`analyse_sa15.py:77`); with 60 planned this makes no difference. It rounds precondition inputs and interval endpoints before applying gates. That can matter at a boundary, but none of this run's decisive pooled lower bounds is near zero.
4. Section 4 specifies NO-EFFECT when B1's interval **includes zero**; the scorer assigns NO-EFFECT whenever B1's lower endpoint is not above zero, including an interval wholly below zero. Section 4 does not specify that negative-interval case. This run's B1 is positive, so the ambiguity is inactive.

## Attempts to break the result

### Records, delivery and caps

All 2,880 planned `(model, scenario, arm, repeat)` keys occur exactly once. There are no duplicate job IDs, extra cells, malformed binary outcomes, `ok=false` rows, or recorded error fields. Each arm has exactly 480 successful *episode executions*, not necessarily successful tasks; `tgc=0` is a legitimate evaluated outcome. The 128 pilot records have unique job IDs, and their eight scenarios do not occur in the main records or the scored pool. The runner saves only `ok` episodes and reports failed attempts separately (`run_sa15.py:123–147`); no error log was supplied, so the final records cannot establish how many failures or retries occurred before completion.

Every BARE row says `base=bare`; every other row says `base=plus`. Recorded modes, task IDs and skill sets match the substrate and runner's arm definitions; no FULL template occurs outside FULL. The reconstructed job IDs agree. BASE+ minus BARE first-turn tokens are exactly +98 for qwen4, +100 for gpt6luna, and +152 for haiku55 across all 120 paired episodes; gemma4 varies mostly by 116–118. This supports an arm-level prompt difference, but the `base` field is copied from the job, and the records do not contain actual prompts. It cannot prove that the deployed provider received the frozen text.

The code uses the same `MAX_TURNS=25` and `MAX_OUTPUT_TOKENS=1024` across arms (`run_sa11.py:68–72,198–204,312`). No recorded episode exceeds 25 turns. Neither cap nor the actual request payload is stored per episode, so the records alone cannot verify equal historical caps. The runner defines one seeded shuffle of jobs and per-job skill order (`run_sa15.py:51–69`); with no saved request transcripts or execution-order log, I did not verify the actual shuffle or the precise prompt text.

### BASE+ is not a complete ordinary-prompt control

BASE+ adds two instructions: inspect API specifications before calls, and call `complete_task`, optionally with an answer (`run_sa15.py:29–35`). Compare the four FULL-only `tpl-` bodies (`sa11_skills.json:6–39`):

1. **API docs:** BASE+ gives the general rule; the template adds exact discovery calls, warns against guessing parameter names, enum values and response keys, and says to check required and optional arguments.
2. **Pagination:** the template says to iterate `page_index` until an empty list and collect all pages. BASE+ does not.
3. **Mutation safety:** the template warns about out-of-scope database changes and asks the agent to verify IDs and read changes back. BASE+ does not.
4. **Completion:** BASE+ provides the completion call and optional `answer`; the template additionally demands the exact concise answer without explanatory prose.

All four are ordinary text instructions, not an ability that requires a skill-loading mechanism. FULL also contains 12 app-specific instructions, including multi-app credential and date rules; the design does not isolate templates from those other instructions, nor test copying the full content into ordinary prompt text. Thus under-repair is a plausible explanation, not a measured decomposition or proof that templates alone caused the gain. The matched and mismatched arms contain no `tpl-` skills; their null contrast does not rule out task-specific effects inside FULL, which adds more and different text.

Behavior is consistent with a protocol or execution mechanism but is not a causal mediation test. Values are pooled over 480 episodes per arm; completion and premature-stop columns are percentages, turns and execution errors are means per episode. An execution error is the runner's output-string heuristic, not a count of independently classified API failures (`run_sa11.py:339–349`).

| Arm | Completed via API | Premature stop | Turns | Execution errors |
|---|---:|---:|---:|---:|
| BARE | 28.96% | 10.42% | 22.19 | 5.62 |
| BASE+ | 34.58% | 8.75% | 21.90 | 4.84 |
| LCTRL | 37.92% | 8.96% | 21.51 | 4.33 |
| FULL | 55.83% | 8.13% | 19.01 | 3.10 |
| MATCH | 37.50% | 8.13% | 21.14 | 3.80 |
| MISMATCH | 34.17% | 7.50% | 21.93 | 4.52 |

Across the main records, all 575 task successes also recorded completion via API; 524 additional completed episodes did not pass the task tests. Completion is therefore not equivalent to `tgc` success.

### Length control and header

The runner builds FULL and LCTRL through the same `ALWAYS_ON` header (`run_sa11.py:128–131,149–156`). Each contains 16 skill blocks, though their content and tokenization differ. First-turn token means, LCTRL versus FULL, are qwen4 1762.28/1805.28, gpt6luna 1698.75/1772.75, haiku55 3016.22/2874.22 and gemma4 1994.33/2063.43. Thus P3 passes, but this is not exact matching and the count includes the task instruction as well as the system prompt. It tests an irrelevant-content control with a matching header and approximately matched total first-turn length, not every possible length, ordering or salience effect.

The pooled ruler includes zero, while gemma4's LCTRL − BASE+ is +7.50 pp [1.67, 14.17]. Omitting gpt6luna also makes the three-model ruler positive in the exploratory analysis below. Those unadjusted diagnostics warn against claiming the header or length has no effect for every model. FULL − LCTRL is positive pooled and on three individual models, so the overall result is not explained by this particular ruler alone.

### One model, and the floor

The B1 pooled effect depends strongly on haiku55: dropping it changes B1 to +2.78 pp [-0.56, 6.39]. B2 and FULL − LCTRL remain positive when any one model is omitted. qwen4 is a qualitatively different floor case: BASE+ solved 0/120, MATCH 0/120 and MISMATCH 0/120, while FULL solved 29/120. The bootstrap's qwen4 B3 interval [0, 0] reflects all observed differences being zero; it is not proof of zero population effect. On qwen4, BASE+ reached turn 25 in 120/120 episodes, recorded no API completion and averaged 8.34 execution errors. FULL reached turn 25 in 89/120, completed via API in 37/120, and averaged 2.14 errors. Those post-treatment measures support investigating the failure mode, not attributing it to any particular skill.

Each cell below is a three-model, equally weighted pooled estimate [95% interval], omitting the named model. These are exploratory and do not alter the locked four-model rule. Each retains 60 scenarios.

| Contrast | Drop qwen4 | Drop gpt6luna | Drop haiku55 | Drop gemma4 |
|---|---:|---:|---:|---:|
| B1 | 11.67 [7.22, 16.67] | 10.00 [6.11, 14.17] | 2.78 [-0.56, 6.39] | 8.89 [4.72, 13.33] |
| B2 | 12.78 [7.78, 17.78] | 20.56 [15.28, 25.83] | 14.17 [8.89, 19.72] | 15.00 [10.00, 20.00] |
| B3 | -0.28 [-5.28, 5.00] | -0.83 [-5.56, 3.89] | 1.11 [-2.50, 4.72] | -0.83 [-5.00, 3.33] |
| LCTRL − BASE+ | 1.67 [-2.50, 5.83] | 3.89 [0.28, 7.50] | 1.94 [-1.39, 5.56] | 0.00 [-4.17, 3.89] |
| FULL − LCTRL | 11.11 [5.83, 16.39] | 16.67 [11.11, 22.22] | 12.22 [7.22, 17.50] | 15.00 [10.28, 20.00] |
| MATCH − BASE+ | 1.11 [-3.33, 5.28] | 2.78 [-1.40, 6.94] | 0.56 [-2.50, 3.62] | -1.11 [-5.28, 2.78] |
| MISMATCH − BASE+ | 1.39 [-3.61, 6.39] | 3.61 [-0.28, 7.50] | -0.56 [-4.44, 3.33] | -0.28 [-5.00, 4.17] |
| FULL − BARE | 24.44 [19.72, 29.44] | 30.56 [24.44, 36.94] | 16.94 [11.39, 22.78] | 23.89 [18.61, 29.17] |

### B3: matching, labels and attempted app calls

All 60 scenarios have nonempty, equal-sized, disjoint matched and mismatched skill lists: four scenarios have one skill per arm, 35 have two and 21 have three. Matched skill apps occur in their instruction-derived labels; mismatched skill apps do not. Mismatches come from Spotify, Venmo and SimpleNote, as designed. These facts establish list construction, not that every mismatched app is irrelevant to the hidden task.

The label rule is plausible for explicit names and relationship words, but it misses inflections and implicit dependencies. For example, scenario `4ac4a8d` says someone **emailed** expenses and asks to forward the thread, yet is labeled only `file_system`: the Gmail expression matches `email` or `emails`, not `emailed` (`build_sa15_substrate.py:23–28`). Scenario `fddb6b6` likewise says caterers have emailed a bill, but is labeled phone only. Named relationships help infer contacts, but the rule also does not include every relationship, and instructions can refer to messages or attachments whose contents reveal further apps. The 41-scenario count-equality subset cannot prove label identity or absence of extra apps.

`apps_called` is a regex over emitted Python code, recorded before execution (`run_sa15.py:76–84`): it identifies attempted app references, including failed calls and text that matches the regex, not gold requirements or necessarily successful API use. On at least one episode in any arm, 47/60 scenarios had an attempted core app absent from the instruction labels; 23/60 had an attempted app represented by that scenario's mismatched skills. Restricting to BARE and BASE+ gives 35/60 and 15/60, respectively. Restricting further to their successful episodes gives 5/37 scenarios with an unlabelled core-app attempt and 0/37 with a mismatched-app attempt. Thus attempted calls alone do not establish that 23 mismatches were genuinely relevant; the cleaner successful-baseline check is reassuring for mismatch contamination but does not validate all labels, especially for tasks no baseline episode solved.

The match arm attempts a mismatched app on 3/60 scenarios and the mismatch arm on 9/60; exposure to mismatch text can itself change attempts, so these are descriptive, post-treatment counts. The B3 contrast is also mostly about phone: 77 of the 137 matched skill placements are phone skills, while mismatched skills are restricted to three other apps. Equal skill counts and scenario pairing do not make these content distributions exchangeable. B3 therefore tests these selected bundles, not a general law that matched skill routing cannot help.

## Final bars

- **P0, P0b, P1 and P3: hold**, with the delivery and floor limitations above; the recorded run is not VOID under the locked gates.
- **B1: holds with a caveat.** The pooled interval is positive, but the positive reading is not robust to removing haiku55.
- **B2: holds with a caveat.** FULL beats both BASE+ and LCTRL pooled. The design does not separate skill-library value from richer ordinary prompt instructions, and the particular length control has a positive gemma4 diagnostic.
- **B3: does not hold.** No positive matched-versus-mismatched gain is shown at this n; the pooled upper bound is +3.75 pp. The floor, imperfect labels and restricted skill bundles limit the scope of that null.
