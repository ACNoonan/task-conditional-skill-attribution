# SA-11 direct-run audit

## Verdict

1. **Content versus length: holds for the stated Phase 1 comparison**, conditional on these records. All four full-library minus control intervals exclude zero. This shows an advantage over this particular infrastructure-text control, not an isolated effect of content with every other prompt feature held constant.
2. **On-demand collapse: does not hold as a general claim.** Full beats on-demand on three of four models in Phase 1, but only two in Phase 3. On-demand is worse than bare on Haiku, not on several core models with intervals excluding zero. The mechanism is not identified.
3. **Held-out tournament: cannot tell that task-specific routing is responsible.** The pooled self-routed arm beats this TF-IDF baseline, even after a conservative multiplicity adjustment. But the fixed, attribution-selected six skills beat the same baseline by almost as much; the self-routed sets are usually the same as the fixed sets. One model's recorded task-specific changes occur with a fitted task-specific weight of zero and near-tied floating-point scores. The claimed common ordering also fails for individual models.
4. **Stronger models gain little or nothing: cannot tell as an equivalence claim.** Point estimates for full and proxy skills versus bare are small or negative on these 30 scenarios, but the intervals permit meaningful gains or losses. Terra's on-demand arm is substantially worse than bare.

The complete independently computed pairwise results, including all per-model and pooled intervals and zero-exclusion labels, are in `audit_results.txt`; `audit_analysis.py` produces them without importing the supplied scorer or runner. I ran `PYTHONHASHSEED=0 uv run --offline --no-project --with numpy python audit_analysis.py > audit_results.txt` with NumPy 2.5.5. The fixed hash seed makes text-similarity summation reproducible in this environment; floating-point router ties can still vary across numerical environments. The results concern the supplied episode records, not independently rerun AppWorld episodes.

## Estimator and scope

For each scenario, average the repeats within each arm, then subtract the comparison arm from the first arm. Average those scenario differences. For a pooled model result, first average the relevant model differences within each scenario, then average scenarios. The scenario is resampled as a whole, keeping its arms, repeats, and models together; 30,000 paired bootstrap samples give the ordinary percentile 95% interval. Positive differences favor the first arm. One worked example: the four Phase 3 self-minus-retrieval differences are 14.44, 11.11, 14.44, and 37.78 percentage points (pp); their equal-model average is 19.44 pp. Resampling scenario differences preserves the paired task difficulty and avoids counting repeated episodes or the same scenario across models as independent units. It conditions on the fitted routers and on these particular models; it does not capture uncertainty from choosing the training data, tuning the router, provider changes, or possible scenario dependence. The selected, difficulty-stratified scenarios are not necessarily a random sample of all real tasks. A stratified bootstrap or repeated independent experimental samples would address different uncertainty; neither was used here. An interval containing zero is not evidence of equivalence.

Phase 1 has **30 scenarios × 3 repeats** per relevant arm and model. Phase 3 has **45 scenarios × 2 repeats** per arm and model. Phase 3b has **30 scenarios**, with two repeats for Terra but **one for Sonnet**. Pooled results weight models equally, not episodes equally. All intervals below are in pp and are unadjusted 95% intervals unless stated otherwise. An interval excludes zero only when both endpoints are strictly on one side; a printed endpoint of zero is treated as including zero.

## 1. Full library versus length control

I reconstructed per-scenario means from `rollouts_sa11_p1.jsonl` and bootstrapped full minus control. All four differences are positive and exclude zero.

| Model | Full TGC | Control TGC | Full − control, pp [95% CI] |
|---|---:|---:|---:|
| qwen4 | 72.22% | 7.78% | +64.44 [52.22, 76.67] |
| gpt6luna | 55.56% | 36.67% | +18.89 [3.33, 33.33] |
| haiku55 | 76.67% | 40.00% | +36.67 [20.00, 53.33] |
| gemma4 | 46.67% | 26.67% | +20.00 [2.22, 37.78] |
| Four-model pooled | 62.78% | 27.78% | +35.00 [26.67, 43.33] |

This is not uniform on the held-out Phase 3 split: full minus control is +47.78 [35.56, 60.00], +1.11 [−7.78, 11.11], +41.11 [28.89, 53.33], and +13.33 [2.22, 24.44] pp, in the model order above; pooled +25.83 [19.44, 31.94], n=45. Luna's interval includes zero there.

**Control check.** The runner uses the same `SKILL_HEADER_ALWAYS_ON` for full and control. Mean first-turn control/full token ratios in Phase 1 are 0.9745, 0.9552, 1.0527, and 0.9644, respectively, all within the locked 0.94–1.06 range. Phase 3 ratios are 0.9747, 0.9555, 1.0525, and 0.9643. However, these are ratios of mean **entire first-turn prompts**, including task and base prompt, not proof that added library tokens match per scenario. The control contains actionable but unrelated infrastructure instructions and invented interfaces, not neutral padding; it differs in relevance, semantics, and potentially distraction. Haiku sees about 5.3% more total prompt tokens under control. The estimate is therefore full versus this control, not proof that skill content alone caused the lift.

## 2. On-demand loading

| Model | Phase 1 full − on-demand, n=30 | Phase 1 on-demand − bare, n=30 | Phase 3 full − on-demand, n=45 | Phase 3 on-demand − bare, n=45 |
|---|---:|---:|---:|---:|
| qwen4 | +38.89 [24.44, 52.22] | +24.44 [13.33, 35.56] | +35.56 [22.22, 48.89] | +12.22 [4.44, 21.11] |
| gpt6luna | +3.33 [−8.89, 16.67] | +11.11 [−3.33, 25.56] | −2.22 [−14.47, 10.00] | +18.89 [7.78, 30.00] |
| haiku55 | +48.89 [32.22, 65.56] | −12.22 [−22.22, −2.22] | +47.78 [34.44, 61.11] | −17.78 [−28.89, −7.78] |
| gemma4 | +30.00 [11.11, 47.78] | −1.11 [−10.00, 6.67] | +12.22 [−1.11, 25.56] | +7.78 [−2.22, 18.89] |
| Four-model pooled | +30.28 [21.67, 38.61] | +5.56 [0.28, 10.83] | +23.33 [15.28, 31.11] | +5.28 [0.00, 11.11] |

Every interval entirely above or below zero in the table excludes zero; the others do not. Pooled on-demand versus bare is not a pooled collapse. Model-specific, unadjusted comparisons also need the multiplicity caution below.

Phase 3 on-demand records show the following per 90 episodes: qwen4 loads a mean of 1.77 distinct skills and records zero loads in 20 episodes; Luna 4.24 and zero in 0; Haiku 2.21 and zero in 29; Gemma 0.07 and zero in 86. Phase 1 Gemma records zero in 89/90 episodes. However, the runner converts an error parsing the final `_SA11_LOADED` list to an empty list, so a recorded zero is not independently verified non-use. Phase 1 Gemma's one nonzero-load episode records 39 load calls but only five distinct skills. `audit_results.txt` contains full load counts and success/turn summaries by observed count.

The same runner sets 25 turns and 1,024 output tokens per response for all arms, but actually reaching turn 25 is not necessarily truncation: the task may complete on that turn. In Phase 3, qwen4 on-demand reaches turn 25 without recorded API completion in 60/90 episodes, compared with 28/90 full; for Haiku the respective counts are 1/90 and 0/90. Thus a turn cap is plausible for some Qwen episodes but cannot generally explain Haiku's gap. The records do not contain per-turn traces, load timing, output-token stop reasons, or the number of turns devoted exclusively to loading; multiple loads can be made in one Python execution. They do not establish that loading time caused the gap.

The on-demand arm has a directory, descriptions, a different instruction header, and a callable `load_skill`; full has bodies in the system prompt and no loading step, and bare has neither directory nor skill header. These differences prevent attributing the observed contrast solely to access timing or discovery.

## 3. Held-out tournament and the routing headline

The 45 Phase 3 scenarios are disjoint from the 30 Phase 1/2 scenarios in the supplied substrate and records. Here are observed TGC percentages; n=45 scenarios and 90 episodes for each model-arm cell. Pooled is the equal-model average.

| Arm | qwen4 | gpt6luna | haiku55 | gemma4 | Pooled |
|---|---:|---:|---:|---:|---:|
| Causal self | 42.22 | 48.89 | 65.56 | 48.89 | 51.39 |
| Global top six | 41.11 | 52.22 | 56.67 | 53.33 | 50.83 |
| Full 16 | 53.33 | 44.44 | 73.33 | 30.00 | 50.28 |
| Causal proxy | 41.11 | 50.00 | 67.78 | 27.78 | 46.67 |
| TF-IDF routed | 27.78 | 37.78 | 51.11 | 11.11 | 31.94 |
| On-demand | 17.78 | 46.67 | 25.56 | 17.78 | 26.94 |
| Length control | 5.56 | 43.33 | 32.22 | 16.67 | 24.44 |
| Bare | 5.56 | 27.78 | 43.33 | 10.00 | 21.67 |

The pooled ranking roughly follows the headline, but it is not a universal model-level ordering: for Gemma, self beats full by +18.89 [5.56, 31.11] pp; for Luna, on-demand exceeds bare and nearly matches full. The pooled self-minus-full difference is +1.11 [−4.72, 7.22] pp, and self-minus-global is +0.56 [−3.89, 5.28] pp. These intervals include zero; neither establishes equivalence.

### The reported self-versus-retrieval comparison

| Model | Self − TF-IDF, pp [95% CI] | Global − TF-IDF, pp [95% CI] | Self − global, pp [95% CI] |
|---|---:|---:|---:|
| qwen4 | +14.44 [1.11, 27.78] | +13.33 [1.11, 26.67] | +1.11 [−8.89, 11.11] |
| gpt6luna | +11.11 [−3.33, 25.56] | +14.44 [2.22, 26.67] | −3.33 [−12.22, 6.67] |
| haiku55 | +14.44 [4.44, 24.44] | +5.56 [−6.67, 17.78] | +8.89 [0.00, 17.78] |
| gemma4 | +37.78 [23.33, 52.22] | +42.22 [28.89, 55.56] | −4.44 [−13.33, 4.44] |
| Four-model pooled | +19.44 [12.22, 26.67] | +18.89 [11.94, 26.11] | +0.56 [−3.89, 5.28] |

Unadjusted, the self-versus-TF-IDF interval excludes zero for Qwen, Haiku, Gemma, and pooled, but not Luna. The pooled fixed set also clearly beats TF-IDF. This is evidence that these selected six-skill **arms** beat this particular TF-IDF router, not evidence that task-specific causal routing adds value over a good fixed set.

### What was routed

I independently computed the Phase 2 mask contrasts, shrinkage and TF-IDF neighbors, then compared reconstructed sets with records. Global and TF-IDF sets match every one of 360 checked Phase 3 records each; proxy sets match 360 Phase 3 and 90 Phase 3b records. Self sets match all Qwen, Luna and Gemma records but disagree on **40/90 Haiku records**. The supplied scorer's P7 recomputes exact sets, so it is not established to pass here. This check is sensitive to numerical environment and tie-breaking; it does not by itself establish held-out outcome leakage.

The fitted task-specific shrinkage weights are Qwen **0.0470**, Luna **0.0849**, Haiku **0.0000**, and Gemma **0.0454**. At Haiku's zero weight, every task has mathematically identical skill scores. Three candidates at the sixth-place boundary have the same exact mean, 11/360, represented with tiny floating-point differences. The different recorded/reconstructed sets are consistent with numerical tie-breaking, not a meaningful task-specific attribution signal. The actual Haiku self set differs from global on 13 scenarios despite that zero weight; the observed variation cannot demonstrate task-dependent causal information.

| Model | Scenarios where recorded self set differs from global | Self − global on those scenarios, pp [95% CI] |
|---|---:|---:|
| qwen4 | 21/45 | −2.38 [−16.67, 11.90], n=21 |
| gpt6luna | 3/45 | 0.00 [0.00, 0.00], n=3 |
| haiku55 | 13/45 | +3.85 [−7.69, 15.38], n=13 |
| gemma4 | 2/45 | +25.00 [0.00, 50.00], n=2 |

The differing sets always swap only one of six skills; 39 of 180 model-scenarios differ, leaving 141 identical. These post-hoc subgroup intervals are particularly fragile. On the 31 scenarios where at least one model differs, averaging only the differing models within each scenario, self minus global is −0.81 [−11.29, 9.68] pp; self minus TF-IDF is +11.29 [−3.23, 25.81], and global minus TF-IDF is +12.10 [−1.61, 25.81]. Model composition varies by scenario in this pooled subgroup. All include zero.

Even when their sets match, global and self are separately shuffled and run as distinct episodes. None of their 360 same-model, same-scenario, same-repeat ordered skill lists is identical. The direct comparison therefore combines any effect of selection with skill order and run variability; the record cannot isolate selection.

### Templates, baseline construction, and unequal tuning

Self and global each provide two or three of the four `tpl-` procedural skills in every Phase 3 episode. TF-IDF provides zero or one template on **33/45 scenarios** and at least two on 12/45. On the former 33 scenarios, pooled self minus TF-IDF is +24.62 [17.05, 32.58] pp and global minus TF-IDF is +24.62 [17.05, 32.95]. On the other 12, the respective differences are +5.21 [−7.29, 17.71] and +3.12 [−7.29, 13.54]. These are post-hoc, scenario-selected associations; task difficulty, app mix and which skills appear also change. They do **not** prove template count causes the result. A template-count-matched fixed set and a retrieval baseline forced to include the same templates were not run.

The retrieval baseline is deterministic TF-IDF over skill ID, description and body, queried with the task instruction; its label `EMBED_ROUTED_6` does not mean a neural embedding. It receives no outcome fitting. Global top six uses each model's Phase 2 skill-presence differences averaged across 30 attribution scenarios. Self additionally shrinks the per-task estimates and uses eight nearest attribution instructions with a softmax temperature of 5. The proxy uses another model's attribution data. The locked card specifies these methods, but the supplied files do not establish when the choices, skill texts, tokenizer/stopword list, or hyperparameters were actually finalized, nor contain an alternative-tuning history. The attribution arms consume **720 masked rollouts per source model**, while TF-IDF consumes none; this is an outcome-data and development-effort asymmetry, not an apples-to-apples test of task-conditional routing against the best cheap retrieval. The same 24 masks and their order are reused across all tasks and models; correlations in masking artifacts can recur across models. Their columns are balanced and maximum absolute pairwise correlation is 0.1667, and all recorded Phase 2 skill sets match the corresponding masks, but balance does not remove the shared-design concern.

### Multiplicity

The supplied scorer specifies eight Phase 3 contrasts for each of four models and six pooled contrasts: **38 reported Phase 3 bootstrap contrasts**, before its many other analyses and gates. This audit computes **215** ordinary all-pair contrasts: 30 for the four Phase 1 arms, 140 for eight Phase 3 arms, and 45 for six Phase 3b arms, including per-model and pooled results. This count excludes the extra exploratory split/template analyses and all other scorer tests, so it is not the total number of hypotheses in the study.

As an exploratory, conservative family-wise sensitivity check, I used Bonferroni-adjusted percentile bootstrap endpoints for a family of 215, with 500,000 scenario-bootstrap draws for the headline. Pooled self minus TF-IDF remains +19.44 [6.39, 33.33] pp; Gemma remains +37.78 [11.11, 64.29]. The corresponding adjusted intervals for Qwen, Luna and Haiku include zero. These are approximate extreme-tail bootstrap intervals, not preregistered simultaneous tests; they do not account for every analysis, adaptive development, or router fitting uncertainty. The pooled result is also driven in part by Gemma's +37.78 pp; it is not four separately multiplicity-confirmed wins.

## 4. Stronger models

| Model | Bare | Full | Proxy | TF-IDF | On-demand | Full − bare, pp [95% CI] | Full − control, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt61terra | 80.00% | 71.67% | 73.33% | 73.33% | 48.33% | −8.33 [−21.67, 5.00] | −3.33 [−16.67, 10.00] |
| sonnet56 | 90.00% | 93.33% | 90.00% | 86.67% | 90.00% | +3.33 [0.00, 10.00] | +6.67 [0.00, 16.67] |
| Two-model pooled | 85.00% | 82.50% | 81.67% | 80.00% | 69.17% | −2.50 [−10.00, 5.00] | +1.67 [−6.67, 10.00] |

All displayed full-versus-bare and full-versus-control intervals include zero. Proxy minus bare is −6.67 [−21.67, 8.33] pp for Terra, 0.00 [0.00, 0.00] for Sonnet, and −3.33 [−10.83, 4.17] pooled. The degenerate Sonnet interval reflects identical observed scenario outcomes in those two arms; one repeat and only 30 scenarios do not prove identical underlying performance. Terra on-demand minus bare is **−31.67 [−45.00, −18.33] pp**, while Sonnet is 0.00 [−10.00, 10.00]. The normal/challenge split estimates are in `audit_results.txt`: Terra's on-demand-minus-bare is −25.00 [−41.67, −11.11] on 18 normal scenarios and −41.67 [−66.67, −20.83] on 12 challenge scenarios. Those small post-hoc splits are not independent confirmations.

The 30-scenario strong pool reuses **18 of the 45 Phase 3 scenarios**; only 12 are challenge scenarios. It is held out from Phase 1/2, not an independent new scenario sample relative to Phase 3. Results are specific to these two models and this selected hard pool, not a general claim about model capability.

## Skill text, leakage and split provenance

The real library provides benchmark-specific environment and grader guidance. `tpl-03` explicitly says AppWorld unit tests fail for out-of-scope database mutations; `tpl-04` describes completion and concise-answer formatting; `tpl-02` supplies a pagination rule; `app-01` gives concrete credential and login conventions. Those are powerful harness/API rules, not ordinary domain-neutral descriptions. For example, held-out task `13547f5_1` asks for a voice message to roommates, and `app-06` advises resolving roommates through phone contacts; `552869a_1` asks about payments this year and `app-02` describes relative dates. This is task-relevant procedure and environmental knowledge. I did not find a specific held-out person's name, payment amount, output value, or fixed solution in the skill bodies; that is not proof that no answer or held-out-specific rule leaked. `app-04` mentions raising a rating to five stars and `app-10` gives an example path, but I found no such literal held-out instruction in the supplied scenario lists. The benchmark data, hidden gold tests, skill-writing history, and train task list are absent, so the claimed strictly train-only induction cannot be independently established.

The builder asserts train/attribution/holdout disjointness but requires the absent AppWorld data. In the supplied substrate, attribution versus holdout and attribution versus strong have zero scenario overlap; each split has one task per scenario. The six smoke IDs hard-coded in `run_sa11.py` have zero overlap with the listed attribution, holdout and strong IDs. **The smoke record itself is missing**, so its actual tasks, other exploratory smoke runs, and train membership cannot be audited. The scorer's P1 defaults missing train IDs to zero overlap if called without them; this is not evidence that train disjointness was checked.

## Record and scorer audit

- All four files have their full expected Cartesian grids: Phase 1 **2,760**, Phase 2 **3,360**, Phase 3 **2,880**, and Phase 3b **540** records, **9,540** total. There are no duplicate job IDs or model/arm/repeat/task cells, no missing or extra planned cells, no cached error records, no invalid binary outcomes, no zero-test records, and no recorded success with a nonzero failure count. This cannot reveal discarded failed attempts: the runner prints errors but does not cache them.
- The same task ID is used across arms and repeats within each split. The runner submits jobs in fixed model/arm order in Phase 1 and Phase 2, and fixed model/rep/task/arm order in Phase 3 and 3b, with 12 concurrent workers. Completion order is mixed; there are no actual start/end timestamps in the episode records, only wall duration. Arm, model, and time effects therefore cannot be fully separated. This also matters for provider changes and load. The runner applies common nominal turn/output caps; outcome-dependent premature stops and cap hits differ by arm.
- `analyse_sa11.py` averages repeats by scenario and uses a paired scenario bootstrap for the main estimates, matching the audit's estimand. Its seed and 5,000 draws differ from this audit, so finite-simulation endpoints can differ. I compared the source after computing estimates; I did **not** run the scorer, which imports absent `run_sa07` and AppWorld, and no scorer output is supplied. Its separate McNemar calculation counts repeat-level binary pairs as independent; it should not replace the scenario-clustered interval.
- The scorer labels on-demand `OD-PARITY` whenever the positive contrast is not significant; that does not establish a small effect. Its routing-gate implementation can label `R2-ROUTED-MATCHES-FULL-CHEAPER` without checking the card's lower-cost condition or a significant win over global/on-demand. For Luna, recorded Phase 3 self costs $0.00686 per solve versus $0.00646 full, and self-minus-global and self-minus-on-demand intervals both include zero, yet the code's fallback labels R2. This does not satisfy the written gate.
- Provenance cannot be proven from the locked-card assertion alone: file timestamps, version history, raw model messages, hidden grading tests, actual provider requests, the smoke cache, and training dataset are not supplied. In particular, independent reconstruction of selected sets cannot prove the router was not previously tuned on held-out outcomes.

## Strongest supported sentences

On the supplied Phase 1 records, the full library beats the specific length-control library on all four core models, with scenario-bootstrap intervals excluding zero. On 45 Phase 3 scenarios, the pooled self-selected six-skill arm beats the supplied zero-shot TF-IDF arm by 19.44 pp [12.22, 26.67]; the fixed global six-skill arm beats it by 18.89 pp [11.94, 26.11]. In these records, task-specific routing has not shown an advantage over the fixed selected set. On-demand performance depends strongly on the model; it is not uniformly worse than bare. The strong-model data do not establish equivalence between skills and no skills.

**Disclose beside those sentences:** the task-specific router usually sends the global set; Haiku's task-specific weight is zero and its sixth-place ties are numerically unstable; the selected arms use masked outcome data whereas TF-IDF does not; the template mix differs; the control is only approximately length-matched; skills include benchmark-specific grader and API guidance; uncertainty is scenario-clustered but conditional on fitted routers; several model-level claims do not survive a broad multiplicity adjustment; and the strong pool overlaps Phase 3.

**Not checked:** rerunning any episode, hidden test rules or database diffs, raw trajectories or loader execution, provider responses and token stop reasons, external training/benchmark data and train membership, the actual smoke cache or any other exploratory runs, pre-lock history and independent skill-authoring provenance, stronger tuned/template-matched retrieval baselines, or the supplied scorer's executable output. No network or API call was made.
