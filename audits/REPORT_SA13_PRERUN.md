# SA-13 pre-run audit

**Verdict: do not run yet.** The implemented P1 accepts a design shared across every log and model; P3 is not a guarantee against shared-error failure; the reported task-conditional variance share is badly behaved at the noise floor; and the interval for a cross-fitted arm contrast has not been validated against dependence induced by shared training logs. The runner does not even import in the supplied folder. These are distinct issues: passing the existing tests does not resolve them.

No network or API calls were made. No SA-13 rollout was generated. I did not change the card, scorer, runner, existing simulations or supplied results. All new scripts and machine-readable outputs have the `audit_` prefix. The supplied test suite passed: `11 passed`.

## 1. Design and rejection

**Verdict: does not hold as an implemented precondition; the generated arrays have the claimed pairwise balance, but rejection is not bias-free in every sense.**

Running `design_sa13.py` gave 320 distinct designs, 24 on and 24 off in every column, maximum off-diagonal Gram entry 0, row counts from 9 to 23, and digest `cff51ad90d697e2cb803cdb05c858cfa97c090e1d8be0d4ad40a729706d4f995`. There are 320 distinct derived seeds for 80 distinct task IDs. The first 32 columns include 26 real skills and six controls, not 32 real skills. With ±1 columns, zero column sums and zero cross-products imply all four on/off combinations occur 12 times in each column pair: this is a valid strength-two orthogonal array. Different deterministic seeds and outputs are not a mathematical proof of statistical independence; under the usual ideal independent-stream model, accepting each model–log draw separately preserves independence *between* model–log designs.

Rejection changes the joint distribution *within* an array. For example, a uniformly sampled row of any accepted design cannot have fewer than 9 or more than 23 columns on. Independent fair bits would violate that bound with probability 0.0070004. Thus the 32 row entries are not mutually independent, even though every pair is balanced. In 12,000 independent proposals, `audit_checks.py` accepted 8,256 (68.8%); the mean fixed interaction alias was -0.00220 among accepted proposals, with SD 0.1480, versus +0.00272 among the 3,744 rejected. These finite-sample means are consistent with zero, not proof of no conditioning effect on higher moments.

There is an exact symmetry for any fixed, design-independent pair interaction and a distinct fixed target column: globally flipping all 47 signs maps every accepted design to another accepted design, preserves its row bounds, and reverses the target × first-interacting × second-interacting triple product. Therefore the alias distribution is symmetric and its mean is exactly zero under the randomized construction; it is not merely symmetric with an unknown mean. This does not imply independent alias errors among skills within a log, immunity to higher-order interactions, or that 320 fixed pseudorandom realizations happen to average to zero.

The *gate* is broken. `audit_procedural.py` replaced every design with the same valid array, and `check_p0_p1()` still returned `P1_designs_orthogonal: true`, while the digest changed to `2980d3e2ec9661e2ecf2d2eb4f31f6733dd46eb3a909f9cbb377dc867cb1c314`. The code only prints the digest and tests balance and Gram entries; it enforces neither the pinned digest, distinctness nor the row-count limit (`analyse_sa13.py:318-324`). The existing broken-design test uses a nonorthogonal array and misses a shared *orthogonal* array.

Raw distinctness alone is not enough. In `audit_shared_permuted.py`, 320 separately shuffled row orders of the same OA are all byte-distinct, and P1 passes, but there is only one array after ignoring row order. The triple-product alias of interaction columns 0 and 10 onto candidate column 7 is +1/3 in every design. Row shuffling changes presentation order, not aliasing. Compare the pinned digest and check for repeated arrays modulo row order; even that duplicate check alone cannot prove absence of shared alias patterns.

## 2. Two-skill interactions

**Verdict: holds in expectation for a fixed centered two-factor interaction under independent randomized designs; does not hold as a blanket claim that interactions cannot fake results.**

`audit_checks.py` simulates independent binary outcomes with probability 0.5 plus `0.28 × z[a] × z[b]`, with each z a ±1 mask column. Every response probability is 0.22 or 0.78; there is no main effect or skill-by-log structure on the full factorial mask population. I tried a curated–oracle pair `(0,29)` and candidate pair `(7,8)`, each shared across all four models and 80 logs, for 12 independent trials per condition. The table shows means across trials; arm values and contrasts are percentage points. B1 here uses 500 bootstrap draws per trial, P3 the scorer defaults. This is a small diagnostic, not a precise false-positive study.

| Interaction; design pattern | Mean B1 r | B1 clears | P3 fires | Mean STATIC | Mean ROUTED | Mean ROUTED − STATIC |
|---|---:|---:|---:|---:|---:|---:|
| curated–oracle; independent | 0.0011 | 0/12 | 1/12 | 0.97 | 1.04 | 0.07 |
| curated–oracle; shared within model | 0.0002 | 1/12 | 12/12 | 51.81 | 51.82 | 0.00 |
| curated–oracle; shared across models within log | 0.3280 | 12/12 | 12/12 | 0.79 | 0.96 | 0.17 |
| curated–oracle; globally shared | 0.0001 | 0/12 | 12/12 | 46.14 | 46.10 | -0.04 |
| candidate pair; independent | -0.0040 | 0/12 | 0/12 | 0.55 | 0.53 | -0.02 |
| candidate pair; shared within model | 0.0003 | 1/12 | 12/12 | 53.41 | 53.41 | -0.00 |
| candidate pair; shared across models within log | 0.3044 | 12/12 | 12/12 | -0.25 | -0.16 | 0.09 |
| candidate pair; globally shared | 0.0042 | 1/12 | 12/12 | 50.92 | 50.94 | 0.02 |

Thus a fixed interaction is aliased as zero-mean *randomization error* under fresh independent draws, but individual cells can be substantially wrong. Sharing the design within a model fakes very large static and routed additive arm means even without candidate effects. Sharing within a log fakes B1 decisively. In the globally shared constant-interaction case, double-centring subtracts the common skill pattern, so B1 is mostly quiet despite the fake arm means. These trials do not establish that routed minus static is generally unbiased or that P3 always catches shared error.

`audit_armv_interactions.py` ran 24 independent-design binary trials through selection and eight direct repeats. For the curated–oracle pair, which cannot appear in any chosen six, true TF-IDF-minus-static and routed-minus-static were exactly zero; observed means were +0.25 and +0.45 pp, with B2 and B3 each clearing 0/24. For the candidate pair, true mean TF-IDF-minus-static was +2.30 pp and routed-minus-static +0.31 pp; observed means were +2.40 and +0.20 pp, and B2 cleared 1/24, B3 3/24. These are real differences between six-skill sets generated by interaction, not fake direct effects. All counts are too small for tight error rates.

## 3. Train/test leak

**Verdict: holds for the examined Arm A selectors, conditional on the recorded inputs and choices remaining unchanged; does not hold as an enforced end-to-end Arm V provenance guarantee.**

I read `analyse_sa13.py:89-136,288-315,331-372` and `analyse_sa12.py:156-233`. Four folds have 20 logs each. For a held-out log, static means, shrinkage and neighbor outcome weights use only the other three folds. Router IDF, TF-IDF IDF and GREP document frequencies use the training logs; BM25 uses the skill corpus. Using held-out *text* to select its own skills is intended, not outcome leakage. In `audit_checks.py` I changed all 47 held-out cells and its variance by very large amounts; all five arms retained the same selections for that log, for all four models.

Arm V is generated after Arm A, so fresh Arm V outcomes do not enter the selections in the intended sequence. But the runner's cache key contains only arm, repeat and task, not the chosen skill IDs, choices hash, prompt hash or design hash (`run_sa13.py:63-72`; `run_sa10.py:350-374`). Changing or replacing `sa13_choices.json` can silently reuse old Arm V records for different sets. Final analysis recomputes the selections and merely records `choices_match_stage_a` if the file exists; a mismatch does not stop scoring (`analyse_sa13.py:369-372`). It never verifies that cached Arm V prompts actually used those choices. Freeze and check choices and prompt hashes before requests, on resume and at final scoring.

There is a second missing-data failure: if an entire model has no Arm V records, the `all(...)` guard at `analyse_sa13.py:359-369` simply skips Arm V rather than failing. Partial Arm V data with at least one record per model does raise. Neither Arm V parsing rate nor the binary values are validated there. Make final scoring require all 10,240 valid, parsed Arm V records and verified choice identity.

## 4. P3 placebo

**Verdict: does not hold as a reliable guarantee.**

The supplied placebo test exercises one globally shared design with one favorable interaction (`tests/test_sa13_scorer.py:136-157`). My two single-pair interaction stress tests above also caught all 12/12 in each of the three sharing patterns, including within-model-only and within-log-only sharing. That is evidence the placebo can detect those strong examples, not a sensitivity estimate for milder effects or other interactions. Its strict 99.8% intervals favor fewer false voids at the cost of less power; its 15 null columns need not carry the alias that contaminates 19 candidates.

`audit_blind_placebo.py` constructs an adversarial counterexample for one globally shared OA. It solves for 496 two-skill coefficients whose combined response on that design reproduces just one candidate column; the coefficient absolute sum is 0.2, so all full-factorial probabilities remain valid even with the log-varying multiplier. It was deliberately tailored to the broken shared design, so it is a worst-case possibility, not a random-design frequency estimate. Its true full-factorial response has only pair interactions and no candidate main effects. On noiseless expected outcomes the candidate B1 is 1.0 [1.0, 1.0], while all five placebo readings are zero and P3 passes. Roundoff below 1e-14 is set to exact zero in that *noiseless algebraic check*, because the theoretically zero placebo correlations would otherwise be dominated by machine precision. In 40 independent binary-outcome repetitions of the same counterexample, P3 fired 3/40; B1 cleared 1/40, and that one also passed P3. Mean binary B1 r was 0.0021. This finite-sample example demonstrates a blind direction, not a high estimated rate of spurious B1; 40 repetitions are insufficient to estimate that rate reliably.

The earlier, uncorrected `blind_attack` entry in `audit_results.json` reports a P3 cross-model breach because it correlates identical floating-point remnants no larger than 8.4e-17. The separate `audit_blind_placebo_results.json` states the exact-zero convention and also includes the binary trials without that convention. Do not mistake the floating-point breach for sensitivity to a nonzero placebo signal.

The borrowed first-15 candidate text matrices do not automatically induce outcome leakage: the placebo labels are not presented to the model. But these 15 are not the real 19 candidate skills, their rank choices are not the same, and TF-IDF features were fitted for the original 19-skill corpus before slicing. A zero placebo text-arm mean does not validate the real text arms or identify all candidate-specific aliasing. `P3` only reports four arm means and mean cross-model r; the routed-minus-static placebo contrast is calculated but not a void check (`analyse_sa13.py:217-239`).

I reran `prelock_sa13_p3.py` through `audit_sim_wrapper.py` with 20 draws per world without overwriting its supplied output. It returned 0/60 pooled false voids at 99.8%, 2/60 at 99.5% and 4/60 at 99%; this small run is consistent with considerable Monte Carlo uncertainty and does not invalidate the supplied 8/300 result.

## 5. Residual noise and variance share

**Verdict: does not hold as a general noise or signal estimator.** It is calibrated for the simple homoskedastic Bernoulli null I checked, not for arbitrary mask-dependent probabilities or interaction aliasing.

The fit has 48 rows, one intercept and 32 real columns, leaving 15 residual degrees of freedom. The reported estimate is `4 × (residual sum of squares / 15) / 48`: the factor 4 arises because a balanced on-minus-off effect doubles the coefficient on a ±1 design column. For constant independent Bernoulli probability 0.5, the true cell sampling variance is `4 × 0.25 / 48 = 0.0208333`. In 3,000 binary-null replicates of 80 logs, `audit_variance_null.py` obtained mean estimated variance 0.0208435 and mean double-centred cell mean square 0.0208333. That supports the formula in this narrow case.

For independent Bernoulli outcomes with different mask-specific probabilities, the design is orthogonal and all rows have equal leverage, so the noise part of the residual estimate averages the row-specific Bernoulli variances. However, omitted two-skill or higher interactions leave deterministic signal in the residual. The estimate then combines sampling noise and omitted-signal residual and is not automatically the variance of a candidate's alias plus sampling error. In `audit_checks.py`, across 3,000 independent designs for the curated–oracle interaction above, mean squared binary sampling error for a candidate was 0.01418 (analytic 0.01430), mean residual estimate was 0.02114, and random-design alias variance was 0.00693; their sum was 0.02111. So the estimate happens to approximate the *combined* variance in this particular randomized world, but overstates the pure Bernoulli variance by about 49%. This single interaction does not establish calibration for log-specific, correlated, high-order or design-dependent interactions. Same-log candidate errors can be correlated, which a scalar variance does not describe.

Wrong noise does more than change router shrinkage and descriptive disattenuated correlation: `variance_share()` subtracts it from the task-conditional variance, truncates both variance components to zero and divides them (`analyse_sa13.py:203-214`). At a true zero-effect null in 3,000 independent Bernoulli simulations, the share was undefined in 730 runs. Among the other 2,270, its mean was 0.637, median 0.9507, and 61.6% were above 0.8. There is no true skill variance to partition in this example; conditional-on-being-defined, large shares are artifacts of noisy near-zero components. The same fixed OA is harmless for this specific null calculation because outcomes are independent between logs and there is no mask effect. Do not report this ratio as evidence of task-conditional skill variation without a validated signal-detection rule and uncertainty for the components and ratio.

## 6. Bars, interpretation and intervals

**Verdict: does not hold in full.**

**B1.** Double-centring removes an exactly additive model-specific skill mean and log mean, including shared skill main effects and log difficulty. It does not remove mask interactions, model-shared stochastic errors, or nonlinear skill-by-difficulty effects; the latter may constitute real marginal skill-by-log effects rather than an estimator defect, depending on the estimand. Oracles and nulls are excluded from the 19 candidate correlation itself but can affect it through model responses to their presence. Their effects are not automatically removed by double-centring.

Changing from five significant pairs to a significant mean is not just more power; it changes the claim. In `audit_b1.py`, only models 1 and 2 share a signal; models 3 and 4 are independent. The mean of six correlations is 0.184 [0.1585, 0.2091] and B1 clears, even though only one of six pairwise lower bounds is positive. The new test supports a positive *average* over these six pairs, not agreement across all four families or even most pairs. Name the mean and report all pairs; revise the card's unqualified sentence.

The card says 10,000 log bootstrap draws (`SA-13.md:221-223`), but `cross_model()` defaults to 2,000 for final B1 and 300 in the power simulation (`analyse_sa13.py:156-157,251-265`; `prelock_sa13.py:164`). The 99.8% P3 correlation interval also uses 2,000 draws, placing each nominal tail at about the second order statistic. Report and pre-register the actual draw counts and test Monte Carlo stability.

**B2/B3.** The final contrast uses fresh Arm V outcomes when the intended pipeline and cache provenance are respected; its 80-log bootstrap pairs arms and models within each sampled log. But it resamples the already-computed contrasts and never refits the four overlapping training folds or recomputes the selections. `audit_procedural.py` constructs a cross-fitted mean-zero contrast where each held-out outcome includes the mean of the other three folds. In 1,000 datasets, the nominal 95% bootstrap covered zero 65.4% of the time; empirical SD of the estimated mean was 0.02244, versus mean reported half-width 0.02146. The 2,000-draw percentile interval is calculated by the actual `S.boot` function. This is an explicit counterexample to generic validity, not an estimate of SA-13's own coverage: the example is a stylized selection-dependence mechanism, not its router. Simulate the *whole* Arm A selection plus Arm V process and evaluate coverage under relevant null and non-null worlds. Refitting within a properly specified resampling or using independent training/evaluation data are alternatives; neither is proven valid here.

**B4.** It checks signs, not agreement in magnitude. `audit_procedural.py` gives additive [0.9, 1.1] pp and direct [49, 51] pp; the implemented sign rule returns `HOLDS`. Both intervals exclude zero with the same sign, but they plainly do not establish numerical agreement. Conversely `NOT-SHOWN` need not mean that *no* contrast was large enough: a large direct contrast with an imprecise additive contrast also produces it. Rename this as a directional-consistency check or specify and validate an equivalence criterion. B2/B3 are evaluated separately; the card does not control a joint family-wise error across B1–B3.

## 7. Power table and simulated worlds

**Verdict: cannot establish the table's general power; the stored table mostly transcribes its simulation, but important qualifications and one mismatch are missing.**

I compared `prelock_sa13.py:74-198,239-253`, `result_sa13_prelock.json` and `SA-13.md:288-312`. The table's headline 8-repeat B2/B3 entries and B1 values are present in the stored 100-draw results. There are 16 generated worlds, but the table shows 15, omitting `unroutable_saturating`; that omitted world has B1 100%, raw r 0.0984, and true r 0.358. A rate from 100 worlds has substantial Monte Carlo error: for example 90/100 has a roughly 6 percentage point 95% half-width. The `true_r` used here is computed from noiseless responses on each realized 48-row design, including any design-specific aliasing and clipping; it is not an independently computed full-mask-population parameter.

The B4 `HOLDS`/`FAILS` rates in the stored power run use **four**, not eight, Arm V repeats: `S.score(... armv=v4)` computes B4; `v8` is used only for the B2/B3 checks (`prelock_sa13.py:161-174`). Thus the card applies four-repeat B4 rates to an eight-repeat run without saying so. The B1 simulation also uses only 300 bootstrap draws, not the final 2,000. Current `S.placebo` defaults to 99.8%, but no version hash is supplied to prove that the saved 100-draw power file used this exact code. Reproduce and pin the complete simulation and scorer.

I reran all 16 worlds with five draws each through `audit_sim_wrapper.py` without overwriting the supplied output. For example, B1 cleared 0/5 in the independent-model null, 5/5 at true mean r 0.444, and 5/5 at true mean r 0.879. At retrieval share 0.5, B2 cleared 5/5 with eight repeats; at route share 1.0, B3 cleared 2/5. This reproduces the qualitative shape only. Five draws per world cannot verify the reported 100-draw percentages.

The worlds are useful but not neutral coverage of possible truths. Routing signal is explicitly generated from the same text-neighbor representation used by the router; retrieval signal is explicitly aligned with that scorer's TF-IDF matrix (`prelock_sa13.py:71-95`). This tests performance when the model class is correctly specified, not arbitrary routable effects. The mean skill strength and interaction scale come from previously contaminated estimates, shrunk over chosen ranges, and 100 draws cannot validate other ranges. The apparent truth is mostly additive in centered mask bits, then clipped or passed through a common link. The study omits explicit skill-pair synergy or antagonism, heterogeneous model/log-specific interactions and sign reversals, context-length or skill-order effects, correlated API sampling, and direct six-skill outcomes that reverse or diverge from the 9–23-skill additive stand-in. The saturating link does produce nonlinear mask effects, but is not a substitute for those worlds. The simulated zero-candidate world can still have aliasing and clipping; it is not a proof of zero observed 48-row marginal effects.

The simulation's predictive power rates are unconditional on passing P2/P3, while the planned decision is void when either fails. It does not report joint `bar clears AND no void` rates. Thus the rates are not the probability of a usable positive result.

## 8. Runner and mask mapping

**Verdict: cannot run as supplied; mapping holds in a dependency-stubbed offline check, subject to rollout provenance.**

The requested unmodified command `uv run --offline --with numpy --with pytest python run_sa13.py --stage a --dry-run` fails with `ModuleNotFoundError: No module named 'build_sa08_substrate'`. The imports of `run_sa07` and `run_sa08` are also absent from this folder (`run_sa10.py:45-47`). No actual runner command was issued without `--dry-run`.

To inspect the job builder despite the missing unrelated imports, `audit_procedural.py` temporarily stubs those three imported modules in memory. It runs the unmodified dry-run CLI and real `build_prompt_from_skills`, not a replacement prompt builder. The dry run returns 3,840 jobs and 3,840 distinct keys per model, 9–23 skills per prompt. Across all 15,360 jobs, there are zero mismatches among row index in the key, `design_for(slug, task)[row, :32]`, job mask and actual skill-ID markers in the prompt. The 32 skill IDs are in the same order for all four models. The scorer reconstructs the same design and reads `armA|k|task` in k order (`analyse_sa13.py:304-311`). This is a code-path check with import stubs, not a successful standalone run, an API check, or proof that later cached records contain the claimed masks.

P0 counts unparseable Arm A answers against the 8% cap but retains their recorded `y`, computed from whether the parser's prediction equals the label. If failed parses produce no matching label, they count as zero; mask-dependent parsing failures can then bias skill effects even below the cap. The parser implementation is absent here, so I did not verify its failure return values. The card says failed parses will be re-requested if P0 fails, but the runner's cache treats unparsed records as completed (`run_sa10.py:350-374,397-405`); an ordinary rerun skips them. Implement a selective re-request protocol and record provenance. The stated $7 cap is checked after completed calls, while 28 workers may already have calls in flight (`run_sa10.py:384-437`), so it is not a strict maximum total charge.

## Changes since approval

The card explicitly admits that replacing the five-of-six B1 rule makes it easier, and that eight repeats improve power. It also discloses that the B2/B3 source moves to Arm V and its intervals narrow. Additional implications not admitted clearly enough:

1. The B1 change allows one strong pair to carry the mean; the meaning changes, not just sensitivity. The synthetic example above clears with only one positive pair.
2. B4 now says `HOLDS` for any single same-sign significant contrast, even if its effect sizes disagree drastically and other comparisons are inconclusive. The old and new rules answer different questions; the card's sentence “Direct measurement agrees with the additive estimates” overstates this.
3. P3's 99.8% intervals and move from 200 random sets to only 15 designated columns can reduce detection of shared error. Its clean false-void rate does not establish its power on the partial-sharing and candidate-targeted alternatives that matter. The earlier rule's sensitivity was not measured here, so the size and direction of the change are not established.
4. Removing the router-collapse precondition allows a run to be scored where the router is effectively static. The card admits this, but a nonsignificant B3 cannot establish an outcome-based router was meaningfully tested. The removal changes which experiments can receive substantive negative conclusions.
5. Raising the P0 threshold can admit parse failures that depend on masks, changing outcomes rather than merely rescuing a parser. Its aggregate cap does not limit a single log or column. Arm V lacks a parse gate altogether.
6. Moving B2/B3 from additive effects at 9–23 included columns to direct accuracy with exactly six changes the estimand, not only interval width. This is an appropriate direct question but cannot validate the original additive attribution by itself.

## Before any run

### Must fix

1. Restore and verify the runner dependencies; run the unmodified dry-run successfully. Require P1 to compare the pinned digest, check uniqueness modulo row order and enforce the row bounds as well as orthogonality. Inspect alias signatures as well; neither byte-distinctness nor row-canonical uniqueness alone proves independence. Add deliberately shared and row-shuffled shared-OA tests that make the actual P1 gate fail.
2. Freeze the candidate/skill mapping, design and Arm V choices; bind every record and resume cache to hashes of the actual mask, prompt and choices. Stop on mismatch or missing choices. Require complete, parsed Arm V data and prevent final scoring without it.
3. Validate B2/B3 intervals with full-pipeline coverage simulations that include shared training, the actual selectors and the direct binary outcome. Choose a defensible inference procedure and estimand before lock.
4. Replace or constrain the noise-floor variance-share and disattenuation claims. Test residual and randomization error under mask-dependent binary probabilities, explicit interactions and high-order effects. Do not interpret a large ratio when both estimated components are consistent with zero.
5. Establish P3 sensitivity under partial sharing and interactions that target candidates, not merely clean-world specificity. Either strengthen the detection design and its validated power or state that P3 is diagnostic, not proof that shared estimation error is absent. Do not spend on Arm V before checking the preconditions intended to void the run.
6. Fix B1/B4 wording to match their actual mean-pair and sign-only tests. Recompute the pre-lock power and coverage using the same final scorer, draw counts and eight repeats; pin the file versions and disclose unconditional versus non-void power. Agree the changed decision rules before locking.
7. Specify and implement the re-request and parse-failure rules, including Arm V and mask-dependent failures. Treat the budget cap as an approximate stop unless in-flight spend is bounded.

### Disclose

- This is one reused, screened set of 80 logs, with four models and 19 candidate skills. Generalization beyond it is untested. Skill estimates average over roughly half-on masks; direct six-skill accuracy is a different estimand.
- P3's text features are borrowed from the first 15 candidates; its selected sets and text scores need not match the 19-candidate arm, and its null cannot check the validity of the text feature construction.
- P3's 8/300 reported false-void rate at 99.8% has a 95% Wilson interval of approximately 1.4%–5.2%, conditional on those three simulated worlds. Five nominal 0.2% two-sided checks have a union-bound target of at most 1% if their intervals are actually calibrated. The observed 2.7% is not itself evidence that they are calibrated, and it was used to choose the level.
- Pre-lock tuning of bars, threshold and repeat count was done on simulated, not new SA-13, outcomes. The world choices and tuning still limit what the resulting operating characteristics support.

### Not checked

- No actual SA-13 outputs, production APIs, costs, rate limits, model responses or parser behavior were tested. No network or API call was made.
- The exact coverage of the implemented B2/B3 bootstrap under the real selectors and response distribution, and the actual effect of higher-order interactions on all bars, remain unknown.
- The missing imports were stubbed only to inspect the local job builder. Their real implementations were not available in this folder.
