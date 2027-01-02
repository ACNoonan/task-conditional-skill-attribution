# SA-13 Arm A audit

**Verdict: the positive correlation is reproducible, but it does not establish the broad interpretation that models recognize which skill helps which individual log.** A log-blind label-voting classifier produces an even larger correlation and a near-zero placebo on the same designs. This is a counterexample, not evidence that the real models used that shortcut. SA-13 remains **VOID**: Arm V failed its prespecified parse gate. Every Arm A reading below is exploratory, not a reinstated pass.

## Scope and computation

The audit used the four local rollout files and the 80 local tasks. No network or model API was used. For each model and log, `audit_sa13.py` rebuilds the 48 × 47 design and checks each Arm A key against an independently constructed SHA-256 tag of the IDs in its design row. It reads the stored `y` and checks it against the recorded prediction and true label. The key validates the recorded selection **tag**, not the actual prompt text sent: the rollout records do not contain the full prompt or an independently recorded list of its contents. The five locked source-file hashes match the card.

The cell estimate is the average accuracy in the 24 rows showing a skill minus the average in the 24 rows omitting it. For example, haiku55 on `log-013056b1-eb9a-4340-821f-5b56fe28d6d3` has 4 correct with `induced-00` and 8 correct without it: 4/24 − 8/24 = −0.1667, or −16.67 percentage points. The equal denominator comes from the balanced design; it describes a skill's marginal contrast over the other notes and prompt sizes in this experiment, not that skill alone. Each model's 19 × 80 matrix is double-centred by subtracting its skill mean and log mean and adding back its overall mean. Pearson correlation compares the resulting entries, and the six pair correlations are averaged. The 95% interval resamples the same 80 logs for all models, recalculating the centring each time. This keeps the dependence between the six pairs; it assumes logs are an appropriate resampling unit and does not account for selection or prior exploration. Rank correlation, label-conditioned permutations, and the independent-outcome and log-blind simulations below test different failure modes rather than replacing that assumption.

## 1. Recompute from raw

**Holds as a numerical description.** All 15,360 expected Arm A keys are present once, and all stored binary scores agree with the recorded prediction and label. Independent on-minus-off cells equal `analyse_sa13.py:cells` exactly to machine precision. Using 10,000 paired log-bootstrap draws with audit seed 105193:

| Model pair | Pearson r | 95% log-bootstrap interval |
|---|---:|---:|
| haiku55 / gpt6luna | 0.3897 | [0.2571, 0.5012] |
| haiku55 / qwen4 | 0.3574 | [0.2542, 0.4483] |
| haiku55 / gemma4 | 0.4454 | [0.3228, 0.5479] |
| gpt6luna / qwen4 | 0.4423 | [0.3050, 0.5492] |
| gpt6luna / gemma4 | 0.4914 | [0.3334, 0.6120] |
| qwen4 / gemma4 | 0.4928 | [0.3675, 0.5960] |

The mean is **0.4365 [0.3231, 0.5272]**. All six intervals exclude zero. The unmodified scorer gives the same point estimates and mean **0.4365 [0.3236, 0.5267]**; the small interval difference is from its different bootstrap seed. The intervals are for the fixed four models and fixed skill set, not a sample of model families or skills.

## 2. Design and placebo

**Holds for the checks, with an evidence limit.** All 320 reconstructed 48 × 47 designs are balanced and orthogonal and distinct even after row-order canonicalization. Their aggregate digest matches the card's `cff51ad90d697e2cb803cdb05c858cfa97c090e1d8be0d4ad40a729706d4f995`. Each of the 15,360 rollout key tags agrees with its reconstructed selected IDs. This is stronger than merely reading the generator, but is not an independent capture of the prompts, as stated above.

The 15 unused columns have mean r = **−0.0031**, 95% log-bootstrap interval [−0.0266, 0.0208]; the scorer's locked 99.8% interval is [−0.0396, 0.0341]. The interval includes zero; that does not prove the true statistic is exactly zero. Decoding each log's outcomes with a randomly reassigned log's design within the same model, 5,000 times, gives null 2.5th–97.5th percentiles [−0.0270, 0.0281], median −0.00004. This rejects the particular shared-mask artifact and supports the key/design mapping; it does not exclude the label shortcut in §3.

## 3. Trivial structure and sensitivity

The 15 induced primary notes name a past-case label; at least one procedural note also names an output label. Those notes are not hidden from the models: `run_sa10.py:332–347` places each selected note's text in the prompt, alongside the complete label list. A note naming a label is not automatically a label for the current log. The relevant concern is that a shared tendency to repeat labels in the notes can make accuracy appear skill-by-log dependent because correctness depends on the log's label.

**Constructive counterexample.** `audit_vote_null.py` uses the exact four sets of masks and the actual task labels, but a classifier whose prediction never reads the log or project: it chooses the most common label in the 15 selected induced notes, breaking ties by the fixed label-list order. Its four accuracies are 2.63%, 2.66%, 2.71%, and 2.45%, versus 38.52%–44.22% for the real models. Its six primary pair correlations are 0.5430, 0.5406, 0.5364, 0.6111, 0.6293, and 0.6049; their mean is **0.5776**. Its unused-column placebo mean is **0.00019**. Thus independently randomized designs and a null placebo do not distinguish shared label-response bias from more general skill–log understanding. The counterexample is a demonstration of non-identification, not a fitted explanation or an estimate of how much of the observed effect comes from label voting.

For an additional conditional null, `audit_labels.py` permutes log vectors independently within each actual label in each model, preserving each model's entire class-specific skill-effect distribution. Over 10,000 permutations its mean correlation is 0.2944, with 2.5th–97.5th percentiles [0.2610, 0.3358], versus observed 0.4365; one-sided Monte Carlo p = 0.00010. This reveals a large class-level contribution under that conditional null and additional alignment not explained by that null. Eight of 17 observed labels are singletons or pairs; the null retains those labels' limited variation, and this is an exploratory conditional test, not a fresh preregistered result. It cannot estimate the causal fraction attributable to label bias.

**Other sensitivities.** Mean r and log-bootstrap 95% intervals unless otherwise stated:

| Check | Result |
|---|---|
| Remove every log at observed 0% or 100% for any model | 33 of 80 remain; 0.5091 [0.3900, 0.5990]. This selection uses observed outcomes and changes the target. |
| Leave one primary skill out | 0.3110 to 0.4526. Dropping `induced-08`, which names the compiler-issue label, causes the largest drop, from 0.4365 to 0.3110. |
| Leave one log out | 0.4050 to 0.4439; the largest drop is when removing `log-a338671d-9a21-43c4-82ba-078fa478dd1c`. |
| Spearman rank correlation of already double-centred cells | Mean 0.1839; pair range 0.1291–0.2323. Ties use average ranks. |
| Drop unparseable prompts and recompute on/off means | 0.4458 [0.3312, 0.5381]. Because on/off counts are then unequal and missingness may depend on the prompt, this is a sensitivity, not an unbiased repair. |
| All 26 real skills (primary plus seven curated) | 0.4160 [0.3264, 0.4924]. |
| All 29 non-oracle columns, including three planted nulls | 0.3982 [0.3104, 0.4740]. The brief's 26 excludes these three nulls as well as the oracles. |
| All 32 columns, including three planted oracles | 0.4105 [0.3201, 0.4894]. The oracles explicitly name the answer for particular projects; this is not a clean general-skill test. |
| Four procedural notes only | 0.1318 [0.0062, 0.2641]; pair r values 0.0366–0.1776. Only two of six pairwise intervals exclude zero. One of these notes names an exact output label. |

Observed floor/ceiling log counts are haiku55 24/6, gpt6luna 29/6, qwen4 17/0, gemma4 31/4. Dropping any log extreme for any model rules out extreme logs alone as the source, but does not eliminate saturation or difficulty effects on remaining logs. Arm A unparseable counts are 12/3,840 for haiku55, 210/3,840 for qwen4, and 0 for each other model. The default counts them wrong. Their removal does not erase the finding; it does not fix the separate Arm V gate failure.

As a further descriptive adjustment, 16 of 19 primary notes explicitly contain one of the 21 exact label strings. There are 63 matching note–log-label cells among 1,520. Regressing each model's double-centred cells on a double-centred exact-label-match indicator gives slopes 0.1815, 0.1802, 0.2771, 0.2633; the residual cross-model mean r is 0.2977. Subtracting each skill's within-label mean before centring instead gives 0.2613. These are post-hoc projections on the same data, and neither separates label copying from real label-related evidence or estimates a causal contribution. The full explicit-label mapping and all leave-one-out values are in `audit_results.json`.

**Verdict:** The positive raw association survives these perturbations. The stronger semantic interpretation **does not hold as an identified conclusion**: the log-blind counterexample suffices to refute that inference, while the conditional test also shows residual alignment beyond its particular class-only null.

## 4. Inference

**Holds against the two stated nulls, not against all plausible explanations.** In 5,000 independent permutations per test, shuffling complete log identities between models gives mean-r null median −0.0012 and 95% range [−0.0275, 0.0311]; shuffling skill identities within each log and model gives median −0.0006 and range [−0.0276, 0.0328]. No permutation reaches 0.4365; the plus-one one-sided p value is 1/5,001 = **0.00020** for each. Both destroy class and skill pairing, so neither rules out label-conditioned bias. The within-label permutation and its much higher null in §3 is the more discriminating check. All permutation tests are exploratory and rely on the stated exchangeability; they do not independently establish generalization to new logs or new models.

## 5. Independent-outcome controls

**Holds for this null; not a guarantee against structured mechanisms.** `audit_sa13.py` generated 1,000 independent Bernoulli datasets using the observed solve rate separately for each model and log, on the actual independent designs. The synthetic outcomes have no skill effects. The doubly centred mean r has 2.5th/median/97.5th percentiles **−0.0269 / −0.0006 / 0.0288**, and none reaches the observed 0.4365. Pairwise null means range from −0.0019 to 0.0023. Thus shared floors, ceilings, and model/log solve rates alone, with independent binary outcomes, do not manufacture the observed correlation through the centring. This simulation does not cover shared label-response bias, correlated model errors, or all outcome mechanisms; the log-blind vote in §3 is a working structured counterexample.

## 6. Noise-corrected correlation and variance share

**Noise-corrected r: cannot tell its true size; do not present 0.7419 as a trustworthy estimate of latent agreement.** The locked scorer reports **0.7419 [0.6380, 0.8333]**. It estimates each model's signal variance by subtracting the 15-column residual noise estimate from its double-centred cell variance, then divides the sum of pairwise cross-covariances by the sum of the geometric means of the paired signal variances. In the actual data, those sums are 0.024817 and 0.033452, giving 0.024817 / 0.033452 = 0.7419. Division attempts to undo attenuation by noise; it requires that the subtraction estimates the relevant error and that remaining errors do not share the cross-model pattern. A near-zero estimated signal makes the denominator unstable. Interactions can be aliased into residuals, prompt contexts differ, and the label-voting mechanism shows that a large corrected value need not mean log comprehension. The scorer's own corrected placebo point estimate is **−4.1664**, with 81.72% of bootstrap draws undefined. In the 1,000 independent binary nulls, the correction is defined in 67.7%; its defined 2.5th–97.5th percentiles are **−4.4407 to 3.7387**. The real-data denominator is not near zero, so these null results demonstrate a failure mode, not that its interval necessarily has that coverage.

For a second check, 150 random complementary 24/24 prompt splits were decoded with each half's own on/off counts. The median within-model correlations of centred half-cell estimates are **0.1345, 0.1187, 0.0882, 0.1565** in model order. The median of the mean cross-model opposite-half correlations is **0.2429**. A standard independent, unbiased error model would not predict cross-model signal correlations exceeding all four within-model reliabilities; the discrepancy makes simple disattenuation questionable. The halves partition one orthogonal design and can carry dependent aliasing and imbalance, so these are split diagnostics, not independent replicate reliability estimates. Their split-to-split 2.5th–97.5th percentile ranges are in `audit_results.json`; they are not population confidence intervals.

**Task-conditional variance share: cannot trust the reported percentage or its nominal interval.** The locked scorer reports:

| Model | Skill-mean component | Skill-by-log component | Reported share and 95% interval |
|---|---:|---:|---:|
| haiku55 | 0.000150 | 0.004581 | 0.9683 [0.8973, 0.9840] |
| gpt6luna | 0.000038 | 0.004877 | 0.9923 [0.9409, 0.9984] |
| qwen4 | 0.000378 | 0.006128 | 0.9419 [0.8599, 0.9620] |
| gemma4 | 0.000230 | 0.006927 | 0.9678 [0.9183, 0.9789] |

The share divides the estimated skill-by-log variance by the sum of it and the estimated skill-mean variance. For haiku55, 0.004581 / (0.000150 + 0.004581) = 0.9683. The subtraction of residual noise from the interaction component and subtraction of interaction mean square from the skill-mean component are intended to isolate the two variance sources, but require the residual to measure the right noise and the decomposition to describe the target. Alternatives such as independent repetitions or explicitly modelled interactions would need new data or assumptions; these half splits do not supply independent designs.

The component gate is also miscalibrated under a concrete null. `audit_null_calibration.py` generated 300 independent-outcome datasets at the observed model/log rates and used 500 log-bootstrap draws each. The nominal 95% lower bound for the **zero** skill-mean component was positive in **127/300, 127/300, 134/300 and 130/300** simulations, respectively (42.3%, 42.3%, 44.7%, 43.3%). The interaction lower bound was positive in 4, 12, 6 and 5 of 300. Both component bounds were positive, and a spurious share therefore reported, in 2, 3, 1 and 3 of 300; those reported null shares ranged 0.9672–0.9963. The low joint false-report frequency in this particular null does not validate the component intervals or share estimates when signal is present. Resampling logs adds variability to the squared skill means, so this percentile bootstrap can place the skill-mean lower bound above zero even at a true zero. No calibrated coverage study under real interactions or plausible alternatives is available here.

## Reproduction

Run from this directory with no network:

`OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --offline --with numpy --with scikit-learn python audit_sa13.py`

Run the same command with `audit_labels.py`, `audit_vote_null.py`, and `audit_null_calibration.py` for the additional checks. The `audit_*_results.json` files preserve the numbers and seeds; `audit_run.log` is the primary script's console output. The tests use the stored prediction and parse flags rather than re-parsing raw text.

## Strongest supported sentence, disclosure, and unchecked items

**Strongest supported sentence:** In this exploratory Arm A analysis, the four fixed models' estimated accuracy contrasts for the 19 fixed notes across these 80 build logs are positively correlated after removing note and log means: mean pairwise r = 0.4365 [0.3231, 0.5272].

**Disclose beside it:** The card is VOID on the prespecified Arm V parse check; this is a post-void, same-corpus reading. The notes often name output labels. A classifier that ignores the log and votes over those names produces mean r = 0.5776 and a near-zero placebo on the same designs. The association is therefore not evidence by itself that models identify log-specific useful skills. Estimates average over 9–23 notes, not a six-note deployment. The 0.7419 corrected correlation and 94–99% variance shares are not validated: the split diagnostic challenges the noise model, and the variance-component bootstrap fails the null calibration above. The models and skills are fixed; the interval resamples logs only.

**Not checked:** the actual submitted prompt text, API responses beyond the stored first 100 raw characters, independent parser re-execution, the provenance or semantic paraphrases of every note beyond the exact-label inventory, independent new logs or models, live six-skill efficacy and the Arm V contrasts, or whether real models actually use the label-voting shortcut. I did not rerun the full A1 script because it also scores the separately voided Arm V; I directly compared the locked Arm A scorer functions and their inputs. The conditional permutation is not a causal decomposition, and no analysis here proves the true corrected correlation or variance shares.
