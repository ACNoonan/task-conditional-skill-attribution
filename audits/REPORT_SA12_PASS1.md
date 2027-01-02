# SA-12 audit: the reported routing win is not established

**Verdict: cannot tell whether any of B1, B2 or B3 holds as a claim about the effects of the selected skills.** The frozen scorer correctly produces `ROUTING-HAS-OFFLINE-HEADROOM` under its own arithmetic. Its values, however, mix the effects of other mask columns into the 19 candidate skills. With the original choices held fixed and all 32 mask columns fitted jointly, the B1 estimate falls from +8.15 to +2.75 percentage points; B2 and both B3 estimates move to approximately zero, with intervals crossing zero. The joint fit is a post-data sensitivity analysis, not a validated replacement or a live test.

The original positive **proxy** contrasts are reproducible. The claim that the router's selected skills beat the other selected sets is not established. Do not carry the card's pass sentence as a finding.

## 1. Frozen result and preconditions

I read `SA-12.md` and `analyse_sa12.py` in full, checked the scorer's SHA-256 against the locked value, and ran `uv run --with numpy python analyse_sa12.py --unblind`. It wrote `result_sa12.json`. The scorer uses four models and 80 shared logs. The intervals below are its 10,000-draw paired log-bootstrap 95% intervals, in percentage points (pp).

| Bar | Panel contrast | Estimate [95% interval] | Frozen gate |
|---|---|---:|---|
| B1 | Routed − static | +8.15 [+5.42, +11.09] | clears |
| B2 | Routed − GREP | +5.52 [+1.80, +8.91] | clears |
| B3 | Routed − TF-IDF | +6.35 [+1.95, +10.23] | clears |
| B3 | Routed − BM25 | +6.28 [+1.22, +11.02] | clears |

GREP − static is +2.63 [+0.44, +5.31] pp. The frozen rule uses rounded point estimates: GREP captures 2.63 / 8.15 = **32.3%** of the routed gain, below its 90% threshold. Thus the table and capture rule produce the reported label. D1 gives one-sided permutation p = 0.0050, but tests association with the same contaminated cell estimates, not an isolated effect of a candidate skill.

Panel mean additive scores, **not observed live accuracies**, are:

| Arm | Mean, pp |
|---|---:|
| STATIC | 19.24 |
| GREP | 21.88 |
| TFIDF | 21.04 |
| BM25 | 21.12 |
| ROUTED | 27.40 |
| SHUFFLED | 18.00 |
| ORACLE_SPLIT | 16.38 |

Preconditions:

- **P0:** 15,360 expected Arm 2 records, none missing, no duplicate Arm 2 keys or error/failed records. All stored `y` values agree with the stored prediction and task label. The scorer itself checks missing `y`, not all these conditions; the extra checks are mine.
- **P1:** four folds of 20, 80 distinct task IDs and 80 distinct projects. The split prevents the same log's rollout records from directly entering its training fold.
- **P2:** SHUFFLED − STATIC = **−1.24 [−2.35, −0.20] pp**; its lower bound is not positive, so the programmed void does not fire. The card's assertion that this control has a known true value of zero is not generally true: randomly perturbing a ranking can lower its value. Passing this check does not rule out mask cross-talk.
- **P3:** the card reports size-6 ladder r = **0.343 [0.277, 0.408]** and IV slope 1.29 [0.88, 2.02]. I independently reproduced the pooled correlation: **0.3426 [0.2767, 0.4075]**. The ladder code has a repeated-split bug, explained below. The correlation is positive; its interpretation as a ruler for these routed contrasts is not established.
- **P4:** 38, 39, 34 and 27 distinct routed sets for haiku55, gpt6luna, qwen4 and gemma4. Each exceeds five. This checks variation in choices, not their causal value.
- **P5:** I reproduced the split-half Spearman–Brown cell reliabilities: **0.3740, 0.3545, 0.3402 and 0.3970**, respectively, above 0.30. These measure repeatability of the estimated cells, not whether they isolate individual skill effects.

The main scorer only enforces P0, P1, P2 and P4. It does **not** rerun or gate on P3 or P5; it relies on their pre-lock reports. It also does not print the card's promised 1.29-scaled primary contrast. Scaling the rounded +8.15 by 1.29 gives +10.51 pp, but I would not interpret that as a live gain.

## 2. Why the held-out cells are contaminated

`run_sa10.py:502–528,815–856,911–950` builds one 48-by-32, balanced, low-coherence mask matrix and uses it for **every log and every model**. Each column is on in 24 masks; the largest absolute off-diagonal correlation in this actual matrix is 0.25. The same real and planted skill texts occur across models. In particular, three planted-oracle prompts name a held-out project's correct answer. They appear as mask columns alongside all real skills, including during rollouts of other projects. The 19 primary candidates exclude the seven curated skills and six planted controls **from selection**, not from the masks that produced the outcomes.

There is no direct same-log fold leak in the code I inspected. The defect is different: the fixed mask design makes a candidate's on/off contrast contain outcomes caused by other columns, and the same cross-talk map is used on both sides of the log split. A text router can learn and be rewarded for those shared artefacts. Curated skills were excluded to avoid their provenance leak, but their effects still enter the primary scores through mask correlations.

The scorer's cell is the mean outcome with candidate j on minus the mean with j off. Joint regression instead fits an intercept and all 32 mask columns for each model and log. For this balanced matrix, let R[j,k] be the on-minus-off difference for mask column k when column j changes, and let β[k] be the fitted joint-regression coefficient for column k. The exact in-sample identity is **C[j] = sum over k of R[j,k] × β[k]**. The diagonal R[j,j] is 1; the other terms are cross-talk. It is exact here because the joint-fit residual is orthogonal to the intercept and every mask column. For example, if j has no effect but a different binary column has a one-unit effect and R[j,k] = 0.25, the frozen cell for j is +0.25. The extra term disappears if the design columns are orthogonal or if the other fitted coefficient is zero.

This is an algebraic decomposition of the observed data, **not proof that the joint coefficients are causal effects**. The joint model is full rank (33 including intercept), condition number 42.94, and has only 15 residual degrees of freedom per log. It removes linear cross-talk in this fixed matrix, but interactions, sampling noise, nonlinearity, and extrapolation from masks with 10–23 skills to a six-skill set remain. The separate OLS sensitivity therefore cannot establish a live effect either.

For the *original fixed choices*, the following components are in pp. They add to the frozen contrast up to rounding. Each component and its paired-log interval is in `audit_sa12_results.json`.

| Contrast | Joint candidate coefficients | Cross-talk from other candidates | Curated columns | Planted null columns | Planted oracle columns | Frozen total |
|---|---:|---:|---:|---:|---:|---:|
| Routed − static | +2.75 | +3.45 | +1.43 | −0.10 | +0.63 | +8.15 |
| Routed − GREP | −0.30 | +3.69 | +1.72 | −0.15 | +0.56 | +5.52 |
| Routed − TF-IDF | +0.06 | +3.38 | +2.09 | +0.89 | −0.07 | +6.35 |
| Routed − BM25 | +0.39 | +3.97 | +0.76 | +0.82 | +0.32 | +6.28 |

The original choices scored with joint coefficients have these paired-log bootstrap intervals:

| Contrast | Joint-score estimate [95% interval], pp | Change from frozen point estimate |
|---|---:|---:|
| Routed − static | +2.75 [+0.57, +4.93] | −5.40 |
| Routed − GREP | −0.30 [−3.58, +2.58] | −5.82 |
| Routed − TF-IDF | +0.06 [−4.05, +4.14] | −6.29 |
| Routed − BM25 | +0.39 [−3.98, +4.67] | −5.89 |

Those intervals hold the choices fixed and condition on the observed masks; they do not include uncertainty from refitting the router or drawing new masks. They are not confirmatory intervals for live task accuracy. The shift is a comparison of estimands, not a measured amount of causal bias under an established linear data-generating model.

## 3. A known-zero negative control

`audit_sa12.py` constructs a synthetic binary outcome using only the **seven curated mask columns**, never any of the 19 candidate columns. For each log, BM25 text matching selects one curated column, and the outcome is exactly that column's mask bit. Thus changing any candidate while holding the curated columns fixed has exactly zero effect. The seven text-defined groups contain 5, 2, 13, 15, 0, 16 and 29 logs. I ran the scorer's selection and value rules on the same real masks and log texts, with this constructed outcome repeated across the four model slots. The intervals resample the 80 logs; they are conditional on the constructed data, not a false-positive rate over independent experiments.

| Contrast | Frozen scoring on known-zero data, pp [95% log interval] | Joint score of the same choices |
|---|---:|---:|
| Routed − static | 0.00 [0.00, 0.00] | 0.00 |
| Routed − GREP | +3.02 [+1.04, +5.21] | 0.00 |
| Routed − TF-IDF | +51.04 [+44.79, +57.29] | 0.00 |
| Routed − BM25 | +40.94 [+35.10, +46.88] | 0.00 |

The maximum absolute joint coefficient of a candidate is 1.3 × 10⁻¹⁵. This control proves that positive B2 and B3 **proxy contrasts** can appear when every candidate's true effect is zero. The synthetic effects are deliberately large and are not estimates of the real experiment's bias. The control does **not** reproduce the entire pass: B1 is zero, P2 is 0.00 [0.00, 0.00], and P4 fails because the router gives only three distinct sets per model. The card would return `ROUTER-COLLAPSED`; do not present this as a false full-label pass. D1 p = 0.214 in this control. Four additional nuisance-only Boolean controls are recorded in the results file; they are exploratory and likewise are not false-positive-rate estimates.

P2's failure to flag this control is material: its null check asks whether shuffled choices outperform static, not whether the candidate cells are free of effects from the other mask columns. P4 catches this particular constructed null, but passing P4 on the real data does not establish that cross-talk is absent. D1's permutation p-value tests association between text and the **measured C cells** under its permutation assumptions; rejecting that null does not separately establish that text predicts candidate-specific causal effects.

## 4. Other analyses and defects

### Changing the analysis changes the conclusion

I also refitted the choices using the 32-column joint coefficients and scored them with those coefficients. The result was routed − static **+8.48 [+4.55, +12.52]**, routed − GREP **+5.02 [+0.15, +9.64]**, routed − TF-IDF **+5.44 [−0.20, +10.95]**, and routed − BM25 **+5.77 [−0.30, +11.73]** pp. These are a different router and different static and GREP fills. I retained the original shrinkage formula even though its variance model was derived for the original cell estimator, so these values are sensitivity results, not an alternative preregistered verdict.

I separately trained choices on one half of the masks and scored on the other, averaging 200 shared random splits. The respective contrasts were **+0.75 [−0.12, +1.85]**, **−2.24 [−4.70, −0.24]**, **−7.07 [−11.29, −3.34]**, and **−7.10 [−11.32, −3.24]** pp. This changes the router to one trained on only 24 masks and can increase shrinkage or selection noise. It is not a clean estimate of the original 48-mask router, and splitting a fixed correlated design does not by itself guarantee removal of all cross-talk. It shows sensitivity, not a replacement verdict.

### The ladder's 50 supposed splits are one split

In `prelock_sa12.py:60`, the generator creates a fresh RNG with the **same seed inside every iteration**. All 50 half-splits are identical. This does not change the directly computed full-data Pearson correlation, but it means the purported 50-split IV ruler is one split repeated 50 times. The scorer does not use the ruler in its gate, so this bug moves B1–B3 by **zero in the frozen label**. It does undermine the card's statement that the 1.29 multiplier validates its primary contrasts.

`audit_ladder.py` reconstructs the ten size-6 chains from the recorded SA-10 seed; I checked the reconstruction against `sa10_chains.json`. With 50 genuinely distinct random splits and 1,000 paired log-bootstrap draws, the pooled IV slope is **1.445 [1.083, 2.029]**, versus the card's one-split **1.29 [0.88, 2.02]**. Restricting the comparison to variation *within each model and log* across its ten size-6 sets gives Pearson **0.401 [0.324, 0.469]** and IV slope **1.616 [1.250, 2.411]**. This is positive evidence that the tested random prefix sets' scores track their observed outcomes. It still does not validate a single multiplicative conversion for selectively routed sets, the four routed-versus-baseline contrasts, or extrapolation from Arm 2's larger masks. The IV split halves also share the finite mask design; their errors need not satisfy the claimed independent-noise assumption.

### The log bootstrap is narrower than the scientific uncertainty

The scorer pairs each resampled log across models, as the card specifies. However, the 48 mask rows and their cross-correlations are shared across every log and model and are never resampled. The bootstrap also resamples already-computed cross-fitted scores without refitting the training folds or selections. Its intervals therefore do not measure uncertainty from mask design, training the policy on a new sample, model selection, or the additive surrogate. I did not establish a valid replacement coverage rate or quantify how much those omissions change each bar's interval. The sign of the error in interval width is not known.

### Smaller card/scorer discrepancies

- The card requires GREP signatures of four consecutive tokens. `analyse_sa12.py:79–95,102–125` also permits two- or three-token runs when a quoted segment is short. Excluding those short runs changes **zero log hit patterns and zero model-log choices** here. B1 and B3 are unchanged, and B2 remains +5.52 pp; this is a latent discrepancy, not an explanation of the observed pass.
- The gate uses contrasts rounded to 0.01 pp before checking whether the lower bound is positive. A true lower bound between 0 and 0.005 pp can round to zero and fail a gate. No reported bar is close enough for this to change this label.
- `SA-12.md:347` says the 80 logs were chosen for bare accuracy below 15% on every model. The SA-10 selection instead caps the **share of ceiling logs** at 15% per model; it does not impose an accuracy ceiling on every log. Of the selected 80, 11, 4, 2 and 11 had 4/4 bare screening successes for the four models; 22 logs reached 4/4 on at least one model. This is a scope error, not a measured change to any bar.
- The power simulation in `power_sa12.py` uses the observed mask matrix but plants the routable interaction in the candidate coefficients. Its reported null and power are not a calibration against this audit's text-dependent nuisance-only mechanism. I did not rerun or recalibrate its 150 simulations.

## 5. Bar-by-bar judgment

| Bar | Audit verdict | Reason |
|---|---|---|
| B1 | **Cannot tell** | The frozen proxy is positive, and the original choices retain a positive joint-score interval. But +5.40 pp of the 8.15 pp point estimate is removed by the joint projection; that alternative makes strong linearity and extrapolation assumptions. The half-mask sensitivity crosses zero. No observed six-skill routed-versus-static outcomes are available. |
| B2 | **Cannot tell** | The frozen +5.52 pp becomes −0.30 [−3.58, +2.58] under joint scoring of the same choices. A known-zero candidate-effect control produces a positive B2 proxy. This does not prove GREP wins live. |
| B3 | **Cannot tell** | The frozen +6.35 and +6.28 pp become +0.06 [−4.05, +4.14] and +0.39 [−3.98, +4.67] under joint scoring of the same choices. The known-zero control produces large positive B3 proxies. This does not prove lexical retrieval wins live. |

The frozen label is a faithful reading of the implemented gate, not a defensible substantive verdict. A fresh live comparison of the actual selected six-skill sets, or a new design that independently randomizes masks across logs and explicitly validates the chosen score against those sets, is needed to resolve the question. This audit does not preregister or authorize that study.

## 6. Reproduction, scope, and what I did not check

- Run `uv run --with numpy python audit_sa12.py` for the fixed-choice decomposition, the joint-fit and split-mask sensitivities, GREP check, P5, and synthetic controls. It writes `audit_sa12_results.json`. Its bootstrap seed is 20261229, so its intervals around reproduced original contrasts differ slightly from the frozen scorer's seed 20261227.
- Run `uv run --with numpy python audit_ladder.py` for the ladder checks. It writes `audit_ladder_results.json`. It reconstructs the chains from the seed and uses the supplied raw rollout files; no API calls are made.
- Generation source inspected: `~/Documents/skill-attribution/experiments/skill-attribution/run_sa10.py` and `prelock_sa12.py`. The stored chain file was checked against the reconstruction. I did not rerun the API calls or independently audit the upstream corpus, induced-card provenance, model provider, endpoint or parsing implementation beyond stored `pred`/`y` agreement.
- I did not independently reproduce P2's SA-11 pre-lock calibration, audit its underlying dataset, verify the cited papers, estimate a full refit/bootstrap coverage rate, measure model-call dependence, validate OLS linearity or interactions, or observe the selected six-skill sets live. I did not claim that the null simulation represents the true data-generating process.
- The files are a blind audit of the locked experiment, not a second preregistered experiment. All alternative analyses were selected after the frozen result was seen.
