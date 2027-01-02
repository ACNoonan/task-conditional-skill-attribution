# SA-12 retraction audit

## Bottom line

**Retract the interpretation of `ROUTING-HAS-OFFLINE-HEADROOM`. Do not replace it with a claim that text retrieval beats routing, or that routing ties static.** The locked calculation did produce its registered +8.15 pp result, but a zero-effect placebo produces spurious gains in the same replay. The proposed split-mask replacement also has demonstrable bias, including in comparisons with text arms. The size and direction of the remaining bias on the real data are not identified.

The honest result is: **this offline replay is inconclusive about the relative causal value of the selectors.** The selected sets were never run. A live, independently evaluated comparison could answer that question; this audit does not justify choosing a winner or authorizing a particular live study on its own.

All values below are percentage points (pp) unless marked as correlations. The original registered intervals are paired 95% log-bootstrap intervals. The post-hoc intervals use the same log bootstrap on fixed fitted predictions; they do not account for uncertainty from the shared mask design, refitting selectors, or the limited random splits. The 80 logs are shared across four models, not 320 independent logs. The simulations and alternative analyses are post-hoc, not new registered tests.

## How the bias arises

For a given log in a linear additive example, let the outcome equal an intercept plus the sum of each skill's on/off indicator multiplied by that skill's true effect. The scorer's difference-in-means estimate for candidate j is its true effect plus, for every other skill h, that other skill's true effect multiplied by the difference in h's on-rate between the masks where j is on and the masks where j is off. That extra term is zero only when the other columns balance between those groups, or their effects cancel. Holding out logs does not balance mask columns because each log uses the same mask matrix.

The scorer correctly computes its registered difference in means on these observed masks. Here “bias” means deviation from the simulated skills' known additive causal effects, not an arithmetic error in that registered statistic. In the simulations, the true value of a selected set is the sum of its six coefficients; this equals the set's effect relative to switching those six skills off because the simulated outcome is additive. Actual outcomes need not obey that assumption.

For example, candidate `induced-01` and noncandidate `curated-RC1` each occur in 24 of 48 masks and co-occur in 9. The curated skill is on in 9/24 masks with the candidate and 15/24 masks without it. Its extra contribution to the candidate's measured effect is therefore −0.25 times its true effect: a +20 pp curated effect creates a −5 pp candidate estimate even when the candidate's own true effect is zero. This is a calculation on the actual mask matrix, not an estimated effect of the real curated skill.

Joint regression instead adjusts for all included columns under an additive linear outcome model; independent new randomized masks and live evaluations are other alternatives. Joint regression can remove the illustrated additive cross-column term but not arbitrary interactions, finite-sample outcome noise, or selection effects. The current matrix has 48 rows and 32 columns; with an intercept its regression design has rank 33 and condition number 42.94, leaving 15 residual degrees of freedom per log. Its coefficients are therefore a sensitivity analysis, not ground truth.

## 1. Shared masks inflate outcome-trained arms, but not text arms

**Verdict: does not hold as stated.** The shared-mask mechanism is real; the assertion that text arms are unaffected is false, and the sign and size of each real-data arm's error are not established.

**Reproduction.** The substrate contains one 48 × 32 mask matrix, and `analyse_sa12.py:371-394` applies it to all 80 logs and all four models. There are no missing loaded outcomes, and folds have 20 logs each. The four models' skill IDs, strata and texts match; an oracle's `screen_hits` metadata differs for one model. The saved rollout keys refer to mask indices; I did not independently verify the prompts actually sent to the models. The largest absolute cross-column mask correlation is 0.25. The locked scorer's SHA-256 matches the hash in the card.

An independent placebo using 40 new random 19-column matrices, the real outcomes, and the actual TF-IDF/BM25/GREP feature matrices found mean locked scores of STATIC **+7.32**, ROUTED **+9.21**, TF-IDF **+0.13**, BM25 **+0.56**, and GREP **+7.05**; every fake skill has true effect zero. Across fake matrices, the ROUTED-minus-TFIDF mean was **+9.08** (Monte Carlo standard error 0.57). This reproduces selection-linked inflation in this placebo. GREP is not purely text-based: it fills unmatched positions from STATIC's outcome-trained ranking.

**Own check against the general claim.** I generated known, exactly additive outcomes on the real masks using coefficients obtained from a joint projection of the observed outcomes, rescaled so all probabilities lie between 0.05 and 0.94. The simulation defines these coefficients as truth; it does not establish that they are the real effects. Across 20 independent binary-outcome draws, locked TF-IDF had mean measured value **8.42** versus true **7.55**, bias **+0.87** (Monte Carlo SE 0.31); BM25 had measured **8.95** versus true **7.41**, bias **+1.54** (SE 0.42). Full-mask STATIC and ROUTED biases were **+1.70** (SE 0.65) and **+1.95** (SE 0.66). Text-only selection avoids selecting on outcome estimates, but it does not make the difference-in-means scores immune to the fixed matrix's cross-column imbalance. These results demonstrate possibility and calibration under this specific simulated model, not the bias of the real arms.

## 2. Locked-scorer placebo

**Verdict: holds as a reproduced placebo result; it does not measure the real-result bias.**

**Reproduction.** `posthoc_sa12.py 20` gave placebo ROUTED minus STATIC **+2.03**, SD **2.13**, range **0.00 to 5.97** over 20 fake matrices. ROUTED minus SHUFFLED averaged **+2.08**. The 20-draw result has Monte Carlo SE about **0.48**. Zero of 20 draws reached +8.15; that is not evidence that the true tail probability is zero.

**Own check.** With a different seed, 40 new fake matrices, and the real skill text scores rather than the script's zeroed text features, ROUTED minus STATIC averaged **+1.89**, SD **1.78**, Monte Carlo SE **0.28**. Every fake skill's true effect is zero. The full absolute scores are in claim 1. This independent result supports a nonzero placebo artifact but also shows why **+2.03 cannot simply be subtracted from +8.15**: the real columns have different fixed relationships to the real outcome-generating columns, and real skills can have genuine effects.

## 3. Split-mask replay numbers

**Verdict: holds for the reported calculation, not as a causal ranking.**

**Reproduction.** `posthoc_sa12_split.py 40 15` produced:

| Comparison or arm | Mean / difference | 95% log-bootstrap interval |
|---|---:|---:|
| STATIC | 13.40 | — |
| ROUTED | 14.13 | — |
| TF-IDF | 21.11 | — |
| BM25 | 21.21 | — |
| GREP | 16.31 | — |
| ROUTED − STATIC | +0.73 | [−0.17, +1.81] |
| ROUTED − TF-IDF | −6.97 | [−10.92, −3.39] |
| ROUTED − BM25 | −7.08 | [−11.15, −3.33] |
| ROUTED − GREP | −2.18 | [−4.39, −0.34] |
| ROUTED − SHUFFLED | +1.58 | [+0.04, +3.41] |

The 15-draw fake-column placebo ROUTED minus STATIC averaged **−0.11**, SD **0.34**, Monte Carlo SE **0.09**. Thus the interval for +0.73 crosses zero; it is not proof of equality. Likewise the other intervals describe this estimator, not necessarily the true arm contrasts.

**Own check.** My separate 40-draw placebo, using real text features and eight splits per draw, gave split ROUTED minus STATIC **+0.10** (SE 0.08), versus **+1.89** (SE 0.28) with the full-mask replay. It also gave split ROUTED minus TF-IDF **−0.11** (SE 0.51). This supports the claim that this *particular random-column placebo*, averaged over newly generated fake matrices, is approximately calibrated; it does not establish calibration on the fixed real columns. Claim 4 demonstrates the failure.

## 4. Split-mask unbiasedness and STATIC's drop

**Verdict: does not hold.** Splitting fixed masks is not, by itself, an independent randomization of the other mask columns. The placebo's calibration after averaging over new fake columns does not imply that the real fixed columns are calibrated, nor that mask-learning versus text comparisons are unbiased.

**Own zero-effect counterexample.** On the actual 48 masks, I set all 19 candidate effects to exactly zero. Only `curated-RC1`, outside the candidates, had an effect, varying by log from 0.10 to 0.85; the outcome was its exact additive expected value, with no binary sampling noise. The nuisance column was selected solely as the noncandidate with the largest absolute correlation to a candidate. Across 100 random splits, averaging both directions, the split replay reported STATIC **+4.60**, ROUTED **+4.53**, TF-IDF **−1.12**, and BM25 **−0.84**, when every corresponding true candidate score was **0**. Thus split ROUTED minus TF-IDF was **+5.65** even though its true contrast was **0**. The mean split ROUTED minus STATIC was only **−0.07**, showing why that single placebo contrast can miss a large arm-versus-text error.

For the selected nuisance/candidate pair, the two complementary halves' correlations across these 100 splits correlated **−0.978**. This describes variation across splits of the same fixed matrix; it is not a claim that all pairs have that correlation. Randomly selecting rows from independent newly generated masks can have different calibration properties. Here the original 48 masks are fixed and complementary, and the two halves are not independent replicates of the realized matrix.

**Second check with noise.** In the 20 binary draws described in claim 1, split ROUTED minus BM25 averaged **−3.81**, while the true contrast of the selected sets averaged **−2.53**: bias **−1.28**, Monte Carlo SE **0.48**. Split ROUTED minus STATIC averaged **+0.73**, versus true **+0.94**, bias **−0.21** (SE 0.09). This is one constructed data-generating process, not a correction factor for SA-12.

**How much of the real STATIC drop is learning loss?** The observed drop is **19.24 − 13.40 = 5.84 pp**, but the actual two components cannot be identified from these data without additional assumptions or independent evaluation. I calculated an explicitly assumption-dependent decomposition using the same 40 splits: score each selection against the full-data joint-OLS coefficients as a proxy for effects. The proxy score falls from **14.53** for the 48-mask selection to **12.89** for the 24-mask selection, a **1.64 pp** selection difference. The difference between the DiM score and that proxy falls from **4.72** to **0.52**, a **4.20 pp** discrepancy difference. The two differences add to **5.84 pp**. These are *not* identified honest loss and removed leakage: the proxy is fit on the same outcomes, assumes additivity, and may itself be biased or noisy. Its data-dependent selections share those outcomes. The JSON field named `truth_pp` in `audit_real_proxy_result.json` is this proxy, not truth.

By contrast, in the exact-additive simulation where truth really is known, STATIC fell **8.43 → 5.77**, a **2.66 pp** observed drop. The true value of its selections fell **6.35 → 5.64**, or **0.71 pp**; score bias fell **2.08 → 0.14**, or **1.95 pp**. That decomposition is valid for that simulation only and illustrates why the real drop cannot be assigned to one cause.

## 5. Cross-model skill correlations

**Verdict: cannot tell whether most of the real correlation is leakage.** The numerical pattern is reproduced and demonstrates a serious shared-mask artifact. It does not quantify how much of the real correlation is artifact versus genuine shared effects.

**Reproduction.** For all 26 real skills, the six cross-model raw correlations were:

| Model pair | Full 48, real skills | Full 48, fake-column mean | Disjoint 24-mask halves, real skills |
|---|---:|---:|---:|
| haiku55 / gpt6luna | 0.459 | 0.351 | 0.141 |
| haiku55 / qwen4 | 0.362 | 0.262 | 0.113 |
| haiku55 / gemma4 | 0.514 | 0.396 | 0.164 |
| gpt6luna / qwen4 | 0.502 | 0.413 | 0.137 |
| gpt6luna / gemma4 | 0.566 | 0.470 | 0.169 |
| qwen4 / gemma4 | 0.537 | 0.440 | 0.156 |

The same-half 24-mask raw range was **0.321–0.527**; disjoint was **0.113–0.169**. The placebo ranges are not subtractable from the real correlations: correlations have different denominators, and fake columns and real candidate columns have different mask relationships. A fake column can correlate across models because the models' outcomes share mask-level and log-level structure; it need not isolate one particular causal mechanism.

**Own checks in both directions.** First, in the zero-candidate-effect construction from claim 4, both simulated models have identical effects for only a noncandidate skill. The true cross-model candidate effects are all zero, but estimated double-centered candidate-cell correlation is **1.000** on the full shared masks, **1.000** on the same half, and **0.139** across disjoint halves. The all-zero candidate truth has no defined correlation; the positive estimated correlations are spurious. Second, I simulated two independent binary-outcome models with *identical nonzero true candidate effects* on the actual masks. The true double-centered effect correlation was **1.000**. Across 300 simulated replications the estimated correlation averaged **0.296** on full masks, **0.216** on the same half, and **0.109** across disjoint halves; Monte Carlo SEs were **0.0014–0.0015**. Noise alone can attenuate a genuine correlation severely, and cross-column mixing also affects the same-half estimate. These deliberately different examples show that neither a positive placebo correlation nor a small disjoint-half correlation identifies the real fraction of leakage.

## Script audit and remaining limits

- The post-hoc scripts perform the described calculations on the supplied data. I found no indexing bug that explains away their principal numbers. Both directions of each split are averaged; the split placebo uses **10** random splits per fake matrix, not the main analysis's 40. `posthoc_sa10_shared_masks.py` uses 200 splits and up to 200 accepted fake matrices.
- `posthoc_sa12.py` detects the OLS-versus-DiM scoring path by the number of columns in `Y`; it works for the present 80-log, 60-training-log layout but is brittle if those dimensions change. Its locked-DiM comparison uses only 20 shuffled permutations rather than the frozen scorer's 200: D1 reports **0.0476**, its minimum possible value, rather than the frozen **0.005**. This is Monte Carlo resolution, not a reproduced independent D1 confirmation.
- The four OLS/DiM sensitivities give ROUTED minus STATIC **+8.15** (DiM/DiM), **+8.48** (OLS/OLS), **+2.75** (DiM selection/OLS scoring), and **+3.54** (OLS selection/DiM scoring). For DiM selection/OLS scoring, ROUTED minus TF-IDF is **+0.06 [−4.07, +4.01]** and versus BM25 **+0.39 [−3.94, +4.72]**. These alternatives depend on the estimator and do not validate the locked or split interpretation. In particular, OLS on both sides can itself share outcome/mask-related estimation structure.
- The registered GREP rule says four consecutive tokens, while the frozen implementation can accept two- or three-token quoted runs. I checked the actual 19 candidate cards: there are **zero** such short runs, **zero** changed GREP selections and no score change when enforcing four tokens. This discrepancy has no effect on this dataset.
- I did not validate the accuracy labels, re-run the models, verify the actual prompts from independent execution records, verify the claimed live ladder ruler or its assumptions, estimate all possible interaction effects, or establish external validity to new projects or masks. The additive simulations are controlled examples, not a complete calibration across plausible outcome-generating processes. Nor did I test whether a new live experiment would be adequately powered.

## Reproducibility

The supplied post-hoc scripts were run as requested with `OPENBLAS_NUM_THREADS=1 uv run --with numpy python posthoc_sa12.py 20`, `posthoc_sa12_split.py 40 15`, and `posthoc_sa10_shared_masks.py`. Their generated `result_sa12_posthoc.json`, `result_sa12_posthoc_split.json`, and `result_sa10_shared_masks.json` are in this folder; the frozen `result_sa12.json` was not overwritten.

The independent checks are `audit_checks.py`, `audit_binary.py`, `audit_placebo.py`, `audit_correlation.py`, `audit_real_proxy.py`, and `audit_grep.py`, with their respective `*_result.json` files. Run each with `OPENBLAS_NUM_THREADS=1 uv run --with numpy python <script>`. Seeds, replicate counts, and raw per-replicate values where applicable are stored in those files. The simulations use the actual mask matrix and text features, but their defined effects and simulated outcomes are not assertions about real effects.
