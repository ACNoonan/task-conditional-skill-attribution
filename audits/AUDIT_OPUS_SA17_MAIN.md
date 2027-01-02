Warning: this sign-in ends between 2027-01-08 and 2027-01-11 (in 6 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# SA-17 blind audit report

**The locked verdict is `PROMPT-TEXT`, and I reproduced it from the raw records.** I found no bug that overturns it. It is fragile, though, and the card's prose claims more than its rule tests. The 8 pp equivalence bound fails once `qwen4` is dropped, and the gain itself is concentrated in Gmail tasks.

I edited nothing in the directory and made no API calls.

## (a) What holds

**Completeness and integrity**

| Check | Result |
|---|---|
| Records, unique job IDs, unique cells | 2,832 / 2,832 / 2,832 |
| Error rows and duplicates | 0 and 0 |
| Scenarios | 59, an exact match to `scored_pool` |
| Overlap with pilot scenarios or SA-15's 60 | 0 |
| Job IDs and recorded fields against `build_jobs("main")` | all match |
| `prompt_sha256`, rebuilt from `build_jobs` and from recorded skill IDs through the harness renderer | 2,832 / 2,832 match on both |
| `GEN_TEXT` and `GEN_SKILL` bodies verbatim, same order | 472 / 472 pairs |
| `LCTRL6` in the paired order | 472 / 472 |
| Substrate SHA-256 | matches the card (`fd47c239…`) |
| `tgc` consistent with assertion counts | all rows |

**Preconditions: all pass**

| Gate | qwen4 | gpt6luna | haiku55 | gemma4 | Result |
|---|---|---|---|---|---|
| P0 missing (max 2%) | 0 | 0 | 0 | 0 | pass |
| P0b complete scenarios (min 45) | – | – | – | – | 59, pass |
| P1 `BASE+` success (10–85%) | **4.24%** | 17.80% | 53.39% | 26.27% | 3 of 4 in band, pass |
| P3 `LCTRL6 / GEN-SKILL` tokens (±6%) | 1.0079 | 0.9919 | 1.0216 | 0.9726 | pass |

**Conclusions that survive every attack I tried**
- **The library replicates.** R is +16.3 pp, and its interval stays above zero with any one model dropped.
- **The six generic bodies beat non-procedural text of the same length.** S2 is +17.2 pp and stays above zero in every leave-one-out. The card never computes `GEN-TEXT − LCTRL6`; I get +15.7 [10.2, 21.6], and +9.9 [3.7, 16.4] without `qwen4`.
- **Length and wrapper alone do nothing measurable.** S3 is −1.3 [−4.5, 2.1].

## (b) What breaks or needs a caveat

### 1. The equivalence half of the verdict does not hold beyond `qwen4`
- With `qwen4` dropped, the T2 upper bound is **9.6–9.9 pp**, above the 8.0 margin.
- The locked rule requires only T1 to hold without `qwen4`, so the verdict stands.
- The card's §1 says the text reproduces the gain "within an 8 pp upper bound… and hold[s] beyond `qwen4`". That joint claim is false, and the scorer's docstring is ambiguous on the same point.

### 2. No leave-one-model-out panel returns a clean `PROMPT-TEXT`

| Dropped | R | T1 | T2 | S1 | S2 | S5 | Rule applied literally |
|---|---|---|---|---|---|---|---|
| none | 16.3 [11.0, 21.8] | 14.4 [8.1, 21.2] | 1.9 [−3.2, 7.2] | 1.5 [−3.2, 6.1] | 17.2 [12.1, 22.5] | 0.4 [−4.2, 4.9] | `PROMPT-TEXT` |
| qwen4 | 12.4 [6.5, 18.6] | 9.0 [1.4, 16.7] | 3.4 [−2.5, **9.6**] | 3.1 [−2.3, 8.5] | 13.0 [7.6, 18.4] | 0.3 [−5.1, 5.7] | `PARTIAL-OR-UNBOUNDED` |
| gpt6luna | 20.3 [14.7, 26.0] | 16.4 [9.9, 23.2] | 4.0 [−2.3, **10.2**] | 1.1 [−4.0, 6.2] | 20.3 [14.7, 26.0] | 2.8 [−2.8, 8.5] | `PARTIAL-OR-UNBOUNDED` |
| haiku55 | 15.3 [9.6, 21.2] | 16.1 [9.3, 23.5] | −0.9 [−6.2, 4.5] | 2.8 [−2.8, 8.2] | 20.3 [14.7, 26.3] | −3.7 [−9.0, 1.4] | `PROMPT-TEXT-ONE-MODEL` |
| gemma4 | 17.2 [10.7, 24.0] | 16.1 [8.8, 23.7] | 1.1 [−4.5, 7.1] | −1.1 [−6.2, 4.2] | 15.0 [8.8, 21.5] | 2.3 [−3.1, 7.3] | `PROMPT-TEXT-ONE-MODEL` |

- The last two rows apply the "without `qwen4`" check to only two models. Their T1 lower bounds land at 0.0, so read them as loss of power.
- No single model creates R, T1 or S2. The tight T2 bound does depend on the full panel.

### 3. The models disagree
- **haiku55 is the exception.** The full library beats the six skills by +12.7 [3.4, 22.9] (p = 0.023) and beats the plain text by +10.2 [0.0, 20.3] (p = 0.081).
  - Its T2 differs from the other three models by +11.0 [0.3, 21.2] (p = 0.049, uncorrected). An overall test of T2 differences across models is not significant (p = 0.14); for S5 it is p = 0.024.
  - The gap comes from finishing. `FULL` called `complete_task` in 107 of 118 episodes and `GEN_TEXT` in 91. Success among finished episodes was the same, 80.4% and 81.3%.
  - On haiku55, `GEN_TEXT` also had more premature stops (24) than `BASE+` (13) or `FULL` (10).
- **qwen4 supplies most of T1.** It gains +30.5 pp, against 8.5–9.3 pp for each other model. Each of those three individual T1 intervals crosses zero. T1 differs across models (p = 0.008).
- **gpt6luna shows no library gain.** R is +4.2 [−5.9, 15.3].
- **gemma4 leans towards the skill format.** S1 is +9.3 [0.9, 17.8], with exact p = 0.051. The null pooled S1 therefore doesn't show that the wrapper is inert for every model.

### 4. The pass margin is thin
- The frozen scorer's T2 upper bound is 7.42. Mine is 7.20, and 60 bootstrap seeds gave 6.99–7.42, so seed choice doesn't decide it.
- About 3–4 flipped episodes, of the 944 in the two arms, would push it past 8.0.
- Repeat 0 alone gives `PARTIAL-OR-UNBOUNDED`; repeat 1 alone gives `PROMPT-TEXT`.
- Redrawing the 59 scenarios 1,000 times gave `PROMPT-TEXT` 51%, `PARTIAL-OR-UNBOUNDED` 30%, `*-ONE-MODEL` text 10% and a library verdict 10%.
- Dropping one scenario at a time kept the verdict in 58 of 59 cases.
- The margin is loose: 8 pp is about half of R, and about two-thirds of R without `qwen4`. The text reproduces 88% of the gain [57%, 121%], or 73% [15%, 125%] without `qwen4`.

### 5. The gain is mostly a Gmail result
These strata are post hoc. Tags follow the card's instruction rule.

| Stratum | n | R | T1 | T2 | S2 | T1 without qwen4 |
|---|---|---|---|---|---|---|
| Difficulty 1 | 18 | 23.6 [12.5, 34.7] | 26.4 [10.4, 42.4] | −2.8 [−13.9, 9.0] | 26.4 [18.1, 36.1] | 13.0 [−6.5, 31.5] |
| Difficulty 2 | 28 | 13.0 [5.8, 20.5] | 8.5 [1.3, 15.2] | 4.5 [−2.2, 11.6] | 17.0 [9.8, 24.6] | 5.4 [−3.0, 13.1] |
| Difficulty 3 | 13 | 13.5 [5.8, 21.2] | 10.6 [0.0, 21.2] | 2.9 [−5.8, 12.5] | 4.8 [−3.9, 14.4] | 11.5 [−2.6, 25.6] |
| Single-app | 47 | 15.2 [8.8, 21.8] | 13.8 [6.1, 21.8] | 1.3 [−4.5, 7.7] | 18.1 [12.5, 23.9] | 6.4 [−2.5, 15.3] |
| Multi-app | 12 | 20.8 [13.5, 28.1] | 16.7 [6.3, 26.0] | 4.2 [−3.1, 12.5] | 13.5 [2.1, 25.0] | 19.4 [6.9, 31.9] |
| Names a core app | 6 | 25.0 [14.6, 33.3] | 18.8 [10.4, 27.1] | 6.3 [−4.2, 16.7] | 10.4 [−8.3, 27.1] | 22.2 [11.1, 36.1] |
| Amazon only | 36 | 6.6 [1.7, 11.5] | 5.2 [−1.4, 11.5] | 1.4 [−4.9, 8.0] | 11.8 [6.6, 17.7] | **−1.4 [−10.7, 6.9]** |
| Gmail only | 14 | 33.9 [22.3, 46.4] | 33.9 [17.9, 51.8] | 0.0 [−11.6, 13.4] | 30.4 [18.8, 42.0] | 26.2 [9.5, 44.1] |

- The Gmail-minus-Amazon difference in T1 is +28.7 pp [10.5, 46.9] (p = 0.0005). Without `qwen4` it is +27.6 (p = 0.004).
- On the 36 Amazon-only tasks, neither the library nor the text shows a gain outside `qwen4`. R there is +1.9 [−4.6, 7.9].
- At difficulty 3, S5 is +10.6 [1.9, 18.3] (p = 0.06). The library may add something on hard tasks, but n is 13.
- **S4 and S6 say nothing about the app skills on their own apps.** Only 6 scenarios name a core app. "The ten app skills add nothing" is not supported.

### 6. How episodes ended

| Arm | Completed | Premature | Truncated | Turn cap | Turns | First-turn tokens | Total prompt tokens | Output tokens | Success if completed |
|---|---|---|---|---|---|---|---|---|---|
| `BASE+` | 252 | 22 | 0 | 198 | 19.4 | 408 | 69,729 | 1,388 | 47.6% |
| `GEN-TEXT` | 301 | 32 | 3 | 136 | 17.6 | 949 | 77,428 | 1,892 | 62.5% |
| `GEN-SKILL` | 308 | 26 | 4 | 134 | 17.4 | 1,030 | 79,095 | 1,849 | 63.3% |
| `LCTRL6` | 263 | 18 | 0 | 191 | 19.6 | 1,031 | 87,096 | 1,526 | 43.3% |
| `APP10` | 277 | 22 | 1 | 172 | 18.7 | 1,512 | 90,710 | 1,623 | 47.3% |
| `FULL` | 313 | 18 | 0 | 141 | 17.3 | 2,111 | 97,156 | 2,007 | 62.9% |

- **Much of the effect is finishing within 25 turns.** `qwen4` hit the cap in 106 of 118 `BASE+` episodes and 72 of 118 `GEN_TEXT` episodes. This is success under a 25-turn limit.
- **Truncation is not a driver.** The last call ended on `length` in 9 episodes. At least one call was truncated in 6–26 episodes per arm, most often in `FULL`.
- **App use is similar across arms.** Amazon is called in 60–64% of episodes and Gmail in 30–33%. Core apps are called in 11–13% of episodes for the first four arms, 14% for `APP10` and 17% for `FULL`.

### 7. Scorer, runner and card defects (none changes the verdict)
- **Zero errors is only partly verifiable.** The runner writes failures to `errors_sa17_main.jsonl`, which I wasn't given, and the scorer silently reads a missing file as no errors. I can confirm only that every planned cell has one clean row.
- **The length gate tests the wrong arm.** `PROMPT-TEXT` is about `GEN-TEXT`, but the gate uses `GEN-SKILL − LCTRL6`. The direct contrast passes, so nothing flips.
- **`FULL` has no length control.** It starts with 2.2 times the tokens of `GEN-TEXT`, so a cost of length could hide a benefit from the app skills.
- **The "±3% characters per skill" claim is false.** The ratios are 0.858–0.917, and the builder allows ±18%. Only the token totals match.
- **The "exact" p-values are Monte Carlo.** The scorer uses 5,000 draws with a floor of 0.0002. Mine below are exact.
- **gemma4 was probably served by more than one backend.** Identical `BASE+` prompts got different first-turn token counts in 30 of 59 scenarios, by up to 17 tokens. The runner doesn't record the provider. Job order was randomised, so I expect noise, not bias.
- **The stop label hides 18 episodes.** They ended on turn 25 with no code block and are labelled `turn_cap`.
- **"Plain procedural instructions" undersells the text.** The bodies name AppWorld's `page_index` paging, its login fields and how its unit tests fail. They are benchmark-specific tips.

## (c) Recomputed tables

**Success rate (%)**

| Arm | Pooled | Without qwen4 | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---|---|---|---|---|---|
| `BASE+` | 25.42 | 32.49 | 4.24 | 17.80 | 53.39 | 26.27 |
| `GEN-TEXT` | 39.83 | 41.53 | 34.75 | 26.27 | 62.71 | 35.59 |
| `GEN-SKILL` | 41.31 | 44.63 | 31.36 | 28.81 | 60.17 | 44.92 |
| `LCTRL6` | 24.15 | 31.64 | 1.69 | 21.19 | 52.54 | 21.19 |
| `APP10` | 27.75 | 35.03 | 5.93 | 11.86 | 63.56 | 29.66 |
| `FULL` | 41.74 | 44.92 | 32.20 | 22.03 | 72.88 | 39.83 |

**Pooled contrasts (pp; 59 scenarios, 100,000 bootstrap draws, exact sign-flip p)**

| Contrast | Pooled [95% CI] | p | Without qwen4 [95% CI] | p |
|---|---|---|---|---|
| R `FULL − BASE+` | 16.31 [11.02, 21.82] | 9.4e-8 | 12.43 [6.50, 18.64] | 0.00025 |
| T1 `GEN-TEXT − BASE+` | 14.41 [8.05, 21.19] | 5.3e-5 | 9.04 [1.41, 16.67] | 0.030 |
| T2 `FULL − GEN-TEXT` | 1.91 [−3.18, 7.20] | 0.53 | 3.39 [−2.54, **9.60**] | 0.34 |
| S1 `GEN-SKILL − GEN-TEXT` | 1.48 [−3.18, 6.14] | 0.60 | 3.11 [−2.26, 8.47] | 0.30 |
| S2 `GEN-SKILL − LCTRL6` | 17.16 [12.08, 22.46] | 2.8e-8 | 12.99 [7.63, 18.36] | 2.3e-5 |
| S3 `LCTRL6 − BASE+` | −1.27 [−4.45, 2.12] | 0.53 | −0.85 [−4.80, 3.39] | 0.80 |
| S4 `APP10 − BASE+` | 2.33 [−1.69, 6.36] | 0.31 | 2.54 [−2.54, 7.63] | 0.40 |
| S5 `FULL − GEN-SKILL` | 0.42 [−4.24, 4.87] | 0.93 | 0.28 [−5.08, 5.65] | 1.00 |
| S6 `FULL − APP10` | 13.98 [9.11, 18.86] | 1.2e-6 | 9.89 [4.80, 14.97] | 0.0005 |

**Per-model contrasts (pp [95% CI], exact p)**

| | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---|---|---|---|
| R | 28.0 [19.5, 37.3], 6e-8 | 4.2 [−5.9, 15.3], 0.54 | 19.5 [8.5, 30.5], 0.001 | 13.6 [3.4, 23.7], 0.018 |
| T1 | 30.5 [21.2, 40.7], 6e-8 | 8.5 [−3.4, 20.3], 0.21 | 9.3 [−2.5, 21.2], 0.19 | 9.3 [−1.7, 20.3], 0.14 |
| T2 | −2.5 [−9.3, 4.2], 0.63 | −4.2 [−14.4, 5.9], 0.52 | **10.2 [0.0, 20.3], 0.081** | 4.2 [−6.8, 15.3], 0.56 |
| S1 | −3.4 [−11.0, 4.2], 0.51 | 2.5 [−6.8, 11.9], 0.72 | −2.5 [−11.9, 7.6], 0.74 | 9.3 [0.9, 17.8], 0.051 |
| S2 | 29.7 [20.3, 39.8], 1e-7 | 7.6 [−0.9, 16.1], 0.12 | 7.6 [−0.9, 16.1], 0.14 | 23.7 [14.4, 33.1], 9e-6 |
| S3 | −2.5 [−5.9, 0.0], 0.25 | 3.4 [−3.4, 10.2], 0.49 | −0.9 [−11.0, 9.3], 1.00 | −5.1 [−11.9, 0.9], 0.21 |
| S4 | 1.7 [−3.4, 6.8], 0.75 | −5.9 [−14.4, 2.5], 0.25 | 10.2 [−0.9, 21.2], 0.097 | 3.4 [−5.1, 11.9], 0.56 |
| S5 | 0.9 [−6.8, 9.3], 1.00 | −6.8 [−16.1, 2.5], 0.22 | **12.7 [3.4, 22.9], 0.023** | −5.1 [−15.3, 5.1], 0.43 |
| S6 | 26.3 [17.0, 35.6], 1e-6 | 10.2 [2.5, 17.8], 0.022 | 9.3 [−0.9, 19.5], 0.099 | 10.2 [0.9, 19.5], 0.049 |

The frozen scorer, run in memory, gives the same point estimates, and its intervals differ only by bootstrap noise. Its verdict path is R lower 11.02 > 0, T2 lower −3.39 ≤ 0, T1 lower 8.05 > 0, S2 lower 12.08 > 0, T2 upper 7.42 ≤ 8.0, then T1 without `qwen4` lower 1.41 > 0.

## (d) The honest sentence

──────── COPY BELOW: supported claim ────────

On 59 unseen AppWorld challenge tasks, mostly single-app Amazon and Gmail tasks outside the library's app coverage, with four small and mid-size models averaged equally and a 25-turn cap, adding six AppWorld-specific instruction paragraphs as plain prompt text raised success by 14.4 pp [8.1, 21.2] over the protocol prompt, and the full 16-skill library scored 1.9 pp [−3.2, 7.2] above that text, inside the pre-registered 8 pp margin; that bound does not hold without qwen4 (3.4 pp [−2.5, 9.6]), one model (Haiku 5.5) may still gain from the full library (10.2 pp [0.0, 20.3]), the gain was concentrated in Gmail tasks in a post hoc split, and the run does not test the ten app skills on their own apps.

──────── END COPY ────────

**Do not write:**
- "the library adds nothing beyond prompt text"
- "equivalent across models"
- "holds beyond `qwen4`", unless it refers to T1 alone
- "app-specific skills don't help"
