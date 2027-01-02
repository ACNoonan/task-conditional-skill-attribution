Warning: this sign-in ends between 2027-01-08 and 2027-01-11 (in 6 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# SA-17 Option B audit (exploratory)

**The data are clean and the headline numbers reproduce.**
- **Supported:** the six generic instructions help on these 60 scenarios, whether written as plain text or as skills.
- **Not supported:** that plain text matches the full library. FULL − GEN_TEXT (T2) has an upper bound of +8.3 to +8.5 pp, above the 8.0 pp margin.
- **Not identified:** why APP10 helps. The gain is mostly haiku55 and gemma4, and the same-session data alone don't confirm it.

I made no edits and no API calls. CIs are 95% scenario bootstraps with 20,000 draws. p-values are exact sign-flip, fully enumerated. The project's own scorer, run in memory, gives the same point estimates.

## 1. Integrity: pass

| Check | Result |
|---|---|
| Unique keys, matching `build_jobs('exploratory_sa15')` | 2,400/2,400 |
| Errors, duplicates | 0, 0 |
| `prompt_sha256` match | 2,400/2,400; I also re-rendered every prompt through the harness, with 0 mismatches |
| Design | 60 in every model × arm × repeat cell |
| SA-15 file | 2,880 unique rows, all ok, same 60 scenarios |

| Model | LCTRL6 / GEN_SKILL first-turn tokens |
|---|---|
| qwen4 | 1.0077 |
| gpt6luna | 0.9920 |
| haiku55 | 1.0212 |
| gemma4 | 0.9725 |

All four are within ±6%. Two caveats:
- **A docstring is wrong.** `run_sa17.py` says LCTRL6 matches the generic skills within ±2% of characters. The real ratio is 0.8895 overall and 0.858–0.917 per skill. Token matching holds; the character claim doesn't.
- **SA-15 rows carry no prompt hash.** I could only compare first-turn token counts. They are identical for three models. On gemma4 they mostly differ by 0 or ±1, with four outliers of 16–17.

## 2. Provider drift: none detected, but not ruled out

Fresh r0 minus the SA-15 two-repeat mean, in pp:

| | BASEPLUS | FULL |
|---|---|---|
| **Pooled** | −1.04 [−5.42, +3.33], p=.72 | +2.08 [−3.75, +8.12], p=.54 |
| qwen4 | +1.67 [0.00, +5.00] | +0.83 [−10.00, +11.67] |
| gpt6luna | +0.83 [−8.33, +10.00] | +6.67 [−2.50, +15.83] |
| haiku55 | −3.33 [−13.33, +6.67] | 0.00 [−13.33, +13.33] |
| gemma4 | −3.33 [−11.67, +5.00] | +0.83 [−10.00, +11.67] |

The drift in FULL − BASEPLUS is +3.12 [−4.38, +10.62]. That interval allows drift as large as T2 itself, so T2 in the combined table isn't protected from it. R, T1 and S2 are large enough to survive.

## 3. Results

**Success rates, %** (combined / same-session r0)

| Arm | qwen4 | gpt6luna | haiku55 | gemma4 | Pooled | No qwen4 |
|---|---|---|---|---|---|---|
| BASEPLUS | 0.0 / 1.7 | 17.5 / 18.3 | 43.3 / 40.0 | 11.7 / 8.3 | 18.12 / 17.08 | 24.17 / 22.22 |
| GEN_TEXT | 9.2 / 5.0 | 24.2 / 26.7 | 53.3 / 55.0 | 31.7 / 31.7 | 29.58 / 29.58 | 36.39 / 37.78 |
| GEN_SKILL | 11.7 / 16.7 | 20.0 / 25.0 | 55.0 / 55.0 | 35.8 / 35.0 | 30.63 / 32.92 | 36.94 / 38.33 |
| LCTRL6 | 1.7 / 1.7 | 14.2 / 16.7 | 40.8 / 41.7 | 7.5 / 10.0 | 16.04 / 17.50 | 20.83 / 22.78 |
| APP10 | 2.5 / 1.7 | 10.8 / 5.0 | 60.0 / 61.7 | 23.3 / 18.3 | 24.17 / 21.67 | 31.39 / 28.33 |
| FULL | 24.2 / 25.0 | 18.3 / 25.0 | 63.3 / 63.3 | 29.2 / 30.0 | 33.75 / 35.83 | 36.94 / 39.44 |

**Combined, two repeats, pp**

| Contrast | Pooled | p | No qwen4 | p |
|---|---|---|---|---|
| R: FULL − BASEPLUS | +15.62 [+11.25, +20.00] | 2e-9 | +12.78 [+7.78, +17.78] | 7e-6 |
| T1: GEN_TEXT − BASEPLUS | +11.46 [+6.88, +16.25] | 9e-6 | +12.22 [+6.94, +17.50] | 6e-5 |
| T2: FULL − GEN_TEXT | +4.17 [0.00, +8.54] | .072 | +0.56 [−4.72, +5.83] | .92 |
| S1: GEN_SKILL − GEN_TEXT | +1.04 [−3.33, +5.42] | .71 | +0.56 [−4.44, +5.56] | .92 |
| S2: GEN_SKILL − LCTRL6 | +14.58 [+9.79, +19.38] | 3e-7 | +16.11 [+10.56, +21.94] | 1e-6 |
| S3: LCTRL6 − BASEPLUS | −2.08 [−5.42, +1.04] | .26 | −3.33 [−7.78, +0.83] | .18 |
| S4: APP10 − BASEPLUS | +6.04 [+2.29, +9.58] | .0028 | +7.22 [+2.50, +11.67] | .0046 |
| S5: FULL − GEN_SKILL | +3.12 [−0.62, +6.88] | .13 | 0.00 [−4.44, +4.44] | 1 |
| S6: FULL − APP10 | +9.58 [+5.41, +14.17] | 8e-5 | +5.56 [+1.11, +10.00] | .027 |

**Combined, per model, pp**

| | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---|---|---|---|
| R | +24.2 [15.0, 34.2] p=2e-6 | +0.8 [−8.3, 10.0] p=1 | +20.0 [10.0, 30.0] p=.0003 | +17.5 [7.5, 27.5] p=.002 |
| T1 | +9.2 [4.2, 15.8] p=.004 | +6.7 [−1.7, 15.0] p=.17 | +10.0 [0.8, 19.2] p=.065 | +20.0 [10.0, 30.8] p=.0008 |
| T2 | +15.0 [5.8, 24.2] p=.004 | −5.8 [−14.2, 1.7] p=.23 | +10.0 [0.0, 20.0] p=.081 | −2.5 [−10.8, 5.8] p=.71 |
| S1 | +2.5 [−4.2, 10.0] p=.65 | −4.2 [−12.5, 3.3] p=.41 | +1.7 [−9.2, 12.5] p=.88 | +4.2 [−4.2, 12.5] p=.43 |
| S2 | +10.0 [4.2, 16.7] p=.005 | +5.8 [−3.3, 15.0] p=.30 | +14.2 [5.8, 23.3] p=.005 | +28.3 [19.2, 37.5] p=2e-7 |
| S3 | +1.7 [0.0, 4.2] p=.50 | −3.3 [−10.8, 4.2] p=.53 | −2.5 [−10.8, 5.0] p=.68 | −4.2 [−10.8, 2.5] p=.34 |
| S4 | +2.5 [0.0, 5.8] p=.25 | −6.7 [−13.3, −0.8] p=.076 | +16.7 [6.7, 26.7] p=.003 | +11.7 [4.2, 20.0] p=.011 |
| S5 | +12.5 [4.2, 21.7] p=.009 | −1.7 [−8.3, 5.0] p=.82 | +8.3 [−2.5, 19.2] p=.19 | −6.7 [−13.3, 0.8] p=.12 |
| S6 | +21.7 [13.3, 30.8] p=1e-5 | +7.5 [0.0, 15.8] p=.11 | +3.3 [−5.8, 12.5] p=.61 | +5.8 [−3.3, 15.8] p=.33 |

**Same-session r0, one repeat, pp**

| | Pooled | p | No qwen4 | p |
|---|---|---|---|---|
| R | +18.75 [+12.50, +25.00] | 2e-7 | +17.22 [+10.56, +23.89] | 8e-6 |
| T1 | +12.50 [+7.08, +18.33] | 8e-5 | +15.56 [+8.33, +22.78] | 9e-5 |
| T2 | +6.25 [0.00, +12.92] | .086 | +1.67 [−5.56, +8.89] | .77 |
| S1 | +3.33 [−3.75, +10.42] | .42 | +0.56 [−7.22, +8.33] | 1 |
| S2 | +15.42 [+9.58, +21.67] | 8e-6 | +15.56 [+8.33, +22.78] | .0001 |
| S3 | +0.42 [−5.42, +6.25] | 1 | +0.56 [−6.68, +8.33] | 1 |
| S4 | +4.58 [−0.42, +9.58] | .11 | +6.11 [0.00, +12.22] | .090 |
| S5 | +2.92 [−3.75, +9.58] | .47 | +1.11 [−6.67, +8.89] | .89 |
| S6 | +14.17 [+7.08, +21.25] | .0003 | +11.11 [+3.33, +18.33] | .008 |

**Same-session r0, per model, pp**

| | qwen4 | gpt6luna | haiku55 | gemma4 |
|---|---|---|---|---|
| R | +23.3 [13.3, 35.0] p=.0001 | +6.7 [−6.7, 20.0] p=.48 | +23.3 [8.3, 38.3] p=.007 | +21.7 [10.0, 35.0] p=.002 |
| T1 | +3.3 [0.0, 8.3] p=.50 | +8.3 [−3.3, 20.0] p=.27 | +15.0 [3.3, 26.7] p=.035 | +23.3 [10.0, 36.7] p=.003 |
| T2 | +20.0 [10.0, 31.7] p=.002 | −1.7 [−13.3, 10.0] p=1 | +8.3 [−5.0, 21.7] p=.36 | −1.7 [−11.7, 8.3] p=1 |
| S1 | +11.7 [3.3, 21.7] p=.039 | −1.7 [−13.3, 10.0] p=1 | 0.0 [−15.0, 15.0] p=1 | +3.3 [−8.3, 15.0] p=.79 |
| S2 | +15.0 [6.7, 25.0] p=.004 | +8.3 [−3.3, 21.7] p=.30 | +13.3 [1.7, 25.0] p=.057 | +25.0 [15.0, 36.7] p=6e-5 |
| S3 | 0.0 [−5.0, 5.0] p=1 | −1.7 [−13.3, 10.0] p=1 | +1.7 [−11.7, 15.0] p=1 | +1.7 [−6.7, 10.0] p=1 |
| S4 | 0.0 [−5.0, 5.0] p=1 | −13.3 [−23.3, −3.3] p=.022 | +21.7 [10.0, 33.3] p=.001 | +10.0 [−1.7, 21.7] p=.15 |
| S5 | +8.3 [−1.7, 18.3] p=.23 | 0.0 [−13.3, 13.3] p=1 | +8.3 [−6.7, 23.3] p=.41 | −5.0 [−16.7, 6.7] p=.58 |
| S6 | +23.3 [11.7, 35.0] p=.0005 | +20.0 [10.0, 31.7] p=.002 | +1.7 [−13.3, 16.7] p=1 | +11.7 [1.7, 21.7] p=.065 |

**The verdict label is fragile.** The scorer returns `PARTIAL-OR-UNBOUNDED` on both tables. Over 40 bootstrap seeds, the combined T2 lower bound lands on −0.21, 0.00 or +0.21. A seed giving +0.21 would flip the label to `LIBRARY-BEYOND-TEXT-ONE-MODEL`.

## 4. Attempts to break the interpretation

### APP10 − BASEPLUS = +6.04 pp: cause not identified

- **It depends on the model.** Haiku55 supplies 4.2 of the 6.0 points and gemma4 supplies 2.9. Qwen4 adds 0.6 and gpt6luna subtracts 1.7. Without haiku55 it is +2.50 [−1.39, +6.39], p=.26.
- **Pagination is a real confound.** Six of ten APP10 skills mention it (app-03, 06, 07, 08, 09, 12). Seven of ten also say to check or inspect before acting, so APP10 overlaps several generic skills.
- **A pagination mention alone isn't enough.** SA-15's APP_MISMATCH arm, 1–3 irrelevant app skills, included a pagination skill in 57 of 60 scenarios. It gained only +1.0 [−2.7, +4.8].
- **App relevance alone isn't enough either.** APP_MATCH − APP_MISMATCH is −0.2 [−4.0, +3.8].
- **More core apps doesn't mean more gain.** The gain is +6.1 with one core app (n=43) and +5.9 with two or three (n=17).
- **"Core-app" oversells this pool.** 51 of 60 scenarios also name an app that APP10 has no skill for, mostly gmail (33) or amazon (23).
- **The wording split can't settle it.** Only 6 scenarios have matched skills without pagination wording.

These arms use 1–3 skills against APP10's ten, so the number of skills could still matter. Separating the explanations needs an APP10 arm with the pagination and checking sentences removed.

### T2 = +4.17 pp pooled, +0.56 pp without qwen4

Qwen4's T2 exceeds the mean of the other three by +14.4 [+3.1, +25.8].

| qwen4 | GEN_TEXT | GEN_SKILL | FULL (SA-15) | FULL (fresh) |
|---|---|---|---|---|
| Success | 9.2% | 11.7% | 24.2% | 25.0% |
| Completed the task call | 16.7% | 15.0% | 30.8% | 33.3% |
| Success when completed | 55.0% | 77.8% | 78.4% | 75.0% |
| Hit the 25-turn cap | 81.7% | 84.2% | 69.2% | 66.7% |
| Code executions with errors | 12% | 13% | 9% | 9% |

- **Mostly finishing before the cap.** About 9.4 of the 15 points come from completing more often and 5.6 from being right more often. Against GEN_SKILL, all 12.5 points come from completion.
- **BASEPLUS is at the floor.** Qwen4 hit the cap in 120 of 120 SA-15 BASEPLUS runs. Its gains may partly measure the turn budget; only a rerun with a higher cap would tell.
- **Not one app.** Venmo is largest at +44.4 (n=9), but the gap is +9.8 [+1.0, +19.6] without it. Sixteen scenarios favour FULL, 4 favour GEN_TEXT and 40 tie.
- **Not drift.** Fresh FULL reproduces the SA-15 level.
- **The size is noisy.** Pairing single repeats gives +8.3 to +21.7. The same-session +20.0 is inflated by a low GEN_TEXT r0 (5.0%, against 13.3% in r1).
- **The mechanism is unproven.** The rows hold no transcripts, so I can't say which skill helped.

### Leave one model out (combined, pp)

| Dropped | R | T1 | T2 | S2 | S4 |
|---|---|---|---|---|---|
| qwen4 | +12.8 | +12.2 | +0.6 [−4.7, 5.8] | +16.1 | +7.2 [2.5, 11.7] |
| gpt6luna | +20.6 | +13.1 | +7.5 [2.8, 12.2] | +17.5 | +10.3 [6.1, 14.4] |
| haiku55 | +14.2 | +11.9 | +2.2 [−2.5, 7.2] | +14.7 | +2.5 [−1.4, 6.4] |
| gemma4 | +15.0 | +8.6 | +6.4 [1.4, 11.4] | +10.0 | +4.2 [0.0, 8.1] |

R, T1 and S2 hold in every row (all p < .001). T2 and S4 change conclusion depending on which model is dropped.

### Two further weaknesses

- **S2 depends on the control.** LCTRL6 scores below SA-15's 16-skill control by 3.96 [−7.71, −0.62], and by 11.7 on gemma4. That comparison crosses sessions and lengths. LCTRL6 also contains invented API-style calls such as `geo.valley.ice_profile()`, which might mislead a model. T1 is the safer estimate of the generic gain.
- **T2 can be made "significant" by choice.** Adding fresh r0 as a third BASEPLUS/FULL repeat gives +4.86 [+1.18, +8.61], p=.014. That isn't the scorer's analysis and shouldn't be the headline.

## 5. What Option B supports (exploratory)

**Supports, on these 60 scenarios:**
- The full library beats BASE+ when pooled, by about 13–19 pp.
- The six generic instructions as plain text recover most of that gain, about 11–13 pp. This holds whichever model is dropped.
- Extra prompt length or a skill wrapper around irrelevant text doesn't explain the gain.
- No benefit from skill packaging over the same words was detected (S1 +1.04 [−3.33, +5.42]).

**Does not support:**
- "Plain text is equivalent to the library." The pooled bound misses the margin. It passes only after dropping qwen4, which is a post hoc choice.
- "The library beats plain text in general." That signal is mainly qwen4, with a weaker hint from haiku55.
- "App-specific knowledge helps" or "APP10 works only through pagination." Neither is identified.
- "Skills help every model." No gpt6luna gain over BASE+ is distinguishable from zero.
- Any claim about other models. The intervals resample scenarios, not models.
- Confirmation of SA-17. These scenarios had already been used and scored in SA-15.

**Not checked:** the confirmatory SA-17 result and the `SA-17.md` card aren't in this folder. I can't say how +6.04 compares with the main run, or whether the card was locked before this spend.
