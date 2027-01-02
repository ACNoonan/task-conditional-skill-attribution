Warning: this sign-in ends between 2027-01-08 and 2027-01-11 (in 7 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# SA-17 pre-flight: do not lock, and do not run the pilot yet

There are 7 MAJOR, 12 MINOR and 4 ADVISORY findings. The runner mostly does what the card says. The main problem is the verdict logic: `PROMPT-TEXT` can fire in worlds where its claim is false.

I edited nothing and made no API calls. I rendered the real prompts in memory, ran the scorer's tests, and simulated the verdict tree. I'm a Claude model, so if Claude drafted this card, this review doesn't count as second-family.

## MAJOR: fix before lock or pilot

**M1. `PROMPT-TEXT` treats a non-significant result as proof of no difference.**
- It fires whenever the lower bound of `FULL − GEN-TEXT` is at or below 0 (`analyse_sa17.py:218-221`). `SA-17.md:104-105` says such a null is not "the library adds nothing", but lines 152-155 build the paper's headline on exactly that.
- I simulated the tree with a true `FULL − BASE+` of +15 pp (3,000 trials, Gaussian scenario noise, n = 59):

| True `GEN-TEXT` gain | `PROMPT-TEXT` rate, SD 17.5 | `PROMPT-TEXT` rate, SD 22 |
|---|---|---|
| +15 (all of it) | 97% | 98% |
| +12 | 72% | 81% |
| +10 (a third missing) | 38% | 55% |
| +7.5 (half missing) | 9% | 23% |

- **Fix:** also require the upper bound of `FULL − GEN-TEXT` to fall under a margin set now, and add a `PARTIAL` or `UNRESOLVED` label otherwise. By normal approximation at SD 17.5, a 5 pp margin passes about 59% of the time when the true gap is 0. An 8 pp margin passes about 94%.

**M2. Length alone produces `PROMPT-TEXT`.**
- I set `GEN-TEXT`, `GEN-SKILL`, `LCTRL6` and `FULL` all to 0.48 against `BASE+` at 0.30. The real scorer returned `PROMPT-TEXT`, with `GEN-SKILL − LCTRL6` at 0.0 [-5.3, 5.7].
- `LCTRL6` was added as the length control, but it is in no verdict rule. Its two contrasts (S2 and S3, `analyse_sa17.py:63-64`) are missing from the card's registered list (`SA-17.md:117-118`).
- `SA-15` §4 required `FULL − LCTRL` above zero for this reason. SA-17 dropped that guard without saying so.
- The "edge under 5 pp is not read as content" rule (`SA-17.md:78`) is in neither §4 nor the code.
- **Fix:** register S2 and S3, and gate any "generic instructions" claim on S2. Put the 5 pp rule in the code or delete it.

**M3. The pool makes "app skills add nothing" close to true by construction.**
- `FULL` adds only the ten Spotify, Venmo, phone, file-system and Simple Note skills to the generic six. By the label rule, only 5 of the 59 tasks name any of those apps. None of the 16 skills mentions Amazon or Gmail.
- Lines 164-166 admit this is a weak test, yet lines 152-154 conclude "on this benchmark". The by-construction list (lines 76-81) omits it.
- **Fix:** limit the headline to tasks outside the library's apps, or make option 2 a requirement for the broad claim.

**M4. `LCTRL6` is not irrelevant text.** Five of its six bodies restate the paired generic skill in another domain:

| Control | What it still teaches |
|---|---|
| `ctrl-01` | "inspect … instead of guessing … check required fields" |
| `ctrl-02` | "Always loop … page_index=... until [] is returned" |
| `ctrl-03` | "fail if you attach or remove … outside the requested scope … read back" |
| `ctrl-04` | "incomplete until you call … pass ONLY the concise answer … no extra prose" |
| `ctrl-05` | "Fetch … once … Critical login rule … Cache each token" |

- It can carry the treatment, which biases `GEN-SKILL − LCTRL6` toward zero. `SA-15`'s `LCTRL` contains the same texts, so its `FULL − LCTRL` result is probably conservative and its +1.9 pp is not a pure length ruler.
- **Fix:** write six non-procedural controls. Otherwise call this arm a "domain-swapped paraphrase" and drop "irrelevant".

**M5. `GEN-SKILL` and `GEN-TEXT` differ by more than a wrapper.**
- The six bodies and their order are identical. I confirmed that in the rendered prompts.
- `GEN-SKILL` also gets an instruction: "Consult and follow every skill that applies to this task" (`run_sa11.py:128-131`). It also gets informative IDs such as `tpl-02-exhaustive-pagination`. In total it is 319 characters longer.
- `SA-17.md:52` criticises ICSL for this same confound, and `FULL − GEN-TEXT` inherits it.
- **Fix:** add an equivalent "follow these" line to `GEN-TEXT` and use neutral IDs. Otherwise redefine the contrast as "wrapper, directive and names".

**M6. One floored model can carry the verdict.** With a gain only in `qwen4` (0% to 45%) and none elsewhere, 6 of 6 simulated runs returned `PROMPT-TEXT`. Every `GEN-TEXT − BASE+` interval without `qwen4` crossed zero. The card reports that reading but has no rule for a disagreement. **Fix:** require the sign and the interval to hold without `qwen4`, or add a "one-model" label.

**M7. The runner will spend $24 on an unlocked card.** Only the scorer checks for `locked:`. `execute("main")` (`run_sa17.py:214-222`) does not, and this is the last-look pool. **Fix:** check the lock before any `main` call.

## MINOR: clean up before lock

**Citations and facts in the card**

| ID | Line | Problem | Correction |
|---|---|---|---|
| m1 | 47 | "plain procedural text 47.7 to 62.3%" | The two plain-text baselines are 47.7% and **59.2%**. 62.3% is workflow memory. |
| m2 | 44 | Uses full minus control (+0.6) to call length small | That contrast measures content. Length is control minus no-skill: **-1.4 pp [-3.4, 0.6]**. |
| m3 | 50 | "-2.0 to +3.3 pp across consuming models" | That is the weak-pool skill only. The strong-pool skill runs +1.8 to +9.5. |
| m4 | 45, 49, 53, 42 | Four smaller source errors | SkillsBench has a third, self-generated arm on three configurations. SkillDelta's Table 4 is Qwen only. Haiku's p = 0.035 is not in the note, which says p < 0.05. The ASSAY note doesn't support "its baseline prompt does not state the protocol". |
| m5 | 11-14, 233-235 | The banner says three new arms, 96 episodes, scorer still needed | §3 and the runner have four arms and 128 episodes, and the scorer exists. |
| m6 | 19, 161-163 | `app-01` is "how to log in to every app"; pool description | It names five apps, not Amazon or Gmail. The card also omits that 47 of 59 tasks are single-app (3 of 60 in `SA-15`), the builder's own `POOL_COVARIATE_IMBALANCE` flag, and a `simple_note` task (`f099b4c_1`) the label rule missed. |
| m7 | 131-137 | "cannot pass" without seeing the task | Two scored tasks are yes/no with gold "yes", so a constant answer may pass them. The leak check also skips `LCTRL6` and `BASE+`. I checked `LCTRL6` against 11 of the 13 answers and found no whole-word hit. |

**Code**

- **m8. The 1.9 pp ruler is misapplied** (`analyse_sa17.py:71-77, 205-207`).
  - It subtracts a 16-skill ruler from `GEN-SKILL − GEN-TEXT` (same bodies) and from `LCTRL6 − BASE+` (itself a ruler).
  - It ignores the ruler's own interval [-1.5, 5.0].
  - The card says "every skill-arm contrast", but the code skips three. Use paired `LCTRL6` contrasts instead.
- **m9. The completeness gate is far stricter than the 2% missing-data gate.**
  - A scenario needs all 48 episodes. With 0.6% random errors (about 17 episodes), P0b passes only 47% of the time. At 1% it passes about 1%.
  - Budget for reruns, and don't score after a cap stop.
- **m10. Errors and stop causes are under-reported.**
  - Failed episodes never reach the rollout file, and their records lack `scenario_id`, so the scorer's `error` count is always 0.
  - Error costs are forgotten on resume, and `errors_sa17_*.json` is overwritten.
  - A missing code block on turn 25 counts as `premature_stop`, and so can a reply cut at 1,024 tokens. Save `finish_reason`.
- **m11. Token parity and provenance.**
  - Parity voided `SA-15` but is only a diagnostic here, and the card doesn't flag the change.
  - The whole-prompt ratio hides body gaps: bodies are 0.943, the full prompt is 0.962, and the `app-01`/`ctrl-05` pair is 0.852.
  - No script scores the pilot, and it has no pass rule.
  - Records carry no prompt hash, so a resume could mix prompt versions.
  - The key check is an `assert` (`run_sa11.py:440`), so `python -O` removes it, despite the docstring.
- **m12. The tests miss the cases that matter.**
  - All 8 scorer tests pass. I couldn't run the parity test because of its hard-coded path, so I ran its check directly and it passed for one prompt set.
  - The P0b test also trips P0 (3.18% missing), so P0b is never isolated.
  - The null test sets every arm equal, so the `FULL − BASE+` gate hides false `LIBRARY-BEYOND-TEXT` results.
  - There is no test for partial gain, length only, one model only, or the false-void rate.

## ADVISORY: Adam's decisions

- **A1. Pool choice (§1, first).** I'd keep the fresh pool for the verdict and add option 2. Option 2 compares new runs with older `BASE+` and `FULL` records, so provider drift is a confound. One fresh repeat of both arms is 480 episodes, about $3.50. The scorer has no code for this mode yet.
- **A2. `LCTRL10` (§1, second).** I'd skip it. A 16-skill control on this pool is more useful, because it protects `FULL − BASE+` directly. It is 472 episodes, about $3.
- **A3. Generic label.** `app-01` and `app-02` are marked `specific` in `sa11_skills.json` and were regrouped after `SA-15`. `app-01` is partly app knowledge, which matters most on the phone-heavy `SA-15` pool. Six of the ten app skills also repeat pagination, so `APP10` is not purely app knowledge. Report the four templates separately, or state this limit.
- **A4. `NOT-REPLICATED` hides useful outcomes.** If `GEN-TEXT` gains 10 pp and `FULL` only 3, it fires 72 to 80% of the time. It also can't show the cause was the app mix, because difficulty and app count changed too.

## Checked and clean

- **Worker reuse is not a bug.** Every job sets `R.BASE_SYSTEM_PROMPT` before use (`run_sa17.py:171`), so nothing leaks between jobs.
- **Job tables:** 128, 2,832 and 1,920 jobs, all with unique IDs. The pools don't overlap.
- **Scorer basics:** duplicates are ignored, and failed episodes are never scored as misses.
- **Numbers:** the `SA-15` results, power table, difficulty mix, 1.62 distance, 1.79 SMD and cost arithmetic all match their files.

**Not verifiable from this folder:**
- the reweighted P1 estimates
- the +16.5 pp `SA-11` figure
- the $89.67 balance
- "no unrun scenario is left in any split"
- the four papers on line 51
- the gold answers themselves

## Order of work

1. Decide the `PROMPT-TEXT` margin, the length gate and the `qwen4` rule, then rewrite §4 and the scorer together (M1, M2, M6).
2. Fix the `LCTRL6` text and the header mismatch before the pilot, because the pilot runs those arms (M4, M5).
3. Narrow the headline or commit to option 2 (M3, A1).
4. Add the lock check, prompt hash, `finish_reason` and a pilot pass rule (M7, m10, m11).
5. Add the missing tests, correct the citations, rerun the power simulation on the full verdict tree, then pilot.
