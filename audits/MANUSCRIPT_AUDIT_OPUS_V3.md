Warning: this sign-in ends between 2027-01-08 and 2027-01-11 (in 6 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Two-reviewer audit of `skill-attribution-paper.tex` (v3)

**Verdict: not ready to publish.** The SA-17 tables are almost clean: 1 wrong endpoint in 72 table entries. The problems are:
- two corrupted rows in Table 3
- several statements the source files contradict
- a label-leakage result credited to an audit that reported a different number
- an abstract that picks the favourable cut of each pool

All of this can be fixed by editing. No new rollouts are needed if the claims are narrowed as suggested.

**Limits of this audit**
- I made no edits and no API calls.
- I am Claude Opus, the same family that audited SA-17, so this is not an independent-family check of SA-17.
- There is no `figures/` directory, so I checked captions but not plots.

---

## REVIEWER 1: Facts, numbers, citations, consistency

### 1A. MAJOR: contradicted by the files

| # | Line | Manuscript | Ground truth |
|---|---|---|---|
| F1 | 176 | SA-11 `haiku55` σ̂²γ(E₂ₚ) = `0.0049` | **0.0000.** `result_skill_audit.json` gives 0.0 and flags `HETEROGENEITY_AT_NOISE_FLOOR`. `result_sa11.json` gives −0.001554 untruncated, gate `A3-NO-MEASURABLE-STRUCTURE`. |
| F2 | 178 | SA-11 `qwen4`: `0.451, 1.388×, 1.375×, 1.011×, 0.0046` | **0.364, 1.438×, 1.331×, 1.012×, 0.0014.** Five of six cells are wrong. |
| F3 | 361 | `haiku55` gains on `FULL` minus `GEN-SKILL` "by completing 107/118 vs. 91/118 … 80.4% vs. 81.3%" | The 91/118 and 81.3% belong to **`GEN-TEXT`** (main audit §3). They explain T₂ (+10.2), not S₅ (+12.7). |
| F4 | 289 | Fresh `r0` contrasts "agreed in direction with the combined two-repeat table on every arm" | **False for S₃:** −2.08 combined, **+0.42** in `r0`. Without `qwen4` it is −3.33 and +0.56. |
| F5 | 382 | `gpt-6.1-terra` fell below `FULL_16`, "more than doubling cost per solved task" | $0.13499 vs $0.07929 is **1.70×**. It doubles only against `BARE` (2.11×). |
| F6 | 86 | Table 1 lists "16-skill library adds +15.6 pp over `BASE+`" as a Version 2 claim | +15.62 is an **SA-15** result. V2's 48,436 rollouts are SA-10 (36,480 + 2,416) plus SA-11 (9,540), so V2 had no such number. |
| F7 | 87 | Table 1 lists "On-demand disclosure is a valid control/delivery" as a V2 claim | V2's own title (line 467) includes **"on-demand collapse"**. |
| F8 | 87, 57 | "Load collapse on 4/6 models" | Only **`gemma4`** is in `collapsed_groups`. `haiku55` loads in 52.2% of episodes, `qwen4` in 81.1%, and terra loads 6.77 skills. By the paper's own <10% rule (line 410) it is 1 of 6. What holds on 4 of 6 is lower *success* than always-on. |
| F9 | 52, 84, 234 | Non-matching-cell r = `0.065 [0.020, 0.104]`; Table 1 credits the "SA-13 audit" | That audit document reports **0.133 [0.092, 0.191]**. The 0.065 comes from the later masked-centring code in `skill_audit.py`. The manuscript never mentions 0.133. |
| F10 | 76 | "Every follow-up result was independently verified from raw JSONL logs by a second model family" | Table 2 says SA-16 had only a "Direct log check". The SA-13 file labels the Arm V split "exploratory, unaudited". No supplied audit covers the 0.065 figure. |
| F11 | 97 | "We report every model-level exception and pool limitation verbatim" | Not verbatim and not complete. R3, R4 and R7 list omissions. |
| F12 | 397 | Lim et al.: positive "under embedding retrieval (62.7%, p = 0.016)" | p = 0.016 tests the **interaction** (42.4% → 62.7%). The embedding effect alone is 37 wins to 22 losses, exact p ≈ 0.067 (my calculation). No single cell is significantly positive. |
| F13 | 72, 393 | "Fourteen concurrent 2026 agent-skill papers in full" | `reads/` holds **12** notes. Chen (2605.16508) and Song & Wei (2605.24050) have none. One of the 12 is about leaderboards (2611.22227) and one about profession prompts (2610.00084). |
| F14 | 48, 69 | "**four** pre-registered follow-up studies" and "four follow-up experiments" | **Five** are listed each time. SA-12 is an offline replay and SA-16 a 24-episode "pre-lock load check", so neither is clearly a pre-registered study. |

### 1B. MINOR: number and consistency errors

| # | Line | Issue |
|---|---|---|
| f1 | 158 | AppWorld E₁ range `1.35×–1.43×` should be **1.35×–1.44×** once F2 is fixed. |
| f2 | 338 | S₆ Pool B without `qwen4`, `[1.11, 10.00]`: the frozen scorer gives **[1.11, 10.28]**. 10.00 is the auditor's value, but the caption says the scorer's. |
| f3 | 261, 263 | SA-15 intervals are the auditor's, unlabelled. The scorer gives B1 [5.00, **11.88**], B2 [**11.25**, 20.00], `FULL`−`LCTRL` [**9.17, 18.12**]. |
| f4 | 117 | "105 scen." counts 30+45+30, but 18 strong-pool scenarios are also in the held-out 45. That leaves **87 unique**. |
| f5 | 281, 416 | "6 of 59" touch core apps: the main audit says 6, but the substrate field `n_scored_naming_core_app` and its app tags give **5**. |
| f6 | 357 | "Four robust findings and four essential caveats": the list has **two and two**. |
| f7 | 414 | "L = 16 and L = 26": 26 appears nowhere else in the paper. The files show 32 columns (SA-10) and 19 candidates (SA-13). |
| f8 | 262 | "Exact sign-flip p = 1.00": no exact enumeration is shown for SA-15. The repeated 0.0001 values look like a Monte Carlo floor. |
| f9 | 152, 164 | E₄ is called "exact" but uses 300 Monte Carlo draws. |
| f10 | 264 | The SA-15 auditor named the **four templates** as `FULL`-only. The "six cross-app instructions" framing is the author's. |
| f11 | 225 | The audit says 16 of 19 skills contain a label. The "casing/variant" explanation for 15 vs 16 isn't in any supplied file. |
| f12 | 381 | `gemma4` zero loads: 89/90 matches the JSON, but the SA-11 audit says 86/90 without naming a phase. Reconcile them. |
| f13 | 361 | The quoted sentence "the library adds nothing beyond plain text for every model" appears in neither audit. Remove the quotation marks. |
| f14 | 187 | The cited SOTA paper covers winner *bias* and rank intervals. The read note doesn't support "under-cover". Line 188 should also credit its N^0.9 estimator. |
| f15 | 395 | Our note says ASSAY never states whether the "+ Templates" row also contains the learned library. "Templates supply +6.0 pp" needs that caveat. |
| f16 | 396 | SkillDelta's family mean wins on success partly because it uses skills more often. It is not a matched-rate comparison. |
| f17 | 470 | `nourry2025fuzzing` is never cited. OSS-Fuzz and its label taxonomy have no citation in the text. |

### 1C. Checked and correct
- **Table 2:** the total (82,428), main (79,732) and pilot (2,696) counts add up.
- **Table 3:** all four SA-10 rows, plus SA-11 `gpt6luna` and `gemma4`.
- **Table 4:** all 72 values.
- **Table 5:** all 36 estimates and intervals except f2; the p-values match the audits.
- **Confounds 2 and 3:** SA-10, SA-11 and SA-13 placebo figures, the 63/1,457 split and the per-model cell means.
- **SA-11 routing:** every figure in lines 253–257.
- **Winner interval:** every SA-15 figure in line 190.
- **Citations:** arXiv IDs, titles and author lists match all 12 notes. The ICSL, SkillsBench, Jiang, Huang, Kassis, Thangarajah and Pasha numbers match.

### 1D. Not verifiable from this directory
- SA-12's +8.15 pp [5.42, 11.09] and its "two audits"
- V2's 88%–97% variance share
- The $15.95 and $17.95 costs
- "7 MAJOR and 12 MINOR" pre-flight issues
- The 1,228 quarantined records and the 17-second runtime
- The DOIs

---

## REVIEWER 2: Hostile referee

### MAJOR

**R1. Each pool is headlined on the cut that favours the thesis (lines 55–56, 359).**
- Pool A passes the 8 pp margin pooled and **fails** without `qwen4` (upper bound 9.89).
- Pool B **fails** pooled (8.33) and passes only without `qwen4`, which its audit calls "a post hoc choice".
- The abstract leads with the passing cut each time and never says Pool A's bound fails without `qwen4`.
- Line 359 gives 96% recovery for Pool B without `qwen4`, but not Pool A's matching **73%** [15%, 125%] or Pool B's pooled 73%.
- *Fix:* report both cuts for both pools in the abstract and line 359.

**R2. The confirmatory pool can hardly test the library's app content.**
- Only 5 or 6 of 59 tasks touch an app the ten single-app skills cover. A small `FULL`−`GEN-TEXT` gap is therefore close to guaranteed.
- Where those apps are common (Pool B), the margin fails.
- *Fix:* say in the abstract that Pool A tests plain text against a library mostly irrelevant to the tasks.

**R3. The verdict's fragility is hidden.** The main audit reports all of this, and the paper omits it:
- Resampling scenarios returns `PROMPT-TEXT` only **51%** of the time.
- Three or four flipped episodes would break the margin.
- Repeat 0 alone gives `PARTIAL-OR-UNBOUNDED`.
- No leave-one-model-out panel returns a clean `PROMPT-TEXT`.
- In Pool B, some bootstrap seeds would flip the label to `LIBRARY-BEYOND-TEXT-ONE-MODEL`.

**R4. "Non-procedural" control text contains fake API calls (line 274).**
- `LCTRL6` includes strings such as `rock.basalt_sheet.column_sides(site_name=...)` and `geo.valley.ice_profile()`.
- The Option B audit warns these might mislead a model. `LCTRL6` also scores 3.96 pp below SA-15's control.
- The paper says the notes contain "zero API … instructions". S₂ and S₃ both depend on this arm.
- *Fix:* disclose it and lead with T₁ (`GEN-TEXT` minus `BASE+`), which the audit calls the safer estimate.

**R5. Pool B's `BASE+` and `FULL` rows are old SA-15 data, and the tables don't say so.**
- R = +15.62 in Table 5 is SA-15's own result, not a replication.
- Those 960 rows carry no prompt hash, yet the Table 4 caption advertises "100% `prompt_sha256` verification" of the fresh episodes.
- The paper says drift was not detected. The audit says "not ruled out": drift in `FULL`−`BASE+` is +3.12 [−4.17, 10.62], as large as T₂ itself.

**R6. Null results are written as proof of zero (line 360).**
- "Show zero pooled lift" rests on S₁ intervals reaching +6.14, with no pre-set margin.
- `gemma4` leans +9.32 [0.85, 17.80] towards the skill format.
- "Confirming that content … drives the gain" names specific rules, but nothing ablates the six paragraphs.
- *Fix:* write "no pooled difference detected".

**R7. The gain is mostly a Gmail result, and only line 362 says so.**
- On the 36 Amazon-only tasks (61% of Pool A), neither text nor library shows a gain outside `qwen4`.
- This belongs in the abstract and in the scope limits.

**R8. The label-leakage correction is overstated.**
- The SA-13 audit calls its reading exploratory and "on a voided card". The paper mentions the P0 failure only in a parenthesis about Arm V.
- The auditor's other leakage adjustments left r at 0.26–0.30. These are omitted.
- Even 0.065 has an interval above zero, so "collapses" needs "but not to zero".
- *Fix:* report 0.133 and 0.065 together and explain why the method changed.

**R9. Confound 2 is generalised from one positive case out of two.**
- SA-11 also shared one mask matrix and showed **no** phantom agreement (0.008 [−0.027, 0.041]). The abstract omits this.
- It contradicts "strictly positive" on line 207.
- In SA-10 the real r (0.489) exceeded every placebo set (`share_placebo_ge_real` = 0.0). The paper reports that share for SA-11 but not SA-10.

**R10. "Recur across current agent-skill benchmarks" is not shown (line 48).**
- The read notes show that other papers *lack* these controls. They don't show those papers' results are wrong.
- Every measured confound comes from the author's own experiments.
- *Fix:* "that other benchmarks do not rule out".

**R11. "Screen for these five confounds at zero API cost" is false (line 58).**
- Confound 4 needs new prompt arms. This paper needed 5,232 paid episodes to test it.
- Only checks that replay existing logs are free.

**R12. The self-correction is not yet honest enough.**
- Table 1 credits V2 with two claims it didn't make (F6, F7), which makes the correction look bigger than it was.
- V2's library-versus-decoy lift **survived**: the SA-11 audit lists it under "What holds", and SA-15 found +13.75 pp against its own length control. The paper never says so.
- *Fix:* split Table 1 into "V2 claims overturned", "V2 claims that held" and "new findings".

**R13. The audits' independence is undefined.**
- "Second-family" is never defined, and the paper never says which model wrote the analysis code.
- `result_sa11.json` records a `claude_bet_pp`, so Claude took part in that analysis. Claude Opus then reviewed the SA-17 design and audited its results.
- GPT-6.1 Terra audited SA-11, where it was also a test subject.
- *Fix:* add a statement covering AI use and auditor overlap.

### MINOR
- **On-demand context:** `qwen4` on-demand beats bare by 24.4 pp in Phase 1, and terra's `FULL_16` is 8.3 pp *below* bare (n.s.). Both are missing. "Distraction" is an untested mechanism.
- **SA-16 scope:** each cell has n = 6 and there was no `OWN` arm, so "restored" has no baseline. "Any benchmark…" (line 388) is too broad.
- **Protocol lift:** SA-15's +8.33 pp falls to +2.78 [−0.56, 6.39] without `haiku55`. Say so.
- **E₂ₚ vs E₄:** E₄ simulates the same Bernoulli model that E₂ₚ computes analytically, so their agreement is expected, not validation.
- **Winner interval:** "holds for any pick and any cross-arm dependence" is too strong for a normal approximation with an estimated correlation matrix.
- **Convergence claim:** Huang and Kassis report nulls. They don't test whether skills *substitute* for missing instructions.
- **Statistics:** state that intervals are unadjusted for multiple contrasts. Give the commit hash that proves each pre-registration.
- **Error logs:** the main audit could not confirm "zero errors" because the error log wasn't supplied.
- **Check numbering:** Check 5 covers both winner intervals and load collapse, and Confound 4 has no matching check.

**Prose**
- The abstract is about 630 words with over 100 numbers. Cut it to about 250.
- Remove the exclamation marks (212, 227), "immediately flagged" (264), "robust"/"essential" (357) and the repeated "silently" (130, 373, 398).
- Rewrite the "not coding bugs … They were five" pivot (70–71).
- Define TGC (359). Replace the Markdown backticks around `SAP-04` (103).
- Add a plain-language key for the SA-xx codes.

---

## Publish-readiness

| | MAJOR | MINOR |
|---|---|---|
| Reviewer 1 | 14 | 17 |
| Reviewer 2 | 13 | 9, plus prose |

**Recommendation: major revision. Do not mint Zenodo v3 yet.**

**Fix order**
1. Correct F1–F5, then find out how the two Table 3 rows diverged from the JSON. Rebuild every table and figure from the files.
2. Rebuild Table 1 (F6–F10, R12).
3. Rewrite the abstract around R1, R2, R7, R9 and R11.
4. Add the omitted audit findings (R3–R5, R8, R13).
5. Supply the two missing read notes, or change "fourteen".

**What the evidence supports after revision:** on these AppWorld tasks, with four small and mid-size models and a 25-turn cap, six benchmark-specific paragraphs written as plain text recover much of a 16-skill library's gain. Equivalence to the full library is not established across models or task mixes.
