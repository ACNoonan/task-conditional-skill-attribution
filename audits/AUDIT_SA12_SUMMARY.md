# SA-12 second-family audit (2026-12-27)

Two passes by `openai/gpt-6.1-terra` through OpenRouter (`opencode run --standalone --auto`), on
Adam's personal OpenRouter key `<redacted>`. Total cost $0.63 (account usage 179.857 to 180.484).
Reports are unedited. Each pass folder holds the brief, the report, and the auditor's own scripts
and outputs. The raw rollouts and substrate the auditor worked from are the repo's `SA-10` files.

## Pass 1: blind

**Given:** the locked card with everything from the prediction section onward removed and the
status reset to unrun, the frozen scorer, the substrate, the four rollout files. Not given: the
result, the retraction, the post-hoc scripts. The auditor also read `run_sa10.py`,
`prelock_sa12.py`, `power_sa12.py`, `sa10_chains.json` and `STRUCTURE.md` from the repo on its own
initiative. Its log shows no read of the full card, the ledger or the post-hoc files.

**Found:**

- Reproduced the locked numbers and label exactly.
- Found the shared-mask flaw independently. Verdict on B1, B2 and B3: cannot tell. Scoring the
  original choices with all 32 columns fitted jointly gives routed minus static +2.75 [0.57, 4.93]
  and the other three contrasts about zero.
- A constructed outcome in which every candidate has exactly zero effect gives routed minus TF-IDF
  +51 pp and routed minus BM25 +41 pp under the locked scoring.
- **Bug:** `prelock_sa12.py:60` reseeds inside the loop, so the ladder's 50 splits are one split
  repeated. Corrected ruler slope 1.445 [1.083, 2.029] (card: 1.29 [0.88, 2.02]). No bar moves.
- **Card error:** the "Selected logs" line says bare accuracy was under 15% on every model.
  `SA-10` caps the share of ceiling logs at 15% per model; 22 of the 80 logs were 4/4 bare on at
  least one model.
- The log bootstrap does not resample the mask design or refit selectors, so intervals are too
  narrow by an unknown amount.
- The power simulation never planted effects in non-candidate columns, so it could not see this.

## Pass 2: try to break the retraction

**Given:** pass 1's inputs plus the locked result and the three post-hoc scripts, with five claims
to attack.

| Claim | Auditor's verdict |
|---|---|
| 1. Shared masks inflate STATIC and ROUTED but not the text arms | **Does not hold as stated.** The mechanism is real, but text arms are scored on the same contaminated cells and are biased too (+0.9 and +1.5 pp in its additive simulation). GREP fills from STATIC and is not a pure text arm. |
| 2. Placebo gives about +1.9 pp routed over static through the locked scorer | **Holds** (+1.89, SE 0.28, 40 new draws). It cannot be subtracted from +8.15. |
| 3. Disjoint-half replay numbers | **Reproduced**, but not a causal ranking. |
| 4. The disjoint-half design is unbiased for every arm | **Does not hold.** With all candidate effects zero and one non-candidate column active, the split replay scores STATIC +4.60, ROUTED +4.53, TF-IDF -1.12, BM25 -0.84. Routed minus static is -0.07, which is why the placebo passed, and routed minus TF-IDF is +5.65 against a true value of zero. Complementary halves of a fixed matrix are anti-correlated (-0.98 for the pair tested). |
| 5. Cross-model correlations are mostly the leak | **Cannot tell.** The pattern reproduces and the artifact is real. But two simulated models with *identical* true effects give 0.296 on full masks and 0.109 across disjoint halves, so the +0.11 to +0.17 measured across disjoint halves is compatible with anything from weak to perfect agreement. |

The agent reran `audit_checks.py` and `audit_correlation.py` and got the same numbers.

## What changes

- The retraction of `ROUTING-HAS-OFFLINE-HEADROOM` stands, confirmed by both passes.
- The replacement reading in `SA-12` §6.3 as first written is withdrawn in two places: "retrieval
  beats the router by about 7 pp" and "cross-model agreement is about a third of the reported
  value". Neither is identified by this data.
- What survives: the offline replay cannot rank the selectors, and the paper's cross-model
  per-cell correlations cannot be trusted in either direction.
