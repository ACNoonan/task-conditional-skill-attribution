#!/usr/bin/env python
"""SA-13 scorer: fresh rollouts in which every (model, log) has its own orthogonal mask design.

Text arms, folds, router constants and the paired log bootstrap are SA-12's (imported from the
locked analyse_sa12.py, which is not edited). What differs:

  * a log's cells come from its own 48-run orthogonal design (design_sa13.py), so no estimation
    error is shared between logs or between models;
  * the 15 design columns that no prompt ever carried are the placebo (precondition P3);
  * the verdict is four separate bars: cross-model agreement (B1, Arm A), retrieval against a
    static top six (B2) and routing against a static top six (B3), both on directly measured
    accuracy (Arm V), and whether the additive stand-in agrees with the direct reading (B4).

`score()` is data-agnostic so prelock_sa13.py runs the same code on simulated data.
`main()` refuses to read SA-13 rollouts until SA-13.md carries a `locked:` date.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

import sys

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
PREREG_DIR = HERE.parent / "preregistrations"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyse_sa12 as A
import design_sa13 as DS
SLUGS = A.SLUGS
BUDGET = A.BUDGET
SEED = DS.SEED
N_BOOT = 10000
K_RUNS = DS.N_RUNS
N_REAL = DS.N_REAL
PARSE_FAIL_BAR = 0.08          # P0. SA-10 measured 0.000, 0.000, 0.002 and 0.042 (qwen4) on this arm.
P3_LEVEL = 99.8                # false-void rate measured at 8.3% / 5.0% / 2.7% for 99 / 99.5 / 99.8 (prelock_sa13_p3.py, 300 clean worlds)
P4_MIN_DISTINCT = A.P4_MIN_DISTINCT
ARMV_ARMS = ["STATIC", "TFIDF", "BM25", "ROUTED"]
ARMV_REPS = 8                  # prelock_sa13.py: B2 power at a true +6.7 pp is 76% at 4 repeats, 90% at 8
SEL_ARMS = ("STATIC", "TFIDF", "BM25", "GREP", "ROUTED")
ARMS = [*SEL_ARMS, "SHUFFLED"]
PAIRS = [("TFIDF", "STATIC"), ("BM25", "STATIC"), ("ROUTED", "STATIC"), ("GREP", "STATIC"),
         ("ROUTED", "GREP"), ("ROUTED", "TFIDF"), ("ROUTED", "BM25"), ("SHUFFLED", "STATIC"), ("ROUTED", "SHUFFLED")]


# ----------------------------------------------------------------------------- cells
def cells(y: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, float]:
    """One log's effects under its own design.

    y: (48,) outcomes. D: (48, 47) 0/1 design. Returns the 47 on-minus-off differences and the
    sampling variance of one of them, estimated from the residual of the main-effects fit on the 32
    real columns (15 residual degrees of freedom). In an orthogonal design the difference in means
    and the joint regression coefficient are the same number.
    """
    s = 2.0 * D - 1.0
    eff = s.T @ y / (K_RUNS / 2.0)
    fitted = y.mean() + s[:, :N_REAL] @ (eff[:N_REAL] / 2.0)
    resid_var = float(((y - fitted) ** 2).sum() / (K_RUNS - N_REAL - 1))
    return eff, 4.0 * resid_var / K_RUNS


def double_centre(C: np.ndarray) -> np.ndarray:
    return C - C.mean(axis=1, keepdims=True) - C.mean(axis=0, keepdims=True) + C.mean()


def ms_res(C: np.ndarray) -> float:
    J, M = C.shape
    return float((double_centre(C) ** 2).sum() / ((J - 1) * (M - 1)))


def shrink(C_tr: np.ndarray, v_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink cells toward the skill mean by signal / (signal + noise).

    Noise is the mean residual variance of the training logs' cells. SA-12 used p(1-p)*4/K, which
    counts the spread that the other columns' effects put into y as noise; in prelock_sa13.py that
    overstatement was as large as the signal and set the weight to zero in most folds.
    """
    noise = float(np.mean(v_tr))
    rm = C_tr.mean(axis=1, keepdims=True)
    s2g = max(ms_res(C_tr) - noise, 0.0)
    lam = s2g / (s2g + noise) if (s2g + noise) > 0 else 0.0
    return rm + lam * (C_tr - rm), lam


# ----------------------------------------------------------------------------- arms
def evaluate(feat: dict, Cs: dict[str, np.ndarray], Vs: dict[str, np.ndarray], budget: int = BUDGET,
             n_shuf: int | None = None) -> dict:
    """Score every arm on every held-out log.

    feat: A.text_features() for the candidate skills. Cs: slug -> (J, M) cells, each log from its
    own design. Vs: slug -> (M,) sampling variance of a cell of that log.
    A choice's value is the sum of the held-out log's own cells over the chosen skills.
    """
    fold, W, S, G, B = feat["fold"], feat["W"], feat["S"], feat["G"], feat["B"]
    n_shuf = len(feat["W_perm"]) if n_shuf is None else min(n_shuf, len(feat["W_perm"]))
    W_perm = feat["W_perm"][:n_shuf]
    M = len(fold)
    J = next(iter(Cs.values())).shape[0]
    vals = {a: np.zeros((len(Cs), M)) for a in ARMS}
    shuf_all = np.zeros((n_shuf, len(Cs), M))
    sel = {a: np.zeros((len(Cs), M, J), dtype=bool) for a in SEL_ARMS}
    dev = {a: np.zeros((len(Cs), M, J)) for a in ("PRED", "HELD")}
    d1_perm = np.zeros(n_shuf)
    lam_log = {}
    for mi, (slug, C) in enumerate(Cs.items()):
        lam_log[slug] = []
        for f in np.unique(fold):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            C_tr = C[:, tr]
            C_sh, lam = shrink(C_tr, Vs[slug][tr])
            lam_log[slug].append(round(lam, 4))
            base = C_tr.mean(axis=1)
            static_rank = np.lexsort((np.arange(J), -base))
            pos = np.empty(J, dtype=int)
            pos[static_rank] = np.arange(J)
            for i in te:
                pred = C_sh @ W[i, tr]
                picks = {"STATIC": static_rank[:budget], "TFIDF": A.top_k(S[i], budget), "BM25": A.top_k(B[i], budget),
                         "GREP": np.lexsort((pos, -G[i]))[:budget], "ROUTED": A.top_k(pred, budget)}
                for arm, s in picks.items():
                    vals[arm][mi, i] = C[s, i].sum()
                    sel[arm][mi, i, s] = True
                dev["PRED"][mi, i] = pred - base
                dev["HELD"][mi, i] = C[:, i] - base
                held_c = A._centre(dev["HELD"][mi, i])
                for s_idx, Wp in enumerate(W_perm):
                    pred_s = C_sh @ Wp[i, tr]
                    d1_perm[s_idx] += float((A._centre(pred_s - base) * held_c).sum())
                    shuf_all[s_idx, mi, i] = C[A.top_k(pred_s, budget), i].sum()
        vals["SHUFFLED"][mi] = shuf_all[:, mi].mean(axis=0) if n_shuf else np.nan
    d1_obs = float(A.predictability(dev, "PRED").sum())
    return {"values": vals, "sel": sel, "lambda": lam_log,
            "d1_p_one_sided": float((1 + (d1_perm >= d1_obs).sum()) / (1 + n_shuf)) if n_shuf else None}


def boot(d: np.ndarray, level: float = 95.0, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap over logs of a per-log quantity d (M,), in percentage points."""
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(m, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"diff_pp": round(100 * float(d.mean()), 2), "lo_pp": round(100 * float(lo), 2), "hi_pp": round(100 * float(hi), 2)}


def contrasts(vals: dict[str, np.ndarray], slugs: list[str], pairs=PAIRS) -> dict:
    out = {}
    for a, b in pairs:
        d = vals[a] - vals[b]
        out[f"{a}-{b}"] = {"panel": boot(d.mean(axis=0)), **{s: boot(d[k]) for k, s in enumerate(slugs)}}
    return out


# ----------------------------------------------------------------------------- cross-model agreement
def cross_model(Cs: dict[str, np.ndarray], Vs: dict[str, np.ndarray], level: float = 95.0,
                n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Agreement between models' cells after removing skill and log means.

    Raw: Pearson r for each pair of models, and the mean over pairs. The mean can be carried by
    one strong pair, so every pair is reported with its own interval. Per-cell noise attenuates it,
    so the raw r is a floor on agreement and not its size.
    Disattenuated: (sum over pairs of the cross-covariance) / (sum over pairs of the geometric mean
    of the two models' signal variances), where signal variance is ms_res minus the mean residual
    noise variance. One pooled ratio, because a per-pair ratio divides by a number that is near
    zero when a model's signal is small.
    Intervals resample logs (the same draw for every model) and recentre.
    """
    slugs = list(Cs)
    M = Cs[slugs[0]].shape[1]
    J = Cs[slugs[0]].shape[0]
    pr = list(combinations(range(len(slugs)), 2))
    draws = np.random.default_rng(seed).integers(0, M, size=(n_boot, M))

    def stats(idx) -> tuple[np.ndarray, float | None]:
        X = [double_centre(Cs[s][:, idx]) for s in slugs]
        ss = [float((x * x).sum()) for x in X]
        sig = [max(q / ((J - 1) * (M - 1)) - float(Vs[s][idx].mean()), 0.0) for q, s in zip(ss, slugs)]
        cross = [float((X[a] * X[b]).sum()) for a, b in pr]
        r = np.array([c / np.sqrt(ss[a] * ss[b]) if ss[a] * ss[b] > 0 else 0.0 for c, (a, b) in zip(cross, pr)])
        den = sum(np.sqrt(sig[a] * sig[b]) for a, b in pr)
        return r, (sum(cross) / ((J - 1) * (M - 1)) / den if den > 0 else None)

    r, dis = stats(np.arange(M))
    bs = [stats(idx) for idx in draws]
    rb = np.array([x[0] for x in bs])
    db = np.array([x[1] for x in bs if x[1] is not None])
    q = [(100 - level) / 2, 100 - (100 - level) / 2]
    lo, hi = np.percentile(rb, q, axis=0)
    mlo, mhi = np.percentile(rb.mean(axis=1), q)
    pairs = {f"{slugs[a]}/{slugs[b]}": {"r": round(float(r[k]), 4), "lo": round(float(lo[k]), 4), "hi": round(float(hi[k]), 4)}
             for k, (a, b) in enumerate(pr)}
    out_dis = {"r": round(dis, 4) if dis is not None else None, "lo": None, "hi": None,
               "share_of_draws_undefined": round(1 - len(db) / n_boot, 4)}
    if len(db) >= 0.9 * n_boot:
        dlo, dhi = np.percentile(db, q)
        out_dis.update(lo=round(float(dlo), 4), hi=round(float(dhi), 4))
    return {"pairs": pairs,
            "mean_r": {"r": round(float(r.mean()), 4), "lo": round(float(mlo), 4), "hi": round(float(mhi), 4)},
            "disattenuated_r": out_dis,
            "n_pairs_lower_bound_above_zero": int((lo > 0).sum())}


def variance_share(C: np.ndarray, v: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Two-way decomposition of one model's cells: skill-mean variance (sigma_alpha2) and
    skill-by-log variance (sigma_gamma2), each with a 95% log-bootstrap interval. Noise is the
    mean per-cell residual variance. Components are not truncated at zero.

    The task-conditional share (gamma over alpha plus gamma) is given only when both components'
    lower bounds are above zero. With no true effect the truncated ratio is undefined or near 1
    most of the time (pre-run audit: above 0.8 in 62% of defined null draws), so a ratio of two
    components that are not themselves shown is not reported.
    """
    J, M = C.shape

    def comp(idx) -> tuple[float, float]:
        X = C[:, idx]
        m_res = ms_res(X)
        ms_a = float(M * ((X.mean(axis=1) - X.mean()) ** 2).sum() / (J - 1))
        return (ms_a - m_res) / M, m_res - float(v[idx].mean())

    sa2, sg2 = comp(np.arange(M))
    b = np.array([comp(idx) for idx in np.random.default_rng(seed).integers(0, M, size=(n_boot, M))])
    (alo, glo), (ahi, ghi) = np.percentile(b, [2.5, 97.5], axis=0)
    shown = alo > 0 and glo > 0
    out = {"sigma_alpha2": {"est": round(sa2, 6), "lo": round(float(alo), 6), "hi": round(float(ahi), 6)},
           "sigma_gamma2": {"est": round(sg2, 6), "lo": round(float(glo), 6), "hi": round(float(ghi), 6)},
           "noise_var": round(float(v.mean()), 6), "task_conditional_share": None}
    if shown:
        sh = b[:, 1] / (b[:, 0] + b[:, 1])
        sh = sh[np.isfinite(sh)]
        lo, hi = np.percentile(sh, [2.5, 97.5])
        out["task_conditional_share"] = {"est": round(sg2 / (sa2 + sg2), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    return out


# ----------------------------------------------------------------------------- placebo (P3)
def placebo(feat: dict, Es: dict[str, np.ndarray], Vs: dict[str, np.ndarray], n_shuf: int = 0,
            level: float | None = None, n_boot_r: int = N_BOOT) -> dict:
    """The 15 design columns no prompt carried, scored as if they were skills.

    They borrow the text features of the first 15 candidate skills, so the text arms pick among
    them exactly as they would among real skills. Every arm mean, and the mean cross-model r, has
    true value zero. P3 fails if any of the five intervals (level P3_LEVEL) excludes zero.

    P3 catches gross sharing of estimation error (one design per model, per log or overall: 12 of
    12 in each pattern in the pre-run audit). It is not proof that no error is shared: the audit
    built a set of interactions on a shared design that the 15 placebo columns cannot see. The
    guarantee is P1, which pins the designs themselves.
    """
    n = DS.N_PLACEBO
    level = P3_LEVEL if level is None else level
    pf = {"fold": feat["fold"], "W": feat["W"], "W_perm": feat["W_perm"][:n_shuf],
          "S": feat["S"][:, :n], "B": feat["B"][:, :n], "G": feat["G"][:, :n]}
    Cp = {s: E[N_REAL:] for s, E in Es.items()}
    res = evaluate(pf, Cp, Vs, n_shuf=n_shuf)
    arms = {a: boot(res["values"][a].mean(axis=0), level=level) for a in ("STATIC", "ROUTED", "TFIDF", "BM25")}
    xm = cross_model(Cp, Vs, level=level, n_boot=n_boot_r)
    breaches = [a for a, c in arms.items() if c["lo_pp"] > 0 or c["hi_pp"] < 0]
    if xm["mean_r"]["lo"] > 0 or xm["mean_r"]["hi"] < 0:
        breaches.append("cross_model_r")
    return {"arm_means_pp": arms, "cross_model_mean_r": xm["mean_r"],
            "routed_minus_static_pp": boot((res["values"]["ROUTED"] - res["values"]["STATIC"]).mean(axis=0), level=level),
            "breaches": breaches, "failed": bool(breaches)}


# ----------------------------------------------------------------------------- the whole score
DIRECT_PAIRS = [("TFIDF", "STATIC"), ("BM25", "STATIC"), ("ROUTED", "STATIC"), ("ROUTED", "TFIDF"), ("ROUTED", "BM25")]
B4_PAIRS = ("TFIDF-STATIC", "BM25-STATIC", "ROUTED-STATIC")


def off_zero(c: dict) -> int:
    return 1 if c["lo_pp"] > 0 else (-1 if c["hi_pp"] < 0 else 0)


def score(feat: dict, Es: dict[str, np.ndarray], Vs: dict[str, np.ndarray], cand: np.ndarray,
          n_shuf: int | None = None, armv: dict | None = None, n_boot_r: int = N_BOOT) -> dict:
    """Es: slug -> (47, M) cells. Vs: slug -> (M,) cell noise variance. cand: indices (into the 32
    real columns) of the candidate skills. armv: arm -> (n_models, M) directly measured accuracy of
    the chosen six, or None before Arm V has run.

    B1 reads Arm A. B2 and B3 read Arm V, the directly measured accuracy, which is the real
    outcome; the additive contrasts from Arm A are reported beside them. B4 says whether the two
    point the same way. It is a check of direction, and does not test agreement in size.
    """
    slugs = list(Es)
    Cs = {s: E[cand] for s, E in Es.items()}
    res = evaluate(feat, Cs, Vs, n_shuf=n_shuf)
    con = contrasts(res["values"], slugs)
    xm = cross_model(Cs, Vs, n_boot=n_boot_r)
    distinct = {s: {a: len({tuple(r) for r in res["sel"][a][k]}) for a in SEL_ARMS} for k, s in enumerate(slugs)}
    pre = {"P2_shuffled_beats_static": con["SHUFFLED-STATIC"]["panel"]["lo_pp"] > 0,
           "P3_placebo": placebo(feat, Es, Vs, n_boot_r=n_boot_r)}
    bars = {"B1_cross_model_agreement": xm["mean_r"]["lo"] > 0}
    out = {"additive_arm_means_pp": {a: round(100 * float(v.mean()), 2) for a, v in res["values"].items()},
           "additive_contrasts": con, "cross_model": xm,
           "variance_share": {s: variance_share(Cs[s], Vs[s], n_boot=min(n_boot_r, 2000)) for s in slugs},
           "distinct_sets": distinct, "lambda": res["lambda"], "D1_p_one_sided": res["d1_p_one_sided"],
           "router_collapsed_to_static": min(distinct[s]["ROUTED"] for s in slugs) <= P4_MIN_DISTINCT,
           "preconditions": pre, "bars": bars, "sel": res["sel"]}
    if armv is not None:
        direct = contrasts(armv, slugs, pairs=DIRECT_PAIRS)
        bars["B2_retrieval_beats_static"] = direct["TFIDF-STATIC"]["panel"]["lo_pp"] > 0 and direct["BM25-STATIC"]["panel"]["lo_pp"] > 0
        bars["B3_routing_beats_static"] = direct["ROUTED-STATIC"]["panel"]["lo_pp"] > 0
        both = [off_zero(con[k]["panel"]) * off_zero(direct[k]["panel"]) for k in B4_PAIRS]
        bars["B4_additive_direction_matches_direct"] = "FAILS" if -1 in both else ("HOLDS" if 1 in both else "NOT-SHOWN")
        out["arm_v"] = {"accuracy_pp": {a: round(100 * float(v.mean()), 2) for a, v in armv.items()}, "contrasts": direct}
    void = [k for k, v in (("P2", pre["P2_shuffled_beats_static"]), ("P3", pre["P3_placebo"]["failed"])) if v]
    out["label"] = "VOID-" + "-".join(void) if void else "SCORED"
    return out


# ----------------------------------------------------------------------------- SA-13 loading
def load_sa13() -> dict:
    """Arm A cells from the cache. Every expected key carries a hash of the skills its prompt
    showed (DS.mask_tag), rebuilt here from the design, so a record can only be read back as the
    prompt the design says it was. An unparseable answer counts as a wrong answer, as in SA-10."""
    sub = json.loads((DATA_DIR / "sa10_substrate.json").read_text())
    tasks = sub["tasks"]
    cols = sub["arm2_skills_by_model"][SLUGS[0]]
    Es, Vs, recs_by, stats = {}, {}, {}, {}
    for slug in SLUGS:
        skills = sub["arm2_skills_by_model"][slug]
        if [c["id"] for c in skills] != [c["id"] for c in cols]:
            raise ValueError(f"skill order differs for {slug}")
        recs = {}
        path = DATA_DIR / f"rollouts_sa13_{slug}.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)
            if "error" in r or r.get("FAILED"):
                continue
            recs[r["key"]] = r
        E, V = np.zeros((DS.Q, len(tasks))), np.zeros(len(tasks))
        missing = unparsed = 0
        for i, t in enumerate(tasks):
            D = DS.design_for(slug, t["id"])
            rs = [recs.get(key_a(k, t["id"], [skills[j]["id"] for j in np.where(D[k, :N_REAL])[0]])) for k in range(K_RUNS)]
            missing += sum(r is None for r in rs)
            unparsed += sum(r is not None and not r["parsed"] for r in rs)
            if any(r is None for r in rs):
                continue
            E[:, i], V[i] = cells(np.array([r["y"] for r in rs], dtype=float), D)
        Es[slug], Vs[slug], recs_by[slug] = E, V, recs
        stats[slug] = {"armA_missing": missing, "armA_parse_fail": round(unparsed / (K_RUNS * len(tasks)), 4)}
    return {"sub": sub, "tasks": tasks, "cols": cols, "Es": Es, "Vs": Vs, "recs": recs_by, "stats": stats}


def key_a(k: int, task_id: str, skill_ids: list[str]) -> str:
    return f"armA|{k}|{task_id}|{DS.mask_tag(skill_ids)}"


def key_v(arm: str, rep: int, task_id: str, skill_ids: list[str]) -> str:
    return f"armV|{arm}|{rep}|{task_id}|{DS.mask_tag(skill_ids)}"


def p1_designs(designs: list[np.ndarray], digest: str) -> dict:
    """P1. The designs are the pinned ones, every one is a balanced orthogonal array with 9 to 23
    real skills per prompt, and no two are the same array up to row order. A design shared by
    every log passes the orthogonality test alone, which is why the other three are here."""
    chk = [DS.check_design(D) for D in designs]
    out = {"digest_matches_pin": digest == DS.PINNED_DIGEST,
           "orthogonal_and_balanced": all(c["on_min"] == c["on_max"] == K_RUNS // 2 and c["max_abs_offdiag"] == 0 for c in chk),
           "rows_9_to_23": all(DS.ROW_ON_MIN <= D[:, :N_REAL].sum(axis=1).min() and D[:, :N_REAL].sum(axis=1).max() <= DS.ROW_ON_MAX for D in designs),
           "all_distinct_modulo_row_order": DS.n_distinct_modulo_row_order(designs) == len(designs)}
    out["passed"] = all(out.values())
    return out


def check_p0_p1(d: dict) -> dict:
    ids = [t["id"] for t in d["tasks"]]
    p1 = p1_designs([DS.design_for(s, t) for s in SLUGS for t in ids], DS.digest(SLUGS, ids))
    p0 = all(v["armA_missing"] == 0 and v["armA_parse_fail"] <= PARSE_FAIL_BAR for v in d["stats"].values())
    return {"P0_complete_and_parsed": p0, "P0_detail": d["stats"], "P1_designs_orthogonal": p1["passed"], "P1_detail": p1}


def load_arm_v(d: dict, choices: dict) -> tuple[dict, dict]:
    """Arm V accuracy per arm, model and log. Stops unless every one of the 10,240 rollouts is on
    disk under the key that names the six skills chosen for it."""
    ids = [t["id"] for t in d["tasks"]]
    armv = {a: np.zeros((len(SLUGS), len(ids))) for a in ARMV_ARMS}
    stats = {}
    for k, s in enumerate(SLUGS):
        order = {c["id"]: j for j, c in enumerate(d["cols"])}
        unparsed = 0
        for i, t in enumerate(ids):
            for a in ARMV_ARMS:
                six = sorted(choices[s][t][a], key=order.get)
                rs = [d["recs"][s].get(key_v(a, r, t, six)) for r in range(ARMV_REPS)]
                if any(r is None for r in rs):
                    raise SystemExit(f"Arm V incomplete at {s} {a} {t}: nothing scored.")
                unparsed += sum(not r["parsed"] for r in rs)
                armv[a][k, i] = float(np.mean([r["y"] for r in rs]))
        stats[s] = {"armV_parse_fail": round(unparsed / (len(ids) * len(ARMV_ARMS) * ARMV_REPS), 4)}
    if any(v["armV_parse_fail"] > PARSE_FAIL_BAR for v in stats.values()):
        raise SystemExit("P0 failed on Arm V, nothing scored: " + json.dumps(stats))
    return armv, stats


def card_locked() -> bool:
    return bool(re.search(r"^locked:[ \t]*(\S+)", (PREREG_DIR / "SA-13.md").read_text(), re.M))


def choices_from(sel: dict, cand: np.ndarray, cols: list[dict], tasks: list[dict]) -> dict:
    return {s: {t["id"]: {a: [cols[cand[j]]["id"] for j in np.where(sel[a][k, i])[0]] for a in ARMV_ARMS}
                for i, t in enumerate(tasks)} for k, s in enumerate(SLUGS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "final"], required=True,
                    help="a: check Arm A and write the Arm V choices, reading no contrast. final: score everything.")
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--write", action="store_true", help="write choices/result JSON into data/")
    args = ap.parse_args()
    if not args.unblind or not card_locked():
        raise SystemExit("SA-13 is not locked (or --unblind missing): refusing to read SA-13 rollouts.")
    d = load_sa13()
    pre = check_p0_p1(d)
    if not (pre["P0_complete_and_parsed"] and pre["P1_designs_orthogonal"]):
        raise SystemExit("P0 or P1 failed, nothing scored: " + json.dumps(pre))
    ids = [t["id"] for t in d["tasks"]]
    texts = [t["text"] for t in d["tasks"]]
    cand = A.candidates(d["cols"], primary=True)
    feat = A.text_features(texts, ids, [d["cols"][j]["text"] for j in cand], seed=SEED)
    choice_path = DATA_DIR / "sa13_choices.json"
    if args.stage == "a":
        # Both void checks read Arm A only, so they run before any Arm V money is spent. Only the
        # two preconditions are printed here; no bar and no contrast between real arms.
        early = score(feat, d["Es"], d["Vs"], cand)
        if early["label"] != "SCORED":
            if args.write:
                (DATA_DIR / "result_sa13.json").write_text(json.dumps(
                    {"card": "SA-13", "label": early["label"], "preconditions_P0_P1": pre,
                     "preconditions": early["preconditions"]}, indent=1))
            raise SystemExit(f"{early['label']}: Arm V is not run and no choices file is written.")
        sel = early["sel"]
        ch = choices_from(sel, cand, d["cols"], d["tasks"])
        payload = json.dumps(ch, indent=0, sort_keys=True).encode()
        if args.write:
            choice_path.write_bytes(payload)
        print(json.dumps({**pre, "choices_sha256": hashlib.sha256(payload).hexdigest()}, indent=1))
        return
    sel_now = evaluate(feat, {s: E[cand] for s, E in d["Es"].items()}, d["Vs"], n_shuf=0)["sel"]
    choices = choices_from(sel_now, cand, d["cols"], d["tasks"])
    if choice_path.exists():
        stored = json.loads(choice_path.read_text())
        if stored != choices:
            raise SystemExit("sa13_choices.json does not match the choices recomputed from Arm A: nothing scored.")
    armv, armv_stats = load_arm_v(d, choices)
    pre["P0_arm_v"] = armv_stats
    res = score(feat, d["Es"], d["Vs"], cand, armv=armv)
    res.pop("sel")
    out = {"card": "SA-13", "seed": SEED, "budget": BUDGET, "preconditions_P0_P1": pre, "primary_19_k6": res}
    cand26 = A.candidates(d["cols"], primary=False)
    feat26 = A.text_features(texts, ids, [d["cols"][j]["text"] for j in cand26], n_perm=1, seed=SEED)
    sec = score(feat26, d["Es"], d["Vs"], cand26, n_shuf=0)
    out["secondary_26_k6"] = {k: sec[k] for k in ("additive_arm_means_pp", "additive_contrasts", "cross_model", "variance_share")}
    if args.write:
        (DATA_DIR / "result_sa13.json").write_text(json.dumps(out, indent=1, default=bool))
    print(json.dumps({"label": res["label"], "bars": res["bars"], "arm_v": res.get("arm_v", {}).get("accuracy_pp"),
                      "cross_model": res["cross_model"]["mean_r"]}, indent=1, default=bool))


if __name__ == "__main__":
    main()
