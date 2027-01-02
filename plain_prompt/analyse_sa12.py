#!/usr/bin/env python
"""SA-12 scorer: a $0 leave-log-out routing replay on SA-10's Arm 2 rollouts.

No model is called. Every arm chooses BUDGET skills for a held-out log; the
value of a choice is the sum of that log's own measured C[j, i] over the chosen
skills (an additive estimate, the chosen set is never run).

`evaluate()` is data-agnostic so the pre-lock controls (prelock_sa12.py) and the
power simulation (power_sa12.py) exercise exactly the code that scores the card.
`main()` refuses to score the real contrast until SA-12.md carries a `locked:`
date.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
PREREG_DIR = HERE.parent / "preregistrations"
SLUGS = ["haiku55", "gpt6luna", "qwen4", "gemma4"]
BUDGET = 6
KNN_K = 8          # ASSAY Table 5, as copied by SA-11
KNN_TAU = 5.0      # ASSAY Table 5, as copied by SA-11
MASK_T = -0.10     # ASSAY Table 5 mask threshold (secondary removal-rule arm)
N_FOLDS = 4
SEED = 20261227
N_BOOT = 10000
N_SPLITS = 200
N_SHUF = 200
GREP_N = 4         # shared contiguous tokens that count as an error-line match
GREP_MAX_DF = 0.10 # a quoted n-gram is a signature only if at most this share of training logs contain it
P4_MIN_DISTINCT = 5   # P4: the router must give more than this many distinct sets on every model

ARMS = ["STATIC", "TFIDF", "BM25", "GREP", "ROUTED", "SHUFFLED", "ORACLE_SPLIT"]
BM25_K1, BM25_B = 1.5, 0.75   # the usual defaults; also the values in the SRA-Bench release (2604.24594)


# ----------------------------------------------------------------------------- text
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) >= 2 and not t.isdigit()]


_ANSI = re.compile(r"(\x1b)?\[[0-9;]*m")
_STEP = re.compile(r'^\s*step #\d+(\s*-\s*"[^"]*")?:\s*', re.I)


def norm_line(line: str) -> str:
    return _STEP.sub("", _ANSI.sub("", line))


def idf_fit(docs: list[list[str]]) -> dict[str, float]:
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    n = len(docs)
    return {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}


def tfidf_vec(toks: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = Counter(toks)
    v = {w: (1.0 + math.log(c)) * idf.get(w, 1.0) for w, c in tf.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def cos(a: dict[str, float], b: dict[str, float]) -> float:
    if len(b) < len(a):
        a, b = b, a
    return sum(x * b[w] for w, x in a.items() if w in b)


def pattern_runs(skill_text: str) -> list[list[str]]:
    """Token runs of the error lines a lookup card quotes. Procedural cards quote none."""
    lines = skill_text.split("\n")
    head = lines[0]
    if head.startswith("KNOWN FAILURE PATTERN"):
        body = lines[1:]
    elif head.startswith("OBSERVED PATTERN"):
        body = [ln for ln in lines[1:] if not ln.strip().startswith("were labeled")]
    else:
        return []
    runs = []
    for ln in body:
        for seg in re.split(r"\{[^}]*\}", norm_line(ln)):   # a {placeholder} breaks the run
            toks = tokenize(seg)
            if len(toks) >= 2:
                runs.append(toks)
    return runs


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def log_grams(log_text: str) -> set[tuple[str, ...]]:
    """Every 2..GREP_N token n-gram that sits on a single line of the log."""
    out: set[tuple[str, ...]] = set()
    for ln in log_text.split("\n"):
        toks = tokenize(norm_line(ln))
        for n in range(2, GREP_N + 1):
            out |= ngrams(toks, n)
    return out


def grep_matrix(texts: list[str], runs_by_skill: list[list[list[str]]], fold: np.ndarray) -> np.ndarray:
    """G[i, j] = number of skill j's quoted n-grams found in log i, counting only signatures:
    n-grams present in at most GREP_MAX_DF of the training-fold logs. Boilerplate such as
    'no such file or directory' is in about half the logs and is not a signature."""
    grams = [log_grams(t) for t in texts]
    quoted = [set().union(*[ngrams(r, min(GREP_N, len(r))) for r in runs]) if runs else set() for runs in runs_by_skill]
    G = np.zeros((len(texts), len(runs_by_skill)))
    for f in np.unique(fold):
        tr = np.where(fold != f)[0]
        df = Counter(g for i in tr for g in grams[i])
        cap = GREP_MAX_DF * len(tr)
        for i in np.where(fold == f)[0]:
            for j, q in enumerate(quoted):
                G[i, j] = sum(1 for g in q if g in grams[i] and df[g] <= cap)
    return G


# ----------------------------------------------------------------------------- numbers
def attribution(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """C[j, i] = mean(Y | skill j on) - mean(Y | skill j off). Y is (K, M), X is (K, L)."""
    on = X.astype(float)
    off = 1.0 - on
    return (on.T @ Y) / on.sum(axis=0)[:, None] - (off.T @ Y) / off.sum(axis=0)[:, None]


def shrink(C: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
    """SA-11's E2p empirical-Bayes shrinkage of cells toward the skill mean."""
    K = Y.shape[0]
    J, M = C.shape
    p = Y.mean(axis=0)
    var_e2p = float(np.mean(p * (1.0 - p)) * (4.0 / K))
    rm = C.mean(axis=1, keepdims=True)
    resid = C - rm - C.mean(axis=0, keepdims=True) + C.mean()
    ms_res = float((resid ** 2).sum() / ((J - 1) * (M - 1)))
    s2g = max(ms_res - var_e2p, 0.0)
    lam = s2g / (s2g + var_e2p) if (s2g + var_e2p) > 0 else 0.0
    return rm + lam * (C - rm), lam


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, ties broken by lower index."""
    return np.lexsort((np.arange(len(score)), -score))[:k]


def make_folds(ids: list[str], n_folds: int = N_FOLDS) -> np.ndarray:
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())
    fold = np.zeros(len(ids), dtype=int)
    per = math.ceil(len(ids) / n_folds)
    for rank, i in enumerate(order):
        fold[i] = rank // per
    return fold


def knn_weights(texts: list[str], fold: np.ndarray) -> np.ndarray:
    """W[i, :] = softmax-kNN weights of held-out log i over its training-fold logs (0 elsewhere)."""
    toks = [tokenize(t) for t in texts]
    n = len(texts)
    W = np.zeros((n, n))
    for f in np.unique(fold):
        tr = np.where(fold != f)[0]
        idf = idf_fit([toks[i] for i in tr])
        vecs = {i: tfidf_vec(toks[i], idf) for i in range(n)}
        for i in np.where(fold == f)[0]:
            sims = sorted(((cos(vecs[i], vecs[t]), t) for t in tr), key=lambda x: (-x[0], x[1]))[:KNN_K]
            mx = sims[0][0]
            e = np.array([math.exp(KNN_TAU * (s - mx)) for s, _ in sims])
            W[i, [t for _, t in sims]] = e / e.sum()
    return W


def tfidf_scores(texts: list[str], skill_texts: list[str], fold: np.ndarray) -> np.ndarray:
    """S[i, j] = cosine between log i and skill j; idf from the training-fold logs plus the skill texts."""
    toks = [tokenize(t) for t in texts]
    stoks = [tokenize(t) for t in skill_texts]
    S = np.zeros((len(texts), len(skill_texts)))
    for f in np.unique(fold):
        tr = np.where(fold != f)[0]
        idf = idf_fit([toks[i] for i in tr] + stoks)
        sv = [tfidf_vec(s, idf) for s in stoks]
        for i in np.where(fold == f)[0]:
            v = tfidf_vec(toks[i], idf)
            S[i] = [cos(v, s) for s in sv]
    return S


def bm25_scores(texts: list[str], skill_texts: list[str]) -> np.ndarray:
    """S[i, j] = BM25 score of skill j (the document) for log i (the query). Uses no training logs."""
    docs = [tokenize(t) for t in skill_texts]
    n = len(docs)
    avg = sum(len(d) for d in docs) / n
    df = Counter(w for d in docs for w in set(d))
    idf = {w: max(math.log((n - c + 0.5) / (c + 0.5) + 1.0), 0.0) for w, c in df.items()}
    tfs = [Counter(d) for d in docs]
    S = np.zeros((len(texts), n))
    for i, t in enumerate(texts):
        q = set(tokenize(t))
        for j, tf in enumerate(tfs):
            S[i, j] = sum(idf[w] * tf[w] * (BM25_K1 + 1) / (tf[w] + BM25_K1 * (1 - BM25_B + BM25_B * len(docs[j]) / avg))
                          for w in q if w in tf)
    return S


def text_features(texts: list[str], ids: list[str], skill_texts: list[str], n_perm: int = N_SHUF,
                  seed: int = SEED) -> dict:
    """Everything that depends on text only. Computed once and reused across models and simulations.

    W_perm holds the router's weights after the log texts are permuted across logs (folds stay with
    the log ids). That is the shuffled-features control, and because a whole-text permutation keeps
    the neighbour structure intact it is also an exact permutation null for the predictability test.
    """
    fold = make_folds(ids)
    runs = [pattern_runs(t) for t in skill_texts]
    rng = np.random.default_rng(seed + 99)
    perms = [rng.permutation(len(texts)) for _ in range(n_perm)]
    return {
        "fold": fold,
        "W": knn_weights(texts, fold),
        "W_perm": [knn_weights([texts[k] for k in pm], fold) for pm in perms],
        "S": tfidf_scores(texts, skill_texts, fold),
        "B": bm25_scores(texts, skill_texts),
        "G": grep_matrix(texts, runs, fold),
    }


def evaluate(feat: dict, X: np.ndarray, Ys: dict[str, np.ndarray], cand: np.ndarray,
             budget: int = BUDGET, n_shuf: int | None = None, n_splits: int = N_SPLITS,
             seed: int = SEED) -> dict:
    """Score every arm on every held-out log.

    feat: text_features() restricted to the candidate skills (S and G columns follow `cand`).
    X: (K, L) masks. Ys: slug -> (K, M) outcomes. cand: column indices of the candidate skills.
    Returns values[arm] as (n_models, M); SHUFFLED is also returned per permutation.
    """
    fold, W, S, G = feat["fold"], feat["W"], feat["S"], feat["G"]
    n_shuf = len(feat["W_perm"]) if n_shuf is None else min(n_shuf, len(feat["W_perm"]))
    W_perm = feat["W_perm"][:n_shuf]
    M = len(fold)
    J = len(cand)
    rng = np.random.default_rng(seed)
    K = X.shape[0]
    Xc = X[:, cand]
    # split-half index sets, shared across models; skip degenerate halves
    halves = []
    while len(halves) < n_splits:
        perm = rng.permutation(K)
        a, b = perm[: K // 2], perm[K // 2:]
        if all(0 < Xc[h].sum(axis=0).min() and Xc[h].sum(axis=0).max() < len(h) for h in (a, b)):
            halves.append((a, b))
    d1_perm = np.zeros(n_shuf)

    vals = {a: np.zeros((len(Ys), M)) for a in ARMS}
    shuf_all = np.zeros((n_shuf, len(Ys), M))
    sel = {a: np.zeros((len(Ys), M, J), dtype=bool) for a in ("STATIC", "TFIDF", "BM25", "GREP", "ROUTED")}
    removed = {"ROUTED": [], "SHUFFLED": []}
    # cell-level predictability: the router's predicted deviation from the skill's training mean,
    # against the held-out log's measured deviation from that same mean
    dev = {a: np.zeros((len(Ys), M, J)) for a in ("PRED", "PRED_SHUFFLED", "HELD", "GREP_HIT", "TFIDF")}
    lam_log = {}
    for mi, (slug, Y) in enumerate(Ys.items()):
        C = attribution(Y, X)[cand]                       # (J, M), each log from its own rollouts
        lam_log[slug] = []
        for f in np.unique(fold):
            tr = np.where(fold != f)[0]
            te = np.where(fold == f)[0]
            C_tr = attribution(Y[:, tr], X)[cand]
            C_sh, lam = shrink(C_tr, Y[:, tr])
            lam_log[slug].append(round(lam, 4))
            static_rank = np.lexsort((np.arange(J), -C_tr.mean(axis=1)))
            static = static_rank[:budget]
            pos = np.empty(J, dtype=int)
            pos[static_rank] = np.arange(J)
            for i in te:
                w = W[i, tr]
                pred = C_sh @ w
                routed = top_k(pred, budget)
                base = C_tr.mean(axis=1)
                dev["PRED"][mi, i] = pred - base
                dev["HELD"][mi, i] = C[:, i] - base
                dev["GREP_HIT"][mi, i] = (G[i] > 0) - (G[i] > 0).mean()
                dev["TFIDF"][mi, i] = S[i] - S[i].mean()
                tfidf = top_k(S[i], budget)
                bm25 = top_k(feat["B"][i], budget)
                # GREP: matched cards first (more quoted n-grams first), then the static ranking
                grep = np.lexsort((pos, -G[i]))[:budget]
                for arm, s in (("STATIC", static), ("TFIDF", tfidf), ("BM25", bm25), ("GREP", grep), ("ROUTED", routed)):
                    vals[arm][mi, i] = C[s, i].sum()
                    sel[arm][mi, i, s] = True
                rem = pred < MASK_T
                if rem.any():
                    removed["ROUTED"].append(C[rem, i])
                for s_idx, Wp in enumerate(W_perm):
                    pred_s = C_sh @ Wp[i, tr]
                    d1_perm[s_idx] += float((_centre(pred_s - base) * _centre(dev["HELD"][mi, i])).sum())
                    shuf_all[s_idx, mi, i] = C[top_k(pred_s, budget), i].sum()
                    if s_idx == 0:
                        dev["PRED_SHUFFLED"][mi, i] = pred_s - base
                        rem_s = pred_s < MASK_T
                        if rem_s.any():
                            removed["SHUFFLED"].append(C[rem_s, i])
        vals["SHUFFLED"][mi] = shuf_all[:, mi].mean(axis=0)
        # split-half oracle: choose on half A of the log's own masks, score on half B
        acc = np.zeros(M)
        for a, b in halves:
            Ca = attribution(Y[a], X[a])[cand]
            Cb = attribution(Y[b], X[b])[cand]
            pick = np.lexsort((np.broadcast_to(np.arange(J)[:, None], Ca.shape), -Ca), axis=0)[:budget]
            acc += np.take_along_axis(Cb, pick, axis=0).sum(axis=0)
        vals["ORACLE_SPLIT"][mi] = acc / len(halves)
    d1_obs = float(predictability(dev, "PRED").sum())
    return {"values": vals, "shuffled_each": shuf_all, "sel": sel, "removed": removed, "lambda": lam_log, "dev": dev,
            "d1": {"observed": d1_obs, "perm": d1_perm,
                   "p_one_sided": float((1 + (d1_perm >= d1_obs).sum()) / (1 + n_shuf))}}


def _centre(a: np.ndarray) -> np.ndarray:
    """Remove the mean over skills (last axis). At a fixed budget only the ranking of skills within
    a log matters, so a log where every skill helps more is not routable signal."""
    return a - a.mean(axis=-1, keepdims=True)


def predictability(dev: dict, key: str) -> np.ndarray:
    """Per-log cross-product of a predictor's deviations with the held-out deviations, both centred
    over skills within the log, summed over models and skills. Its mean over logs is positive when
    the predictor ranks a log's skills better than the training mean does."""
    return (_centre(dev[key]) * _centre(dev["HELD"])).sum(axis=(0, 2))


def boot_ci(d: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap over logs of a per-log difference d (M,)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"diff_pp": round(100 * float(d.mean()), 2), "lo_pp": round(100 * float(lo), 2), "hi_pp": round(100 * float(hi), 2)}


def contrasts(vals: dict[str, np.ndarray], slugs: list[str]) -> dict:
    pairs = [("ORACLE_SPLIT", "STATIC"), ("ROUTED", "STATIC"), ("ROUTED", "GREP"), ("ROUTED", "TFIDF"),
             ("ROUTED", "BM25"), ("GREP", "STATIC"), ("TFIDF", "STATIC"), ("BM25", "STATIC"), ("SHUFFLED", "STATIC"), ("ROUTED", "SHUFFLED")]
    out = {}
    for a, b in pairs:
        d = vals[a] - vals[b]
        out[f"{a}-{b}"] = {"panel": boot_ci(d.mean(axis=0)), **{s: boot_ci(d[k]) for k, s in enumerate(slugs)}}
    return out


def verdict(con: dict) -> str:
    def clears(key: str) -> bool:
        return con[key]["panel"]["lo_pp"] > 0
    if not clears("ROUTED-STATIC"):
        return "ROUTING-TIES-STATIC"
    gain = con["ROUTED-STATIC"]["panel"]["diff_pp"]
    captured = con["GREP-STATIC"]["panel"]["diff_pp"] / gain
    if not (clears("ROUTED-GREP") and clears("ROUTED-TFIDF") and clears("ROUTED-BM25")) or captured >= 0.90:
        return "RETRIEVAL-SUFFICES"
    return "ROUTING-HAS-OFFLINE-HEADROOM"


# ----------------------------------------------------------------------------- SA-10 loading
def load_sa10() -> dict:
    sub = json.loads((DATA_DIR / "sa10_substrate.json").read_text())
    tasks = sub["tasks"]
    cols = sub["arm2_skills_by_model"][SLUGS[0]]
    L = len(cols)
    X = np.zeros((len(sub["arm2_masks"]), L), dtype=int)
    for k, m in enumerate(sub["arm2_masks"]):
        X[k, m] = 1
    Ys, n_err = {}, 0
    for slug in SLUGS:
        cache = {}
        for line in (DATA_DIR / f"rollouts_sa10_{slug}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["key"].startswith("arm2|"):
                cache[r["key"]] = r
        Y = np.full((X.shape[0], len(tasks)), np.nan)
        for k in range(X.shape[0]):
            for i, t in enumerate(tasks):
                r = cache.get(f"arm2|{k}|{t['id']}")
                if r is not None and r.get("y") is not None:
                    Y[k, i] = r["y"]
        n_err += int(np.isnan(Y).sum())
        Ys[slug] = Y
    return {"sub": sub, "tasks": tasks, "cols": cols, "X": X, "Ys": Ys, "n_missing": n_err}


def candidates(cols: list[dict], primary: bool) -> np.ndarray:
    keep = ("induced", "procedural") if primary else ("induced", "procedural", "curated")
    return np.array([j for j, c in enumerate(cols) if c["stratum"] in keep])


def card_locked() -> bool:
    m = re.search(r"^locked:[ \t]*(\S+)", (PREREG_DIR / "SA-12.md").read_text(), re.M)
    return bool(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unblind", action="store_true", help="score the real contrast (needs a locked card)")
    ap.add_argument("--write", action="store_true", help="write result_sa12.json into data/")
    args = ap.parse_args()
    if not args.unblind or not card_locked():
        raise SystemExit("SA-12 is not locked (or --unblind missing): refusing to score the real contrast.")
    d = load_sa10()
    if d["n_missing"] != 0:
        raise ValueError(f"P0 failed: {d['n_missing']} missing Arm 2 records")
    ids = [t["id"] for t in d["tasks"]]
    texts = [t["text"] for t in d["tasks"]]
    out = {"card": "SA-12", "seed": SEED, "budget": BUDGET}
    for name, primary in (("primary_19", True), ("secondary_26", False)):
        cand = candidates(d["cols"], primary)
        feat = text_features(texts, ids, [d["cols"][j]["text"] for j in cand])
        fold_sizes = np.bincount(feat["fold"]).tolist()
        if fold_sizes != [len(ids) // N_FOLDS] * N_FOLDS:
            raise ValueError(f"P1 failed: {fold_sizes}")
        for budget in ((BUDGET, 13) if primary else (BUDGET,)):
            res = evaluate(feat, d["X"], d["Ys"], cand, budget=budget)
            con = contrasts(res["values"], SLUGS)
            distinct = {s: {a: len({tuple(r) for r in res["sel"][a][k]}) for a in res["sel"]} for k, s in enumerate(SLUGS)}
            overlap = {s: round(float((res["sel"]["ROUTED"][k] & res["sel"]["STATIC"][k]).sum(axis=1).mean()), 2)
                       for k, s in enumerate(SLUGS)}
            rem = {a: {"n": int(sum(len(x) for x in v)),
                       "mean_heldout_C_pp": round(100 * float(np.concatenate(v).mean()), 2) if v else None}
                   for a, v in res["removed"].items()}
            out[f"{name}_k{budget}"] = {
                "arm_means_pp": {a: round(100 * float(v.mean()), 2) for a, v in res["values"].items()},
                "contrasts": con, "distinct_sets": distinct, "routed_static_overlap": overlap,
                "removal_rule": rem, "lambda": res["lambda"],
                "D1_p_one_sided": round(res["d1"]["p_one_sided"], 4),
                "predictability": {k: {**boot_ci(predictability(res["dev"], k) / 100.0),
                                       "pearson_r": round(float(np.corrcoef(_centre(res["dev"][k]).ravel(), _centre(res["dev"]["HELD"]).ravel())[0, 1]), 4)}
                                   for k in ("PRED", "PRED_SHUFFLED", "GREP_HIT", "TFIDF")},
                "verdict": verdict(con) if (primary and budget == BUDGET) else None,
            }
            if primary and budget == BUDGET:
                p2_void = con["SHUFFLED-STATIC"]["panel"]["lo_pp"] > 0
                p4_collapsed = min(distinct[s]["ROUTED"] for s in SLUGS) <= P4_MIN_DISTINCT
                out["preconditions"] = {"P0_missing": d["n_missing"], "P1_fold_sizes": fold_sizes,
                                        "P2_shuffled_beats_static": p2_void, "P4_router_collapsed": p4_collapsed}
                out["label"] = "VOID-P2" if p2_void else "ROUTER-COLLAPSED" if p4_collapsed else verdict(con)
    # sensitivity of the keyword arm to its signature cap (0.10 is the registered value)
    global GREP_MAX_DF
    cand = candidates(d["cols"], True)
    GREP_MAX_DF = 0.25
    feat = text_features(texts, ids, [d["cols"][j]["text"] for j in cand], n_perm=1)
    GREP_MAX_DF = 0.10
    v = evaluate(feat, d["X"], d["Ys"], cand, n_splits=1)["values"]
    out["grep_cap_0.25"] = {k: boot_ci((v[a] - v[b]).mean(axis=0)) for k, (a, b) in
                            {"GREP-STATIC": ("GREP", "STATIC"), "ROUTED-GREP": ("ROUTED", "GREP")}.items()}
    if args.write:
        (DATA_DIR / "result_sa12.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"label": out["label"], "preconditions": out["preconditions"], **out["primary_19_k6"]}, indent=1))


if __name__ == "__main__":
    main()
