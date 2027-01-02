"""SA-17 runner: six always-on arms testing whether the 16-skill library's gain is carried by
its six generic skills and whether identical words as plain prompt text reproduce it.

Fixes incorporated from blind second-family pre-flight (M4, M5, M7, m10, m11):
  - LCTRL6 uses six strictly non-procedural descriptive passages matched in first-turn tokens
    within +-2.7% across all four model tokenizers (char ratio 0.8895 with matched symbol density;
    loaded from sa17_substrate.json).
  - GEN_TEXT carries the matching operational directive line ("Consult and follow every instruction
    below that applies to this task.") right above the six verbatim bodies, so GEN_SKILL vs GEN_TEXT
    isolates skill-library packaging (`### Skill: <id>` headers + skill framing) without an
    unmatched follow-directive confound.
  - Hard lock check in execute("main") and execute("exploratory_sa15") refuses to spend until
    SA-17.md carries `locked: YYYY-MM-DD`.
  - Records `prompt_sha256`, `finish_reason`, `stop_cause` (distinguishing `turn_cap` at MAX_TURNS
    vs `premature_stop` < MAX_TURNS vs `length_truncated`), appends errors to JSONL with
    `scenario_id`, includes prior error spend in cap tracking on resume, verifies no mixed prompt
    hashes on resume, and enforces key fingerprint without `assert` (safe under `python -O`).

Usage:
  ../../.venv/bin/python run_sa17.py jobs [pilot|main|exploratory_sa15]
  keys run --repo skill-attribution -- ../../.venv/bin/python run_sa17.py pilot
  keys run --repo skill-attribution -- ../../.venv/bin/python run_sa17.py main
"""
from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

import run_sa11 as R
import run_sa15 as R15

HERE = Path(__file__).resolve().parent
SUB = HERE / "sa17_substrate.json"
CARD = HERE / "SA-17.md"
CACHE = {
    "pilot": HERE / "rollouts_sa17_pilot.jsonl",
    "main": HERE / "rollouts_sa17.jsonl",
    "exploratory_sa15": HERE / "rollouts_sa17_exploratory_sa15.jsonl",
}
ERRORS = {
    "pilot": HERE / "errors_sa17_pilot.jsonl",
    "main": HERE / "errors_sa17_main.jsonl",
    "exploratory_sa15": HERE / "errors_sa17_exploratory_sa15.jsonl",
}
CAP = {"pilot": 1.50, "main": 24.00, "exploratory_sa15": 21.50}
WORKERS = 10
SEED = 20261228
SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]

ARMS_MAIN = ["BASEPLUS", "GEN_TEXT", "GEN_SKILL", "LCTRL6", "APP10", "FULL"]
ARMS_NEW = ["GEN_TEXT", "GEN_SKILL", "LCTRL6", "APP10"]

BASE_PLUS_PROMPT = R15.BASE_PLUS_PROMPT
GEN_TEXT_DIRECTIVE = (
    "\nAdditional operational instructions. Consult and follow every instruction below that "
    "applies to this task:\n"
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def check_key_sa17() -> None:
    """Verify OPENROUTER_API_KEY fingerprint without `assert` (safe under `python -O`)."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY missing; run via `keys run -- ...`")
    fp = hashlib.sha256(api_key.encode()).hexdigest()[:12]
    if fp != R.KEY_FINGERPRINT:
        raise RuntimeError(f"Wrong OPENROUTER_API_KEY fingerprint: {fp} != {R.KEY_FINGERPRINT}")


def check_card_locked(card_path: Path = CARD) -> None:
    head = card_path.read_text()[:600]
    if not re.search(r"^locked:\s*\d{4}-\d{2}-\d{2}", head, re.M):
        raise RuntimeError(
            f"Refusing to run paid main/exploratory job: {card_path.name} has no `locked: YYYY-MM-DD` header."
        )


def load_sa17_skills_map(sub: dict) -> dict[str, dict]:
    """Load SA-11 real skills + SA-17's non-procedural LCTRL6 skills."""
    _, by_id = R.load_skills_map()
    merged = dict(by_id)
    for s in sub["lctrl6_nonproc_skills"]:
        merged[s["id"]] = s
    return merged


def _permutation_for(slug: str, scenario_id: str, arm_group: str, rep: int, n: int) -> list[int]:
    seed = int(hashlib.sha256(f"{SEED}|{slug}|{scenario_id}|{arm_group}|{rep}".encode()).hexdigest()[:8], 16)
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def build_arm_prompt_and_skills(
    arm: str,
    slug: str,
    scenario_id: str,
    rep: int,
    sub: dict,
    by_id: dict[str, dict],
) -> tuple[str, str, list[str], str]:
    """Return (base_system_prompt, mode, skill_ids_for_header, full_rendered_system_prompt)."""
    gen_ids = list(sub["generic_skill_ids"])
    lc6_ids = list(sub["lctrl6_skill_ids"])
    app10_ids = list(sub["app10_skill_ids"])
    full_ids = gen_ids + app10_ids

    if arm == "BASEPLUS":
        return BASE_PLUS_PROMPT, "BARE", [], BASE_PLUS_PROMPT

    if arm in ("GEN_TEXT", "GEN_SKILL", "LCTRL6"):
        perm = _permutation_for(slug, scenario_id, "GEN6_GROUP", rep, len(gen_ids))
        gen_ord = [gen_ids[i] for i in perm]
        if arm == "GEN_TEXT":
            bullets = "\n".join(f"- {by_id[sid]['body']}" for sid in gen_ord)
            prompt = BASE_PLUS_PROMPT + GEN_TEXT_DIRECTIVE + bullets + "\n"
            for sid in gen_ord:
                _require(by_id[sid]["body"] in prompt, f"Body missing in GEN_TEXT for {sid}")
            _require(
                "### Skill:" not in prompt and "library of operational skills" not in prompt,
                "Skill header leaked into GEN_TEXT",
            )
            return prompt, "BARE", [], prompt
        if arm == "GEN_SKILL":
            rendered = BASE_PLUS_PROMPT + R.SKILL_HEADER_ALWAYS_ON + "\n\n".join(
                f"### Skill: {sid}\n{by_id[sid]['body']}" for sid in gen_ord
            ) + "\n"
            return BASE_PLUS_PROMPT, "ALWAYS_ON", gen_ord, rendered
        lc6_ord = [lc6_ids[i] for i in perm]
        rendered = BASE_PLUS_PROMPT + R.SKILL_HEADER_ALWAYS_ON + "\n\n".join(
            f"### Skill: {sid}\n{by_id[sid]['body']}" for sid in lc6_ord
        ) + "\n"
        return BASE_PLUS_PROMPT, "ALWAYS_ON", lc6_ord, rendered

    if arm == "APP10":
        perm = _permutation_for(slug, scenario_id, "APP10", rep, len(app10_ids))
        ids = [app10_ids[i] for i in perm]
        rendered = BASE_PLUS_PROMPT + R.SKILL_HEADER_ALWAYS_ON + "\n\n".join(
            f"### Skill: {sid}\n{by_id[sid]['body']}" for sid in ids
        ) + "\n"
        return BASE_PLUS_PROMPT, "ALWAYS_ON", ids, rendered

    if arm == "FULL":
        perm = _permutation_for(slug, scenario_id, "FULL", rep, len(full_ids))
        ids = [full_ids[i] for i in perm]
        rendered = BASE_PLUS_PROMPT + R.SKILL_HEADER_ALWAYS_ON + "\n\n".join(
            f"### Skill: {sid}\n{by_id[sid]['body']}" for sid in ids
        ) + "\n"
        return BASE_PLUS_PROMPT, "ALWAYS_ON", ids, rendered

    raise ValueError(f"Unknown arm: {arm}")


def verify_gen_text_vs_gen_skill_parity(sub: dict, by_id: dict[str, dict]) -> None:
    """Verify exact verbatim body identity, shared directive, and identical ordering."""
    p_text, m_text, s_text, r_text = build_arm_prompt_and_skills("GEN_TEXT", "haiku55", "probe", 0, sub, by_id)
    p_skill, m_skill, s_skill, r_skill = build_arm_prompt_and_skills("GEN_SKILL", "haiku55", "probe", 0, sub, by_id)
    _require(m_text == "BARE" and s_text == [], "GEN_TEXT must use BARE mode with empty skill header")
    _require(m_skill == "ALWAYS_ON" and len(s_skill) == 6, "GEN_SKILL must use ALWAYS_ON with 6 skills")
    prefix = BASE_PLUS_PROMPT + GEN_TEXT_DIRECTIVE
    _require(r_text.startswith(prefix), "GEN_TEXT missing matched directive")
    text_lines = r_text[len(prefix):].strip().splitlines()
    _require(len(text_lines) == 6, f"Expected 6 bullet lines in GEN_TEXT, got {len(text_lines)}")
    text_bodies = [ln[2:] if ln.startswith("- ") else ln for ln in text_lines]
    skill_bodies = [by_id[sid]["body"] for sid in s_skill]
    _require(text_bodies == skill_bodies, "GEN_TEXT bodies/order do not match GEN_SKILL verbatim")
    _require("Consult and follow every" in r_text and "Consult and follow every" in r_skill, "Directive mismatch")


def build_jobs(which: str, sub_path: Path = SUB) -> list[dict]:
    sub = json.loads(sub_path.read_text())
    by_id = load_sa17_skills_map(sub)
    verify_gen_text_vs_gen_skill_parity(sub, by_id)

    if which == "pilot":
        pool, arms, reps, prefix = sub["pilot_pool"], ARMS_NEW, 1, "sa17p"
    elif which == "main":
        pool, arms, reps, prefix = sub["scored_pool"], ARMS_MAIN, 2, "sa17m"
    elif which == "exploratory_sa15":
        # 4 new arms x 2 repeats (1,920 eps) + 1 fresh repeat (r0) of BASEPLUS & FULL (480 eps) for provider-drift check = 2,400 eps
        pool = sub["exploratory_sa15_pool"]
        prefix = "sa17e"
        jobs = []
        for t in pool:
            for slug in SLUGS:
                arm_rep_pairs = [(a, r) for a in ARMS_NEW for r in range(2)] + [("BASEPLUS", 0), ("FULL", 0)]
                for arm, rep in arm_rep_pairs:
                    base_prompt, mode, ids, rendered = build_arm_prompt_and_skills(
                        arm, slug, t["scenario_id"], rep, sub, by_id
                    )
                    gen_order = (
                        [sub["generic_skill_ids"][i] for i in _permutation_for(slug, t["scenario_id"], "GEN6_GROUP", rep, 6)]
                        if arm == "GEN_TEXT"
                        else []
                    )
                    prompt_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
                    jobs.append({
                        "job_id": f"{prefix}_{slug}_{arm}_r{rep}_{t['task_id']}",
                        "phase": "sa17_exploratory_sa15",
                        "slug": slug,
                        "arm": arm,
                        "mode": mode,
                        "sub_id": f"r{rep}",
                        "task_id": t["task_id"],
                        "scenario_id": t["scenario_id"],
                        "origin_split": t["origin_split"],
                        "skill_ids": ids,
                        "gen_text_order": gen_order,
                        "base_system_prompt": base_prompt,
                        "prompt_sha256": prompt_sha,
                    })
        order = np.random.default_rng(SEED).permutation(len(jobs))
        return [jobs[int(i)] for i in order]
    else:
        raise ValueError(f"Unknown mode: {which}")

    jobs = []
    for rep in range(reps):
        for t in pool:
            for slug in SLUGS:
                for arm in arms:
                    base_prompt, mode, ids, rendered = build_arm_prompt_and_skills(
                        arm, slug, t["scenario_id"], rep, sub, by_id
                    )
                    gen_order = (
                        [sub["generic_skill_ids"][i] for i in _permutation_for(slug, t["scenario_id"], "GEN6_GROUP", rep, 6)]
                        if arm == "GEN_TEXT"
                        else []
                    )
                    prompt_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
                    jobs.append({
                        "job_id": f"{prefix}_{slug}_{arm}_r{rep}_{t['task_id']}",
                        "phase": f"sa17_{which}",
                        "slug": slug,
                        "arm": arm,
                        "mode": mode,
                        "sub_id": f"r{rep}",
                        "task_id": t["task_id"],
                        "scenario_id": t["scenario_id"],
                        "origin_split": t["origin_split"],
                        "skill_ids": ids,
                        "gen_text_order": gen_order,
                        "base_system_prompt": base_prompt,
                        "prompt_sha256": prompt_sha,
                    })
    order = np.random.default_rng(SEED).permutation(len(jobs))
    return [jobs[int(i)] for i in order]


def _call_openrouter_with_finish_reason(model_cfg: dict, messages: list[dict], api_key: str) -> dict:
    """Identical to run_sa11.call_openrouter, also capturing finish_reason."""
    req_messages = list(messages)
    if model_cfg["model"].startswith("anthropic/") and req_messages and req_messages[0]["role"] == "system":
        req_messages[0] = {
            "role": "system",
            "content": [{"type": "text", "text": req_messages[0]["content"], "cache_control": {"type": "ephemeral"}}],
        }
    payload = {
        "model": model_cfg["model"],
        "messages": req_messages,
        "temperature": R.TEMPERATURE,
        "max_tokens": R.MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": "none"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/ACNoonan/skill-attribution",
        "X-Title": "SA-17-AppWorld",
    }
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(
            R.OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if "error" in raw:
                msg = str(raw["error"])
                if "reasoning" in msg.lower() and "reasoning" in payload:
                    payload.pop("reasoning", None)
                    continue
                raise RuntimeError(f"OpenRouter error: {msg}")
            choice = raw["choices"][0]
            content = choice["message"].get("content") or ""
            usage = raw.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            pdet = usage.get("prompt_tokens_details") or {}
            cached = int(pdet.get("cached_tokens") or 0)
            cost = usage.get("cost")
            if cost is None:
                cost = pt * model_cfg["in_rate"] + ct * model_cfg["out_rate"]
            return {
                "content": content,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "cost_usd": float(cost),
            }
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")[:400]
            if err.code == 400 and "reasoning" in body.lower() and "reasoning" in payload:
                payload.pop("reasoning", None)
                continue
            last_err = f"HTTP {err.code}: {body}"
            if err.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(last_err)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"OpenRouter failed after retries: {last_err}")


def episode(job: dict) -> dict:
    """Worker: install arm's prompt & SA-17 non-procedural LCTRL6 map, capture finish_reason, run SA-11 loop."""
    import appworld

    sub = json.loads(SUB.read_text())
    sa17_by_id = load_sa17_skills_map(sub)
    R.BASE_SYSTEM_PROMPT = job["base_system_prompt"]

    orig_load = R.load_skills_map
    orig_call = R.call_openrouter
    orig_exec = appworld.AppWorld.execute
    called: dict[str, int] = {}
    finish_reasons: list[str] = []

    def patched_load():
        data, _ = orig_load()
        return data, sa17_by_id

    def patched_call(model_cfg, messages, api_key):
        out = _call_openrouter_with_finish_reason(model_cfg, messages, api_key)
        finish_reasons.append(str(out.get("finish_reason") or "unknown"))
        return out

    def spy(self, code, *a, **k):
        for app in re.findall(r"apis\.([a-z_]+)\.", code or ""):
            called[app] = called.get(app, 0) + 1
        return orig_exec(self, code, *a, **k)

    R.load_skills_map = patched_load
    R.call_openrouter = patched_call
    appworld.AppWorld.execute = spy
    try:
        rec = R.run_one_episode(job)
    finally:
        R.load_skills_map = orig_load
        R.call_openrouter = orig_call
        appworld.AppWorld.execute = orig_exec

    rec["scenario_id"] = job["scenario_id"]
    rec["prompt_sha256"] = job["prompt_sha256"]
    rec["apps_called"] = called
    rec["last_finish_reason"] = finish_reasons[-1] if finish_reasons else None
    rec["n_length_truncations"] = sum(1 for fr in finish_reasons if fr == "length")
    if job.get("gen_text_order"):
        rec["gen_text_order"] = job["gen_text_order"]
    if rec.get("ok"):
        if rec.get("completed_via_api"):
            rec["stop_cause"] = "completed_via_api"
        elif int(rec.get("turns") or 0) >= R.MAX_TURNS:
            rec["stop_cause"] = "turn_cap"
        elif rec.get("last_finish_reason") == "length":
            rec["stop_cause"] = "length_truncated"
        elif rec.get("premature_stop"):
            rec["stop_cause"] = "premature_stop"
        else:
            rec["stop_cause"] = "turn_cap"
    else:
        rec["stop_cause"] = "error"
    return rec


def load_cache(path: Path, expected_hashes: dict[str, str] | None = None) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("ok") or "error" in rec:
            raise RuntimeError(f"SAP-04 violation: corrupted error record in {path}")
        if expected_hashes is not None and rec["job_id"] in expected_hashes:
            if rec.get("prompt_sha256") != expected_hashes[rec["job_id"]]:
                raise RuntimeError(
                    f"Prompt version mismatch on resume for {rec['job_id']}: "
                    f"cached={rec.get('prompt_sha256')} != current={expected_hashes[rec['job_id']]}"
                )
        cache[rec["job_id"]] = rec
    return cache


def load_error_spend(err_path: Path) -> float:
    if not err_path.exists():
        return 0.0
    tot = 0.0
    for line in err_path.read_text().splitlines():
        if line.strip():
            tot += float(json.loads(line).get("cost_usd", 0.0))
    return tot


def execute(which: str) -> None:
    if which in ("main", "exploratory_sa15"):
        check_card_locked(CARD)
    check_key_sa17()
    jobs, path, err_path, cap = build_jobs(which), CACHE[which], ERRORS[which], CAP[which]
    expected_hashes = {j["job_id"]: j["prompt_sha256"] for j in jobs}
    cache = load_cache(path, expected_hashes=expected_hashes)
    spent = sum(float(r.get("cost_usd", 0.0)) for r in cache.values()) + load_error_spend(err_path)
    pending = [j for j in jobs if j["job_id"] not in cache]
    print(f"[{path.name}] total={len(jobs)} cached={len(cache)} pending={len(pending)} spent=${spent:.4f} cap=${cap:.2f}", flush=True)
    if not pending:
        return
    ex = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
    errors, done, idx, flight, t0 = 0, 0, 0, {}, time.perf_counter()
    try:
        while idx < len(pending) or flight:
            while idx < len(pending) and len(flight) < WORKERS and spent < cap - 0.10:
                flight[ex.submit(episode, pending[idx])] = time.perf_counter()
                idx += 1
            if not flight:
                print(f"CAP STOP at ${spent:.4f}", flush=True)
                break
            finished, _ = wait(list(flight), return_when=FIRST_COMPLETED)
            for f in finished:
                ts = flight.pop(f)
                rec = f.result()
                spent += float(rec.get("cost_usd", 0.0))
                if rec.get("ok"):
                    rec["wall_sec"] = round(time.perf_counter() - ts, 2)
                    with path.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done += 1
                    if done <= 8 or done % 25 == 0:
                        print(
                            f"  [{done}/{len(pending)}] {rec['slug']:9s} {rec['arm']:10s} {rec['task_id']} "
                            f"tgc={rec['tgc']} t={rec['turns']} stop={rec['stop_cause']} "
                            f"cum=${spent:.3f} {done / (time.perf_counter() - t0) * 60:.1f}/min",
                            flush=True,
                        )
                else:
                    errors += 1
                    with err_path.open("a") as efh:
                        efh.write(json.dumps(rec) + "\n")
                    print(f"  ERR {rec['job_id']}: {str(rec.get('error', ''))[:200]}", flush=True)
            if spent >= cap - 0.10 and idx < len(pending):
                idx = len(pending)
                print(f"CAP: no new jobs after ${spent:.4f}", flush=True)
    finally:
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
    print(f"[{path.name}] +{done} ok, {errors} errors (logged to {err_path.name}), spent=${spent:.4f}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "jobs":
        which = sys.argv[2] if len(sys.argv) > 2 else "main"
        jobs = build_jobs(which)
        print(which, len(jobs), dict(collections.Counter(j["arm"] for j in jobs)), "unique ids:", len({j["job_id"] for j in jobs}))
        sample_gt = next(j for j in jobs if j["arm"] == "GEN_TEXT")
        sample_gs = next(j for j in jobs if j["arm"] == "GEN_SKILL" and j["slug"] == sample_gt["slug"] and j["task_id"] == sample_gt["task_id"] and j["sub_id"] == sample_gt["sub_id"])
        sample_lc = next(j for j in jobs if j["arm"] == "LCTRL6" and j["slug"] == sample_gt["slug"] and j["task_id"] == sample_gt["task_id"] and j["sub_id"] == sample_gt["sub_id"])
        print(
            "GEN_TEXT chars:", len(sample_gt["base_system_prompt"]),
            "GEN_TEXT order == GEN_SKILL order:", sample_gt["gen_text_order"] == sample_gs["skill_ids"],
            "LCTRL6 paired:", len(sample_lc["skill_ids"]) == 6,
            "prompt_sha256 sample:", sample_gt["prompt_sha256"],
        )
    elif cmd in ("pilot", "main", "exploratory_sa15"):
        execute(cmd)
    else:
        sys.exit(__doc__)
