"""SA-11 — Multi-Turn Agent Skill Attribution, On-Demand Collapse, Calibration, and Live Causal Routing on AppWorld.

    keys run -- .venv/bin/python experiments/skill-attribution/run_sa11.py bare_v2_smoke
    keys run -- .venv/bin/python experiments/skill-attribution/run_sa11.py phase1
    keys run -- .venv/bin/python experiments/skill-attribution/run_sa11.py phase2
    keys run -- .venv/bin/python experiments/skill-attribution/run_sa11.py phase3
    keys run -- .venv/bin/python experiments/skill-attribution/run_sa11.py phase3b
    .venv/bin/python experiments/skill-attribution/run_sa11.py analyse

Runs the SA-11 multi-turn protocol on AppWorld (data-0.2.0) under ONE fixed Python-REPL
harness across 6 OpenRouter models (4 independent labs, 2 capability tiers; personal
OPENROUTER_API_KEY, hard spend cap $85.00):
  Core 4-family panel (Phases 1, 2, 3):
    - qwen4     : qwen/qwen4-35b-a3b
    - gpt6luna  : openai/gpt-6-luna
    - haiku55   : anthropic/claude-haiku-5.5
    - gemma4    : google/gemma-4-31b-it
  Strong-target tier (Phase 3b, 30 hard L3 scenarios = 18 test_normal + 12 test_challenge OOD):
    - gpt61terra: openai/gpt-6.1-terra
    - sonnet56  : anthropic/claude-sonnet-5.6

INVARIANTS:
  - Process isolation (`ProcessPoolExecutor`, sliding 8-worker queue): zero `freezegun`/SQLite collisions.
  - `SAP-04`: failed API/runtime calls are NEVER cached and NEVER become `tgc=0`.
  - Strict zero-leakage routing: Phase 3 & 3b routers read ONLY Phase 2 `attr_pool` `C[j,i]`
    matrices (`M_attr=30`, scenario-disjoint from `holdout_normal` and `strong_l3_pool`).
  - Prompt-framing parity: `L-CTRL` uses the exact same skill header as real skill arms.
  - Hard spend cap ($85.00 USD) checked continuously across all phases.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
APPWORLD_ROOT = ROOT / ".venv" / "appworld_root"
SKILLS_PATH = HERE / "sa11_skills.json"
SUBSTRATE_PATH = HERE / "sa11_substrate.json"
RESULT_PATH = HERE / "result_sa11.json"

CACHE_BARE_V2 = HERE / "rollouts_sa11_bare_v2_smoke.jsonl"
CACHE_P1 = HERE / "rollouts_sa11_p1.jsonl"
CACHE_P2 = HERE / "rollouts_sa11_p2.jsonl"
CACHE_P3 = HERE / "rollouts_sa11_p3.jsonl"
CACHE_P3B = HERE / "rollouts_sa11_p3b.jsonl"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FINGERPRINT = os.environ.get("OPENROUTER_KEY_FINGERPRINT", "")  # optional SHA-256[:12] guard for live re-runs

HARD_CAP_USD = 85.00
SMOKE_CAP_USD = 0.50
MAX_TURNS = 25
MAX_OUTPUT_TOKENS = 1024
OBS_CHAR_LIMIT = 3500
HISTORY_CHAR_LIMIT = 24000
TEMPERATURE = 0.0
WORKERS = 12
SEED = 20261225
ROUTING_K = 6
KNN_K = 8
KNN_TAU = 5.0
BOOT_DRAWS = 5000
NULL_DRAWS = 1000

CORE_SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
STRONG_SLUGS = ["gpt61terra", "sonnet56"]

MODELS = [
    {"slug": "qwen4", "model": "qwen/qwen4-35b-a3b", "tier": "fast",
     "in_rate": 0.020 / 1e6, "out_rate": 0.150 / 1e6},
    {"slug": "gemma4", "model": "google/gemma-4-31b-it", "tier": "fast",
     "in_rate": 0.089 / 1e6, "out_rate": 0.148 / 1e6},
    {"slug": "haiku55", "model": "anthropic/claude-haiku-5.5", "tier": "fast",
     "in_rate": 0.100 / 1e6, "out_rate": 0.500 / 1e6},
    {"slug": "gpt6luna", "model": "openai/gpt-6-luna", "tier": "fast",
     "in_rate": 0.100 / 1e6, "out_rate": 0.500 / 1e6},
    {"slug": "gpt61terra", "model": "openai/gpt-6.1-terra", "tier": "strong",
     "in_rate": 1.000 / 1e6, "out_rate": 5.000 / 1e6},
    {"slug": "sonnet56", "model": "anthropic/claude-sonnet-5.6", "tier": "strong",
     "in_rate": 2.000 / 1e6, "out_rate": 10.000 / 1e6},
]
MODEL_BY_SLUG = {m["slug"]: m for m in MODELS}

# Proxy source mapping for CAUSAL_ROUTED_PROXY (strictly cross-family; ultra-cheap qwen4 routes for all others)
PROXY_SOURCE = {
    "haiku55": "qwen4",
    "gpt6luna": "qwen4",
    "gemma4": "qwen4",
    "qwen4": "gpt6luna",
    "gpt61terra": "qwen4",
    "sonnet56": "qwen4",
}

SMOKE_TRAIN_TASKS = [
    "82e2fac_1", "76f2c72_1", "2a163ab_1", "29caf6f_1", "6104387_1", "22cc237_1",
]

# Clean minimal interface prompt (V2: names public api_docs & supervisor entrypoints so bare
# models do not burn 25 turns guessing REPL boot methods; embeds ZERO domain/pagination/auth/verification skills).
BASE_SYSTEM_PROMPT = """You are an autonomous interactive Python coding agent operating inside AppWorld.

Environment interface:
- Each turn, emit ONE Python code block wrapped in ```python ... ``` to execute inside a stateful IPython shell (variables persist across turns).
- The `apis` object is pre-loaded in Python. Discover apps and endpoint signatures via:
  - `apis.api_docs.show_app_descriptions()`
  - `apis.api_docs.show_api_descriptions(app_name=...)`
  - `apis.api_docs.show_api_doc(app_name=..., api_name=...)`
- The `apis.supervisor` helper exposes user info and completion: `apis.supervisor.show_profile()`, `apis.supervisor.show_account_passwords()`, and `apis.supervisor.complete_task(...)`.
- Write small incremental code blocks, inspect printed outputs, and call `apis.supervisor.complete_task(...)` when finished.
"""

SKILL_HEADER_ALWAYS_ON = (
    "\n---\nBelow is a library of operational skills. Consult and follow every skill that "
    "applies to this task.\n\n"
)

SKILL_HEADER_ON_DEMAND = (
    "\n---\nBelow is a directory of available operational skills. To inspect the full "
    "instructions of any skill that applies to this task, call `load_skill(skill_id)` inside "
    "Python (it prints and returns the skill body). Consult and follow any relevant skill.\n\n"
)


def load_skills_map() -> tuple[dict, dict[str, dict]]:
    data = json.loads(SKILLS_PATH.read_text())
    by_id = {}
    for grp in ("real_skills", "planted_nulls", "lctrl_skills"):
        for s in data[grp]:
            by_id[s["id"]] = s
    return data, by_id


def build_system_prompt(mode: str, skill_ids: list[str], by_id: dict[str, dict]) -> str:
    if mode == "BARE" or not skill_ids:
        return BASE_SYSTEM_PROMPT
    if mode == "ALWAYS_ON":
        blocks = [f"### Skill: {sid}\n{by_id[sid]['body']}" for sid in skill_ids]
        return BASE_SYSTEM_PROMPT + SKILL_HEADER_ALWAYS_ON + "\n\n".join(blocks) + "\n"
    if mode == "ON_DEMAND":
        lines = [f"- `{sid}`: {by_id[sid]['description']}" for sid in skill_ids]
        return BASE_SYSTEM_PROMPT + SKILL_HEADER_ON_DEMAND + "\n".join(lines) + "\n"
    raise ValueError(f"Unknown mode: {mode}")


def extract_python_code(text: str) -> str | None:
    if not text:
        return None
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return matches[0].strip() if matches else None


def truncate_obs(obs: str) -> str:
    if len(obs) <= OBS_CHAR_LIMIT:
        return obs
    half = OBS_CHAR_LIMIT // 2 - 40
    return obs[:half] + "\n...[OUTPUT TRUNCATED]...\n" + obs[-half:]


def trim_messages(messages: list[dict]) -> list[dict]:
    if len(messages) <= 6:
        return messages
    total = sum(len(str(m.get("content", ""))) for m in messages[1:])
    if total <= HISTORY_CHAR_LIMIT:
        return messages
    out = [dict(m) for m in messages]
    for i in range(2, len(out) - 4):
        if out[i]["role"] == "user" and len(out[i]["content"]) > 200:
            out[i]["content"] = "[EARLIER EXECUTION OUTPUT TRIMMED FOR BREVITY]"
            total = sum(len(str(m.get("content", ""))) for m in out[1:])
            if total <= HISTORY_CHAR_LIMIT:
                return out
    return out[:2] + [{"role": "user", "content": "[EARLIER TURNS TRIMMED FOR BREVITY]"}] + out[-6:]


def call_openrouter(model_cfg: dict, messages: list[dict], api_key: str) -> dict:
    req_messages = list(messages)
    if model_cfg["model"].startswith("anthropic/") and req_messages and req_messages[0]["role"] == "system":
        req_messages[0] = {
            "role": "system",
            "content": [{"type": "text", "text": req_messages[0]["content"], "cache_control": {"type": "ephemeral"}}],
        }
    payload = {
        "model": model_cfg["model"],
        "messages": req_messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": "none"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/ACNoonan/skill-attribution",
        "X-Title": "SA-11-AppWorld",
    }
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(
            OPENROUTER_URL,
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


def run_one_episode(job: dict) -> dict:
    from appworld import AppWorld, update_root

    update_root(str(APPWORLD_ROOT))
    _, by_id = load_skills_map()
    model_cfg = MODEL_BY_SLUG[job["slug"]]
    mode = job["mode"]
    skill_ids = list(job["skill_ids"])
    task_id = job["task_id"]
    api_key = os.environ["OPENROUTER_API_KEY"]

    sys_prompt = build_system_prompt(mode, skill_ids, by_id)
    exp_name = f"sa11_{job['job_id']}_{os.getpid()}"

    total_pt = 0
    total_ct = 0
    total_cached = 0
    total_cost = 0.0
    turn1_pt = 0
    turns = 0
    code_execs = 0
    exec_errors = 0
    premature_stop = False
    completed_via_api = False
    loaded_skills: list[str] = []

    try:
        with AppWorld(task_id=task_id, experiment_name=exp_name, load_ground_truth=True) as world:
            if mode == "ON_DEMAND":
                body_map = {sid: by_id[sid]["body"] for sid in skill_ids}
                setup_code = (
                    f"_SA11_SKILLS = {json.dumps(body_map)}\n"
                    "_SA11_LOADED = []\n"
                    "def load_skill(skill_id: str) -> str:\n"
                    "    if skill_id in _SA11_SKILLS:\n"
                    "        _SA11_LOADED.append(skill_id)\n"
                    "        text = f'=== SKILL {skill_id} ===\\n' + _SA11_SKILLS[skill_id]\n"
                    "        print(text)\n"
                    "        return text\n"
                    "    msg = f'Unknown skill_id: {skill_id}. Available: {sorted(_SA11_SKILLS.keys())}'\n"
                    "    print(msg)\n"
                    "    return msg\n"
                )
                world.execute(setup_code)

            instruction = world.task.instruction
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Task instruction:\n{instruction}\n\nBegin by writing your first ```python code block."},
            ]

            for t in range(1, MAX_TURNS + 1):
                turns = t
                res = call_openrouter(model_cfg, trim_messages(messages), api_key)
                if t == 1:
                    turn1_pt = res["prompt_tokens"]
                total_pt += res["prompt_tokens"]
                total_ct += res["completion_tokens"]
                total_cached += res["cached_tokens"]
                total_cost += res["cost_usd"]

                reply = res["content"]
                messages.append({"role": "assistant", "content": reply})

                code = extract_python_code(reply)
                if not code:
                    if t < MAX_TURNS and not world.task_completed():
                        if turns >= 2 and ("complete" in reply.lower() or "done" in reply.lower() or "answer" in reply.lower()):
                            premature_stop = True
                            break
                        messages.append({
                            "role": "user",
                            "content": "No ```python code block detected. Emit one ```python ... ``` block to run code or call `apis.supervisor.complete_task(...)`.",
                        })
                        continue
                    premature_stop = True
                    break

                try:
                    obs = world.execute(code)
                except Exception as exec_exc:
                    obs = f"Execution failed: {type(exec_exc).__name__}: {exec_exc}"
                code_execs += 1
                if "Traceback" in obs or "Execution failed" in obs or "Exception" in obs or "Error:" in obs:
                    exec_errors += 1

                if world.task_completed():
                    completed_via_api = True
                    break

                messages.append({"role": "user", "content": f"Execution output:\n{truncate_obs(obs)}"})

            if mode == "ON_DEMAND":
                raw_loaded = world.execute("import json as _j; print(_j.dumps(_SA11_LOADED))")
                try:
                    loaded_skills = json.loads(raw_loaded.strip().splitlines()[-1])
                except Exception:
                    loaded_skills = []

            ev = world.evaluate().to_dict()
            num_passes = len(ev.get("passes", []))
            num_failures = len(ev.get("failures", []))
            num_tests = num_passes + num_failures
            return {
                "ok": True,
                "job_id": job["job_id"],
                "phase": job["phase"],
                "slug": job["slug"],
                "model": model_cfg["model"],
                "tier": model_cfg["tier"],
                "arm": job["arm"],
                "mode": mode,
                "sub_id": job["sub_id"],
                "task_id": task_id,
                "scenario_id": task_id.split("_")[0],
                "origin_split": job.get("origin_split", ""),
                "difficulty": ev.get("difficulty"),
                "skill_ids": skill_ids,
                "tgc": 1 if ev.get("success") else 0,
                "assertion_pass_rate": (num_passes / num_tests) if num_tests > 0 else 0.0,
                "num_passes": num_passes,
                "num_failures": num_failures,
                "turns": turns,
                "code_execs": code_execs,
                "exec_errors": exec_errors,
                "completed_via_api": completed_via_api,
                "premature_stop": premature_stop,
                "loaded_skills": loaded_skills,
                "turn1_prompt_tokens": turn1_pt,
                "prompt_tokens": total_pt,
                "completion_tokens": total_ct,
                "cached_tokens": total_cached,
                "cost_usd": round(total_cost, 6),
            }
    except Exception as exc:
        return {
            "ok": False,
            "job_id": job["job_id"],
            "slug": job["slug"],
            "arm": job["arm"],
            "task_id": task_id,
            "cost_usd": round(total_cost, 6),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        exp_dir = APPWORLD_ROOT / "experiments" / "outputs" / exp_name
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)


def load_cache(path: Path) -> dict[str, dict]:
    cache = {}
    if not path.exists():
        return cache
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("ok") or "error" in rec:
            raise RuntimeError(f"SAP-04 violation: corrupted error record in {path}")
        cache[rec["job_id"]] = rec
    return cache


def total_spend_all_caches() -> float:
    tot = 0.0
    for p in (CACHE_BARE_V2, CACHE_P1, CACHE_P2, CACHE_P3, CACHE_P3B):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    tot += float(json.loads(line).get("cost_usd", 0.0))
    return tot


def check_key() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY missing; run via `keys run -- ...`")
    fp = hashlib.sha256(api_key.encode()).hexdigest()[:12]
    if KEY_FINGERPRINT and fp != KEY_FINGERPRINT:
        raise ValueError(f"Wrong OPENROUTER_API_KEY fingerprint: {fp} != {KEY_FINGERPRINT}")


def execute_jobs(jobs: list[dict], cache_path: Path, cap_usd: float) -> None:
    check_key()
    cache = load_cache(cache_path)
    spent = total_spend_all_caches()
    pending = [j for j in jobs if j["job_id"] not in cache]
    print(f"[{cache_path.name}] total={len(jobs)} cached={len(cache)} pending={len(pending)} global_spend=${spent:.4f} cap=${cap_usd:.2f}")
    if not pending:
        return

    ctx = mp.get_context("spawn")
    errors = []
    done_new = 0
    t_start = time.perf_counter()

    ex = ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx)
    try:
        in_flight = {}
        idx = 0

        def submit_next():
            nonlocal idx
            while idx < len(pending) and len(in_flight) < WORKERS:
                if spent >= cap_usd - 0.15:
                    return False
                j = pending[idx]
                idx += 1
                in_flight[ex.submit(run_one_episode, j)] = (j, time.perf_counter())
            return True

        submit_next()
        while in_flight:
            done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                j, t0 = in_flight.pop(fut)
                rec = fut.result()
                wall = time.perf_counter() - t0
                spent += rec.get("cost_usd", 0.0)
                if rec.get("ok"):
                    rec["wall_sec"] = round(wall, 2)
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done_new += 1
                    if done_new <= 12 or done_new % 25 == 0 or done_new == len(pending):
                        elapsed = time.perf_counter() - t_start
                        rate = done_new / max(elapsed, 0.1) * 60.0
                        print(
                            f"  [{done_new:4d}/{len(pending)}] {rec['slug']:10s} {rec['arm']:18s} "
                            f"{rec['task_id']} tgc={rec['tgc']} t={rec['turns']:2d} "
                            f"${rec['cost_usd']:.4f} cum=${spent:.3f} ({rate:.1f} ep/min)",
                            flush=True,
                        )
                else:
                    errors.append(rec)
                    print(f"  ERR {rec['job_id']}: {rec['error']}", flush=True)
            if not submit_next() and not in_flight:
                print(f"CAP STOP: cumulative spend ${spent:.4f} reached cap ${cap_usd:.2f}", flush=True)
                break
    finally:
        # Avoid ProcessPoolExecutor.__exit__ hang when AppWorld worker threads linger after last future
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=2.0)

    print(f"[{cache_path.name}] finished +{done_new} ok, {len(errors)} errors, global_spend=${spent:.4f}", flush=True)


# ----------------------------------------------------------------------------- Phase job builders

def jobs_bare_v2_smoke() -> list[dict]:
    jobs = []
    for slug in CORE_SLUGS:
        for tid in SMOKE_TRAIN_TASKS:
            jobs.append({
                "job_id": f"bv2_{slug}_{tid}",
                "phase": "bare_v2_smoke",
                "slug": slug,
                "arm": "BARE_V2",
                "mode": "BARE",
                "sub_id": "r0",
                "task_id": tid,
                "origin_split": "train",
                "skill_ids": [],
            })
    return jobs


def jobs_phase1(sub: dict, skills_data: dict) -> list[dict]:
    """Arm 1 (nested ladder s in {0,4,8,12,16} x 3 chains) + Arm 1b (LCTRL_16 x3, LCTRL_8 x2, ONDEMAND_16 x3)."""
    jobs = []
    real_ids = [s["id"] for s in skills_data["real_skills"]]
    lctrl_ids = [s["id"] for s in skills_data["lctrl_skills"]]
    attr_tasks = sub["attr_pool"]

    for slug in CORE_SLUGS:
        # Arm 1: nested prefix ladder
        for ch in sub["ladder_chains"]:
            cid = ch["chain_id"]
            order = ch["skill_order"]
            for s in sub["ladder_sizes"]:
                prefix = order[:s]
                for t in attr_tasks:
                    jobs.append({
                        "job_id": f"p1_{slug}_s{s}_c{cid}_{t['task_id']}",
                        "phase": "phase1",
                        "slug": slug,
                        "arm": f"LADDER_s{s}",
                        "mode": "BARE" if s == 0 else "ALWAYS_ON",
                        "sub_id": f"c{cid}",
                        "task_id": t["task_id"],
                        "origin_split": t["origin_split"],
                        "skill_ids": prefix,
                    })
        # Arm 1b: LCTRL_16 x 3 reps, LCTRL_8 x 2 reps, ONDEMAND_16 x 3 reps
        for r in range(3):
            rng = random.Random(SEED + 3000 + r)
            shuf = list(lctrl_ids)
            rng.shuffle(shuf)
            for t in attr_tasks:
                jobs.append({
                    "job_id": f"p1_{slug}_lctrl16_r{r}_{t['task_id']}",
                    "phase": "phase1",
                    "slug": slug,
                    "arm": "LCTRL_16",
                    "mode": "ALWAYS_ON",
                    "sub_id": f"r{r}",
                    "task_id": t["task_id"],
                    "origin_split": t["origin_split"],
                    "skill_ids": shuf,
                })
        for r in range(2):
            rng = random.Random(SEED + 3100 + r)
            shuf = list(lctrl_ids)
            rng.shuffle(shuf)
            sub8 = shuf[:8]
            for t in attr_tasks:
                jobs.append({
                    "job_id": f"p1_{slug}_lctrl8_r{r}_{t['task_id']}",
                    "phase": "phase1",
                    "slug": slug,
                    "arm": "LCTRL_8",
                    "mode": "ALWAYS_ON",
                    "sub_id": f"r{r}",
                    "task_id": t["task_id"],
                    "origin_split": t["origin_split"],
                    "skill_ids": sub8,
                })
        for r in range(3):
            rng = random.Random(SEED + 3200 + r)
            shuf = list(real_ids)
            rng.shuffle(shuf)
            for t in attr_tasks:
                jobs.append({
                    "job_id": f"p1_{slug}_ondemand16_r{r}_{t['task_id']}",
                    "phase": "phase1",
                    "slug": slug,
                    "arm": "ONDEMAND_16",
                    "mode": "ON_DEMAND",
                    "sub_id": f"r{r}",
                    "task_id": t["task_id"],
                    "origin_split": t["origin_split"],
                    "skill_ids": shuf,
                })
    return jobs


def jobs_phase2(sub: dict) -> list[dict]:
    """Arm 2: K=24 balanced low-coherence masks x M_attr=30 + 8 reliability masks x 15 scenarios."""
    jobs = []
    skill_ids = sub["arm2_skill_ids"]
    attr_tasks = sub["attr_pool"]
    rel_set = set(sub["reliability_task_ids"])
    rel_tasks = [t for t in attr_tasks if t["task_id"] in rel_set]

    for slug in CORE_SLUGS:
        for m_idx, mask_bits in enumerate(sub["arm2_masks"]):
            active = [sid for sid, bit in zip(skill_ids, mask_bits) if bit == 1]
            rng = random.Random(SEED + 4000 + m_idx)
            rng.shuffle(active)
            for t in attr_tasks:
                jobs.append({
                    "job_id": f"p2_{slug}_m{m_idx:02d}_{t['task_id']}",
                    "phase": "phase2",
                    "slug": slug,
                    "arm": "ARM2_MASK",
                    "mode": "ALWAYS_ON",
                    "sub_id": f"m{m_idx:02d}",
                    "task_id": t["task_id"],
                    "origin_split": t["origin_split"],
                    "skill_ids": active,
                })
        for rm_idx, mask_bits in enumerate(sub["reliability_masks"]):
            active = [sid for sid, bit in zip(skill_ids, mask_bits) if bit == 1]
            rng = random.Random(SEED + 4500 + rm_idx)
            rng.shuffle(active)
            for t in rel_tasks:
                jobs.append({
                    "job_id": f"p2_{slug}_rel{rm_idx:02d}_{t['task_id']}",
                    "phase": "phase2",
                    "slug": slug,
                    "arm": "ARM2_REL",
                    "mode": "ALWAYS_ON",
                    "sub_id": f"rel{rm_idx:02d}",
                    "task_id": t["task_id"],
                    "origin_split": t["origin_split"],
                    "skill_ids": active,
                })
    return jobs


# ----------------------------------------------------------------------------- Phase 2 Attribution & Causal Router (ZERO holdout leakage!)

def compute_attr_matrix_and_router(sub: dict, p2_cache: dict[str, dict], slug: str) -> dict:
    """Computes C[j,i] (18 x 30), E2p noise floor, empirical-Bayes shrinkage lambda, global top-6, and kNN router."""
    skill_ids = sub["arm2_skill_ids"]
    real_16 = skill_ids[:16]
    tasks = [t["task_id"] for t in sub["attr_pool"]]
    X = np.array(sub["arm2_masks"], dtype=int)  # (24, 18)
    K, L = X.shape
    M = len(tasks)

    Y = np.full((K, M), np.nan)
    for m_idx in range(K):
        for i, tid in enumerate(tasks):
            rec = p2_cache.get(f"p2_{slug}_m{m_idx:02d}_{tid}")
            if rec is not None:
                Y[m_idx, i] = rec["tgc"]
    if np.isnan(Y).any():
        missing = int(np.isnan(Y).sum())
        raise RuntimeError(f"SAP-04: Phase 2 incomplete for {slug} ({missing} missing cells); finish phase2 before phase3!")

    # Compute C[j,i] = mean(Y | X[:,j]=1) - mean(Y | X[:,j]=0)
    C = np.zeros((L, M))
    for j in range(L):
        pos = X[:, j] == 1
        neg = ~pos
        C[j, :] = Y[pos, :].mean(axis=0) - Y[neg, :].mean(axis=0)

    # E2p per-task plug-in noise variance on 16 real skills
    p_task = Y.mean(axis=0)  # (M,)
    var_e2p = float(np.mean(p_task * (1.0 - p_task)) * (4.0 / K))
    C_real = C[:16, :]
    row_means = C_real.mean(axis=1)  # (16,)
    col_means = C_real.mean(axis=0)
    grand = C_real.mean()
    resid = C_real - row_means[:, None] - col_means[None, :] + grand
    ms_res = float(np.sum(resid ** 2) / ((16 - 1) * (M - 1)))
    sig2_gamma = max(ms_res - var_e2p, 0.0)
    lam = sig2_gamma / (sig2_gamma + var_e2p) if (sig2_gamma + var_e2p) > 0 else 0.0
    C_shrunk = row_means[:, None] + lam * (C_real - row_means[:, None])

    # Global top-6 real skills by mean_i C[j,i]
    order_global = sorted(range(16), key=lambda j: (-float(row_means[j]), real_16[j]))
    global_top6 = [real_16[j] for j in order_global[:ROUTING_K]]

    return {
        "slug": slug,
        "real_16": real_16,
        "attr_tasks": sub["attr_pool"],
        "C_all18": C,
        "C_real16": C_real,
        "C_shrunk16": C_shrunk,
        "row_means16": row_means,
        "var_e2p": var_e2p,
        "ms_res": ms_res,
        "sig2_gamma": sig2_gamma,
        "shrinkage_lambda": lam,
        "global_top6": global_top6,
    }


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    out = []
    for t in toks:
        out.append(t)
        if "_" in t:
            out.extend(p for p in t.split("_") if len(p) >= 2)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "all", "are", "you",
        "your", "have", "any", "not", "before", "when", "into", "using", "only",
        "each", "use", "can", "will", "via", "apis", "api", "appworld", "access",
        "token", "access_token", "page_index", "call", "calling", "return", "list",
    }
    return [w for w in out if len(w) >= 2 and w not in stop]


def route_task_causal(instruction: str, router_state: dict, k: int = ROUTING_K) -> list[str]:
    """ASSAY-style kNN cosine softmax (k=8, tau=5.0) over E2p-shrunk C_shrunk[j,i], selecting top-k."""
    attr_tasks = router_state["attr_tasks"]
    docs = [tokenize(t["instruction"]) for t in attr_tasks]
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    n_docs = len(docs)
    idf = {w: math.log((1 + n_docs) / (1 + c)) + 1.0 for w, c in df.items()}

    def vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        v = {w: (1.0 + math.log(c)) * idf.get(w, 1.0) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    qv = vec(tokenize(instruction))
    sims = []
    for i, d in enumerate(docs):
        dv = vec(d)
        sim = sum(qv[w] * dv[w] for w in qv.keys() & dv.keys())
        sims.append((sim, i))
    sims.sort(key=lambda x: (-x[0], x[1]))
    top_nn = sims[:KNN_K]
    max_s = top_nn[0][0]
    exps = [math.exp(KNN_TAU * (s - max_s)) for s, _ in top_nn]
    Z = sum(exps) or 1.0
    w = np.zeros(len(attr_tasks))
    for e, (_, i) in zip(exps, top_nn):
        w[i] = e / Z

    pred = router_state["C_shrunk16"] @ w  # (16,)
    real_16 = router_state["real_16"]
    ranked = sorted(range(16), key=lambda j: (-float(pred[j]), real_16[j]))
    return [real_16[j] for j in ranked[:k]]


def jobs_phase3(sub: dict, skills_data: dict, p2_cache: dict[str, dict]) -> list[dict]:
    """Arm 3: Live held-out routing tournament on M_test=45 unseen test_normal scenarios x 2 reps x 8 arms."""
    routers = {slug: compute_attr_matrix_and_router(sub, p2_cache, slug) for slug in CORE_SLUGS}
    real_ids = [s["id"] for s in skills_data["real_skills"]]
    lctrl_ids = [s["id"] for s in skills_data["lctrl_skills"]]
    holdout = sub["holdout_normal"]

    jobs = []
    for slug in CORE_SLUGS:
        r_self = routers[slug]
        r_proxy = routers[PROXY_SOURCE[slug]]
        for rep in range(2):
            for t_idx, t in enumerate(holdout):
                tid = t["task_id"]
                rng = random.Random(SEED + 5000 + rep * 1000 + t_idx)

                def shuf(lst):
                    x = list(lst)
                    rng.shuffle(x)
                    return x

                arm_specs = [
                    ("BARE", "BARE", []),
                    ("LCTRL_16", "ALWAYS_ON", shuf(lctrl_ids)),
                    ("FULL_16", "ALWAYS_ON", shuf(real_ids)),
                    ("ONDEMAND_16", "ON_DEMAND", shuf(real_ids)),
                    ("GLOBAL_TOP_6", "ALWAYS_ON", shuf(r_self["global_top6"])),
                    ("EMBED_ROUTED_6", "ALWAYS_ON", shuf(t["embed_top6"])),
                    ("CAUSAL_SELF_6", "ALWAYS_ON", shuf(route_task_causal(t["instruction"], r_self, ROUTING_K))),
                    ("CAUSAL_PROXY_6", "ALWAYS_ON", shuf(route_task_causal(t["instruction"], r_proxy, ROUTING_K))),
                ]
                for arm_name, mode, sids in arm_specs:
                    jobs.append({
                        "job_id": f"p3_{slug}_{arm_name}_r{rep}_{tid}",
                        "phase": "phase3",
                        "slug": slug,
                        "arm": arm_name,
                        "mode": mode,
                        "sub_id": f"r{rep}",
                        "task_id": tid,
                        "origin_split": t["origin_split"],
                        "skill_ids": sids,
                    })
    return jobs


def jobs_phase3b(sub: dict, skills_data: dict, p2_cache: dict[str, dict]) -> list[dict]:
    """Arm 3b: Strong-target hard L3 live tournament (18 test_normal L3 + 12 test_challenge OOD L3)."""
    r_qwen = compute_attr_matrix_and_router(sub, p2_cache, "qwen4")
    real_ids = [s["id"] for s in skills_data["real_skills"]]
    lctrl_ids = [s["id"] for s in skills_data["lctrl_skills"]]
    pool = sub["strong_l3_pool"]

    reps_by_slug = {"gpt61terra": 2, "sonnet56": 1}
    jobs = []
    for slug in STRONG_SLUGS:
        n_reps = reps_by_slug[slug]
        for rep in range(n_reps):
            for t_idx, t in enumerate(pool):
                tid = t["task_id"]
                rng = random.Random(SEED + 6000 + rep * 1000 + t_idx)

                def shuf(lst):
                    x = list(lst)
                    rng.shuffle(x)
                    return x

                arm_specs = [
                    ("BARE", "BARE", []),
                    ("LCTRL_16", "ALWAYS_ON", shuf(lctrl_ids)),
                    ("FULL_16", "ALWAYS_ON", shuf(real_ids)),
                    ("ONDEMAND_16", "ON_DEMAND", shuf(real_ids)),
                    ("EMBED_ROUTED_6", "ALWAYS_ON", shuf(t["embed_top6"])),
                    ("CAUSAL_PROXY_6", "ALWAYS_ON", shuf(route_task_causal(t["instruction"], r_qwen, ROUTING_K))),
                ]
                for arm_name, mode, sids in arm_specs:
                    jobs.append({
                        "job_id": f"p3b_{slug}_{arm_name}_r{rep}_{tid}",
                        "phase": "phase3b",
                        "slug": slug,
                        "arm": arm_name,
                        "mode": mode,
                        "sub_id": f"r{rep}",
                        "task_id": tid,
                        "origin_split": t["origin_split"],
                        "skill_ids": sids,
                    })
    return jobs


def cmd_analyse() -> None:
    """Quick summary across whichever phases have data; full statistical scorer locks with SA-11.md."""
    for label, path in [("bare_v2_smoke", CACHE_BARE_V2), ("phase1", CACHE_P1), ("phase2", CACHE_P2), ("phase3", CACHE_P3), ("phase3b", CACHE_P3B)]:
        c = load_cache(path)
        if not c:
            continue
        rows = list(c.values())
        cost = sum(r["cost_usd"] for r in rows)
        print(f"\n=== {label} (n={len(rows)}, ${cost:.4f}) ===")
        by_ma = defaultdict(list)
        for r in rows:
            by_ma[(r["slug"], r["arm"])].append(r)
        for (slug, arm), grp in sorted(by_ma.items()):
            n = len(grp)
            tgc = sum(r["tgc"] for r in grp) / n
            apr = sum(r["assertion_pass_rate"] for r in grp) / n
            turns = sum(r["turns"] for r in grp) / n
            c_ep = sum(r["cost_usd"] for r in grp) / n
            print(f"  {slug:10s} {arm:16s} n={n:3d} TGC={tgc*100:5.1f}% APR={apr*100:5.1f}% turns={turns:4.1f} ${c_ep:.4f}/ep")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    skills_data, _ = load_skills_map()
    if cmd == "bare_v2_smoke":
        execute_jobs(jobs_bare_v2_smoke(), CACHE_BARE_V2, cap_usd=SMOKE_CAP_USD)
        cmd_analyse()
        return
    sub = json.loads(SUBSTRATE_PATH.read_text())
    if cmd == "phase1":
        execute_jobs(jobs_phase1(sub, skills_data), CACHE_P1, cap_usd=HARD_CAP_USD)
    elif cmd == "phase2":
        execute_jobs(jobs_phase2(sub), CACHE_P2, cap_usd=HARD_CAP_USD)
    elif cmd == "phase3":
        p2 = load_cache(CACHE_P2)
        execute_jobs(jobs_phase3(sub, skills_data, p2), CACHE_P3, cap_usd=HARD_CAP_USD)
    elif cmd == "phase3b":
        p2 = load_cache(CACHE_P2)
        execute_jobs(jobs_phase3b(sub, skills_data, p2), CACHE_P3B, cap_usd=HARD_CAP_USD)
    elif cmd == "analyse":
        cmd_analyse()
    else:
        sys.exit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
