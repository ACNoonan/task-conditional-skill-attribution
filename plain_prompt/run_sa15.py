"""SA-15 runner: six direct arms on unused AppWorld test_challenge scenarios.

Reuses SA-11's harness (run_sa11.run_one_episode: same loop, caps, models, skill header) and changes
only the base system prompt per arm. BASE+ appends two instructions copied from the benchmark's own
agent prompt (AppWorld paper, arXiv 2407.18901, ReAct prompt, instructions 5 and 8).

  ../../.venv/bin/python run_sa15.py jobs  [pilot|main]   # print the job table, no calls
  keys run --repo <repo> -- ../../.venv/bin/python run_sa15.py pilot
  keys run --repo <repo> -- ../../.venv/bin/python run_sa15.py main
"""
import hashlib, json, multiprocessing as mp, os, re, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

import run_sa11 as R

HERE = Path(__file__).resolve().parent
SUB = HERE / "sa15_substrate.json"
CACHE = {"pilot": HERE / "rollouts_sa15_pilot.jsonl", "main": HERE / "rollouts_sa15.jsonl"}
CAP = {"pilot": 1.15, "main": 25.00}
WORKERS = 6
SEED = 20261227
SLUGS = ["qwen4", "gpt6luna", "haiku55", "gemma4"]
CORE_APPS = ["spotify", "venmo", "phone", "file_system", "simple_note"]
ALL_APPS = CORE_APPS + ["amazon", "gmail", "splitwise", "todoist"]

BASE_PLUS_ADDITION = (
    "- Always look at API specifications (using apis.api_docs.show_api_doc) before calling an API.\n"
    "- Once you have completed the task, make sure to call apis.supervisor.complete_task(). If the task "
    "asked for some information, return it as the answer argument, i.e. call "
    "apis.supervisor.complete_task(answer=<answer>). Many tasks do not require an answer, so in those "
    "cases, just call apis.supervisor.complete_task() i.e. do not pass any argument.\n"
)
BASE_PLUS_PROMPT = R.BASE_SYSTEM_PROMPT + BASE_PLUS_ADDITION
ARMS_MAIN = ["BARE", "BASEPLUS", "LCTRL", "FULL", "APP_MATCH", "APP_MISMATCH"]
ARMS_PILOT = ["BARE", "BASEPLUS", "LCTRL", "FULL"]


def arm_skills(arm: str, task: dict, skills: dict) -> list[str]:
    if arm in ("BARE", "BASEPLUS"):
        return []
    if arm == "FULL":
        return [s["id"] for s in skills["real_skills"]]
    if arm == "LCTRL":
        return [s["id"] for s in skills["lctrl_skills"]]
    return list(task["app_match"] if arm == "APP_MATCH" else task["app_mismatch"])


def build_jobs(which: str) -> list[dict]:
    sub = json.loads(SUB.read_text())
    skills = json.loads(R.SKILLS_PATH.read_text())
    pool, arms, reps = (sub["pilot_pool"], ARMS_PILOT, 1) if which == "pilot" else (sub["scored_pool"], ARMS_MAIN, 2)
    jobs = []
    for rep in range(reps):
        for t in pool:
            for slug in SLUGS:
                for arm in arms:
                    ids = arm_skills(arm, t, skills)
                    seed = int(hashlib.sha256(f"{SEED}|{slug}|{t['scenario_id']}|{arm}|{rep}".encode()).hexdigest()[:8], 16)
                    ids = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
                    jobs.append({"job_id": f"sa15{which[0]}_{slug}_{arm}_r{rep}_{t['task_id']}", "phase": f"sa15_{which}",
                                 "slug": slug, "arm": arm, "mode": "ALWAYS_ON" if ids else "BARE", "sub_id": f"r{rep}",
                                 "task_id": t["task_id"], "origin_split": t["origin_split"], "skill_ids": ids,
                                 "base": "bare" if arm == "BARE" else "plus"})
    # interleave arms and models in time: a fixed seeded shuffle of the whole table
    order = np.random.default_rng(SEED).permutation(len(jobs))
    return [jobs[i] for i in order]


def episode(job: dict) -> dict:
    """Worker: set the arm's base prompt, record which apps the executed code called, run SA-11's loop."""
    import appworld
    R.BASE_SYSTEM_PROMPT = R.__dict__["_SA15_BARE"] if job["base"] == "bare" else BASE_PLUS_PROMPT
    called: dict[str, int] = {}
    orig = appworld.AppWorld.execute

    def spy(self, code, *a, **k):
        for app in re.findall(r"apis\.([a-z_]+)\.", code or ""):
            called[app] = called.get(app, 0) + 1
        return orig(self, code, *a, **k)

    appworld.AppWorld.execute = spy
    try:
        rec = R.run_one_episode(job)
    finally:
        appworld.AppWorld.execute = orig
    rec["base"] = job["base"]
    rec["apps_called"] = called
    return rec


R._SA15_BARE = R.BASE_SYSTEM_PROMPT


def load(path: Path) -> dict:
    return {json.loads(l)["job_id"]: json.loads(l) for l in path.read_text().splitlines() if l.strip()} if path.exists() else {}


def execute(which: str) -> None:
    R.check_key()
    jobs, path, cap = build_jobs(which), CACHE[which], CAP[which]
    cache = load(path)
    spent = sum(r.get("cost_usd", 0.0) for r in cache.values())
    pending = [j for j in jobs if j["job_id"] not in cache]
    print(f"[{path.name}] total={len(jobs)} cached={len(cache)} pending={len(pending)} spent=${spent:.4f} cap=${cap:.2f}", flush=True)
    if not pending:
        return
    ex = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
    errors, done, idx, flight, t0 = [], 0, 0, {}, time.perf_counter()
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
                spent += rec.get("cost_usd", 0.0)
                if rec.get("ok"):
                    rec["wall_sec"] = round(time.perf_counter() - ts, 2)
                    with path.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done += 1
                    if done <= 8 or done % 25 == 0:
                        print(f"  [{done}/{len(pending)}] {rec['slug']:9s} {rec['arm']:12s} {rec['task_id']} tgc={rec['tgc']} "
                              f"t={rec['turns']} cum=${spent:.3f} {done / (time.perf_counter() - t0) * 60:.1f}/min", flush=True)
                else:
                    errors.append(rec)
                    print(f"  ERR {rec['job_id']}: {rec['error'][:200]}", flush=True)
            if spent >= cap - 0.10 and idx < len(pending):
                idx = len(pending)
                print(f"CAP: no new jobs after ${spent:.4f}", flush=True)
    finally:
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
    print(f"[{path.name}] +{done} ok, {len(errors)} errors, spent=${spent:.4f}", flush=True)
    if errors:
        (HERE / f"errors_sa15_{which}.json").write_text(json.dumps(errors, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "jobs":
        which = sys.argv[2] if len(sys.argv) > 2 else "main"
        jobs = build_jobs(which)
        import collections
        print(which, len(jobs), dict(collections.Counter(j["arm"] for j in jobs)), "unique ids", len({j["job_id"] for j in jobs}))
        print("BASE+ adds", len(BASE_PLUS_ADDITION), "chars")
    elif cmd in ("pilot", "main"):
        execute(cmd)
    else:
        sys.exit(__doc__)
