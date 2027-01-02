"""SA-15 substrate: pilot and scored scenario pools from unused AppWorld test_challenge scenarios.

No outcome is read here. A scenario's apps come from a text rule on the task instruction alone. Only scenarios the rule ties to at
least one of the five core apps (those the SA-11 library has single-app skills for) are eligible,
so every scored scenario can carry the APP-MATCH and APP-MISMATCH arms.

Run:  ../../.venv/bin/python build_sa15_substrate.py
"""
import hashlib, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / ".venv" / "appworld_root" / "data"
SEED = 20261227
N_PILOT, N_SCORED, MAX_APP_SKILLS = 8, 60, 3
CORE = ["spotify", "venmo", "phone", "file_system", "simple_note"]
OTHER = ["amazon", "gmail", "splitwise", "todoist"]
# Instruction text only. The first draft also read the grader's requirement list, which tags an app
# for side effects the agent never touches (an Amazon order writes a receipt file, so 65 of 127
# scenarios read as "file_system"). Relationship words point at the phone app, where AppWorld keeps
# contacts and their roles.
KW = {"spotify": r"spotify|playlist|\bsongs?\b|\balbums?\b|\bartists?\b", "venmo": r"venmo",
      "phone": r"\bphone\b|text message|voice message|\bcontacts?\b|\balarm|\btext(ed|s)?\b",
      "file_system": r"file[ _]system|\bfiles?\b|folder|director|~/|\.(pdf|txt|csv|md)\b",
      "simple_note": r"simple ?note|simplenote",
      "amazon": r"amazon", "gmail": r"gmail|\be-?mails?\b", "splitwise": r"splitwise", "todoist": r"todoist"}
REL = r"\b(friends?|roommates?|mother|father|mom|dad|parents?|siblings?|brother|sister|coworkers?|manager|husband|wife|partner|boss|family)\b"


# The 8 pilot scenarios were run on 2026-12-27 and are never scored, whatever the label rule says.
PILOT_FROZEN = ['2e9b91e', 'bcb9696', 'f6be291', 'baeb104', 'e7f15ba', '36705ae', '16be9ce', '30e8586']
# Mismatch skills come only from apps the rule detects with no false negative that matters on the
# gold required_apps of train+dev (spotify 26/26, venmo 13/14, simple_note 5/5). phone and
# file_system are used without being named on challenge tasks (contacts, attachments).
MISMATCH_APPS = ["spotify", "venmo", "simple_note"]


def apps_of(task_id: str, instruction: str) -> list[str]:
    t = instruction.lower()
    a = {k for k, p in KW.items() if re.search(p, t)}
    if re.search(REL, t):
        a.add("phone")
    return sorted(a)


def main() -> None:
    sa11 = json.loads((HERE / "sa11_substrate.json").read_text())
    used = {t["scenario_id"] for v in sa11.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "scenario_id" in v[0] for t in v}
    train = {l.strip().split("_")[0] for l in (DATA / "datasets" / "train.txt").read_text().splitlines() if l.strip()}
    chal = sorted({l.strip().split("_")[0] for l in (DATA / "datasets" / "test_challenge.txt").read_text().splitlines() if l.strip()})
    skills = json.loads((HERE / "sa11_skills.json").read_text())
    single = {s["id"]: s["apps"][0] for s in skills["real_skills"] if len(s["apps"]) == 1 and s["apps"][0] != "all"}
    if not (len(single) == 10 and set(single.values()) == set(CORE)):
        raise ValueError("Unexpected single-app skill mapping")
    elig = []
    for s in chal:
        if s in used or s in train:
            continue
        tid = f"{s}_1"
        spec = json.loads((DATA / "tasks" / tid / "specs.json").read_text())
        meta = json.loads((DATA / "tasks" / tid / "ground_truth" / "metadata.json").read_text())
        apps = apps_of(tid, spec["instruction"])
        if set(apps) & set(CORE) or s in PILOT_FROZEN:
            elig.append({"task_id": tid, "scenario_id": s, "origin_split": "test_challenge", "difficulty": meta["difficulty"],
                         "instruction": spec["instruction"], "apps": apps})
    rng = np.random.default_rng(SEED)
    order = [elig[i] for i in rng.permutation(len(elig))]
    # difficulty-stratified round robin so pilot and scored pools both span levels
    by = {d: [t for t in order if t["difficulty"] == d] for d in (1, 2, 3)}
    seq = []
    while any(by.values()):
        for d in (1, 2, 3):
            if by[d]:
                seq.append(by[d].pop(0))
    pilot = [t for t in seq if t["scenario_id"] in PILOT_FROZEN]
    scored = [t for t in seq if t["scenario_id"] not in PILOT_FROZEN][:N_SCORED]
    if not (len(pilot) == N_PILOT and len(scored) == N_SCORED and not ({t["scenario_id"] for t in pilot} & {t["scenario_id"] for t in scored})):
        raise ValueError("Pilot/scored pool size or disjointness check failed")
    for t in pilot + scored:
        r = np.random.default_rng(int(hashlib.sha256(f"{SEED}|{t['scenario_id']}".encode()).hexdigest()[:8], 16))
        match = sorted(j for j, a in single.items() if a in t["apps"])
        mism = sorted(j for j, a in single.items() if a not in t["apps"] and a in MISMATCH_APPS)
        t["num_apps_gold"] = json.loads((DATA / "tasks" / t["task_id"] / "ground_truth" / "metadata.json").read_text())["num_apps"]
        t["label_count_matches"] = len(t["apps"]) == t["num_apps_gold"]
        k = min(MAX_APP_SKILLS, len(match), len(mism))
        if k == 0:
            t["app_match"], t["app_mismatch"] = [], []
            continue
        t["app_match"] = sorted(r.choice(match, k, replace=False).tolist())
        t["app_mismatch"] = sorted(r.choice(mism, k, replace=False).tolist())
        if set(t["app_match"]) & set(t["app_mismatch"]):
            raise ValueError(f"Overlap between app_match and app_mismatch on {t['scenario_id']}")
    out = {"seed": SEED, "eligible": len(elig), "unused_challenge": len([s for s in chal if s not in used and s not in train]),
           "core_apps": CORE, "single_app_skills": single, "pilot_pool": pilot, "scored_pool": scored}
    (HERE / "sa15_substrate.json").write_text(json.dumps(out, indent=1))
    import collections
    print("eligible", len(elig), "pilot", len(pilot), "scored", len(scored))
    for name, pool in (("pilot", pilot), ("scored", scored)):
        print(name, "difficulty", dict(collections.Counter(t["difficulty"] for t in pool)),
              "apps", dict(collections.Counter(a for t in pool for a in t["apps"])),
              "k", dict(collections.Counter(len(t["app_match"]) for t in pool)),
              "count-match", sum(t["label_count_matches"] for t in pool),
              "B3 and count-match", sum(t["label_count_matches"] and len(t["app_match"]) > 0 for t in pool))
    print("sha256", hashlib.sha256((HERE / "sa15_substrate.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
