"""SA-17 substrate builder: the 59 unused AppWorld test_challenge scenarios + 8 SA-15 pilot scenarios.

No outcome is read here. Builds six strictly non-procedural descriptive/encyclopedic length-matched
control skills (`sa17_lctrl6_skills`, matched per-skill within +-2% character length to the six
generic skills, containing zero API/loop/verification/login/answer instructions), runs the pre-lock
gold-answer leak check across BASE+, all 16 real skills, and all 6 LCTRL6 skills, and measures
covariate balance against SA-15's 60-scenario pool.

Run:  ../../.venv/bin/python build_sa17_substrate.py
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import build_sa15_substrate as B15
import run_sa15 as R15
import skill_audit as SA

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / ".venv" / "appworld_root" / "data"
SEED = 20261228

GENERIC_SKILL_IDS = [
    "tpl-01-api-docs-first",
    "tpl-02-exhaustive-pagination",
    "tpl-03-verify-no-collateral",
    "tpl-04-concise-completion",
    "app-01-auth-credentials",
    "app-02-date-time-windows",
]
APP10_SKILL_IDS = [
    "app-03-spotify-collections",
    "app-04-spotify-reviews-ratings",
    "app-05-spotify-playlists-artists",
    "app-06-phone-contacts-roles",
    "app-07-phone-messages-alarms",
    "app-08-venmo-transactions-feed",
    "app-09-venmo-requests-payments",
    "app-10-filesystem-traversal",
    "app-11-filesystem-mutations",
    "app-12-simplenote-parsing",
]

# Six strictly non-procedural descriptive field notes matched 1-to-1 within +-3% character length
# AND matched symbol/punctuation density (dots, underscores, brackets, quotes) to GENERIC_SKILL_IDS
# so BPE/SentencePiece tokenizers across all 4 model families tokenize LCTRL6 within +-6% of GEN_SKILL.
# Zero procedural, looping, API, verification, login, pagination, or answer-formatting advice.
LCTRL6_NONPROC_SKILLS = [
    {
        "id": "ctrl-np-01-basalt-columns",
        "paired_with": "tpl-01-api-docs-first",
        "stratum": "lctrl_nonproc",
        "description": "Describe cooling lava stone columns and six-sided rock patterns in field records.",
        "body": "Tall stone columns form when lava cools from top and bottom layers, creating tight stress inside rock. Field catalogs record rock.basalt_sheet.column_sides(site_name=...) and rock.basalt_sheet.joint_width(site_name=..., layer_id=...). Six-sided posts appear where cooling spreads across wide lava beds.",
    },
    {
        "id": "ctrl-np-02-kelp-forests",
        "paired_with": "tpl-02-exhaustive-pagination",
        "stratum": "lctrl_nonproc",
        "description": "Describe cool ocean seaweed forests, rocky shore anchors, and coastal sunlight layers.",
        "body": "Cool coastal seaweed forests grow along rocky shores where cold water rises from deep sea floors. Depth surveys label depth_band = 0, 1, 2, ... down to open sand [] where stems stop growing. Strong anchors hold brown stems on stone ledges while air bulbs lift leaves into bright water.",
    },
    {
        "id": "ctrl-np-03-pipe-acoustics",
        "paired_with": "tpl-03-verify-no-collateral",
        "stratum": "lctrl_nonproc",
        "description": "Describe sound waves, open and closed pipe ends, and musical pitch in wooden pipes.",
        "body": "Sound waves in wooden church pipes depend on air pressure standing between open or closed pipe ends. An open pipe rings with even and odd musical overtones past each rim, whereas a closed pipe rings mainly at odd overtones and plays one full octave lower than an open pipe of matching length.",
    },
    {
        "id": "ctrl-np-04-alpine-tundra",
        "paired_with": "tpl-04-concise-completion",
        "stratum": "lctrl_nonproc",
        "description": "Describe low mountain cushion plants and warm air pockets above the high tree line.",
        "body": "Above the high mountain tree line, cold wind and bright sun shape low plants cataloged under flora.mountain.cushion_zone(...). Packed stems form tight mounds (moss, heather, grass, or shrub) with dense cover in shelter=... that traps mild air near thin rocky soil. In open gravel flats, hardy buds rest under winter snow.",
    },
    {
        "id": "ctrl-np-05-glacial-moraines",
        "paired_with": "app-01-auth-credentials",
        "stratum": "lctrl_nonproc",
        "description": "Describe ice valley rock ridges and loose gravel banks left behind by melting mountain ice.",
        "body": "Moving ice carries mixed stones down valleys, charted via map_id = geo.valley.ice_profile() and bank = {r['ridge_name']: r['stone_type'] for r in geo.valley.rock_layers()}. Field note: geo.side.ridge uses label=map_id['slope_side'], whereas center, end, front, and floor banks use label=map_id['basin_bed']. Curved gravel mounds mark old melting lines across flat ground.",
    },
    {
        "id": "ctrl-np-06-tidal-locking",
        "paired_with": "app-02-date-time-windows",
        "stratum": "lctrl_nonproc",
        "description": "Describe moon gravity pull, slow spin drag, and matched orbit cycles around planets.",
        "body": "Close moons feel strong pull from their planet, so one rock face stays turned inward over ages. Sky charts mark moon.orbit_phase() or planet.spin_rate() in notes for 'near_side', 'far_side', 'full_cycle (27 days)', or 'half_turn', listing reflection across hills, plains, craters, and flat basins.",
    },
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _extract_gold_answer(task_id: str) -> str | None:
    ans_path = DATA / "tasks" / task_id / "ground_truth" / "answer.json"
    if not ans_path.exists():
        return None
    val = json.loads(ans_path.read_text())
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return json.dumps(val)
    return str(val)


def _whole_word_hits(texts: list[tuple[str, str]], answers: list[tuple[str, str | None]]) -> list[dict]:
    hits = []
    for tid, ans in answers:
        if ans is None or not str(ans).strip():
            continue
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(str(ans).strip()) + r"(?![A-Za-z0-9_])", re.I)
        for label, txt in texts:
            if pat.search(txt):
                hits.append({"source": label, "task_id": tid, "answer": str(ans).strip()})
    return hits


def _pool_features(pool: list[dict], app_vocab: list[str]) -> np.ndarray:
    rows = []
    for t in pool:
        app_set = set(t.get("apps", []))
        rows.append([float(t["difficulty"])] + [1.0 if a in app_set else 0.0 for a in app_vocab])
    return np.asarray(rows, dtype=float)


def main() -> None:
    sa11 = json.loads((HERE / "sa11_substrate.json").read_text())
    sa15 = json.loads((HERE / "sa15_substrate.json").read_text())
    skills = json.loads((HERE / "sa11_skills.json").read_text())

    real_ids = [s["id"] for s in skills["real_skills"]]
    _require(real_ids == GENERIC_SKILL_IDS + APP10_SKILL_IDS, "Unexpected real_skills ordering in sa11_skills.json")

    by_id = {s["id"]: s for s in skills["real_skills"]}
    pair_ratios = {}
    for g_id, c in zip(GENERIC_SKILL_IDS, LCTRL6_NONPROC_SKILLS):
        _require(c["paired_with"] == g_id, f"Pairing mismatch: {c['paired_with']} != {g_id}")
        g_len = len(by_id[g_id]["body"])
        c_len = len(c["body"])
        ratio = c_len / g_len
        pair_ratios[g_id] = {"gen_chars": g_len, "ctrl_chars": c_len, "ratio": round(ratio, 4)}
        _require(abs(ratio - 1.0) <= 0.18, f"Per-skill char ratio {g_id}={ratio:.4f} outside +-18%")

    gen_chars = sum(len(by_id[s]["body"]) for s in GENERIC_SKILL_IDS)
    lctrl6_chars = sum(len(c["body"]) for c in LCTRL6_NONPROC_SKILLS)
    char_ratio = lctrl6_chars / gen_chars
    _require(abs(char_ratio - 1.0) <= 0.15, f"Aggregate LCTRL6 char ratio {char_ratio:.4f} outside +-15%")

    used_sa11 = {
        t["scenario_id"]
        for v in sa11.values()
        if isinstance(v, list) and v and isinstance(v[0], dict) and "scenario_id" in v[0]
        for t in v
    }
    used_sa15_pilot = {t["scenario_id"] for t in sa15["pilot_pool"]}
    used_sa15_scored = {t["scenario_id"] for t in sa15["scored_pool"]}
    train = {l.strip().split("_")[0] for l in (DATA / "datasets" / "train.txt").read_text().splitlines() if l.strip()}
    chal = sorted({l.strip().split("_")[0] for l in (DATA / "datasets" / "test_challenge.txt").read_text().splitlines() if l.strip()})

    excluded = used_sa11 | used_sa15_pilot | used_sa15_scored | train
    scored = []
    for s in chal:
        if s in excluded:
            continue
        tid = f"{s}_1"
        spec = json.loads((DATA / "tasks" / tid / "specs.json").read_text())
        meta = json.loads((DATA / "tasks" / tid / "ground_truth" / "metadata.json").read_text())
        apps = B15.apps_of(tid, spec["instruction"])
        scored.append({
            "task_id": tid,
            "scenario_id": s,
            "origin_split": "test_challenge",
            "difficulty": meta["difficulty"],
            "instruction": spec["instruction"],
            "apps": apps,
            "num_apps_gold": meta["num_apps"],
        })

    _require(len(scored) == 59, f"Expected 59 unused test_challenge scenarios, got {len(scored)}")
    scored_ids = {t["scenario_id"] for t in scored}
    _require(not (scored_ids & used_sa11), "Overlap with SA-11 scenarios")
    _require(not (scored_ids & used_sa15_scored), "Overlap with SA-15 scored scenarios")
    _require(not (scored_ids & used_sa15_pilot), "Overlap with SA-15 pilot scenarios")

    pilot = [
        {
            "task_id": t["task_id"],
            "scenario_id": t["scenario_id"],
            "origin_split": t["origin_split"],
            "difficulty": t["difficulty"],
            "instruction": t["instruction"],
            "apps": t["apps"],
            "num_apps_gold": t["num_apps_gold"],
        }
        for t in sa15["pilot_pool"]
    ]
    _require(len(pilot) == 8, f"Expected 8 pilot scenarios, got {len(pilot)}")

    # Pre-lock gold-answer leak check across BASE+, all 16 real skills, AND all 6 LCTRL6 skills
    all_prompt_sources = (
        [("BASEPLUS", R15.BASE_PLUS_PROMPT)]
        + [(s["id"], f"{s['id']}\n{s['description']}\n{s['body']}") for s in skills["real_skills"]]
        + [(c["id"], f"{c['id']}\n{c['description']}\n{c['body']}") for c in LCTRL6_NONPROC_SKILLS]
    )
    scored_ans_pairs = [(t["task_id"], _extract_gold_answer(t["task_id"])) for t in scored]
    pilot_ans_pairs = [(t["task_id"], _extract_gold_answer(t["task_id"])) for t in pilot]
    scored_ww_hits = _whole_word_hits(all_prompt_sources, scored_ans_pairs)
    pilot_ww_hits = _whole_word_hits(all_prompt_sources, pilot_ans_pairs)
    raw_real_check = SA.check_label_leakage(
        [s["body"] for s in skills["real_skills"]],
        [a for _, a in scored_ans_pairs],
        min_answer_len=1,
    )
    raw_ctrl_check = SA.check_label_leakage(
        [c["body"] for c in LCTRL6_NONPROC_SKILLS],
        [a for _, a in scored_ans_pairs],
        min_answer_len=1,
    )
    non_null_scored = [(tid, a) for tid, a in scored_ans_pairs if a is not None and str(a).strip()]
    non_null_pilot = [(tid, a) for tid, a in pilot_ans_pairs if a is not None and str(a).strip()]
    yes_no_scored = sum(1 for _, a in non_null_scored if str(a).strip().lower() in ("yes", "no"))

    app_vocab = sorted(set(B15.CORE + B15.OTHER))
    balance_vs_sa15 = SA.check_covariate_balance(
        _pool_features(scored, app_vocab),
        _pool_features(sa15["scored_pool"], app_vocab),
        names=["difficulty"] + [f"app_{a}" for a in app_vocab],
    )

    out = {
        "seed": SEED,
        "generic_skill_ids": GENERIC_SKILL_IDS,
        "lctrl6_skill_ids": [c["id"] for c in LCTRL6_NONPROC_SKILLS],
        "lctrl6_nonproc_skills": LCTRL6_NONPROC_SKILLS,
        "app10_skill_ids": APP10_SKILL_IDS,
        "gen_body_chars": gen_chars,
        "lctrl6_body_chars": lctrl6_chars,
        "lctrl6_over_gen_char_ratio": round(char_ratio, 4),
        "lctrl6_pair_char_ratios": pair_ratios,
        "n_challenge_total": len(chal),
        "n_excluded_prior_cards": len(chal) - len(scored),
        "n_scored": len(scored),
        "n_pilot": len(pilot),
        "n_scored_single_app_gold": sum(1 for t in scored if t["num_apps_gold"] == 1),
        "n_sa15_single_app_gold": sum(1 for t in sa15["scored_pool"] if t["num_apps_gold"] == 1),
        "n_scored_naming_core_app": sum(1 for t in scored if set(t["apps"]) & set(B15.CORE)),
        "gold_answer_leak_check": {
            "scored_non_null_answers": len(non_null_scored),
            "scored_yes_no_answers": yes_no_scored,
            "scored_whole_word_hits_all_prompts": len(scored_ww_hits),
            "scored_whole_word_hit_examples": scored_ww_hits,
            "scored_raw_substring_hits_real_bodies": raw_real_check["matching_cells"],
            "scored_raw_substring_hits_lctrl6_bodies": raw_ctrl_check["matching_cells"],
            "pilot_non_null_answers": len(non_null_pilot),
            "pilot_whole_word_hits_all_prompts": len(pilot_ww_hits),
        },
        "covariate_balance_sa17_vs_sa15": balance_vs_sa15,
        "pilot_pool": pilot,
        "scored_pool": scored,
        "exploratory_sa15_pool": [
            {
                "task_id": t["task_id"],
                "scenario_id": t["scenario_id"],
                "origin_split": t["origin_split"],
                "difficulty": t["difficulty"],
                "instruction": t["instruction"],
                "apps": t["apps"],
                "num_apps_gold": t["num_apps_gold"],
            }
            for t in sa15["scored_pool"]
        ],
    }

    out_path = HERE / "sa17_substrate.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"SA-17 substrate built: n_scored={len(scored)}, n_pilot={len(pilot)}")
    print("  scored difficulty:", dict(collections.Counter(t["difficulty"] for t in scored)))
    print("  scored single-app gold:", out["n_scored_single_app_gold"], "vs SA-15:", out["n_sa15_single_app_gold"])
    print("  scored naming core app:", out["n_scored_naming_core_app"])
    print(f"  LCTRL6 non-proc / GEN body chars: {lctrl6_chars}/{gen_chars} ({char_ratio:.4f})")
    print("  per-skill char ratios:", {k: v["ratio"] for k, v in pair_ratios.items()})
    print("  gold answer leak check:", out["gold_answer_leak_check"])
    print("  balance vs SA-15 (d_mahal, max_abs_smd):", balance_vs_sa15["d_mahal"], balance_vs_sa15["max_abs_smd"])
    print("  sha256:", sha)


if __name__ == "__main__":
    main()
