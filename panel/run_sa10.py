"""SA-10 — 4-model cross-family skill attribution, composition curvature, and length control.

    uv run --with numpy python panel/run_sa10.py analyse
    OPENROUTER_API_KEY=... uv run --with numpy python panel/run_sa10.py smoke
    OPENROUTER_API_KEY=... uv run --with numpy python panel/run_sa10.py screen
    OPENROUTER_API_KEY=... uv run --with numpy python panel/run_sa10.py phase2 [slug]

Runs the SA-10 three-arm protocol across four independent model families via OpenRouter
(temperature 1.0, max_tokens 40, reasoning disabled, hard spend cap $12 across the panel):
  - haiku55 : anthropic/claude-haiku-5.5
  - gpt6luna: openai/gpt-6-luna
  - qwen4   : qwen/qwen4-35b-a3b
  - gemma4  : google/gemma-4-31b-it

INVARIANTS ENFORCED IN CODE:
  - Failed API calls are NEVER cached and NEVER become y=0; load_cache() refuses any
    record carrying an error/FAILED flag; incomplete chains/reps/masks are dropped whole.
  - Leak-free screening: Phase 1 screening rollouts live in separate files
    (data/rollouts_sa10_screen_<slug>.jsonl) that phase_analyse() NEVER opens.
  - Hard spend cap ($12): tracked live across threads from OpenRouter usage.cost (with token
    rate fallback); new requests halt immediately if cumulative spend reaches the cap.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "audit"))
from run_sa07 import varcomp  # noqa: E402


def split_of(log_id: str) -> str:
    """Deterministic SHA-256 partition: 30% task_pool, 70% induce."""
    h = int(hashlib.sha256(log_id.encode()).hexdigest()[:8], 16)
    return "task_pool" if h % 100 < 30 else "induce"


def parse(out: str, labels: list[str]) -> tuple[str | None, bool]:
    """Deterministic label parser: exact match or unique case-insensitive substring."""
    s = out.strip().strip('"').strip("'").strip()
    for lab in labels:
        if s == lab:
            return lab, True
    hits = [lab for lab in labels if lab.lower() in s.lower()]
    if len(hits) == 1:
        return hits[0], True
    return None, False


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

PANEL = [
    {"slug": "haiku55", "model": "anthropic/claude-haiku-5.5",
     "in_rate": 0.100 / 1e6, "out_rate": 0.500 / 1e6},
    {"slug": "gpt6luna", "model": "openai/gpt-6-luna",
     "in_rate": 0.100 / 1e6, "out_rate": 0.500 / 1e6},
    {"slug": "qwen4", "model": "qwen/qwen4-35b-a3b",
     "in_rate": 0.020 / 1e6, "out_rate": 0.150 / 1e6},
    {"slug": "gemma4", "model": "google/gemma-4-31b-it",
     "in_rate": 0.069 / 1e6, "out_rate": 0.115 / 1e6},
]
PANEL_BY_SLUG = {m["slug"]: m for m in PANEL}

TEMPERATURE = 1.0
MAX_OUTPUT_TOKENS = 40
WORKERS = 28
SEED = 20261224
HARD_CAP_USD = 12.00

# Pre-registered design constants (SA-10.md §3)
SCREEN_REPS = 4
G0_MIN_NON_CEILING = 40
M_EVAL = 80
MAX_SHARED_CEILING_SHARE = 0.15
TARGET_CEILING_CAP = 8

LADDER_SIZES = [0, 6, 13, 20, 26]
LADDER_CHAINS = 10
CTRL_REPS_26 = 10
CTRL_REPS_13 = 6
ARM2_MASKS = 48
ARM2_F = 0.5
ARM2_MAX_R_BUILD = 0.25
ARM2_MAX_R_GATE = 0.30

NULL_DRAWS = 1000
BOOT_DRAWS = 10000
PARSE_FAIL_BAR = 0.05

SUBSTRATE_PATH = DATA / "sa10_substrate.json"
CHAINS_PATH = DATA / "sa10_chains.json"
SMOKE_PATH = DATA / "result_sa10_smoke.json"
RESULT_PATH = DATA / "result_sa10.json"

_lock = threading.Lock()
_api_key_cache: str | None = None


def screen_cache_path(slug: str) -> Path:
    return DATA / f"rollouts_sa10_screen_{slug}.jsonl"


def main_cache_path(slug: str) -> Path:
    return DATA / f"rollouts_sa10_{slug}.jsonl"


# ----------------------------------------------------------------------------- L-CTRL library
# 26 coherent, plausibly formatted operational troubleshooting notes across unrelated domains
# (Kubernetes, PostgreSQL, iOS signing, CI Docker caching, office/facility SOPs).
# Token-matched within ±3% of the 26 real SA-08 skills (verified per model in smoke and P5).

LCTRL_SKILLS = [
    ("ctrl-k8s-01",
     "KNOWN EVENT PATTERN for 'NodeTaintRejection'. Logs showing this pattern were labeled "
     "'NodeTaintRejection':\n"
     "0/12 nodes available: 12 node(s) had untolerated taint {workload: gpu-pool}.\n"
     "preemption: 0/12 nodes available: 12 Preemption is not helpful for scheduling."),
    ("ctrl-k8s-02",
     "KNOWN EVENT PATTERN for 'IngressTLSHandshake'. Logs showing this pattern were labeled "
     "'IngressTLSHandshake':\n"
     "[/etc/ingress/tls/edge-prod.crt]\n"
     "x509: certificate expired or not yet valid: time > notAfter on secret/ingress-tls."),
    ("ctrl-k8s-03",
     "KNOWN EVENT PATTERN for 'PVCPendingTopology'. Logs showing this pattern were labeled "
     "'PVCPendingTopology':\n"
     "WaitForFirstConsumer: storageclass/gp3-reg has no nodes matching zone=us-east-1c."),
    ("ctrl-k8s-04",
     "KNOWN EVENT PATTERN for 'CoreDNSLoop'. Logs showing this pattern were labeled "
     "'CoreDNSLoop':\n"
     "plugin/loop: Loop (127.0.0.1:53 -> :53) detected for zone '.', /etc/resolv.conf."),
    ("ctrl-k8s-05",
     "KNOWN EVENT PATTERN for 'HPAMissingRequest'. Logs showing this pattern were labeled "
     "'HPAMissingRequest':\n"
     "failed to get cpu utilization: missing request for cpu in deploy/checkout-api."),
    ("ctrl-k8s-06",
     "KNOWN EVENT PATTERN for 'ConfigMapImmutable'. Logs showing this pattern were labeled "
     "'ConfigMapImmutable':\n"
     "ConfigMap/flags-v4 invalid: data: Forbidden: field immutable when immutable=true."),
    ("ctrl-k8s-07",
     "KNOWN EVENT PATTERN for 'ReadinessTimeout'. Logs showing this pattern were labeled "
     "'ReadinessTimeout':\n"
     "Readiness probe failed: Get http://10.42.3.18:8080/healthz: context deadline exceeded."),
    ("ctrl-pg-08",
     "OBSERVED PATTERN. Database tickets whose PostgreSQL log contains an error line like:\n"
     "    ERROR: [pg_16/locks.c:412] canceling statement due to lock_timeout on public.orders_2026\n"
     "were routed to 'DDL Migration Contention' in 14 of 17 past cases (82% of that group)."),
    ("ctrl-pg-09",
     "OBSERVED PATTERN. Database tickets whose PostgreSQL log contains an error line like:\n"
     "    WARN: [wal/slot.c:89] oldest xmin=982144 stale; slot='analytics_cdc' active=false\n"
     "were routed to 'Stale Replication Slot' in 11 of 12 past cases (92% of that group)."),
    ("ctrl-pg-10",
     "OBSERVED PATTERN. Database tickets whose PostgreSQL log contains an error line like:\n"
     "    FATAL: [proc/conn.c:210] remaining connection slots reserved for superuser (max=200)\n"
     "were routed to 'Connection Pool Full' in 19 of 21 past cases (90% of that group)."),
    ("ctrl-pg-11",
     "OBSERVED PATTERN. Tickets whose PostgreSQL log contains an error line like:\n"
     "    ERROR: [tx/ssi.c:774] could not serialize access: read/write dep (SQLSTATE=40001)\n"
     "were routed to 'Serializable Retry' in 9 of 13 past cases (69% of that group)."),
    ("ctrl-pg-12",
     "OBSERVED PATTERN. Tickets whose PostgreSQL log contains an error line like:\n"
     "    LOG: [bg/ckpt.c:305] checkpoints every 18s; tune max_wal_size (/var/lib/pg)\n"
     "were routed to 'WAL Checkpoint Throttle' in 8 of 10 past cases (80% of that group)."),
    ("ctrl-pg-13",
     "OBSERVED PATTERN. Tickets whose PostgreSQL log contains an error line like:\n"
     "    ERROR: [nbt/insert.c:612] index row 3120 > btree v4 max 2704 idx='notes_idx'\n"
     "were routed to 'BTree Index Row Cap' in 6 of 7 past cases (86% of that group)."),
    ("ctrl-ios-14",
     "OBSERVED PATTERN. Releases whose Xcode log contains an error line like:\n"
     "    error: profile '/Library/Profiles/AppStore.mobileprovision' lacks Apple Dist\n"
     "were routed to 'Profile-Cert Mismatch' in 15 of 16 past cases (94% of that group)."),
    ("ctrl-ios-15",
     "OBSERVED PATTERN. Releases whose App Store log contains an error line like:\n"
     "    ITMS-90034: invalid signature -- /Payload/App.app/Frameworks/Core.dylib\n"
     "were routed to 'Keychain Unlock Failure' in 10 of 14 past cases (71% of that group)."),
    ("ctrl-ios-16",
     "OBSERVED PATTERN. Releases whose Fastlane log contains an error line like:\n"
     "    [match/sign.rb:94] no profile for bundle='com.acme.app.widget' type='store'\n"
     "were routed to 'Extension Entitlement Gap' in 12 of 15 past cases (80% of that group)."),
    ("ctrl-ios-17",
     "OBSERVED PATTERN. Releases whose TestFlight email contains an error line like:\n"
     "    ITMS-90683: Info.plist missing NSLocationWhenInUseUsageDescription (build #418)\n"
     "were routed to 'Privacy Manifest Omission' in 9 of 9 past cases (100% of that group)."),
    ("ctrl-docker-18",
     "OBSERVED PATTERN. Alerts whose BuildKit log contains an error line like:\n"
     "    ERROR: [registry/pull.go:188] toomanyrequests: HTTP 429 pull rate limit\n"
     "were routed to 'Unauth Registry Pull' in 18 of 20 past cases (90% of that group)."),
    ("ctrl-docker-19",
     "OBSERVED PATTERN. Alerts whose BuildKit log contains an error line like:\n"
     "    ERROR: [cache/export.go:514] blob PUT /v2/cache/blobs -> HTTP 413 Too Large\n"
     "were routed to 'Remote Cache Layer Cap' in 7 of 11 past cases (64% of that group)."),
    ("ctrl-docker-20",
     "OBSERVED PATTERN. Alerts whose disk log contains an error line like:\n"
     "    overlay2: write /var/lib/docker/sha256/9f82b1c4: ENOSPC no space left\n"
     "were routed to 'Runner Disk Full' in 16 of 18 past cases (89% of that group)."),
    ("ctrl-ops-21",
     "OBSERVED PATTERN. Tickets whose badge log contains an error line like:\n"
     "    [door/fl4] card=4419 status=0x04 (ERR_SCHED_CLOSED) zone='hq-east'\n"
     "were routed to 'After-Hours Access' in 13 of 15 past cases (87% of that group)."),
    ("ctrl-ops-22",
     "OBSERVED PATTERN. Tickets whose room AV log contains an error line like:\n"
     "    [hdmi/sw-03] port=in3 EDID_LOST=1 standby_wake=0x02 room='conf-b'\n"
     "were routed to 'Display Cable Reset' in 8 of 12 past cases (67% of that group)."),
    ("ctrl-proc-23",
     "INCIDENT ORDERING RULE. A pager storm often emits several error patterns, because\n"
     "the first gateway failure causes later ones. The root cause is the alert that appears\n"
     "FIRST in the timeline. Later alerts are consequences, not causes. Example: a DNS\n"
     "TTL expiry followed by 'HTTP 502' -- the root cause is the DNS failure, not 502."),
    ("ctrl-proc-24",
     "ALERT SEVERITY RULE. Only count a disk alert as Sev-1 when free WAL partition space\n"
     "falls below 10% and archival stopped. A vacuum WARNING during nightly batch imports\n"
     "is not a Sev-1 outage and must not be paged as a disk failure."),
    ("ctrl-proc-25",
     "ESCALATION RULE. Some tickets do not say whether the VPN proxy or CDN node dropped\n"
     "the request, and some HAR captures are too truncated to diagnose. In those cases mark\n"
     "'Awaiting Trace'. It is a real status, not a fallback -- prefer it over guessing a\n"
     "plausible network hop from weak evidence."),
    ("ctrl-proc-26",
     "OWNERSHIP RULE. Decide first WHERE the outage lives, then pick the queue inside it.\n"
     "DNS, TLS, and ingress sit with platform infra. Migrations, locks, and replication sit\n"
     "with data eng. Signing certs and manifests are release ops. Badge readers and room\n"
     "hardware belong to workplace facilities. Many outages come from external teams."),
]


# ----------------------------------------------------------------------------- key & OpenRouter API

def get_api_key() -> str:
    global _api_key_cache
    if _api_key_cache is not None:
        return _api_key_cache
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        raise SystemExit(
            "OPENROUTER_API_KEY not set. Export your OpenRouter API key to run live API phases."
        )
    _api_key_cache = k
    return k


def openrouter_generate(model_spec: dict, system: str, user: str) -> tuple[str, dict]:
    key = get_api_key()
    payload = {
        "model": model_spec["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": "none", "exclude": True},
        "usage": {"include": True},
    }
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://github.com/ACNoonan/skill-attribution",
            "X-Title": "skill-attribution SA-10",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode())
    if "error" in data:
        raise RuntimeError(f"OpenRouter error: {json.dumps(data['error'])[:240]}")
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices in response: {json.dumps(data)[:240]}")
    msg = choices[0].get("message") or {}
    txt = msg.get("content") or ""
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens", 0) or 0)
    out_tok = int(usage.get("completion_tokens", 0) or 0)
    comp_det = usage.get("completion_tokens_details") or {}
    reas_tok = int(comp_det.get("reasoning_tokens", 0) or 0)
    api_cost = usage.get("cost")
    if api_cost is not None:
        cost_usd = float(api_cost)
    else:
        cost_usd = in_tok * model_spec["in_rate"] + out_tok * model_spec["out_rate"]
    return txt, {
        "in_tok": in_tok,
        "out_tok": out_tok,
        "reas_tok": reas_tok,
        "cost": round(cost_usd, 8),
        "finish": choices[0].get("finish_reason", ""),
    }


def record_cost(r: dict, model_spec: dict | None = None) -> float:
    if "cost" in r and r["cost"] is not None:
        return float(r["cost"])
    if model_spec is not None:
        return r.get("in_tok", 0) * model_spec["in_rate"] + r.get("out_tok", 0) * model_spec["out_rate"]
    return 0.0


def cost_of(recs: list[dict], model_spec: dict | None = None) -> dict:
    in_tok = sum(r.get("in_tok", 0) for r in recs)
    out_tok = sum(r.get("out_tok", 0) for r in recs)
    reas_tok = sum(r.get("reas_tok", 0) for r in recs)
    usd = sum(record_cost(r, model_spec) for r in recs)
    return {
        "in_tok": in_tok,
        "out_tok": out_tok,
        "reas_tok": reas_tok,
        "usd": round(usd, 4),
    }


def total_spend_on_disk() -> float:
    tot = 0.0
    for m in PANEL:
        for p in (screen_cache_path(m["slug"]), main_cache_path(m["slug"])):
            if p.exists():
                for line in p.read_text().splitlines():
                    if line.strip():
                        tot += record_cost(json.loads(line), m)
    return tot


# ----------------------------------------------------------------------------- prompt & cache

def build_prompt_from_skills(labels: list[str], skill_list: list[dict], mask: list[int], task: dict):
    system = (
        "You diagnose OSS-Fuzz fuzzing build failures. You are shown the failing build step "
        "of a build log. Identify the ROOT CAUSE of the failure.\n\n"
        "Answer with EXACTLY ONE of these labels, copied verbatim, and nothing else:\n"
        + "\n".join(f"- {l}" for l in labels)
    )
    parts = []
    if mask:
        notes = "\n\n".join(
            f"[{skill_list[j]['id']}]\n{skill_list[j]['text']}" for j in mask
        )
        parts.append("NOTES FROM PAST DIAGNOSES:\n\n" + notes)
    parts.append(f"PROJECT: {task['project']}\n\nFAILING BUILD STEP:\n{task['text']}")
    parts.append("Root cause (one label, verbatim):")
    return system, "\n\n---\n\n".join(parts)


def load_cache(cache_path: Path) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    out = {}
    for line in cache_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "error" in r or r.get("FAILED"):
                continue  # SAP-04: failed call is missing data, never a zero
            out[r["key"]] = r
    return out


def run_batch(
    model_spec: dict,
    cache_path: Path,
    labels: list[str],
    jobs: list[tuple[str, list[dict], list[int], dict]],
    label: str,
    cap_usd: float = HARD_CAP_USD,
) -> dict[str, dict]:
    """jobs: list of (key, skill_list, mask, task). Cached, resumable, SAP-04 compliant."""
    done = load_cache(cache_path)
    todo = [j for j in jobs if j[0] not in done]
    spent = [total_spend_on_disk()]
    print(
        f"  [{model_spec['slug']}] {label}: {len(jobs)} rollouts, "
        f"{len(jobs) - len(todo)} cached, {len(todo)} to run "
        f"(panel spend ${spent[0]:.3f} / cap ${cap_usd:.2f})",
        flush=True,
    )
    if not todo:
        return {k: done[k] for k, _, _, _ in jobs if k in done}

    stop_event = threading.Event()
    n_done, n_fail, first_err = [0], [0], [None]

    def worker(job):
        key, skill_list, mask, task = job
        if stop_event.is_set():
            return {"key": key, "error": "HARD_CAP_STOP", "FAILED": True}
        system, user = build_prompt_from_skills(labels, skill_list, mask, task)
        last = None
        for attempt in range(6):
            if stop_event.is_set():
                return {"key": key, "error": "HARD_CAP_STOP", "FAILED": True}
            try:
                txt, usage = openrouter_generate(model_spec, system, user)
                pred, ok = parse(txt, labels)
                return {
                    "key": key,
                    "raw": txt[:100],
                    "pred": pred,
                    "parsed": ok,
                    "y": int(pred == task["label"]),
                    **usage,
                }
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                last = f"HTTPError {e.code}: {body}"
                if e.code in (408, 429, 500, 502, 503, 504):
                    time.sleep(min(25.0, (1.6 ** attempt) + random.random()))
                else:
                    break
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
                time.sleep(min(20.0, (1.6 ** attempt) + random.random()))
        return {"key": key, "error": last, "FAILED": True}

    with cache_path.open("a") as fh, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for rec in ex.map(worker, todo):
            with _lock:
                if rec.get("FAILED"):
                    n_fail[0] += 1
                    if first_err[0] is None:
                        first_err[0] = rec["error"]
                        print(f"    !! [{model_spec['slug']}] first failure: {rec['error'][:180]}", flush=True)
                else:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    done[rec["key"]] = rec
                    spent[0] += record_cost(rec, model_spec)
                    if spent[0] >= cap_usd and not stop_event.is_set():
                        stop_event.set()
                        print(
                            f"    !! HARD SPEND CAP ${cap_usd:.2f} REACHED "
                            f"(panel spend ${spent[0]:.3f}); stopping remaining jobs",
                            flush=True,
                        )
                n_done[0] += 1
                if n_done[0] % 400 == 0 or n_done[0] == len(todo):
                    print(
                        f"    [{model_spec['slug']}] {n_done[0]}/{len(todo)}  "
                        f"({n_fail[0]} failed, panel spend ${spent[0]:.3f})",
                        flush=True,
                    )
    if n_fail[0]:
        print(
            f"  !! [{model_spec['slug']}] {n_fail[0]}/{len(todo)} rollouts FAILED and were NOT cached (SAP-04).",
            flush=True,
        )
    return {k: done[k] for k, _, _, _ in jobs if k in done}


# ----------------------------------------------------------------------------- corpus & skills

def load_fresh_pool():
    corpus = B8.load_corpus()
    labels = sorted({r["label"] for r in corpus})
    sa08 = json.loads((HERE / "sa08_substrate.json").read_text())
    sa08_ids = {t["id"] for t in sa08["tasks"]}
    induce_logs = [r for r in corpus if B8.split_of(r["id"]) == "induce"]
    pool = [r for r in corpus if B8.split_of(r["id"]) == "task_pool"]
    fresh_elig = [
        r for r in pool
        if (r["key"] or r["label"] == "Not enough information") and r["id"] not in sa08_ids
    ]
    fresh_elig.sort(key=lambda r: r["id"])
    return labels, induce_logs, fresh_elig, sa08_ids


def build_real_skills(induce_logs: list[dict]) -> list[dict]:
    rng = random.Random(B8.SEED)
    skills = []
    for lab, rc, pat in B8.CURATED:
        skills.append(B8.fmt(
            f"curated-{rc}", "curated",
            f"KNOWN FAILURE PATTERN for '{lab}'. Logs showing this pattern were "
            f"labeled '{lab}':\n{pat}",
            {"kind": "curated", "rc": rc, "label": lab,
             "provenance": "Nourry et al. 2025 Table 5, transcribed"},
        ))
    skills += B8.induce_skills(induce_logs, rng)
    for sid, body, src in B8.PROCEDURAL:
        skills.append(B8.fmt(sid, "procedural", body, {"kind": "procedural", "cite": src}))
    if len(skills) != 26:
        raise ValueError(f"Expected 26 skills, got {len(skills)}")
    return skills


def build_lctrl_skills() -> list[dict]:
    out = [
        B8.fmt(sid, "length-control", body, {"kind": "length-control"})
        for sid, body in LCTRL_SKILLS
    ]
    if len(out) != 26:
        raise ValueError(f"Expected 26 lctrl skills, got {len(out)}")
    return out


def build_low_coherence_masks(
    n_skills: int, n_masks: int, f: float, max_r: float, seed: int
) -> list[list[int]]:
    per = round(f * n_masks)
    if per * 2 != n_masks:
        raise ValueError(f"n_masks must be even for f={f}, got {n_masks}")
    max_dot = int(math.floor(max_r * n_masks + 1e-9))
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_skills):
        found = None
        for _ in range(50000):
            v = np.full(n_masks, -1, dtype=int)
            v[rng.choice(n_masks, size=per, replace=False)] = 1
            if not rows:
                found = v
                break
            if int(np.abs(np.asarray(rows) @ v).max()) <= max_dot:
                found = v
                break
        if found is None:
            raise RuntimeError(f"could not place row {j} with max_r <= {max_r}")
        rows.append(found)
    M = np.asarray(rows)
    R = (M @ M.T) / n_masks
    np.fill_diagonal(R, 0.0)
    if float(np.abs(R).max()) > max_r + 1e-9:
        raise ValueError(f"Max off-diagonal correlation {float(np.abs(R).max())} exceeded {max_r}")
    return [[j for j in range(n_skills) if M[j, m] == 1] for m in range(n_masks)]


def build_arm1_chains(seed: int) -> dict:
    rng = np.random.default_rng(seed + 10)
    chains = []
    for _ in range(LADDER_CHAINS):
        perm = [int(x) for x in rng.permutation(26)]
        chains.append({str(s): sorted(perm[:s]) for s in LADDER_SIZES})
    rng_c = np.random.default_rng(seed + 20)
    ctrl_13 = []
    for _ in range(CTRL_REPS_13 // 2):
        perm = [int(x) for x in rng_c.permutation(26)]
        ctrl_13.append(sorted(perm[:13]))
        ctrl_13.append(sorted(perm[13:]))
    return {
        "seed": seed,
        "sizes": LADDER_SIZES,
        "chains": chains,
        "ctrl_26_reps": CTRL_REPS_26,
        "ctrl_13_masks": ctrl_13,
    }


def stratified_take(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if n <= 0 or not rows:
        return []
    by_lab = defaultdict(list)
    for r in sorted(rows, key=lambda x: (x["label"], x["id"])):
        by_lab[r["label"]].append(r)
    for lab in by_lab:
        rng.shuffle(by_lab[lab])
    order = sorted(by_lab.keys(), key=lambda l: (-len(by_lab[l]), l))
    picked = []
    while len(picked) < n:
        progressed = False
        for lab in order:
            if by_lab[lab] and len(picked) < n:
                picked.append(by_lab[lab].pop())
                progressed = True
        if not progressed:
            break
    return picked


# ----------------------------------------------------------------------------- phases

def phase_smoke():
    """Phase 0: 12 calls per model (5 bare + 5 real26 + 2 ctrl26) across all 4 panel models.
    Verifies reasoning=0, parse fail < 5%, L-CTRL_26 token match <= 3%, and total panel cost <= $12."""
    labels, induce_logs, fresh_elig, _ = load_fresh_pool()
    real = build_real_skills(induce_logs)
    ctrl = build_lctrl_skills()
    sample_tasks = fresh_elig[:10]

    out = {"panel": {}, "total_smoke_usd": 0.0, "total_projected_usd": 0.0, "all_passed": True}
    for m in PANEL:
        slug = m["slug"]
        recs = []
        plan = (
            [("bare", [], [], t) for t in sample_tasks]
            + [("real26", real, list(range(26)), t) for t in sample_tasks]
            + [("ctrl26", ctrl, list(range(26)), t) for t in sample_tasks[:2]]
        )
        for arm_name, skills, mask, t in plan:
            system, user = build_prompt_from_skills(labels, skills, mask, t)
            txt, usage = openrouter_generate(m, system, user)
            pred, ok = parse(txt, labels)
            recs.append({
                "arm": arm_name, "task_id": t["id"], "label": t["label"],
                "raw": txt[:100], "pred": pred, "parsed": ok,
                "y": int(pred == t["label"]), **usage,
            })

        bare = [r for r in recs if r["arm"] == "bare"]
        full = [r for r in recs if r["arm"] == "real26"]
        c26 = [r for r in recs if r["arm"] == "ctrl26"]
        r26_pair = full[:2]

        avg_bare = float(np.mean([r["in_tok"] for r in bare]))
        avg_full = float(np.mean([r["in_tok"] for r in full]))
        avg_mid = 0.5 * (avg_bare + avg_full)
        avg_out = float(np.mean([r["out_tok"] for r in recs]))
        max_reas = max(r["reas_tok"] for r in recs)
        parse_fail = float(np.mean([not r["parsed"] for r in recs]))

        # Compare L-CTRL_26 vs REAL_26 on identical 2 tasks
        mean_r26_2 = float(np.mean([r["in_tok"] for r in r26_pair]))
        mean_c26_2 = float(np.mean([r["in_tok"] for r in c26]))
        mean_b_2 = float(np.mean([r["in_tok"] for r in bare[:2]]))
        prompt_diff = abs(mean_c26_2 - mean_r26_2) / mean_r26_2
        lib_diff = abs((mean_c26_2 - mean_b_2) - (mean_r26_2 - mean_b_2)) / max(mean_r26_2 - mean_b_2, 1.0)

        # Projected full run (9,734 rollouts for this model)
        proj_in = (
            604 * avg_bare
            + 4000 * avg_mid
            + 800 * avg_full
            + 480 * avg_mid
            + 3840 * (avg_bare + (16.0 / 26.0) * (avg_full - avg_bare))
        )
        proj_out = 9734 * avg_out
        # Scale by actual OpenRouter billing ratio if available
        actual_smoke = sum(r["cost"] for r in recs)
        rate_smoke = sum(r["in_tok"] * m["in_rate"] + r["out_tok"] * m["out_rate"] for r in recs)
        proj_usd = proj_in * m["in_rate"] + proj_out * m["out_rate"]
        if rate_smoke > 0 and actual_smoke > 0:
            proj_usd *= (actual_smoke / rate_smoke)

        ok_m = (
            max_reas == 0
            and parse_fail < PARSE_FAIL_BAR
            and prompt_diff <= 0.03
        )
        out["panel"][slug] = {
            "model": m["model"],
            "n_calls": len(recs),
            "smoke_usd": round(actual_smoke, 5),
            "avg_bare_in_tok": round(avg_bare, 1),
            "avg_full_in_tok": round(avg_full, 1),
            "avg_out_tok": round(avg_out, 2),
            "max_reas_tok": max_reas,
            "parse_fail_rate": round(parse_fail, 4),
            "bare_acc_5": float(np.mean([r["y"] for r in bare])),
            "real26_acc_5": float(np.mean([r["y"] for r in full])),
            "lctrl_prompt_diff": round(prompt_diff, 5),
            "lctrl_lib_diff": round(lib_diff, 5),
            "projected_usd": round(proj_usd, 3),
            "passed": bool(ok_m),
            "records": recs,
        }
        out["total_smoke_usd"] = round(out["total_smoke_usd"] + actual_smoke, 5)
        out["total_projected_usd"] = round(out["total_projected_usd"] + proj_usd, 3)
        if not ok_m:
            out["all_passed"] = False

        print(
            f"  [{slug:8s}] {m['model']:32s}  in={avg_bare:.0f}/{avg_full:.0f}  out={avg_out:.1f}  "
            f"reas={max_reas}  pfail={parse_fail:.2f}  lctrl_diff={prompt_diff:.2%}/{lib_diff:.2%}  "
            f"proj=${proj_usd:.2f}  -> {'PASS' if ok_m else 'FAIL'}",
            flush=True,
        )

    if out["total_projected_usd"] > HARD_CAP_USD:
        out["all_passed"] = False
    SMOKE_PATH.write_text(json.dumps(out, indent=1))
    print(
        f"\nPhase 0 smoke total: ${out['total_smoke_usd']:.4f}  |  "
        f"projected 4-model panel: ${out['total_projected_usd']:.2f} (cap ${HARD_CAP_USD:.2f})  |  "
        f"{'ALL PASS' if out['all_passed'] else 'FAIL'}"
    )
    if not out["all_passed"]:
        raise SystemExit("Phase 0 smoke failed for one or more models or exceeded $12 projection")
    return out


def phase_screen():
    """Phase 1: 151 fresh logs x 4 bare s=0 reps across all 4 panel models.
    Applies shared-first selection with <=15% per-model bare ceiling guard, locks sa10_substrate.json
    and sa10_chains.json, and discards all screening rollouts before Phase 2."""
    smoke = json.loads(SMOKE_PATH.read_text())
    if not smoke.get("all_passed"):
        raise SystemExit("Phase 0 smoke did not pass")

    labels, induce_logs, fresh_elig, sa08_ids = load_fresh_pool()
    if len(fresh_elig) != 151:
        raise ValueError(f"expected 151 fresh eligible logs, found {len(fresh_elig)}")

    hits_by_model: dict[str, dict[str, int]] = {}
    screen_stats = {}
    for m in PANEL:
        slug = m["slug"]
        jobs = [
            (f"screen|{r['id']}|{rep}", [], [], r)
            for r in fresh_elig
            for rep in range(SCREEN_REPS)
        ]
        recs = run_batch(m, screen_cache_path(slug), labels, jobs, "Phase 1 bare screen")
        hm = {}
        missing = 0
        for r in fresh_elig:
            ys = [recs[f"screen|{r['id']}|{rep}"]["y"] for rep in range(SCREEN_REPS)
                  if f"screen|{r['id']}|{rep}" in recs]
            if len(ys) < SCREEN_REPS:
                missing += 1
                continue
            hm[r["id"]] = sum(ys)
        if missing:
            raise SystemExit(f"Phase 1 screen incomplete for {slug}: {missing} logs missing")
        hits_by_model[slug] = hm
        hist = Counter(hm.values())
        n_non_ceil = sum(1 for v in hm.values() if v < SCREEN_REPS)
        pf = float(np.mean([not r["parsed"] for r in recs.values()]))
        screen_stats[slug] = {
            "histogram_151": dict(sorted(hist.items())),
            "n_non_ceiling_151": n_non_ceil,
            "mean_bare_acc_151": round(float(np.mean(list(hm.values())) / SCREEN_REPS), 4),
            "parse_fail_rate": round(pf, 4),
            "cost": cost_of(list(recs.values()), m),
        }
        print(
            f"  [{slug:8s}] hist={dict(sorted(hist.items()))}  mean={screen_stats[slug]['mean_bare_acc_151']:.3f}  "
            f"non_ceil={n_non_ceil}/151  pfail={pf:.4f}  cost=${screen_stats[slug]['cost']['usd']:.3f}"
        )
        if n_non_ceil < G0_MIN_NON_CEILING:
            raise SystemExit(f"G0 SUBSTRATE-AT-CEILING on {slug}: only {n_non_ceil}/151 < 4/4")

    # Shared-first task selection (M = 80, seed 20261224)
    slugs = [m["slug"] for m in PANEL]
    enriched = []
    for r in fresh_elig:
        tid = r["id"]
        hmap = {s: hits_by_model[s][tid] for s in slugs}
        n_ceil = sum(v == 4 for v in hmap.values())
        n_int = sum(1 <= v <= 3 for v in hmap.values())
        enriched.append({**r, "screen_hits": hmap, "n_ceil_models": n_ceil, "n_int_models": n_int})

    print("\n  Shared non-ceiling breakdown across 151 logs:")
    print(f"    n_ceil_models histogram: {dict(sorted(Counter(r['n_ceil_models'] for r in enriched).items()))}")

    rng = random.Random(SEED)
    # 1) Up to TARGET_CEILING_CAP (8) all-4-ceiling tasks, sized so we never blow past the
    #    <=15% shared ceiling guard when n_ceil_models==0 has < 72 logs (keep at least 2 so
    #    harm-at-ceiling remains observable on every model).
    zero_ceil_all = [r for r in enriched if r["n_ceil_models"] == 0]
    n_all4_target = min(TARGET_CEILING_CAP, max(2, M_EVAL - max(M_EVAL - TARGET_CEILING_CAP, M_EVAL - len(zero_ceil_all))))
    if len(zero_ceil_all) < M_EVAL - TARGET_CEILING_CAP:
        n_all4_target = 2
    ceil_all = [r for r in enriched if r["n_ceil_models"] == len(slugs)]
    chosen = stratified_take(ceil_all, min(n_all4_target, len(ceil_all)), rng)
    chosen_ids = {r["id"] for r in chosen}

    # 2) Prioritize n_ceil_models == 0 (non-ceiling on ALL 4 models):
    #    a) interior on >=2 models, b) interior on 1 model, c) 0/4 on all 4 models
    zero_ceil = [r for r in zero_ceil_all if r["id"] not in chosen_ids]
    tiers = [
        [r for r in zero_ceil if r["n_int_models"] >= 2],
        [r for r in zero_ceil if r["n_int_models"] == 1],
        [r for r in zero_ceil if r["n_int_models"] == 0],
    ]
    for tier in tiers:
        if len(chosen) >= M_EVAL:
            break
        take = stratified_take(tier, M_EVAL - len(chosen), rng)
        chosen += take
        chosen_ids |= {r["id"] for r in take}

    # 3) If still < M_EVAL, greedily add from n_ceil_models == 1, 2, ... balancing ceiling load
    #    across models (always picking tasks that minimize the current max ceiling count).
    for nc in range(1, len(slugs) + 1):
        if len(chosen) >= M_EVAL:
            break
        pool_nc = [r for r in enriched if r["n_ceil_models"] == nc and r["id"] not in chosen_ids]
        rng.shuffle(pool_nc)
        # Sort dynamically to keep per-model ceiling counts balanced
        while pool_nc and len(chosen) < M_EVAL:
            cur_ceil = {s: sum(t["screen_hits"][s] == 4 for t in chosen) for s in slugs}
            pool_nc.sort(
                key=lambda r: (
                    max(cur_ceil[s] + (1 if r["screen_hits"][s] == 4 else 0) for s in slugs),
                    -r["n_int_models"],
                    r["id"],
                )
            )
            pick = pool_nc.pop(0)
            chosen.append(pick)
            chosen_ids.add(pick["id"])

    if len(chosen) != M_EVAL:
        raise ValueError(f"Expected {M_EVAL} chosen tasks, got {len(chosen)}")
    chosen.sort(key=lambda r: r["id"])

    # Verify <=15% bare ceiling guard on EVERY model
    ceil_shares = {}
    print("\n  Selected shared M=80 task set per-model screening profile:")
    for s in slugs:
        h80 = Counter(t["screen_hits"][s] for t in chosen)
        cshare = h80[4] / M_EVAL
        ceil_shares[s] = cshare
        screen_stats[s]["selected_histogram_80"] = dict(sorted(h80.items()))
        screen_stats[s]["ceiling_share_80"] = round(cshare, 4)
        print(f"    [{s:8s}] hist80={dict(sorted(h80.items()))}  ceiling_share={cshare:.1%} (guard <= {MAX_SHARED_CEILING_SHARE:.0%})")

    if max(ceil_shares.values()) > MAX_SHARED_CEILING_SHARE:
        raise SystemExit(
            f"SHARED CEILING GUARD TRIGGERED: max ceiling share {max(ceil_shares.values()):.1%} "
            f"> {MAX_SHARED_CEILING_SHARE:.0%} ({ceil_shares}). Stop and switch to per-model 80-task sets."
        )

    # Planted-oracle targets: prefer 3 shared tasks in T_eval scoring <=1/4 on ALL 4 models
    # with unique project in T_eval. Otherwise select per-model <=1/4 unique-project targets.
    proj_counts = Counter(t["project"] for t in chosen)
    shared_orc_cands = [
        t for t in chosen
        if proj_counts[t["project"]] == 1 and all(t["screen_hits"][s] <= 1 for s in slugs)
    ]
    rng_o = random.Random(SEED + 3)
    if len(shared_orc_cands) >= 3:
        shared_oracles = stratified_take(shared_orc_cands, 3, rng_o)
        oracle_tasks_by_model = {s: shared_oracles for s in slugs}
        oracles_shared = True
    else:
        oracles_shared = False
        oracle_tasks_by_model = {}
        for idx_m, s in enumerate(slugs):
            cands = [t for t in chosen if proj_counts[t["project"]] == 1 and t["screen_hits"][s] <= 1]
            if len(cands) < 3:
                cands = [t for t in chosen if t["screen_hits"][s] <= 1]
            oracle_tasks_by_model[s] = stratified_take(cands, 3, random.Random(SEED + 3 + idx_m))

    real_skills = build_real_skills(induce_logs)
    lctrl_skills = build_lctrl_skills()

    arm2_skills_by_model = {}
    for s in slugs:
        sk = list(real_skills)
        for sid, body in B8.NULL_SKILLS:
            sk.append(B8.fmt(sid, "control", body, {"kind": "planted-null"}))
        for k, t in enumerate(oracle_tasks_by_model[s]):
            sk.append(B8.fmt(
                f"oracle-{k}", "control",
                f"PROJECT-SPECIFIC NOTE. For the project '{t['project']}', this fuzzing build "
                f"failure has been diagnosed before and the root cause is "
                f"'{t['label']}'. Answer '{t['label']}' for this project.",
                {"kind": "planted-oracle", "task_id": t["id"], "project": t["project"],
                 "label": t["label"], "screen_hits": t["screen_hits"][s]},
            ))
        if len(sk) != 32:
            raise ValueError(f"Expected 32 arm2 skills for {s}, got {len(sk)}")
        arm2_skills_by_model[s] = sk

    arm2_masks = build_low_coherence_masks(32, ARM2_MASKS, ARM2_F, ARM2_MAX_R_BUILD, SEED + 4)
    chains = build_arm1_chains(SEED)

    # Programmatic split verification (P3)
    eval_ids = {t["id"] for t in chosen}
    induce_ids = {r["id"] for r in induce_logs}
    overlap_induce = eval_ids & induce_ids
    overlap_sa08 = eval_ids & sa08_ids
    overlap_members = set()
    for sk in real_skills:
        overlap_members |= (set(sk["source"].get("member_ids") or []) & eval_ids)
    if overlap_induce or overlap_sa08 or overlap_members:
        raise ValueError("Split leakage detected across induce/SA-08/eval sets")

    sub = {
        "seed": SEED,
        "panel": PANEL,
        "labels": labels,
        "shared_task_set": True,
        "oracles_shared": oracles_shared,
        "screen_summary": {
            "n_candidates": len(fresh_elig),
            "by_model": screen_stats,
            "total_screen_usd": round(sum(v["cost"]["usd"] for v in screen_stats.values()), 4),
            "note": "ALL Phase 1 screening rollouts are discarded before Phase 2 scoring.",
        },
        "split_verification": {
            "n_induce": len(induce_ids),
            "n_sa08": len(sa08_ids),
            "n_eval": len(eval_ids),
            "overlap_induce": len(overlap_induce),
            "overlap_sa08": len(overlap_sa08),
            "overlap_induced_members": len(overlap_members),
            "passed": True,
        },
        "tasks": [
            {"id": t["id"], "project": t["project"], "label": t["label"],
             "text": t["text"], "screen_hits": t["screen_hits"]}
            for t in chosen
        ],
        "real_skills": real_skills,
        "lctrl_skills": lctrl_skills,
        "arm2_skills_by_model": arm2_skills_by_model,
        "arm2_masks": arm2_masks,
        "arm2_mask_f": ARM2_F,
        "oracle_task_ids_by_model": {s: [t["id"] for t in oracle_tasks_by_model[s]] for s in slugs},
    }
    SUBSTRATE_PATH.write_text(json.dumps(sub, indent=1))
    CHAINS_PATH.write_text(json.dumps(chains, indent=1))

    print(f"\nLocked {SUBSTRATE_PATH.name} (shared M={len(chosen)} tasks, oracles_shared={oracles_shared})")
    print(f"Split check (P3): 0 overlap with induce ({len(induce_ids)}) and SA-08 ({len(sa08_ids)}) -> PASS")
    print(f"Total Phase 1 screen spend: ${sub['screen_summary']['total_screen_usd']:.4f}")
    return sub


def phase_run_phase2(only_slug: str | None = None):
    sub = json.loads(SUBSTRATE_PATH.read_text())
    chains = json.loads(CHAINS_PATH.read_text())
    labels = sub["labels"]
    tasks = sub["tasks"]
    real_skills = sub["real_skills"]
    lctrl_skills = sub["lctrl_skills"]
    arm2_masks = sub["arm2_masks"]

    models = [PANEL_BY_SLUG[only_slug]] if only_slug else PANEL
    for m in models:
        slug = m["slug"]
        cache_p = main_cache_path(slug)
        arm2_skills = sub["arm2_skills_by_model"][slug]

        arm1_jobs = [
            (f"arm1|{c}|{s}|{t['id']}", real_skills, chains["chains"][c][str(s)], t)
            for c in range(len(chains["chains"]))
            for s in chains["sizes"]
            for t in tasks
        ]
        run_batch(m, cache_p, labels, arm1_jobs, "Arm 1 nested ladder")

        arm1b_jobs = [
            (f"arm1b|26|{r}|{t['id']}", lctrl_skills, list(range(26)), t)
            for r in range(chains["ctrl_26_reps"])
            for t in tasks
        ] + [
            (f"arm1b|13|{r}|{t['id']}", lctrl_skills, chains["ctrl_13_masks"][r], t)
            for r in range(len(chains["ctrl_13_masks"]))
            for t in tasks
        ]
        run_batch(m, cache_p, labels, arm1b_jobs, "Arm 1b length control")

        arm2_jobs = [
            (f"arm2|{mi}|{t['id']}", arm2_skills, arm2_masks[mi], t)
            for mi in range(len(arm2_masks))
            for t in tasks
        ]
        run_batch(m, cache_p, labels, arm2_jobs, "Arm 2 attribution matrix")

        cm = cost_of(list(load_cache(cache_p).values()), m)
        print(f"  [{slug}] Phase 2 complete: ${cm['usd']:.3f}  (total panel spend ${total_spend_on_disk():.3f})", flush=True)


# ----------------------------------------------------------------------------- analysis helpers

def logit(p: float, eps: float = 1e-3) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def task_cluster_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = BOOT_DRAWS) -> dict:
    vals = np.asarray(vals, dtype=float)
    m = len(vals)
    mean = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(m))
    idx = rng.integers(0, m, size=(n_boot, m))
    boots = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": mean,
        "se": se,
        "ci_boot": [float(lo), float(hi)],
        "ci_normal": [float(mean - 1.96 * se), float(mean + 1.96 * se)],
        "p_positive": float((boots > 0).mean()),
    }


def contribution_matrix(n_skills: int, masks: list[list[int]], Y: np.ndarray):
    K, M = Y.shape
    present = np.zeros((n_skills, K), dtype=bool)
    for m, mask in enumerate(masks):
        for j in mask:
            present[j, m] = True
    C = np.zeros((n_skills, M))
    P = np.zeros((n_skills, M))
    for j in range(n_skills):
        w, wo = present[j], ~present[j]
        C[j] = Y[w].mean(axis=0) - Y[wo].mean(axis=0)
        P[j] = (Y[w].sum(axis=0) + Y[wo].sum(axis=0)) / K
    n_w = present.sum(axis=1)
    return C, P, present, n_w


def ms_res_of(Cs: np.ndarray) -> float:
    J, I = Cs.shape
    row = Cs.mean(axis=1, keepdims=True)
    col = Cs.mean(axis=0, keepdims=True)
    g = Cs.mean()
    return float(((Cs - row - col + g) ** 2).sum() / ((J - 1) * (I - 1)))


def icc_from(C_sub: np.ndarray, se_known: float) -> dict | None:
    if C_sub.shape[0] < 2 or C_sub.shape[1] < 2:
        return None
    sa2, sg2, sb2 = varcomp(C_sub[None, :, :], np.array([se_known]))
    sa2, sg2, sb2 = float(sa2[0]), float(sg2[0]), float(sb2[0])
    tot = sa2 + sg2
    return {
        "sigma_alpha2": sa2,
        "sigma_gamma2": sg2,
        "sigma_beta2": sb2,
        "icc": (sa2 / tot) if tot > 0 else None,
        "signal": tot,
    }


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return pearson(ra, rb)


def analyse_one_model(m_spec: dict, sub: dict, chains_doc: dict, seed_offset: int):
    slug = m_spec["slug"]
    cache_p = main_cache_path(slug)
    cache = load_cache(cache_p)  # NEVER opens screen cache

    tasks = sub["tasks"]
    M = len(tasks)
    sizes = chains_doc["sizes"]
    chains = chains_doc["chains"]
    arm2_skills = sub["arm2_skills_by_model"][slug]
    arm2_masks = sub["arm2_masks"]
    L = len(arm2_skills)

    screen_in_main = sum(1 for k in cache if k.startswith("screen|"))
    if screen_in_main != 0:
        raise ValueError(f"screening leakage in {cache_p.name}!")

    raw_errors = 0
    if cache_p.exists():
        for line in cache_p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" in r or r.get("FAILED"):
                    raw_errors += 1

    kept_chains = [
        c for c in range(len(chains))
        if all(f"arm1|{c}|{s}|{t['id']}" in cache for s in sizes for t in tasks)
    ]
    kept_c26 = [
        r for r in range(chains_doc["ctrl_26_reps"])
        if all(f"arm1b|26|{r}|{t['id']}" in cache for t in tasks)
    ]
    kept_c13 = [
        r for r in range(len(chains_doc["ctrl_13_masks"]))
        if all(f"arm1b|13|{r}|{t['id']}" in cache for t in tasks)
    ]
    kept_masks = [
        mi for mi in range(len(arm2_masks))
        if all(f"arm2|{mi}|{t['id']}" in cache for t in tasks)
    ]

    cov_arm1 = len(kept_chains) / len(chains)
    cov_arm1b = (len(kept_c26) + len(kept_c13)) / (
        chains_doc["ctrl_26_reps"] + len(chains_doc["ctrl_13_masks"])
    )
    cov_arm2 = len(kept_masks) / len(arm2_masks)
    parse_fail_main = float(np.mean([not r["parsed"] for r in cache.values()])) if cache else 1.0
    p0_passed = bool(
        raw_errors == 0
        and cov_arm1 >= 0.99
        and cov_arm1b >= 0.99
        and cov_arm2 >= 0.99
        and parse_fail_main < PARSE_FAIL_BAR
    )

    # P3: split disjointness
    sa08 = json.loads((DATA / "sa08_substrate.json").read_text())
    sa08_ids = {t["id"] for t in sa08["tasks"]}
    eval_ids = {t["id"] for t in tasks}
    overlap_sa08 = len(eval_ids & sa08_ids)
    overlap_induce_hash = sum(1 for tid in eval_ids if split_of(tid) != "task_pool")
    overlap_members = sum(
        1 for sk in sub["real_skills"]
        for mid in (sk["source"].get("member_ids") or [])
        if mid in eval_ids
    )
    p3_passed = bool(overlap_sa08 == 0 and overlap_induce_hash == 0 and overlap_members == 0)

    # P6: ladder nesting
    nesting_bad = []
    for c, ch in enumerate(chains):
        for a, b in zip(sizes, sizes[1:]):
            if not (set(ch[str(a)]) < set(ch[str(b)])):
                nesting_bad.append((c, a, b))
    p6_passed = bool(not nesting_bad)

    # P5: token match from actual API prompt_tokens
    bare_in = [cache[f"arm1|{c}|0|{t['id']}"]["in_tok"] for c in kept_chains for t in tasks]
    r26_in = [cache[f"arm1|{c}|26|{t['id']}"]["in_tok"] for c in kept_chains for t in tasks]
    c26_in = [cache[f"arm1b|26|{r}|{t['id']}"]["in_tok"] for r in kept_c26 for t in tasks]
    r13_in = [cache[f"arm1|{c}|13|{t['id']}"]["in_tok"] for c in kept_chains for t in tasks]
    c13_in = [cache[f"arm1b|13|{r}|{t['id']}"]["in_tok"] for r in kept_c13 for t in tasks]
    mean_bare = float(np.mean(bare_in))
    mean_r26, mean_c26 = float(np.mean(r26_in)), float(np.mean(c26_in))
    mean_r13, mean_c13 = float(np.mean(r13_in)), float(np.mean(c13_in))
    p5_prompt_diff_26 = abs(mean_c26 - mean_r26) / mean_r26
    p5_lib_diff_26 = abs((mean_c26 - mean_bare) - (mean_r26 - mean_bare)) / (mean_r26 - mean_bare)
    p5_lib_diff_13 = abs((mean_c13 - mean_bare) - (mean_r13 - mean_bare)) / (mean_r13 - mean_bare)
    p5_passed = bool(p5_prompt_diff_26 <= 0.03 and p5_lib_diff_13 <= 0.05)

    # Arm 1 & 1b matrices
    A1 = np.zeros((len(sizes), len(kept_chains), M))
    for si, s in enumerate(sizes):
        for ci, c in enumerate(kept_chains):
            for i, t in enumerate(tasks):
                A1[si, ci, i] = cache[f"arm1|{c}|{s}|{t['id']}"]["y"]
    A1_task = A1.mean(axis=1)  # (5, 80)

    C26 = np.zeros((len(kept_c26), M))
    for ri, r in enumerate(kept_c26):
        for i, t in enumerate(tasks):
            C26[ri, i] = cache[f"arm1b|26|{r}|{t['id']}"]["y"]
    C26_task = C26.mean(axis=0)

    C13 = np.zeros((len(kept_c13), M))
    for ri, r in enumerate(kept_c13):
        for i, t in enumerate(tasks):
            C13[ri, i] = cache[f"arm1b|13|{r}|{t['id']}"]["y"]
    C13_task = C13.mean(axis=0)

    rng = np.random.default_rng(SEED + 100 + seed_offset)

    delta_raw = task_cluster_ci(A1_task[-1] - A1_task[0], rng)
    delta_adj = task_cluster_ci(A1_task[-1] - C26_task, rng)
    delta_len_26 = task_cluster_ci(C26_task - A1_task[0], rng)
    delta_len_13 = task_cluster_ci(C13_task - A1_task[0], rng)
    delta_adj_13 = task_cluster_ci(A1_task[2] - C13_task, rng)

    per_size = {}
    for si, s in enumerate(sizes):
        ci_s = task_cluster_ci(A1_task[si], rng)
        per_size[f"s={s}"] = {
            "accuracy": ci_s["mean"],
            "task_se": ci_s["se"],
            "ci_boot": ci_s["ci_boot"],
            "sd_across_chains": float(A1[si].mean(axis=1).std(ddof=1)),
            "n_rollouts": int(len(kept_chains) * M),
        }
    per_size["L-CTRL_13"] = {
        "accuracy": float(C13_task.mean()),
        "task_se": float(C13_task.std(ddof=1) / math.sqrt(M)),
        "sd_across_reps": float(C13.mean(axis=1).std(ddof=1)),
        "n_rollouts": int(len(kept_c13) * M),
    }
    per_size["L-CTRL_26"] = {
        "accuracy": float(C26_task.mean()),
        "task_se": float(C26_task.std(ddof=1) / math.sqrt(M)),
        "sd_across_reps": float(C26.mean(axis=1).std(ddof=1)),
        "n_rollouts": int(len(kept_c26) * M),
    }

    # Curvature on proportion & logit scales
    x = np.array(sizes, dtype=float) / 26.0
    X_quad = np.column_stack([np.ones_like(x), x, x * (x - 1.0)])
    pinv_quad = np.linalg.pinv(X_quad)

    means_obs = A1_task.mean(axis=1)
    boot_idx = rng.integers(0, M, size=(BOOT_DRAWS, M))
    boot_means = A1_task[:, boot_idx].mean(axis=2)  # (5, BOOT_DRAWS)

    c_prop_pt = float((pinv_quad @ means_obs)[2])
    c_prop_boots = pinv_quad[2] @ boot_means
    c_prop_lo, c_prop_hi = np.percentile(c_prop_boots, [2.5, 97.5])

    y_l_obs = np.array([logit(v) for v in means_obs])
    c_logit_pt = float((pinv_quad @ y_l_obs)[2])
    bm_clip = np.clip(boot_means, 1e-3, 1.0 - 1e-3)
    c_logit_boots = pinv_quad[2] @ np.log(bm_clip / (1.0 - bm_clip))
    c_logit_lo, c_logit_hi = np.percentile(c_logit_boots, [2.5, 97.5])

    curvature_proportion = {
        "c": c_prop_pt,
        "ci_task_boot": [float(c_prop_lo), float(c_prop_hi)],
        "p_convex_gt0": float((c_prop_boots > 0).mean()),
        "p_concave_lt0": float((c_prop_boots < 0).mean()),
    }
    curvature_logit = {
        "c": c_logit_pt,
        "ci_task_boot": [float(c_logit_lo), float(c_logit_hi)],
        "p_convex_gt0": float((c_logit_boots > 0).mean()),
        "p_concave_lt0": float((c_logit_boots < 0).mean()),
    }

    # Arm 2 attribution matrix
    masks_kept = [arm2_masks[mi] for mi in kept_masks]
    K = len(masks_kept)
    Y2 = np.zeros((K, M))
    for a, mi in enumerate(kept_masks):
        for i, t in enumerate(tasks):
            Y2[a, i] = cache[f"arm2|{mi}|{t['id']}"]["y"]
    C, P, present, n_w = contribution_matrix(L, masks_kept, Y2)

    # P4
    bal_ok = bool(all(int(v) == round(ARM2_F * len(arm2_masks)) for v in n_w))
    Xf = present.astype(float)
    Xc = Xf - Xf.mean(axis=1, keepdims=True)
    norms = np.sqrt((Xc ** 2).sum(axis=1))
    Rmat = (Xc @ Xc.T) / np.outer(norms, norms)
    np.fill_diagonal(Rmat, 0.0)
    max_abs_r = float(np.abs(Rmat).max())
    p4_passed = bool(bal_ok and max_abs_r <= ARM2_MAX_R_GATE)

    idx_s = {sk["id"]: j for j, sk in enumerate(arm2_skills)}
    non_ctrl = [j for j, sk in enumerate(arm2_skills) if sk["stratum"] != "control"]
    nulls = [idx_s[sk["id"]] for sk in arm2_skills if sk["source"].get("kind") == "planted-null"]

    # P1: planted oracles
    orc = []
    for sk in arm2_skills:
        if sk["source"].get("kind") != "planted-oracle":
            continue
        j = idx_s[sk["id"]]
        ti = next(i for i, t in enumerate(tasks) if t["id"] == sk["source"]["task_id"])
        others = [i for i in range(M) if i != ti]
        orc.append({
            "skill": sk["id"],
            "task_id": sk["source"]["task_id"],
            "project": sk["source"]["project"],
            "C_own_task": float(C[j, ti]),
            "median_abs_C_elsewhere": float(np.median(np.abs(C[j, others]))),
            "base_rate_own_task": float(Y2[:, ti].mean()),
            "arm1_s0_own_task": float(A1_task[0, ti]),
        })
    mean_orc_own = float(np.mean([o["C_own_task"] for o in orc]))
    max_orc_med_abs_off = float(max(o["median_abs_C_elsewhere"] for o in orc))
    p1_passed = bool(mean_orc_own >= 0.30 and max_orc_med_abs_off <= 0.05)

    # Noise models
    p_bar = float(P.mean())
    p_task = Y2.mean(axis=0)
    nw_mean = float(np.mean(n_w))
    pair = 1.0 / nw_mean + 1.0 / (K - nw_mean)
    E1_sd = math.sqrt(0.25 * pair)
    E2_sd = math.sqrt(p_bar * (1.0 - p_bar) * pair)
    E2p_sd = math.sqrt(float(np.mean(p_task * (1.0 - p_task))) * pair)

    nrng = np.random.default_rng(SEED + 200 + seed_offset)
    null_ms, null_sa, null_mean_c = [], [], []
    for _ in range(NULL_DRAWS):
        Yn = (nrng.random((K, M)) < p_task).astype(float)
        Cn, _, _, _ = contribution_matrix(L, masks_kept, Yn)
        Cs = Cn[non_ctrl]
        mr = ms_res_of(Cs)
        J, I = Cs.shape
        row = Cs.mean(axis=1, keepdims=True)
        ms_a = float((I * ((row - Cs.mean()) ** 2).sum()) / (J - 1))
        null_ms.append(mr)
        null_sa.append((ms_a - mr) / I)
        null_mean_c.append(Cs.mean(axis=1))
    E4_var = float(np.mean(null_ms))
    E4_sd = math.sqrt(E4_var)
    sd_mean_c_null = float(np.std(np.concatenate(null_mean_c)))

    var_c_null = float(np.var(C[nulls]))
    var_c_null_ratio = var_c_null / E4_var
    p2_passed = bool(var_c_null_ratio <= 1.35)

    var_c_real = float(np.var(C[non_ctrl]))
    var_c_ratio = var_c_real / E4_var
    var_c_vs_planted = var_c_real / var_c_null if var_c_null > 0 else float("inf")

    noise_models = {
        "E1_eq2_bound": {"sd": E1_sd, "var": E1_sd ** 2, "ratio_to_E4_var": (E1_sd ** 2) / E4_var},
        "E2_pooled_jensen": {"sd": E2_sd, "var": E2_sd ** 2, "ratio_to_E4_var": (E2_sd ** 2) / E4_var},
        "E2p_per_task_plugin": {"sd": E2p_sd, "var": E2p_sd ** 2, "ratio_to_E4_var": (E2p_sd ** 2) / E4_var},
        "E4_design_calibrated_null": {"sd": E4_sd, "var": E4_var, "ratio_to_E4_var": 1.0, "draws": NULL_DRAWS},
        "planted_null_ruler": {"sd": math.sqrt(var_c_null), "var": var_c_null, "ratio_to_E4_var": var_c_null_ratio},
    }

    # ICC & signed mean C per stratum
    strata = {
        "curated": [idx_s[sk["id"]] for sk in arm2_skills if sk["stratum"] == "curated"],
        "induced": [idx_s[sk["id"]] for sk in arm2_skills if sk["stratum"] == "induced"],
        "procedural": [idx_s[sk["id"]] for sk in arm2_skills if sk["stratum"] == "procedural"],
    }
    strata["all"] = strata["curated"] + strata["induced"] + strata["procedural"]
    strata["disjoint_only"] = strata["induced"] + strata["procedural"]

    brng = np.random.default_rng(SEED + 300 + seed_offset)
    icc_by_stratum, signed_mean_c_by_stratum = {}, {}
    for name, js in strata.items():
        Cs = C[js]
        mr_s = ms_res_of(Cs)
        J_s = len(js)
        ms_a_s = float((M * ((Cs.mean(axis=1) - Cs.mean()) ** 2).sum()) / (J_s - 1))
        boots = []
        for _ in range(2000):
            ti = brng.integers(0, M, M)
            jj = brng.integers(0, len(js), len(js))
            r = icc_from(C[np.array(js)[jj]][:, ti], E4_sd)
            if r and r["icc"] is not None:
                boots.append(r["icc"])
        ci_icc = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [None, None]
        icc_by_stratum[name] = {
            "n_skills": len(js),
            "var_C": float(np.var(Cs)),
            "var_C_over_E4": float(np.var(Cs) / E4_var),
            "E1": icc_from(Cs, E1_sd),
            "E2p": icc_from(Cs, E2p_sd),
            "E4": icc_from(Cs, E4_sd),
            "E4_ci_boot": ci_icc,
            "untruncated": {
                "ms_res": mr_s,
                "sigma_alpha2_untrunc": (ms_a_s - mr_s) / M,
                "sigma_gamma2_untrunc_E1": mr_s - E1_sd ** 2,
                "sigma_gamma2_untrunc_E4": mr_s - E4_var,
            },
        }
        mc = float(Cs.mean())
        se_st = sd_mean_c_null / math.sqrt(len(js))
        signed_mean_c_by_stratum[name] = {
            "n_skills": len(js),
            "mean_C": mc,
            "se_null": se_st,
            "z_null": mc / se_st,
            "mean_abs_C": float(np.abs(Cs).mean()),
            "n_positive": int(sum(C[j].mean() > 0 for j in js)),
            "n_negative": int(sum(C[j].mean() < 0 for j in js)),
        }

    sa_obs = icc_by_stratum["all"]["untruncated"]["sigma_alpha2_untrunc"]
    sa_null_mean = float(np.mean(null_sa))
    sa_null_sd = float(np.std(null_sa))
    sigma_alpha_z = float((sa_obs - sa_null_mean) / sa_null_sd)

    per_skill = [
        {
            "id": arm2_skills[j]["id"],
            "stratum": arm2_skills[j]["stratum"],
            "mean_C": float(C[j].mean()),
            "z_null": float(C[j].mean()) / sd_mean_c_null,
            "var_C_across_tasks": float(C[j].var()),
        }
        for j in non_ctrl
    ]

    # Additive-model fraction captured (L1 check)
    X_arm2 = present.T.astype(float)
    A_ols = np.hstack([
        np.repeat(np.eye(M)[None], K, axis=0).reshape(K * M, M),
        np.repeat(X_arm2, M, axis=0),
    ])
    coef, *_ = np.linalg.lstsq(A_ols, Y2.reshape(-1), rcond=None)
    tau_hat, beta_hat = coef[:M], coef[M:]
    pred_gain_arm2 = float(beta_hat[non_ctrl].sum())
    obs_gain_raw = float(delta_raw["mean"])
    obs_gain_adj = float(delta_adj["mean"])
    additive_fraction_captured = {
        "pred_gain_from_Arm2_OLS": pred_gain_arm2,
        "pred_acc_0": float(tau_hat.mean()),
        "pred_acc_26": float(tau_hat.mean() + pred_gain_arm2),
        "obs_gain_0_to_26_raw": obs_gain_raw,
        "obs_gain_vs_LCTRL26_adj": obs_gain_adj,
        "fraction_of_raw_gain": (pred_gain_arm2 / obs_gain_raw) if abs(obs_gain_raw) > 1e-6 else None,
        "fraction_of_adj_gain": (pred_gain_arm2 / obs_gain_adj) if abs(obs_gain_adj) > 1e-6 else None,
    }

    # Gate evaluation
    all_p = bool(p0_passed and p1_passed and p2_passed and p3_passed and p4_passed and p5_passed and p6_passed)
    d_adj_lo, _ = delta_adj["ci_boot"]
    if not all_p:
        ladder_gate = "VOID — PRECONDITION FAILED"
    elif d_adj_lo <= 0.0:
        ladder_gate = "G1-NO-CONTENT-EFFECT"
    elif c_prop_lo > 0.0 and c_logit_lo > 0.0:
        ladder_gate = "G2-SKILLS-COMPOSE"
    elif c_prop_hi < 0.0 and c_logit_hi < 0.0:
        ladder_gate = "G4-SATURATING"
    elif c_prop_lo > 0.0 and c_logit_lo <= 0.0:
        ladder_gate = "G3-ADDITIVE (COMPOSE-OR-CEILING: proportion-only c>0)"
    else:
        ladder_gate = "G3-ADDITIVE"

    if not (p0_passed and p1_passed and p2_passed and p3_passed and p4_passed):
        arm2_gate = "VOID — PRECONDITION FAILED"
    elif var_c_ratio > 1.15 and sigma_alpha_z >= 2.0:
        arm2_gate = "A1-MEASURABLE-PARTS"
    elif var_c_ratio > 1.15 and sigma_alpha_z < 2.0:
        arm2_gate = "A2-CONDITIONAL-ONLY"
    else:
        arm2_gate = "A3-NO-MEASURABLE-STRUCTURE"

    res = {
        "slug": slug,
        "model": m_spec["model"],
        "n_tasks_eval": M,
        "P0_passed": p0_passed, "P1_passed": p1_passed, "P2_passed": p2_passed,
        "P3_passed": p3_passed, "P4_passed": p4_passed, "P5_passed": p5_passed,
        "P6_passed": p6_passed,
        "preconditions": {
            "P0": {"passed": p0_passed, "raw_errors": raw_errors,
                   "cov_arm1": cov_arm1, "cov_arm1b": cov_arm1b, "cov_arm2": cov_arm2,
                   "parse_fail_main": parse_fail_main,
                   "would_fail_if": "any error record in cache, <99% coverage, or parse fail >= 5%"},
            "P1": {"passed": p1_passed, "mean_C_own": mean_orc_own,
                   "max_median_abs_off": max_orc_med_abs_off, "oracles": orc,
                   "would_fail_if": "mean C on oracle target < +0.30 or median |C| off-target > 0.05"},
            "P2": {"passed": p2_passed, "var_c_null": var_c_null, "E4_var": E4_var,
                   "ratio": var_c_null_ratio, "bar": 1.35,
                   "would_fail_if": "Var(C_null) / E4_var > 1.35"},
            "P3": {"passed": p3_passed, "overlap_sa08": overlap_sa08,
                   "overlap_induce_hash": overlap_induce_hash, "overlap_members": overlap_members,
                   "would_fail_if": "any eval task overlaps induce or SA-08"},
            "P4": {"passed": p4_passed, "balanced": bal_ok, "max_abs_corr": max_abs_r,
                   "would_fail_if": "skill count != 24/48 or pairwise mask |r| > 0.30"},
            "P5": {"passed": p5_passed, "mean_bare": mean_bare, "mean_r26": mean_r26,
                   "mean_c26": mean_c26, "prompt_rel_diff_26": p5_prompt_diff_26,
                   "lib_rel_diff_26": p5_lib_diff_26, "lib_rel_diff_13": p5_lib_diff_13,
                   "would_fail_if": "L-CTRL_26 deviates > 3% from REAL_26 or L-CTRL_13 > 5%"},
            "P6": {"passed": p6_passed, "bad_transitions": nesting_bad,
                   "would_fail_if": "any Arm 1 chain mask not a strict subset of next size"},
        },
        "delta_raw": delta_raw, "delta_adj": delta_adj,
        "delta_len_26": delta_len_26, "delta_len_13": delta_len_13, "delta_adj_13": delta_adj_13,
        "per_size": per_size,
        "curvature_proportion": curvature_proportion,
        "curvature_logit": curvature_logit,
        "additive_fraction_captured": additive_fraction_captured,
        "noise_models": noise_models,
        "var_c_ratio": var_c_ratio,
        "var_c_vs_planted_null": var_c_vs_planted,
        "sigma_alpha_z": sigma_alpha_z,
        "icc_by_stratum": icc_by_stratum,
        "signed_mean_c_by_stratum": signed_mean_c_by_stratum,
        "per_skill": sorted(per_skill, key=lambda r: r["mean_C"]),
        "arm2_mean_accuracy": float(Y2.mean()),
        "ladder_gate": ladder_gate,
        "arm2_gate": arm2_gate,
        "cost_phase2": cost_of(list(cache.values()), m_spec),
    }
    raw_vecs = {
        "a0": A1_task[0],
        "a26": A1_task[-1],
        "c26": C26_task,
        "lift_adj": A1_task[-1] - C26_task,
        "A1_task": A1_task,
        "C13_task": C13_task,
        "C_real": C[non_ctrl],  # (26, 80)
    }
    return res, raw_vecs


def phase_analyse():
    sub = json.loads(SUBSTRATE_PATH.read_text())
    chains_doc = json.loads(CHAINS_PATH.read_text())
    smoke_doc = json.loads(SMOKE_PATH.read_text()) if SMOKE_PATH.exists() else {}

    by_model = {}
    vecs = {}
    for idx_m, m in enumerate(PANEL):
        res, rv = analyse_one_model(m, sub, chains_doc, idx_m * 1000)
        by_model[m["slug"]] = res
        vecs[m["slug"]] = rv

    slugs = [m["slug"] for m in PANEL]
    M = len(sub["tasks"])

    # Panel-pooled task-level curves (average across all 4 models per task -> M=80 task clusters)
    rng_p = np.random.default_rng(SEED + 9000)
    A1_pool = np.mean([vecs[s]["A1_task"] for s in slugs], axis=0)  # (5, 80)
    C26_pool = np.mean([vecs[s]["c26"] for s in slugs], axis=0)
    C13_pool = np.mean([vecs[s]["C13_task"] for s in slugs], axis=0)

    p_delta_raw = task_cluster_ci(A1_pool[-1] - A1_pool[0], rng_p)
    p_delta_adj = task_cluster_ci(A1_pool[-1] - C26_pool, rng_p)
    p_delta_len_26 = task_cluster_ci(C26_pool - A1_pool[0], rng_p)
    p_delta_len_13 = task_cluster_ci(C13_pool - A1_pool[0], rng_p)
    p_delta_adj_13 = task_cluster_ci(A1_pool[2] - C13_pool, rng_p)

    sizes = chains_doc["sizes"]
    x = np.array(sizes, dtype=float) / 26.0
    pinv_quad = np.linalg.pinv(np.column_stack([np.ones_like(x), x, x * (x - 1.0)]))
    boot_idx = rng_p.integers(0, M, size=(BOOT_DRAWS, M))
    bm = A1_pool[:, boot_idx].mean(axis=2)
    pc_prop = float((pinv_quad @ A1_pool.mean(axis=1))[2])
    pc_prop_b = pinv_quad[2] @ bm
    pc_logit = float((pinv_quad @ np.array([logit(v) for v in A1_pool.mean(axis=1)]))[2])
    bmc = np.clip(bm, 1e-3, 1.0 - 1e-3)
    pc_logit_b = pinv_quad[2] @ np.log(bmc / (1.0 - bmc))

    p_per_size = {
        f"s={s}": {"accuracy": float(A1_pool[si].mean()), "task_se": float(A1_pool[si].std(ddof=1) / math.sqrt(M))}
        for si, s in enumerate(sizes)
    }
    p_per_size["L-CTRL_13"] = {"accuracy": float(C13_pool.mean()), "task_se": float(C13_pool.std(ddof=1) / math.sqrt(M))}
    p_per_size["L-CTRL_26"] = {"accuracy": float(C26_pool.mean()), "task_se": float(C26_pool.std(ddof=1) / math.sqrt(M))}

    # Cross-model concordance (enabled by shared 80-task set!)
    cross = {"bare_acc_spearman": {}, "lift_adj_pearson": {},
             "skill_mean_C_spearman": {}, "skill_mean_C_pearson": {},
             "cell_C_pearson": {}}
    for i in range(len(slugs)):
        for j in range(i + 1, len(slugs)):
            a, b = slugs[i], slugs[j]
            k = f"{a}_vs_{b}"
            cross["bare_acc_spearman"][k] = round(spearman(vecs[a]["a0"], vecs[b]["a0"]), 4)
            cross["lift_adj_pearson"][k] = round(pearson(vecs[a]["lift_adj"], vecs[b]["lift_adj"]), 4)
            ma = vecs[a]["C_real"].mean(axis=1)
            mb = vecs[b]["C_real"].mean(axis=1)
            cross["skill_mean_C_spearman"][k] = round(spearman(ma, mb), 4)
            cross["skill_mean_C_pearson"][k] = round(pearson(ma, mb), 4)
            cross["cell_C_pearson"][k] = round(pearson(vecs[a]["C_real"].ravel(), vecs[b]["C_real"].ravel()), 4)

    total_p2_usd = sum(by_model[s]["cost_phase2"]["usd"] for s in slugs)
    total_scr_usd = sub["screen_summary"]["total_screen_usd"]
    total_smk_usd = smoke_doc.get("total_smoke_usd", 0.0)

    out = {
        "id": "SA-10",
        "panel": [m["model"] for m in PANEL],
        "n_tasks_eval": M,
        "screen_discarded": True,
        "P0_passed": all(by_model[s]["P0_passed"] for s in slugs),
        "P1_passed": all(by_model[s]["P1_passed"] for s in slugs),
        "P2_passed": all(by_model[s]["P2_passed"] for s in slugs),
        "P3_passed": all(by_model[s]["P3_passed"] for s in slugs),
        "P4_passed": all(by_model[s]["P4_passed"] for s in slugs),
        "P5_passed": all(by_model[s]["P5_passed"] for s in slugs),
        "P6_passed": all(by_model[s]["P6_passed"] for s in slugs),
        "delta_raw": p_delta_raw,
        "delta_adj": p_delta_adj,
        "delta_len_26": p_delta_len_26,
        "delta_len_13": p_delta_len_13,
        "delta_adj_13": p_delta_adj_13,
        "per_size": p_per_size,
        "curvature_proportion": {
            "c": pc_prop,
            "ci_task_boot": [float(np.percentile(pc_prop_b, 2.5)), float(np.percentile(pc_prop_b, 97.5))],
            "p_convex_gt0": float((pc_prop_b > 0).mean()),
        },
        "curvature_logit": {
            "c": pc_logit,
            "ci_task_boot": [float(np.percentile(pc_logit_b, 2.5)), float(np.percentile(pc_logit_b, 97.5))],
            "p_convex_gt0": float((pc_logit_b > 0).mean()),
        },
        "additive_fraction_captured": {s: by_model[s]["additive_fraction_captured"] for s in slugs},
        "noise_models": {s: by_model[s]["noise_models"] for s in slugs},
        "var_c_ratio": {s: by_model[s]["var_c_ratio"] for s in slugs},
        "sigma_alpha_z": {s: by_model[s]["sigma_alpha_z"] for s in slugs},
        "icc_by_stratum": {s: by_model[s]["icc_by_stratum"] for s in slugs},
        "signed_mean_c_by_stratum": {s: by_model[s]["signed_mean_c_by_stratum"] for s in slugs},
        "by_model": by_model,
        "cross_model": cross,
        "cost": {
            "smoke_usd": round(total_smk_usd, 4),
            "screen_usd": round(total_scr_usd, 4),
            "phase2_usd": round(total_p2_usd, 4),
            "total_usd": round(total_smk_usd + total_scr_usd + total_p2_usd, 4),
        },
    }
    RESULT_PATH.write_text(json.dumps(out, indent=1))

    # Print readable panel summary
    print(f"\n{'=' * 102}")
    print(f"  SA-10 4-MODEL PANEL RESULTS  (M={M} shared fresh tasks, total spend ${out['cost']['total_usd']:.2f})")
    print(f"{'=' * 102}")
    for s in slugs:
        r = by_model[s]
        p_ok = sum(r[f"P{k}_passed"] for k in range(7))
        da = r["delta_adj"]
        dr = r["delta_raw"]
        dl = r["delta_len_26"]
        cp, cl = r["curvature_proportion"], r["curvature_logit"]
        print(f"\n  --- {s} ({r['model']})  preconditions {p_ok}/7  spend ${r['cost_phase2']['usd']:.2f} ---")
        print(f"    s=0:{r['per_size']['s=0']['accuracy']:.3f}  s=6:{r['per_size']['s=6']['accuracy']:.3f}  "
              f"s=13:{r['per_size']['s=13']['accuracy']:.3f}  s=20:{r['per_size']['s=20']['accuracy']:.3f}  "
              f"s=26:{r['per_size']['s=26']['accuracy']:.3f}  L-CTRL_13:{r['per_size']['L-CTRL_13']['accuracy']:.3f}  "
              f"L-CTRL_26:{r['per_size']['L-CTRL_26']['accuracy']:.3f}")
        print(f"    Delta_raw={dr['mean']*100:+.2f}pp [{dr['ci_boot'][0]*100:+.2f}, {dr['ci_boot'][1]*100:+.2f}]  "
              f"Delta_adj={da['mean']*100:+.2f}pp [{da['ci_boot'][0]*100:+.2f}, {da['ci_boot'][1]*100:+.2f}]  "
              f"Delta_len26={dl['mean']*100:+.2f}pp")
        print(f"    Curv prop={cp['c']:+.4f} [{cp['ci_task_boot'][0]:+.4f}, {cp['ci_task_boot'][1]:+.4f}]  "
              f"logit={cl['c']:+.4f} [{cl['ci_task_boot'][0]:+.4f}, {cl['ci_task_boot'][1]:+.4f}]  "
              f"L1 frac_raw={r['additive_fraction_captured']['fraction_of_raw_gain']}")
        nm = r["noise_models"]
        print(f"    Arm2: P1_orc={r['preconditions']['P1']['mean_C_own']:+.3f}  "
              f"P2_null={r['preconditions']['P2']['ratio']:.3f}  "
              f"E1/E4={nm['E1_eq2_bound']['ratio_to_E4_var']:.2f}x  "
              f"E2p/E4={nm['E2p_per_task_plugin']['ratio_to_E4_var']:.2f}x  "
              f"Var(C)/E4={r['var_c_ratio']:.3f}  sa2_z={r['sigma_alpha_z']:+.2f}")
        for st in ("curated", "induced", "procedural", "all"):
            ic = r["icc_by_stratum"][st]["E4"]["icc"]
            sc = r["signed_mean_c_by_stratum"][st]
            print(f"      {st:11s} mean_C={sc['mean_C']:+.4f} (z={sc['z_null']:+.2f})  "
                  f"ICC(E4)={'n/a' if ic is None else f'{ic:.4f}'} {r['icc_by_stratum'][st]['E4_ci_boot']}")
        print(f"    GATES: {r['ladder_gate']}  |  {r['arm2_gate']}")

    print(f"\n  --- PANEL POOLED (mean across 4 models, M={M} tasks) ---")
    print(f"    Delta_raw={p_delta_raw['mean']*100:+.2f}pp [{p_delta_raw['ci_boot'][0]*100:+.2f}, {p_delta_raw['ci_boot'][1]*100:+.2f}]")
    print(f"    Delta_adj={p_delta_adj['mean']*100:+.2f}pp [{p_delta_adj['ci_boot'][0]*100:+.2f}, {p_delta_adj['ci_boot'][1]*100:+.2f}]")
    print(f"    Delta_len26={p_delta_len_26['mean']*100:+.2f}pp [{p_delta_len_26['ci_boot'][0]*100:+.2f}, {p_delta_len_26['ci_boot'][1]*100:+.2f}]")
    print(f"    Curv prop={pc_prop:+.4f} {out['curvature_proportion']['ci_task_boot']}  "
          f"logit={pc_logit:+.4f} {out['curvature_logit']['ci_task_boot']}")
    print(f"\n  --- CROSS-MODEL CONCORDANCE ---")
    for k, v in cross.items():
        print(f"    {k:24s}: {v}")
    print(f"\n  wrote {RESULT_PATH.name}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "phase2":
        phase_run_phase2(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        {"smoke": phase_smoke, "screen": phase_screen, "analyse": phase_analyse}[cmd]()
