"""Fetch the 677 real OSS-Fuzz build logs referenced by the labeling CSV.

    python env/external/fetch_logs.py

Source: replication package of Nourry et al., "My Fuzzers Won't Build: An
Empirical Study of Fuzzing Build Failures" (TOSEM 2025 / FSE 2025 Journal
First), github.com/posl/FuzzingBuildLogs-ReplicationPackage, Apache 2.0.
NOTE the paper's own citation [48] gives a URL that 404s (missing hyphen);
the repo above is the real one.

Logs live in a public GCS bucket and are fetched verbatim. Cached to
`logs/<uuid>.txt`, gitignored — regenerate by re-running. Retrieval failures
are recorded rather than silently dropped: a missing log is link rot, and the
proportion lost has to be reportable.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "ossfuzz-labeling-results.csv"
LOGS = HERE / "logs"
MANIFEST = HERE / "logs_manifest.json"


def log_id(url: str) -> str:
    return url.rsplit("/", 1)[-1].removesuffix(".txt")


def fetch(row):
    lid = log_id(row["URL"])
    dest = LOGS / f"{lid}.txt"
    if dest.exists() and dest.stat().st_size > 0:
        return lid, row, dest.stat().st_size, None
    try:
        with urllib.request.urlopen(row["URL"], timeout=60) as f:
            data = f.read()
        dest.write_bytes(data)
        return lid, row, len(data), None
    except Exception as e:
        return lid, row, 0, f"{type(e).__name__}: {e}"


def main():
    LOGS.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(CSV)))
    print(f"{len(rows)} logs referenced")

    ok, failed, manifest = 0, [], []
    with cf.ThreadPoolExecutor(16) as ex:
        for i, (lid, row, size, err) in enumerate(ex.map(fetch, rows), 1):
            if err:
                failed.append({"id": lid, "project": row["Project"], "error": err})
            else:
                ok += 1
                manifest.append({"id": lid, "project": row["Project"],
                                 "label": row["Label"], "bytes": size})
            if i % 100 == 0:
                print(f"  {i}/{len(rows)}  ok={ok} failed={len(failed)}", flush=True)

    MANIFEST.write_text(json.dumps({"n_referenced": len(rows), "n_retrieved": ok,
                                    "failures": failed, "logs": manifest}, indent=2))
    total = sum(m["bytes"] for m in manifest)
    print(f"\nretrieved {ok}/{len(rows)} ({ok / len(rows):.1%})  "
          f"{total / 1e6:.1f} MB  median {sorted(m['bytes'] for m in manifest)[ok // 2] / 1000:.0f} KB")
    if failed:
        print(f"link rot: {len(failed)} unavailable")
        for f in failed[:5]:
            print(f"  {f['project']}: {f['error'][:70]}")
    print(f"wrote {MANIFEST.name}")


if __name__ == "__main__":
    main()
