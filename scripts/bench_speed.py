"""Speed A/B for one fixture (M10): run the full pipeline with the transcript cache off and
print the timings as one JSON line. Compare two code versions on the SAME VM, one after the
other, at least twice each (the VMs differ a lot from night to night).

    python3 scripts/bench_speed.py [fixture] [--runs 2] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = ROOT / "tests" / "fixtures" / "videos"
KEYS = ["transcribe_seconds", "clips_chosen_seconds", "preview_ready_seconds", "first_clip_seconds",
        "refine_seconds", "total_seconds"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture", nargs="?", default="long_talk")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.environ["CLIPMAKER_TRANSCRIPT_CACHE_HOURS"] = "0"  # always transcribe for real
    from clipmaker.pipeline import run_pipeline

    gt = json.loads((FIXTURES / "manifest.json").read_text())["fixtures"][args.fixture]
    runs = []
    for i in range(args.runs):
        out = Path(args.out or tempfile.mkdtemp(prefix="bench-speed-")) / f"run{i}"
        t0 = time.perf_counter()
        r = run_pipeline(FIXTURES / gt["file"], out, language=gt.get("language"))
        tm = {k: r["timings"].get(k) for k in KEYS}
        tm["wall"] = round(time.perf_counter() - t0, 2)
        tm["clips"] = [(c["id"], c["start"], c["end"], bool(c.get("file"))) for c in r["clips"]]
        runs.append(tm)
        print(json.dumps({"run": i, **tm}), flush=True)
    med = {k: statistics.median([r[k] for r in runs if r.get(k) is not None] or [0]) for k in KEYS + ["wall"]}
    print(json.dumps({"fixture": args.fixture, "median": med, "cpus": os.cpu_count()}))


if __name__ == "__main__":
    main()
