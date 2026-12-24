"""M10: time-to-first-clip report from a finished job's clips.json (e.g. on the live server).

    python3 scripts/speed_report.py /path/to/job/clips.json

Prints one JSON object: the input length, each stage's seconds, when the clips were chosen,
when the first clip could be watched in the page (`time_to_first_preview_s`), when the
first MP4 was ready (`first_mp4_s`), the preview-first floor (`preview_floor_s`) and the total. Jobs rendered before the M10
milestones existed (no `clips_chosen_seconds`) still get the stage breakdown.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clipmaker.metrics import speed_report  # noqa: E402


def report(result: dict) -> dict:
    duration = float((result.get("input") or {}).get("duration") or 0.0)
    total = float((result.get("timings") or {}).get("total_seconds") or 0.0)
    rep = speed_report(result, total, duration) or {}
    rep["clip_count"] = len(result.get("clips") or [])
    rep["video_source"] = result.get("video_source", "file")
    rep["selection_source"] = result.get("selection_source", "asr")
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips_json", type=Path)
    args = parser.parse_args(argv)
    result = json.loads(args.clips_json.read_text(encoding="utf-8"))
    print(json.dumps(report(result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
