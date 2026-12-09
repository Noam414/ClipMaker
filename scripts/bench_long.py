"""Speed and memory of the audio-first stages on a long input (M5.5 "long videos", D-041).

Builds an N-hour audio file by looping the `long_talk` fixture's audio (run
`scripts/make_test_videos.py` first), then times: decode, transcription (VAD + ASR),
highlight scoring and clip selection, and reports the peak RAM of this process (all resident pages, and anonymous memory only).
Render is not included: it only touches the selected clips, so it does not grow with length.

    python3 scripts/bench_long.py --hours 2      # prints one JSON line
    python3 scripts/bench_long.py --hours 4 --keep /tmp/four_hours.m4a

The transcript cache is turned off for the run. Uses espeak speech, so the speech density
(~78 %) is that of `long_talk`, not of a real stream with long quiet stretches.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "videos" / "long_talk.mp4"


def make_audio(hours: float, dest: Path) -> float:
    """Loop the fixture's audio track to `hours`; returns the duration in seconds."""
    seconds = hours * 3600
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-i", str(FIXTURE), "-vn",
                    "-t", str(seconds), "-c:a", "aac", "-b:a", "64k", str(dest)], check=True)
    return seconds


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # Linux: KiB


class AnonPeak:
    """Peak of `RssAnon` (process memory the kernel can't drop; D-042), sampled every 50 ms.
    `ru_maxrss` also counts file pages, e.g. the memory-mapped audio, which the page cache
    can drop under pressure. Linux only; reports None elsewhere."""

    def __init__(self):
        self.peak_kb = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def now_kb():
        try:
            for line in open("/proc/self/status"):
                if line.startswith("RssAnon:"):
                    return int(line.split()[1])
        except OSError:
            return None
        return None

    def _run(self):
        while not self._stop.is_set():
            kb = self.now_kb()
            if kb is not None:
                self.peak_kb = max(self.peak_kb or 0, kb)
            self._stop.wait(0.05)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def mb(self):
        return None if self.peak_kb is None else round(self.peak_kb / 1024, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--prescan", choices=("auto", "on", "off"), default="auto",
                    help="pre-scan (D-045): auto = on for inputs over an hour")
    ap.add_argument("--keep", type=Path, help="keep the generated audio at this path")
    args = ap.parse_args(argv)
    if not FIXTURE.is_file():
        print("long_talk fixture missing: run scripts/make_test_videos.py", file=sys.stderr)
        return 2
    os.environ["CLIPMAKER_TRANSCRIPT_CACHE_HOURS"] = "0"

    from clipmaker.highlights import rescore
    from clipmaker.segment import auto_max_clips, candidate_clips, select_clips, split_sentences
    from clipmaker.transcribe import SAMPLE_RATE, _transcribe_audio, load_audio, prescan_wanted

    with tempfile.TemporaryDirectory() as tmp, AnonPeak() as anon:
        path = args.keep or Path(tmp) / "long.m4a"
        t = time.perf_counter()
        seconds = make_audio(args.hours, path)
        build_s = time.perf_counter() - t

        t = time.perf_counter()
        audio = load_audio(path)
        decode_s = time.perf_counter() - t
        rss_after_decode = peak_rss_mb()
        anon_after_decode = anon.mb()

        t = time.perf_counter()
        force = {"on": True, "off": False}.get(args.prescan)
        scan = prescan_wanted(len(audio) / SAMPLE_RATE, force)
        transcript = _transcribe_audio(audio, "en", None, os.environ.get("CLIPMAKER_WHISPER_MODEL", "base"), scan)
        asr_s = time.perf_counter() - t
        del audio

        t = time.perf_counter()
        sentences = split_sentences(transcript.to_dict()["segments"])
        candidates = candidate_clips(sentences)
        rescore(candidates, sentences)
        n = auto_max_clips(seconds)
        clips = select_clips(candidates, max_clips=n)
        pick_s = time.perf_counter() - t

    out = {
        "hours": args.hours, "input_s": round(seconds), "cpus": os.cpu_count(),
        "build_audio_s": round(build_s, 1), "decode_s": round(decode_s, 1),
        "transcribe_s": round(asr_s, 1), "highlights_s": round(pick_s, 1),
        "audio_to_clip_list_s": round(decode_s + asr_s + pick_s, 1),
        "s_per_input_min": round((decode_s + asr_s + pick_s) / (seconds / 60), 2),
        "prescan": scan, "sentences": len(sentences), "candidates": len(candidates),
        "max_clips": n, "clips": len(clips),
        "peak_rss_mb_after_decode": rss_after_decode, "peak_rss_mb": peak_rss_mb(),
        "peak_anon_mb_after_decode": anon_after_decode, "peak_anon_mb": anon.mb(),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
