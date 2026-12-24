"""Hebrew ASR on real speech: WER and speed on Google FLEURS he_il (D-063).

The synthetic Hebrew fixture (espeak-ng) is barely intelligible, so its WER says little
(H-003). FLEURS is read Hebrew speech with transcripts, CC-BY-4.0; the dev split (~150 MB)
is downloaded once into the cache directory (never committed).

    python3 scripts/eval_hebrew.py                 # the default Hebrew engine, 30 utterances
    python3 scripts/eval_hebrew.py --engines zipformer-he,whisper-base --n 60

Writes eval/results/hebrew_latest.json and appends to eval/results/hebrew_history.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clipmaker import transcribe as asr  # noqa: E402
from clipmaker.config import get_settings  # noqa: E402
from clipmaker.metrics import wer  # noqa: E402
from clipmaker.models import _download  # noqa: E402

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/he_il/{name}"


def fleurs_dev() -> Path:
    folder = get_settings().cache_dir / "fleurs_he_il"
    if not (folder / "dev").is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        _download(FLEURS.format(name="dev.tsv"), folder / "dev.tsv")
        tar = folder / "dev.tar.gz"
        _download(FLEURS.format(name="audio/dev.tar.gz"), tar)
        with tarfile.open(tar) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".wav")
                       and ".." not in m.name and not m.name.startswith("/")]
            tf.extractall(folder, members=members, filter="data")
        tar.unlink()
    return folder


def load(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(asr.SAMPLE_RATE),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def decode_fn(engine: str):
    rec, label = asr._recognizer(engine, "he", 2)
    if hasattr(rec, "is_ready"):
        return (lambda x: asr.decode_transducer(rec, x, 0.0)[0]), label

    def whisper(x):
        s = rec.create_stream()
        asr.raise_token_limits(s)
        s.accept_waveform(asr.SAMPLE_RATE, x)
        rec.decode_stream(s)
        return s.result.text
    return whisper, label


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--engines", default="")
    args = ap.parse_args()
    folder = fleurs_dev()
    rows = list(csv.reader(open(folder / "dev.tsv", encoding="utf-8"), delimiter="\t"))[: args.n]
    clips = [(load(folder / "dev" / r[1]), r[2]) for r in rows]
    audio_s = sum(len(x) for x, _ in clips) / asr.SAMPLE_RATE
    engines = [e for e in args.engines.split(",") if e] or [asr.choose_engine("he", "base")]
    results = {}
    for engine in engines:
        fn, label = decode_fn(engine)
        errors = words = 0.0
        t0 = time.perf_counter()
        for x, ref in clips:
            k = len(ref.split())
            errors += wer(ref, fn(x)) * k
            words += k
        dt = time.perf_counter() - t0
        results[engine] = {"model": label, "wer": round(errors / words, 4), "decode_s": round(dt, 1),
                           "rtf": round(dt / audio_s, 3)}
        print(f"{engine:16s} {label:28s} WER {errors / words:.3f}  RTF {dt / audio_s:.3f}", flush=True)
    out = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": "fleurs he_il dev",
           "utterances": len(clips), "audio_s": round(audio_s, 1), "results": results}
    res_dir = ROOT / "eval" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "hebrew_latest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    with open(res_dir / "hebrew_history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
