"""Compare ASR engines on the same VAD chunks: WER, speed, and word-timing accuracy.

    python3 scripts/bench_asr.py [--fixture long_talk] [--chunks 40] [--engines moonshine-base,fw-base.en]

Engines: the sherpa-onnx ones the pipeline uses ("moonshine-base", "whisper-base", ...) and
faster-whisper / CTranslate2 ones ("fw-<model>", e.g. "fw-tiny.en", "fw-base.en", "fw-small.en";
weights from Hugging Face, int8 on CPU, greedy decoding like the sherpa path). faster-whisper is
not a ClipMaker dependency (D-047): `pip install faster-whisper` to bench it.

Word timing ("join_err_s"): two neighbouring VAD chunks are decoded as ONE stretch of audio,
and the start time the engine gives the first word of the second chunk is compared with that
chunk's real start (from VAD, so known exactly). sherpa-onnx has no word times, so its words
are spread in proportion to their length (`spread_words`, what the pipeline does today).
This is the error filler-word cutting inside a sentence would have (D-006).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clipmaker import models  # noqa: E402
from clipmaker.metrics import normalize_words, wer  # noqa: E402
from clipmaker.transcribe import (SAMPLE_RATE, _recognizer, clipped, drop_blips,  # noqa: E402
                                  load_audio, spread_words, vad_chunks)

MANIFEST = ROOT / "tests" / "fixtures" / "videos" / "manifest.json"


def sherpa_engine(name: str, language: str, workers: int = 1):
    import queue

    threads = max(1, (os.cpu_count() or 1) // workers)
    recs = queue.SimpleQueue()
    for _ in range(workers):
        rec, label = _recognizer(name, language, threads=threads)
        recs.put(rec)

    def run(samples, offset: float):
        rec = recs.get()
        try:
            return _run(rec, samples, offset)
        finally:
            recs.put(rec)

    def _run(rec, samples, offset: float):
        stream = rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, clipped(samples))
        rec.decode_stream(stream)
        text = stream.result.text.strip()
        return text, spread_words(text, offset, offset + len(samples) / SAMPLE_RATE) if text else []
    return run, label


def fw_engine(name: str, language: str, workers: int = 1):
    from faster_whisper import WhisperModel

    model = WhisperModel(name, device="cpu", compute_type="int8", num_workers=workers,
                         cpu_threads=max(1, (os.cpu_count() or 1) // workers))

    def run(samples, offset: float):
        segs, _ = model.transcribe(clipped(samples), language=language, beam_size=1,
                                   word_timestamps=True, vad_filter=False,
                                   condition_on_previous_text=False)
        words = [(offset + w.start, w.word.strip()) for s in segs for w in (s.words or [])]
        return " ".join(w for _, w in words), words
    return run, f"faster-whisper-{name}-int8"


def word_starts(words) -> list[float]:
    return [w.start if hasattr(w, "start") else w[0] for w in words]


def bench(engine: str, chunks, ref_text: str, language: str, workers: int = 1) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    make = fw_engine if engine.startswith("fw-") else sherpa_engine
    run, label = make(engine[3:] if engine.startswith("fw-") else engine, language, workers)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:  # parallel decoding as in D-021
        texts = [t for t, _ in pool.map(lambda c: run(c[1], c[0]), chunks)]
    decode_s = time.perf_counter() - t0
    audio_s = sum(len(s) for _, s in chunks) / SAMPLE_RATE
    # Word timing: decode pairs of neighbouring chunks as one stretch of audio.
    errs = []
    for (a0, a), (b0, b), ta in list(zip(chunks, chunks[1:], texts))[::2]:
        gap = b0 - (a0 + len(a) / SAMPLE_RATE)
        if gap > 1.5 or not ta:
            continue
        joined = np.concatenate([a, np.zeros(int(gap * SAMPLE_RATE), np.float32), b])
        _, words = run(joined, a0)
        n = len(normalize_words(ta))
        starts = word_starts(words)
        if n < len(starts):
            errs.append(abs(starts[n] - b0))
    return {"engine": label, "workers": workers, "load_s": round(load_s, 2), "decode_s": round(decode_s, 2),
            "rtf": round(decode_s / audio_s, 3), "wer": round(wer(ref_text, " ".join(texts)), 4),
            "join_err_median_s": round(statistics.median(errs), 3) if errs else None,
            "join_err_p90_s": round(sorted(errs)[int(0.9 * (len(errs) - 1))], 3) if errs else None,
            "join_pairs": len(errs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="long_talk")
    ap.add_argument("--chunks", type=int, default=40, help="first N VAD chunks only (0 = all)")
    ap.add_argument("--engines", default="moonshine-base,whisper-base,fw-tiny.en,fw-base.en")
    ap.add_argument("--workers", type=int, default=1, help="parallel decoders (the pipeline uses one per core)")
    args = ap.parse_args()
    gt = json.loads(MANIFEST.read_text())["fixtures"][args.fixture]
    audio = load_audio(MANIFEST.parent / gt["file"])
    chunks = drop_blips(vad_chunks(audio, models.silero_vad()))
    if args.chunks:
        chunks = chunks[: args.chunks]
    end = chunks[-1][0] + len(chunks[-1][1]) / SAMPLE_RATE
    ref = " ".join(s["text"] for s in gt["speech_segments"] if s["start"] < end - 0.25)
    language = gt.get("language") or "en"
    print(f"{args.fixture}: {len(chunks)} chunks, {end:.0f} s of input, cpus={os.cpu_count()}")
    for engine in args.engines.split(","):
        print(json.dumps(bench(engine.strip(), chunks, ref, language, args.workers)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
