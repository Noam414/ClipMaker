"""Transcribe while the audio is still downloading (L6, D-081).

yt-dlp appends to `audio.<ext>.part`. A thread pipes that growing file through ffmpeg, and the
steps of `transcribe` (voice detection, language detection, recognition) run on the finished
parts of it. Every result is remembered under a hash of the exact samples it came from.

`transcribe` then runs as always on the complete file and only skips a step whose samples have
a remembered result. So the transcript is the same with or without this, and whatever goes
wrong here (a container that can't be read from a pipe, a restarted download) only costs the
head start. Turn it off with `CLIPMAKER_EARLY_ASR=0`.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

POLL_S = 0.1
STEP_S = 20.0    # look for finished speech each time this much new audio has arrived
SETTLE_S = 5.0   # a region this far from the end of the audio so far can't change any more


def enabled() -> bool:
    # Windows can't rename a file another process has open, so yt-dlp would fail to finish it.
    return os.name != "nt" and os.environ.get("CLIPMAKER_EARLY_ASR", "1").strip().lower() \
        not in ("0", "false", "no", "off")


class Memo:
    """Results of the transcription steps, by step, settings and exact samples."""

    def __init__(self) -> None:
        self._done: dict[tuple, object] = {}
        self._recognizers: dict[tuple, list] = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def run(self, step: tuple, samples, fn: Callable[[], object]):
        """The remembered result for these samples, else `fn()`, remembered."""
        import numpy as np

        key = (*step, len(samples), hashlib.sha1(memoryview(np.ascontiguousarray(samples)).cast("B")).digest())
        with self._lock:
            if key in self._done:
                self.hits += 1
                return self._done[key]
            self.misses += 1
        value = fn()
        with self._lock:
            self._done[key] = value
        return value

    def recognizer(self, *spec, load: Callable[[], tuple]) -> tuple:
        """A loaded (recognizer, label) that `give_back` returned earlier, else `load()`."""
        with self._lock:
            free = self._recognizers.get(spec)
            if free:
                return free.pop()
        return load()

    def give_back(self, *spec, loaded: tuple) -> None:
        with self._lock:
            self._recognizers.setdefault(spec, []).append(loaded)

    def drop_recognizers(self) -> None:
        with self._lock:
            self._recognizers.clear()


def settled_regions(audio) -> list[tuple[int, int]]:
    """The `active_regions` of the audio so far that will be the same for the whole file:
    all but the last one, and the last one too when enough silence follows it."""
    from clipmaker.transcribe import GATE_FRAME_S, SAMPLE_RATE, active_regions

    frame = int(GATE_FRAME_S * SAMPLE_RATE)
    audio = audio[:len(audio) // frame * frame]
    regions = active_regions(audio)
    if regions and regions[-1][1] > len(audio) - SETTLE_S * SAMPLE_RATE:
        regions.pop()
    return regions


class EarlyTranscriber:
    """`start(folder)`, download into that folder, `stop()`; then `transcribe(..., memo=e.memo)`.

    `language`, `selection_only` and `prescan` as for `transcribe`. When the input will be
    pre-scanned (over an hour), which speech gets transcribed is only known at the end, so
    only voice and language detection run early."""

    def __init__(self, language: str | None = None, selection_only: bool = False, prescan: bool = False):
        self.language, self.selection_only, self.prescan = language, selection_only, prescan
        self.memo = Memo()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, folder: Path) -> None:
        self._thread = threading.Thread(target=self._run, args=(Path(folder),), name="early-asr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """End the head start; steps already running finish and are remembered."""
        self._stop.set()
        if self._thread:
            self._thread.join()

    def _run(self, folder: Path) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="clipmaker-early-"))
        proc = feeder = None
        try:
            part = self._wait_for_part(folder)
            if part is None:
                return
            raw = tmp / "audio.f32"
            from clipmaker.transcribe import pcm_args

            with open(part, "rb") as src:
                proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", "pipe:0", *pcm_args(), "-y", str(raw)],
                                        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                feeder = threading.Thread(target=self._feed, args=(src, proc.stdin), daemon=True)
                feeder.start()
                self._work(raw)
        except Exception:
            log.warning("transcribing during the download failed; it runs after it", exc_info=True)
        finally:
            self._stop.set()
            if proc:
                proc.kill()  # also unblocks a feeder waiting on a full pipe
                proc.wait()
            if feeder:
                feeder.join()
            shutil.rmtree(tmp, ignore_errors=True)

    def _wait_for_part(self, folder: Path) -> Path | None:
        while not self._stop.wait(POLL_S):
            for p in folder.glob("audio.*.part"):
                return p
        return None

    def _feed(self, src, sink) -> None:
        try:
            while not self._stop.is_set():
                data = src.read(1 << 18)
                if data:
                    sink.write(data)
                    sink.flush()
                else:
                    self._stop.wait(POLL_S)
        except (OSError, ValueError):  # ffmpeg gave up on this file, or was stopped
            pass
        finally:
            try:
                sink.close()
            except OSError:
                pass

    def _work(self, raw: Path) -> None:
        import numpy as np

        from clipmaker import transcribe as t

        workers = t.asr_workers(1000)
        seen = 0
        chunks: dict[tuple[int, int], object] = {}  # region -> future of its speech chunks
        sent: set[tuple[int, int]] = set()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                while not self._stop.wait(POLL_S):
                    n = raw.stat().st_size // 4 if raw.exists() else 0
                    if n - seen >= STEP_S * t.SAMPLE_RATE:
                        seen = n
                        audio = np.memmap(raw, dtype=np.float32, mode="r", shape=(n,))
                        for lo, hi in settled_regions(audio):
                            if (lo, hi) not in chunks:
                                chunks[lo, hi] = pool.submit(t.region_chunks, audio, lo, hi, self.memo)
                    self._decode_ready(pool, chunks, sent, workers)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

    def _decode_ready(self, pool, chunks: dict, sent: set, workers: int) -> None:
        """Send the speech of finished regions to the recognizers, in order."""
        from clipmaker import transcribe as t

        ready = []
        for region in sorted(chunks):
            if not chunks[region].done():
                break
            ready.append(region)
        if self.language is None:
            speech = [c for r in ready for c in chunks[r].result()][:-1]  # the last may still be a blip
            speech = t.drop_blips(speech)
            if sum(len(s) for _, s in speech) < t.LID_SECONDS * t.SAMPLE_RATE:
                return
            self.language = t.remembered_language(speech, t.default_whisper(), self.memo) or None
            if self.language is None:
                self.prescan = True  # unknown language: leave the recognition to `transcribe`
        if self.prescan:
            return
        engine = t.choose_engine(self.language, t.default_whisper(), self.selection_only)
        for region in ready:
            if region not in sent:
                sent.add(region)
                for chunk in chunks[region].result():
                    pool.submit(self._decode, chunk, engine, t._recognizer_threads(workers))

    def _decode(self, chunk, engine: str, threads: int) -> None:
        from clipmaker import transcribe as t

        spec = (engine, self.language, threads)
        rec = self.memo.recognizer(*spec, load=lambda: t._recognizer(*spec))
        try:
            t.decode_chunk(rec[0], chunk, engine, self.language, self.memo)
        finally:
            self.memo.give_back(*spec, loaded=rec)
