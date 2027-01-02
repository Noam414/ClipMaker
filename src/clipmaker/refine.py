"""Optional refine pass (D-049): re-transcribe only the selected clips with a stronger model.

The main transcription stays fast (Moonshine, D-016/D-047). When `CLIPMAKER_REFINE` names a
faster-whisper model (e.g. "small.en"), each chosen clip's audio is transcribed again with it
and its words, which carry real word timestamps, replace the transcript's words inside the
clip. Cost is bounded by the clips (max_clips x <= 60 s, 90 s when long clips are asked for), not by the input's length.
Off by default; faster-whisper is an optional dependency (`pip install ".[refine]"`).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

PAD_S = 0.3  # audio decoded around each clip, so its first and last words are whole
OVERLAP_S = 0.05  # a new word must reach this far into the clip to be kept


DEFAULT_MODEL = "small.en"  # D-047: WER 0.038 and word times within ~0.04 s on long_talk


def refine_model(override: str | bool | None = None) -> str | None:
    """The model for the refine pass: a per-job choice (`True` = the configured or default
    model, `False` = off) wins over `CLIPMAKER_REFINE`. Without either, accurate captions are
    the default wherever faster-whisper is installed (D-064); `CLIPMAKER_REFINE=0` turns that off."""
    value = os.environ.get("CLIPMAKER_REFINE", "").strip()
    off = value.lower() in ("0", "off", "false", "no")
    env = None if off or not value else value
    if override is False:
        return None
    if override is True:
        return env or DEFAULT_MODEL
    if override:
        return override
    if off:
        return None
    return env or (DEFAULT_MODEL if available() else None)


def available() -> bool:
    """Whether the optional faster-whisper dependency is installed (the web toggle needs it)."""
    import importlib.util
    return importlib.util.find_spec("faster_whisper") is not None


def usable_for(model: str, language: str | None) -> bool:
    """English-only Whisper models (".en") can't refine other languages (e.g. Hebrew)."""
    return not (model.endswith(".en") and language not in (None, "en"))


_MODELS: dict[str, object] = {}  # model name -> loaded WhisperModel, kept for the process
_MODELS_LOCK = threading.Lock()


def refine_parallelism() -> tuple[int, int]:
    """(clips refined at once, threads each). Measured on 4 cores (long_talk, 5 clips of 28 s,
    small.en): 1 x 4 threads 15.2 s, 4 x 1 10.8 s, 2 x 2 9.3 s. `CLIPMAKER_REFINE_WORKERS`
    overrides the number of clips at once."""
    cores = max(1, min(8, os.cpu_count() or 1))
    env = os.environ.get("CLIPMAKER_REFINE_WORKERS", "").strip()
    workers = int(env) if env.isdigit() and int(env) > 0 else max(1, cores // 2)
    workers = min(workers, cores)
    return workers, max(1, cores // workers)


def whisper_model(model_name: str):
    """The faster-whisper model, loaded once per process (a warm load still costs ~1.2 s, a
    cold one ~10 s) with one worker per clip refined at once; None without faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.warning("CLIPMAKER_REFINE is set but faster-whisper isn't installed; skipping the refine pass")
        return None
    with _MODELS_LOCK:
        if model_name not in _MODELS:
            workers, threads = refine_parallelism()
            _MODELS[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8",
                                               cpu_threads=threads, num_workers=workers)
        return _MODELS[model_name]


def preload(model: str | bool | None = None, language: str | None = None) -> threading.Thread | None:
    """Load the refine model in the background (while the main transcription runs), so the
    first clip's refine doesn't wait for it. Errors are left for the refine pass to report."""
    name = refine_model(model)
    if not name or not available() or (language and not usable_for(name, language)):
        return None

    def load() -> None:
        from clipmaker.pipeline import REFINE_NICE, lower_thread_priority

        # the model's threads start from this one and keep its priority: refining yields to
        # the best clip's planning and encoding (D-072)
        lower_thread_priority(REFINE_NICE)
        try:
            whisper_model(name)
        except Exception:  # reported again, with the clip, when the refine pass loads it
            log.debug("refine model preload failed", exc_info=True)
    t = threading.Thread(target=load, name="refine-preload", daemon=True)
    t.start()
    return t


def faster_whisper_words(model_name: str, language: str | None):
    """A function (samples, offset) -> [{start, end, word}] backed by faster-whisper, or None.
    Safe to call from several threads at once: each call takes one of the model's workers."""
    model = whisper_model(model_name)
    if model is None:
        return None

    def run(samples, offset: float) -> list[dict]:
        segs, _ = model.transcribe(samples, language=language, beam_size=1, word_timestamps=True,
                                   vad_filter=False, condition_on_previous_text=False)
        return [{"start": round(offset + w.start, 3), "end": round(offset + w.end, 3),
                 "word": w.word.strip()} for s in segs for w in (s.words or []) if w.word.strip()]
    return run


def merge_words(segments: list[dict], start: float, end: float, words: list[dict]) -> None:
    """Replace the words of `segments` (in place) whose middle lies in [start, end) with the
    `words` that overlap [start, end) (a first word may start just before the clip, as
    sentence starts are VAD times); each goes to the segment holding its middle (else the
    nearest)."""
    if not segments:
        return
    def mid(w):
        return (w["start"] + w["end"]) / 2
    for seg in segments:
        seg["words"] = [w for w in seg["words"] if not start <= mid(w) < end]
    for w in words:
        if w["end"] <= start + OVERLAP_S or w["start"] >= end - OVERLAP_S:
            continue
        m = mid(w)
        seg = min(segments, key=lambda s: 0.0 if s["start"] <= m <= s["end"]
                  else min(abs(s["start"] - m), abs(s["end"] - m)))
        seg["words"].append({**w, "exact": True})  # real word times: fillers may be cut (D-051)
    for seg in segments:
        seg["words"].sort(key=lambda w: w["start"])
        if seg["words"]:
            seg["text"] = " ".join(w["word"] for w in seg["words"])


class ClipRefiner:
    """Refines one clip at a time, from any thread (M10: each clip is refined by its own worker
    as soon as the clips are chosen). Only the clip's own audio is decoded. Merging the words
    into the shared transcript is locked; `snapshot()` copies the segments under the same lock."""

    def __init__(self, input_path: str | Path | None, transcript: dict, model: str | bool | None = None,
                 words_fn=None, audio_of=None):
        """`audio_of(clip)` -> (file, its start time in the source) when each clip has its own
        file (D-076); otherwise every clip's audio comes from `input_path`."""
        self.audio_of = audio_of or (lambda clip: (Path(input_path), 0.0))
        self.transcript = transcript
        self.name = refine_model(model)
        self.lock = threading.Lock()
        self._fn, self._fn_lock, self.done = words_fn, threading.Lock(), []
        self.usable = bool(words_fn or self.name)
        if words_fn is None and self.name and not usable_for(self.name, transcript.get("language")):
            log.warning("refine model %s is English-only; skipping the refine pass for %s",
                        self.name, transcript.get("language"))
            self.usable = False

    def words_fn(self):
        with self._fn_lock:  # loaded once, by the first clip that needs it
            if self._fn is None and self.usable:
                self._fn = faster_whisper_words(self.name, self.transcript.get("language"))
                self.usable = self._fn is not None
            return self._fn

    def __call__(self, clip: dict) -> bool:
        """Refine `clip` (its words in the transcript and its text). False when refine is off."""
        fn = self.words_fn()
        if fn is None:
            return False
        from clipmaker.transcribe import load_audio_range

        path, off = self.audio_of(clip)
        samples, a = load_audio_range(path, max(0.0, clip["start"] - off - PAD_S), clip["end"] - off + PAD_S)
        words = fn(samples, a + off)
        inside = [w["word"] for w in words
                  if w["end"] > clip["start"] + OVERLAP_S and w["start"] < clip["end"] - OVERLAP_S]
        with self.lock:
            merge_words(self.transcript["segments"], clip["start"], clip["end"], words)
            if inside:
                clip["text"] = " ".join(inside)
            self.done.append([clip["start"], clip["end"]])
            self.transcript["refined"] = sorted(self.done)
        return True

    def snapshot(self) -> list[dict]:
        with self.lock:
            return [{**s, "words": list(s["words"])} for s in self.transcript["segments"]]

    def summary(self) -> dict | None:
        return {"model": self.name or "custom", "clips": len(self.done)} if self.done else None


def refine_clips(input_path: str | Path, transcript: dict, clips: list[dict],
                 words_fn=None, model: str | bool | None = None, on_clip=None) -> dict | None:
    """Run the refine pass over `clips`, one after another (updates `transcript` and each
    clip's text in place). `on_clip(clip)` is called after each one. Returns a summary for
    clips.json, or None when it is off or unavailable."""
    if not clips or (words_fn is None and not refine_model(model)):
        return None
    refiner = ClipRefiner(input_path, transcript, model, words_fn)
    for clip in clips:
        if not refiner(clip):
            return None
        if on_clip:
            on_clip(clip)
    return refiner.summary()
