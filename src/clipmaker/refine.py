"""Optional refine pass (D-049): re-transcribe only the selected clips with a stronger model.

The main transcription stays fast (Moonshine, D-016/D-047). When `CLIPMAKER_REFINE` names a
faster-whisper model (e.g. "small.en"), each chosen clip's audio is transcribed again with it
and its words, which carry real word timestamps, replace the transcript's words inside the
clip. Cost is bounded by the clips (max_clips x <= 60 s), not by the input's length.
Off by default; faster-whisper is an optional dependency (`pip install ".[refine]"`).
"""
from __future__ import annotations

import logging
import os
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


def faster_whisper_words(model_name: str, language: str | None):
    """A function (samples, offset) -> [{start, end, word}] backed by faster-whisper, or None."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.warning("CLIPMAKER_REFINE is set but faster-whisper isn't installed; skipping the refine pass")
        return None
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         cpu_threads=max(1, min(4, os.cpu_count() or 1)))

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


def refine_clips(input_path: str | Path, transcript: dict, clips: list[dict],
                 words_fn=None, model: str | bool | None = None, on_clip=None) -> dict | None:
    """Run the refine pass over `clips` (updates `transcript` and each clip's text in place).
    `on_clip(clip)` is called after each one, so it can be rendered while the next is refined.
    Returns a summary for clips.json, or None when it is off or unavailable."""
    name = refine_model(model)
    if not clips or (words_fn is None and not name):
        return None
    if words_fn is None and not usable_for(name, transcript.get("language")):
        log.warning("refine model %s is English-only; skipping the refine pass for %s",
                    name, transcript.get("language"))
        return None
    from clipmaker.transcribe import SAMPLE_RATE, clipped, load_audio

    words_fn = words_fn or faster_whisper_words(name, transcript.get("language"))
    if words_fn is None:
        return None
    audio = load_audio(input_path)
    segments = transcript["segments"]
    for clip in clips:
        a = max(0.0, clip["start"] - PAD_S)
        b = min(len(audio) / SAMPLE_RATE, clip["end"] + PAD_S)
        words = words_fn(clipped(audio[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)]), a)
        merge_words(segments, clip["start"], clip["end"], words)
        inside = [w["word"] for w in words
                  if w["end"] > clip["start"] + OVERLAP_S and w["start"] < clip["end"] - OVERLAP_S]
        if inside:
            clip["text"] = " ".join(inside)
        if on_clip:
            on_clip(clip)
    transcript["refined"] = [[c["start"], c["end"]] for c in clips]
    return {"model": name or "custom", "clips": len(clips)}
