"""YouTube's own captions, used only to choose *where* a video's clips are (D-075, D-076).

A link's captions arrive in about a second, while downloading and transcribing an hour of
audio takes about a minute. Their words never reach a clip: each chosen clip's section is
transcribed by our own engines, which also set its exact start and end (`snap_clip`).

Auto-generated captions carry a start time per word but mostly no punctuation, so sentences
are approximated by phrases: runs of words without a pause, cut at their widest pause when
they are long. Anything doubtful (no captions in the video's language, only a translation,
large uncaptioned parts) returns None and the caller transcribes the audio as usual.
"""
from __future__ import annotations

import json
import logging
import os
import re

from clipmaker.segment import (CLEAN_CUT_GAP_S, MAX_CLIP_S, MIN_CLIP_S, PAUSE_SPLIT_S, SENTENCE_END,
                               Sentence, split_sentences)

log = logging.getLogger(__name__)

SOURCE = "youtube"            # `source` of every caption word; never present in a finished clip
SECTION_PAD_S = 4.0           # video fetched around each clip, so a sentence that runs over still fits
MIN_WORDS = 20
MIN_COVERAGE = 0.8            # captioned share of the video below which the audio is transcribed instead
COVERAGE_GAP_S = 10.0         # shorter uncaptioned stretches are ordinary pauses
MAX_PHRASE_S = 12.0           # longer unpunctuated runs are cut at their widest pause
PHRASE_EDGE_S = 2.0           # ... but not this close to their ends
EDGE_S = 0.4                  # speech this close to a section's cut may be half a sentence
UNCLEAN_COST_S = 2.0          # a boundary without a pause counts as this many seconds of distance
UNFINISHED_COST_S = 4.0       # ... and one at a mere pause inside a sentence (no . ? !) as this many


def enabled() -> bool:
    return os.environ.get("CLIPMAKER_YT_CAPTIONS", "1").strip().lower() not in ("0", "false", "no", "off")


def base_language(code: str | None) -> str | None:
    """'en-US' / 'en-orig' -> 'en'; YouTube's old code for Hebrew, 'iw' -> 'he'."""
    base = re.split(r"[-_]", (code or "").strip().lower())[0]
    return {"iw": "he"}.get(base, base) or None


def pick_track(info: dict, language: str | None = None) -> tuple[str, str] | None:
    """(kind, key) of the captions in the language spoken in the video, from yt-dlp's info:
    'uploaded' ones first, else 'auto'. Never a machine translation. None when there are
    none, or when `language` (the user's choice) says something else is spoken."""
    def has_json3(entries) -> bool:
        return any(e.get("ext") == "json3" and "tlang=" not in (e.get("url") or "") for e in entries or [])

    auto = {k: v for k, v in (info.get("automatic_captions") or {}).items() if has_json3(v)}
    uploaded = {k: v for k, v in (info.get("subtitles") or {}).items() if has_json3(v)}
    originals = [k for k in auto if k.endswith("-orig")]
    spoken = base_language(info.get("language")) or (base_language(originals[0]) if originals else None)
    if spoken is None or (language and base_language(language) != spoken):
        return None
    for kind, tracks in (("uploaded", uploaded), ("auto", auto)):
        keys = [k for k in tracks if base_language(k) == spoken]
        if keys:
            return kind, min(keys, key=lambda k: (not k.endswith("-orig"), len(k), k))
    return None


_NOISE = re.compile(r"\[[^\]]*\]|\([^)]*\)|>>+|[♪♫\u200b-\u200f\u202a-\u202e\ufeff]")


def parse_json3(data: dict) -> list[dict]:
    """Words [{start, end, word, source}] of a json3 track. YouTube gives word starts only (or,
    for uploaded captions, a line's start and length): ends are estimated from the word's
    length, never past the next word."""
    from clipmaker.transcribe import spread_words

    raw: list[tuple[float, float | None, str]] = []  # (start, known end, word)
    events = [e for e in data.get("events") or [] if e.get("segs")]
    for e in events:
        t0 = float(e.get("tStartMs") or 0) / 1000
        length = float(e.get("dDurationMs") or 0) / 1000
        segs = [(t0 + float(s.get("tOffsetMs") or 0) / 1000, s.get("utf8") or "") for s in e["segs"]]
        if len(segs) == 1 or all(t == t0 for t, _ in segs):  # a whole line at once
            text = " ".join(_NOISE.sub(" ", "".join(s for _, s in segs)).split())
            if len(text.split()) > 1:
                raw += [(w.start, w.end, w.word) for w in spread_words(text, t0, t0 + max(length, 0.1))]
            elif text:
                raw.append((t0, None, text))
            continue
        for t, s in segs:
            raw += [(t, None, w) for w in _NOISE.sub(" ", s).split()]
    raw.sort(key=lambda r: r[0])
    words = []
    for i, (start, end, word) in enumerate(raw):
        end = end if end is not None else start + 0.2 + 0.08 * len(word)
        if i + 1 < len(raw):
            end = min(end, raw[i + 1][0])
        words.append({"start": round(start, 3), "end": round(max(end, start), 3), "word": word, "source": SOURCE})
    return words


def _split_long(words: list[dict]) -> list[list[dict]]:
    """Cut a run longer than MAX_PHRASE_S at its widest pause, repeatedly."""
    out, todo = [], [words]
    while todo:
        run = todo.pop()
        a, b = run[0]["start"], run[-1]["end"]
        cuts = [i for i in range(1, len(run))
                if run[i]["start"] - a >= PHRASE_EDGE_S and b - run[i]["start"] >= PHRASE_EDGE_S]
        if b - a <= MAX_PHRASE_S or not cuts:
            out.append(run)
            continue
        i = max(cuts, key=lambda i: run[i]["start"] - run[i - 1]["end"])
        todo += [run[i:], run[:i]]
    return out


def phrase_segments(words: list[dict]) -> list[dict]:
    """Transcript segments whose sentences (`segment.split_sentences`) are the phrases. In
    unpunctuated captions every phrase gets a final period: nobody ever sees this text."""
    runs: list[list[dict]] = []
    for w in words:
        if runs and w["start"] - runs[-1][-1]["end"] < PAUSE_SPLIT_S:
            runs[-1].append(w)
        else:
            runs.append([w])
    ends = sum(w["word"].endswith(SENTENCE_END) for w in words)
    if ends * 40 < len(words):
        runs = [[*p[:-1], {**p[-1], "word": p[-1]["word"].rstrip(".,") + "."}]
                for r in runs for p in _split_long(r)]
    return [{"start": r[0]["start"], "end": r[-1]["end"], "text": " ".join(w["word"] for w in r),
             "words": r, "source": SOURCE} for r in runs]


def coverage(words: list[dict], duration: float) -> float:
    """Share of the video that is captioned; pauses up to COVERAGE_GAP_S count as captioned.
    (How much *speech* is captioned can't be known without the audio, so a video with long
    music or silence also lands on the audio path: slower, never worse.)"""
    if duration <= 0:
        return 0.0
    missing, last = 0.0, 0.0
    for start, end in [(w["start"], w["end"]) for w in words] + [(duration, duration)]:
        if start - last > COVERAGE_GAP_S:
            missing += start - last
        last = max(last, end)
    return max(0.0, 1.0 - missing / duration)


def selection_from(data: dict, kind: str, key: str, duration: float) -> dict | None:
    """What `run_pipeline(selection=...)` takes, or None when the captions are too thin."""
    words = parse_json3(data)
    share = coverage(words, duration)
    if len(words) < MIN_WORDS or share < MIN_COVERAGE:
        log.info("YouTube captions not used: %d words, %.0f%% of the video", len(words), 100 * share)
        return None
    return {"source": "youtube_captions", "kind": kind, "duration": float(duration),
            "language": base_language(key), "coverage": round(share, 3), "segments": phrase_segments(words)}


def fetch_selection(link, dest_dir, language: str | None = None, config=None) -> dict | None:
    """The captions of an extracted link (`platforms.LinkInfo`) as a selection transcript, or
    None when the audio has to be transcribed. Never raises for a failed download."""
    from clipmaker.platforms import fetch_subtitles

    track, duration = pick_track(link.data, language), float(link.data.get("duration") or 0)
    if not enabled() or track is None or duration <= 0:
        return None
    try:
        path = fetch_subtitles(link, *track, dest_dir, config)
        return selection_from(json.loads(path.read_text(encoding="utf-8")), *track, duration)
    except Exception:
        log.warning("YouTube captions could not be read; transcribing the audio instead", exc_info=True)
        return None


# ------------------------------------------------------------ exact cut from our own words
def clip_limits(clips: list[dict], duration: float) -> dict[str, tuple[float, float]]:
    """clip id -> how far its boundaries may move: up to halfway to the neighbouring clip, so
    clips never overlap and each keeps its own words."""
    ordered = sorted(clips, key=lambda c: c["start"])
    out = {}
    for i, c in enumerate(ordered):
        lo = (ordered[i - 1]["end"] + c["start"]) / 2 if i else 0.0
        hi = (c["end"] + ordered[i + 1]["start"]) / 2 if i + 1 < len(ordered) else max(duration, c["end"])
        out[c["id"]] = (lo, hi)
    return out


def snap_clip(start: float, end: float, segments: list[dict], section: tuple[float, float],
              limits: tuple[float, float], duration: float,
              length: tuple[float, float] = (MIN_CLIP_S, MAX_CLIP_S)) -> tuple[float, float]:
    """The run of our whole sentences closest to [start, end], preferring edges in a real
    pause and at the end of a finished sentence. `segments` are our words for the `section` (source times). Sentences the section
    cuts through can't start or end a clip. `length`: the shortest and longest clip wanted."""
    sentences: list[Sentence] = split_sentences(segments)
    if not sentences:
        raise ValueError("No speech was found in this part of the video.")
    lo, hi = limits
    n = len(sentences)
    tol = 0.05
    starts = [(i, s.start) for i, s in enumerate(sentences) if s.start >= lo - tol
              and (section[0] <= 0.05 or s.start - section[0] >= EDGE_S)]
    ends = [(j, s.end) for j, s in enumerate(sentences) if s.end <= hi + tol
            and (section[1] >= duration - 0.05 or section[1] - s.end >= EDGE_S)]

    def cost(i: int, a: float, j: int, b: float) -> float:
        clean_a = i == 0 or a - sentences[i - 1].end >= CLEAN_CUT_GAP_S
        clean_b = j == n - 1 or sentences[j + 1].start - b >= CLEAN_CUT_GAP_S
        whole_a = i == 0 or sentences[i - 1].text.endswith(SENTENCE_END)
        whole_b = sentences[j].text.endswith(SENTENCE_END)
        return (abs(a - start) + abs(b - end) + UNCLEAN_COST_S * ((not clean_a) + (not clean_b))
                + UNFINISHED_COST_S * ((not whole_a) + (not whole_b)))

    # a short video's only clip may itself be shorter than the minimum
    for shortest in (min(length[0], end - start), 5.0):
        runs = [(cost(i, a, j, b), a, b) for i, a in starts for j, b in ends
                if i <= j and shortest <= b - a <= length[1]]
        if runs:
            _, a, b = min(runs)
            return round(max(a, 0.0), 3), round(b, 3)
    # one endless sentence: whole words inside the chosen range
    words = [w for s in segments for w in s["words"] if w["end"] > max(start, lo) and w["start"] < min(end, hi)]
    if not words:
        raise ValueError("No speech was found in this part of the video.")
    return round(words[0]["start"], 3), round(words[-1]["end"], 3)


def trim_segments(segments: list[dict], lo: float, hi: float) -> list[dict]:
    """`segments` cut to the words whose middle lies in [lo, hi)."""
    out = []
    for s in segments:
        words = [w for w in s["words"] if lo <= (w["start"] + w["end"]) / 2 < hi]
        if len(words) == len(s["words"]):
            out.append({**s, "words": words})
        elif words:
            out.append({**s, "start": max(s["start"], words[0]["start"]), "end": min(s["end"], words[-1]["end"]),
                        "text": " ".join(w["word"] for w in words), "words": words})
    return out
