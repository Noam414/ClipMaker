"""Transcript cache (M6, D-035): the same audio transcribed with the same settings is
read back from disk instead of being decoded again (a re-upload of one video with another
aspect ratio or layout, a retried job, the eval's extra passes).

Key: sha256 of the decoded 16 kHz audio samples + the transcription settings + a format
version. Entries live in `<cache_dir>/transcripts/<key>.json` and expire after
`CLIPMAKER_TRANSCRIPT_CACHE_HOURS` (default: `CLIPMAKER_RETENTION_HOURS` when that is set,
so a public server forgets transcripts together with the projects, else 7 days;
0 turns the cache off).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

FORMAT = 2  # 2: isolated blips dropped (D-043). Bump when the transcript format or the ASR pipeline changes its output
DEFAULT_HOURS = 168.0


def ttl_hours() -> float:
    raw = os.environ.get("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "").strip()
    if not raw:
        raw = os.environ.get("CLIPMAKER_RETENTION_HOURS", "").strip()
        if not raw or _num(raw) <= 0:
            return DEFAULT_HOURS
    return max(_num(raw), 0.0)


def _num(raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        return 0.0


def cache_dir() -> Path:
    from clipmaker.config import get_settings

    return get_settings().cache_dir / "transcripts"


def cache_key(samples, settings: dict) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"format": FORMAT, **settings}, sort_keys=True).encode())
    h.update(memoryview(samples).cast("B"))
    return h.hexdigest()


def load(key: str) -> dict | None:
    hours = ttl_hours()
    if hours <= 0:
        return None
    path = cache_dir() / f"{key}.json"
    try:
        if time.time() - path.stat().st_mtime > hours * 3600:
            path.unlink(missing_ok=True)
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:  # a broken entry is a miss, never a failed job
        log.warning("transcript cache: unreadable %s (%s)", path.name, exc)
        return None


def save(key: str, data: dict) -> None:
    hours = ttl_hours()
    if hours <= 0:
        return
    d = cache_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=key, suffix=".part")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, d / f"{key}.json")
        prune(hours)
    except OSError as exc:
        log.warning("transcript cache: can't write (%s)", exc)


def prune(hours: float | None = None) -> int:
    """Delete expired entries; returns how many were removed."""
    hours = ttl_hours() if hours is None else hours
    d = cache_dir()
    if not d.is_dir():
        return 0
    cutoff = time.time() - hours * 3600
    n = 0
    for p in d.glob("*.json"):
        try:
            if hours <= 0 or p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            pass
    return n
