"""Audio of YouTube/Twitch links, kept for a while (L7, D-086): the same video pasted again
skips the download, and with it the transcription (`transcript_cache` is keyed by the audio).

The link is still extracted every time, so a video that was removed or made private since is
refused as usual and no signed URL is ever stored. Entries live in `<cache_dir>/link_audio/`,
expire like transcripts do (`CLIPMAKER_TRANSCRIPT_CACHE_HOURS`), and the least recently saved
ones go first when they take more than `CLIPMAKER_LINK_CACHE_GB` (default 2, 0 = off) or when
the server runs low on disk (`cleanup.make_room`)."""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from clipmaker.transcript_cache import ttl_hours

log = logging.getLogger(__name__)
DEFAULT_GB = 2.0


def max_bytes() -> int:
    raw = os.environ.get("CLIPMAKER_LINK_CACHE_GB", "").strip()
    try:
        return int(max(float(raw) if raw else DEFAULT_GB, 0.0) * 1024 ** 3)
    except ValueError:
        return 0


def enabled() -> bool:
    return max_bytes() > 0 and ttl_hours() > 0


def cache_dir() -> Path:
    from clipmaker.config import get_settings

    return get_settings().cache_dir / "link_audio"


def key_of(info: dict) -> str | None:
    """The cache key of an extracted link, or None when the video can't be told apart from
    others. The duration is part of it: a Twitch VOD can be cut after it was published."""
    from clipmaker.platforms import AUDIO_FORMAT

    site, vid, duration = info.get("extractor"), info.get("id"), info.get("duration")
    if not (site and vid and duration):
        return None
    return hashlib.sha256(f"{site}|{vid}|{float(duration):.0f}|{AUDIO_FORMAT}".encode()).hexdigest()


def _place(src: Path, dest: Path) -> None:
    """`dest` with the content of `src`, appearing at once: a hard link (no copy, no extra
    disk) where the file system allows it. Nothing ever writes into these files."""
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=".cache-", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        tmp.unlink()
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _entries() -> list[tuple[float, int, Path]]:
    """(saved at, size, path), oldest first."""
    out = []
    for p in cache_dir().glob("*"):
        try:
            st = p.stat()
        except OSError:
            continue
        out.append((st.st_mtime, st.st_size, p))
    return sorted(out)


def load(info: dict, dest_dir: Path) -> Path | None:
    """The link's audio placed in `dest_dir`, or None. Never raises for a broken cache."""
    key = key_of(info) if enabled() else None
    if key is None:
        return None
    try:
        prune()
        hit = next(iter(cache_dir().glob(f"{key}.*")), None)
        if hit is None:
            return None
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"audio{hit.suffix}"
        _place(hit, out)
        return out
    except OSError as exc:
        log.warning("link audio cache: can't read (%s)", exc)
        return None


def save(info: dict, audio: Path) -> None:
    key = key_of(info) if enabled() else None
    if key is None:
        return
    try:
        cache_dir().mkdir(parents=True, exist_ok=True)
        dest = cache_dir() / f"{key}{Path(audio).suffix}"
        _place(Path(audio), dest)
        os.utime(dest)  # yt-dlp may date the file by its upload
        prune()
    except OSError as exc:
        log.warning("link audio cache: can't write (%s)", exc)


def prune() -> int:
    """Delete expired entries, then the oldest ones over the size limit; returns how many."""
    cutoff, limit = time.time() - ttl_hours() * 3600, max_bytes()
    entries, n = _entries(), 0
    total = sum(size for _, size, _ in entries)
    for saved, size, path in entries:
        if saved >= cutoff and total <= limit:
            break
        path.unlink(missing_ok=True)
        total -= size
        n += 1
    return n


def clear() -> int:
    """Delete everything (the disk is nearly full); returns how many entries."""
    entries = _entries()
    for _, _, path in entries:
        path.unlink(missing_ok=True)
    return len(entries)
