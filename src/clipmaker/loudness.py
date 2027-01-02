"""Even loudness on every clip (D-083): measure the kept audio once, then one constant gain.

A constant gain keeps the speaker's own dynamics; ffmpeg's one-pass `loudnorm` moves the
level all the time, which can be heard as pumping. A limiter catches the few peaks the gain
would push over the ceiling. Turn it off with `CLIPMAKER_LOUDNESS=off`.
"""
from __future__ import annotations

import logging
import math
import os
import re
import subprocess
from pathlib import Path

from clipmaker.media import require_tool

log = logging.getLogger(__name__)

TARGET_LUFS = -14.0  # what YouTube, TikTok and Reels play at, roughly
PEAK_DB = -1.5       # sample-peak ceiling; leaves room for the AAC encoder
MAX_GAIN_DB = 20.0   # a near-silent clip isn't blown up into noise
MIN_CHANGE_DB = 0.5  # nobody hears less
SILENCE_LUFS = -60.0

_INTEGRATED = re.compile(r"^\s*I:\s*(-?[\d.]+|-?inf|nan) LUFS", re.MULTILINE)


def target() -> float | None:
    """`CLIPMAKER_LOUDNESS`: a level in LUFS (default -14), or "off"."""
    raw = os.environ.get("CLIPMAKER_LOUDNESS", "").strip().lower()
    if raw in ("off", "0", "no", "false"):
        return None
    try:
        return min(-5.0, max(-40.0, float(raw))) if raw else TARGET_LUFS
    except ValueError:
        return TARGET_LUFS


def measure(src: Path, start: float, ranges: list[list[float]]) -> float | None:
    """Integrated loudness (EBU R128, LUFS) of the source-time `ranges`; `start` is where the
    clip begins. None without audio or when it is silent."""
    keep = "+".join(f"between(t,{a - start:.3f},{b - start:.3f})" for a, b in ranges)
    proc = subprocess.run(
        [require_tool("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-ss", f"{start:.3f}",
         "-t", f"{max(b for _, b in ranges) - start:.3f}", "-i", str(src), "-vn", "-sn",
         "-af", f"aselect='{keep}',asetpts=N/SR/TB,ebur128", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace")
    found = _INTEGRATED.findall(proc.stderr) if proc.returncode == 0 else []
    if not found:  # no audio stream, or unreadable: the render itself will say so
        return None
    value = float(found[-1])
    return value if math.isfinite(value) and value > SILENCE_LUFS else None


def gain_filter(src: Path, start: float, ranges: list[list[float]]) -> str | None:
    """The ffmpeg audio filter that brings the clip to the target, or None to leave it alone."""
    wanted = target()
    level = measure(src, start, ranges) if wanted is not None else None
    if level is None:
        return None
    gain = min(MAX_GAIN_DB, wanted - level)
    if abs(gain) < MIN_CHANGE_DB:
        return None
    log.info("clip loudness %.1f LUFS, gain %+.1f dB", level, gain)
    limit = 10 ** (PEAK_DB / 20)
    # level=0: without it the limiter turns everything up to its ceiling again
    return f"volume={gain:.2f}dB,alimiter=limit={limit:.4f}:level=0:attack=5:release=50"
