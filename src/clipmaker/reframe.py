"""Speaker-following 9:16 reframing on CPU.

1. Sample low-resolution frames of the clip's source range (a few per second).
2. Find the subject in each frame: YuNet faces (OpenCV, MIT model) first; if the
   detector finds no face anywhere in the clip, fall back to the largest skin-coloured
   region. With two or more people: frame them together if they fit in the crop,
   otherwise follow the active speaker (most lower-face motion, with hysteresis).
3. Move the camera like an editor (D-084), separately for each shot: hold still, make a short
   eased move or a cut when the subject leaves the centre. A subject that keeps moving is
   followed along a path smoothed with a zero-lag Gaussian, clamped to the frame, with the
   subject box kept inside the crop.
4. Simplify the path to keyframes; ffmpeg's crop filter follows them through a
   piecewise-linear expression.
5. Split screen (`layout="split"`, D-032): when two people don't fit one crop, each gets
   a 1080x960 panel (stacked) with its own smoothed path along x, instead of cutting
   between them.
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from clipmaker.media import MediaError, expr_sum, require_tool
from clipmaker.render import OUT_H, OUT_W, Crop

log = logging.getLogger(__name__)

SAMPLE_FPS = 4.0
ANALYSIS_W = 480
# D-066: a second, sharper look when the first one finds faces missing or tiny (a wide studio
# shot of a 1440p source: ~100 px faces are ~19 px at 480 wide, where YuNet misses many).
DETAIL_W = 960
SMALL_FACE_PX = 28  # median face height (analysis pixels) below which faces count as tiny
SMOOTH_SIGMA_S = 0.5
FACE_MIN_SHARE = 0.2  # share of samples with a YuNet face needed to trust faces only


@dataclass(frozen=True)
class Box:
    cx: float
    cy: float
    w: float
    h: float


def sample_size(src_w: int, src_h: int, width: int = ANALYSIS_W) -> tuple[int, int]:
    """(width, height) of analysis frames: at most `width` wide, even numbers."""
    scale = min(1.0, width / src_w)
    return int(round(src_w * scale / 2) * 2), int(round(src_h * scale / 2) * 2)


def split_frames(data: bytes, w: int, h: int, start: float, fps: float = SAMPLE_FPS) -> tuple[list[float], list[np.ndarray]]:
    """(source times, frames) of raw bgr24 `data` sampled at `fps` from `start`."""
    size = w * h * 3
    n = len(data) // size
    return ([start + (i + 0.5) / fps for i in range(n)],
            [np.frombuffer(data, np.uint8, size, i * size).reshape(h, w, 3) for i in range(n)])


def scan_clip(src: Path, start: float, end: float, src_w: int, src_h: int,
              duration: float | None = None, whole: bool = False) -> tuple[list[float], tuple]:
    """Scene cuts around [start, end) and its `sample_frames`, from a single decode (D-082).

    The same results as `scenes.detect_scene_cuts_in` (or, with `whole`,
    `scenes.detect_scene_cuts` on the whole file) plus `sample_frames`, which decode the
    clip twice."""
    from clipmaker.scenes import ANALYSIS_DECODE, padded_ranges, parse_scdet, scdet_filter

    ffmpeg = require_tool("ffmpeg")
    a, b = (0.0, None) if whole else padded_ranges([(start, end)], duration)[0]
    w, h = sample_size(src_w, src_h)
    lead = start - a
    seek = (["-ss", f"{a:.3f}"] if a > 0 else []) + (["-t", f"{b - a:.3f}"] if b is not None else [])
    graph = (f"[0:v]split[s][f];[s]{scdet_filter()}[scenes];"
             f"[f]trim=start={lead:.3f}:end={lead + end - start:.3f},setpts=PTS-{lead:.3f}/TB,"
             f"fps={SAMPLE_FPS},scale={w}:{h}[frames]")
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", *ANALYSIS_DECODE, *seek, "-i", str(src), "-filter_complex", graph,
         "-map", "[scenes]", "-f", "null", "-", "-map", "[frames]", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        capture_output=True)
    log_text = proc.stderr.decode(errors="replace")
    if proc.returncode != 0:
        raise MediaError(f"clip analysis failed: {log_text.strip()[-300:]}")
    times, frames = split_frames(proc.stdout, w, h, start)
    return [round(t + a, 3) for t in parse_scdet(log_text)], (times, frames, w / src_w)


def sample_frames(src: Path, start: float, end: float, src_w: int, src_h: int,
                  fps: float = SAMPLE_FPS, width: int = ANALYSIS_W) -> tuple[list[float], list[np.ndarray], float]:
    """Return (source times, BGR frames, scale) for [start, end) at `fps`, downscaled to `width`."""
    ffmpeg = require_tool("ffmpeg")
    w, h = sample_size(src_w, src_h, width)
    from clipmaker.scenes import ANALYSIS_DECODE

    cmd = [ffmpeg, "-v", "error", *ANALYSIS_DECODE, "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
           "-vf", f"fps={fps},scale={w}:{h}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(f"frame sampling failed: {proc.stderr.decode(errors='replace')[-300:]}")
    times, frames = split_frames(proc.stdout, w, h, start, fps)
    return times, frames, w / src_w


class FaceDetector:
    """YuNet via cv2.FaceDetectorYN; unavailable (returns []) if OpenCV or the model is missing."""

    def __init__(self) -> None:
        self._det = None
        try:
            import cv2

            from clipmaker.models import yunet

            self._det = cv2.FaceDetectorYN.create(str(yunet()), "", (320, 320), 0.7, 0.3, 50)
        except Exception as exc:  # no network, no OpenCV: skin fallback only
            log.warning("face detector unavailable, using skin-colour fallback: %s", exc)

    @property
    def available(self) -> bool:
        return self._det is not None

    def detect(self, frame: np.ndarray) -> list[Box]:
        if self._det is None:
            return []
        h, w = frame.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(frame)
        if faces is None:
            return []
        return [Box(f[0] + f[2] / 2, f[1] + f[3] / 2, f[2], f[3]) for f in faces]


def skin_box(frame: np.ndarray, min_share: float = 0.005) -> Box | None:
    """Bounding box of the largest skin-coloured blob (YCrCb thresholds), or None."""
    f = frame.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128
    cb = (b - y) * 0.564 + 128
    mask = (cr > 135) & (cr < 175) & (cb > 80) & (cb < 130) & (y > 60)
    if mask.mean() < min_share:
        return None
    try:
        import cv2

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y0, w, h = (float(v) for v in stats[i, :4])
    except ImportError:
        ys, xs = np.nonzero(mask)
        x, y0, w, h = float(xs.min()), float(ys.min()), float(xs.ptp() + 1), float(ys.ptp() + 1)
    return Box(x + w / 2, y0 + h / 2, w, h)


def face_tracks(faces: list[list[Box]], min_share: float = 0.25) -> list[list[Box | None]]:
    """Group per-frame faces into tracks by position (greedy nearest match).

    Returns only tracks present in at least `min_share` of frames, biggest first."""
    tracks: list[dict] = []
    for i, frame_faces in enumerate(faces):
        used: set[int] = set()
        for b in sorted(frame_faces, key=lambda f: -f.w * f.h):
            best, best_d = None, None
            for k, tr in enumerate(tracks):
                d = abs(tr["last"].cx - b.cx) + abs(tr["last"].cy - b.cy)
                if k not in used and d < max(b.w, b.h) and (best_d is None or d < best_d):
                    best, best_d = k, d
            if best is None:
                tracks.append({"boxes": {}, "last": b})
                best = len(tracks) - 1
            tracks[best]["boxes"][i] = b
            tracks[best]["last"] = b
            used.add(best)
    n = len(faces)
    keep = [t for t in tracks if n and len(t["boxes"]) / n >= min_share]
    keep.sort(key=lambda t: -np.mean([b.w * b.h for b in t["boxes"].values()]))
    return [[t["boxes"].get(i) for i in range(n)] for t in keep]


def mouth_activity(frames: list[np.ndarray], track: list[Box | None]) -> np.ndarray:
    """Mean absolute change of the lower-face region between consecutive samples."""
    out = np.zeros(len(frames))
    for i in range(1, len(frames)):
        b = track[i] or track[i - 1]
        if b is None:
            continue
        h, w = frames[i].shape[:2]
        x0, x1 = int(max(b.cx - 0.3 * b.w, 0)), int(min(b.cx + 0.3 * b.w, w))
        y0, y1 = int(max(b.cy + 0.1 * b.h, 0)), int(min(b.cy + 0.5 * b.h, h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        a = frames[i][y0:y1, x0:x1].astype(np.int16).mean(axis=2)
        p = frames[i - 1][y0:y1, x0:x1].astype(np.int16).mean(axis=2)
        out[i] = float(np.abs(a - p).mean())
    return out


def pick_speaker(activity: list[np.ndarray], fps: float = SAMPLE_FPS, window_s: float = 1.0,
                 margin: float = 1.5, hold_s: float = 0.75) -> list[int]:
    """Index of the active track per sample, with hysteresis: switch only when another
    track is clearly more active for `hold_s`; the switch is back-dated to when that began."""
    n = len(activity[0])
    k = max(1, int(round(window_s * fps)))
    smooth = [np.convolve(a, np.ones(k) / k, mode="same") for a in activity]
    cur = int(np.argmax([sm[: k + 1].sum() for sm in smooth]))
    out = [cur] * n
    run_start, run_who = None, None
    hold = max(1, int(round(hold_s * fps)))
    for i in range(n):
        best = int(np.argmax([sm[i] for sm in smooth]))
        if best != cur and smooth[best][i] > margin * smooth[cur][i] + 0.2:
            if run_who != best:
                run_start, run_who = i, best
            if i - run_start + 1 >= hold:
                cur = best
                for j in range(run_start, i + 1):
                    out[j] = cur
                run_start, run_who = None, None
        else:
            run_start, run_who = None, None
        out[i] = cur
    return out


def detect_subjects(frames: list[np.ndarray], detector: FaceDetector | None = None,
                    info: dict | None = None, crop_frac: float = 9 / 16 * 9 / 16,
                    voices: Callable[[], list[int | None]] | None = None,
                    faces: list[list[Box]] | None = None) -> list[Box | None]:
    """One subject box per frame (analysis pixels), or None where nothing was found.

    Sets `info["source"]` ("face", "speakers", "group" or "skin") and, when following
    the active speaker, `info["switches"]` (sample indexes where the speaker changes).
    `crop_frac` is crop width / frame width: two faces that fit together are framed together.
    `voices`, when given, returns a voice label per sample (or None in pauses, D-037); it is
    only called when following the active speaker, and the voices then decide who talks
    wherever they can be linked to a face (`info["audio"]` is True).
    `faces`: the faces in each frame, if the caller already ran the detector.
    """
    info = {} if info is None else info
    info["switches"] = []
    if faces is None:
        faces = [detector.detect(f) if detector else [] for f in frames]
    found = sum(1 for x in faces if x)
    if not frames or found / len(frames) < FACE_MIN_SHARE:
        info["source"] = "skin"
        return [skin_box(f) for f in frames]
    tracks = face_tracks(faces)
    if len(tracks) < 2:
        info["source"] = "face"
        return [max(x, key=lambda b: b.w * b.h) if x else None for x in faces]
    tracks = tracks[:4]
    width = frames[0].shape[1]
    span = [max(b.cx + b.w / 2 for b in x) - min(b.cx - b.w / 2 for b in x) if len(x) > 1 else 0 for x in faces]
    if np.median(span) <= 0.9 * crop_frac * width:  # everyone fits: frame the group
        info["source"] = "group"
        out = []
        for x in faces:
            if not x:
                out.append(None)
                continue
            lo, hi = min(b.cx - b.w / 2 for b in x), max(b.cx + b.w / 2 for b in x)
            top, bot = min(b.cy - b.h / 2 for b in x), max(b.cy + b.h / 2 for b in x)
            out.append(Box((lo + hi) / 2, (top + bot) / 2, hi - lo, bot - top))
        return out
    info["source"] = "speakers"
    info["tracks"] = tracks
    activity = [mouth_activity(frames, t) for t in tracks]
    who = pick_speaker(activity)
    info["audio"] = False
    if voices is not None:
        from clipmaker.speakers import link_voices, speaker_per_sample
        try:
            voice = voices()
        except Exception as exc:  # no model, decode error: keep the visual pick
            log.warning("audio speaker detection unavailable: %s", exc)
            voice = None
        if voice and len(voice) == len(who):
            fused = speaker_per_sample(voice, link_voices(voice, activity), who,
                                       hold=max(1, int(round(0.75 * SAMPLE_FPS))))
            if fused is not None:
                who, info["audio"] = fused, True
    info["switches"] = [i for i in range(1, len(who)) if who[i] != who[i - 1]]
    out = []
    for i, k in enumerate(who):
        b = tracks[k][i]
        if b is None:  # nearest sighting of that person
            seen = [j for j, x in enumerate(tracks[k]) if x is not None]
            b = tracks[k][min(seen, key=lambda j: abs(j - i))]
        out.append(b)
    return out


def _gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if len(values) < 3 or sigma <= 0:
        return values.copy()
    radius = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, k, mode="valid")


def camera_path(times: list[float], centers: list[float | None], sizes: list[float | None],
                crop_len: float, frame_len: float, cuts: list[float] = (),
                fps: float = SAMPLE_FPS, sigma_s: float = SMOOTH_SIGMA_S) -> list[float]:
    """Crop offsets (along the cropped axis, source pixels) for each sample time.

    `centers`/`sizes` are the subject's centre and extent on that axis (None = not found).
    The path is smoothed per shot, so it jumps cleanly at a scene cut instead of panning.
    """
    n = len(times)
    if n == 0:
        return []
    max_off = max(frame_len - crop_len, 0.0)
    shots, cur = [], [0]
    cuts = sorted(cuts)
    for i in range(1, n):
        if any(times[i - 1] < c <= times[i] for c in cuts):
            shots.append(cur)
            cur = []
        cur.append(i)
    shots.append(cur)
    out = np.zeros(n)
    for shot in shots:
        c = np.array([np.nan if centers[i] is None else centers[i] for i in shot], dtype=float)
        if np.all(np.isnan(c)):
            c[:] = frame_len / 2
        else:  # hold the nearest detection over gaps
            idx = np.arange(len(c))
            ok = ~np.isnan(c)
            c = np.interp(idx, idx[ok], c[ok])
        smooth = _gaussian_smooth(c, sigma_s * fps)
        off = np.clip(smooth - crop_len / 2, 0, max_off)
        for j, i in enumerate(shot):  # keep the whole subject inside the crop when it fits
            size = sizes[i]
            if centers[i] is None or size is None or size > crop_len:
                continue
            lo, hi = centers[i] - size / 2, centers[i] + size / 2
            if lo < off[j]:
                off[j] = max(lo, 0)
            elif hi > off[j] + crop_len:
                off[j] = min(hi - crop_len, max_off)
        out[shot] = off
    return out.tolist()


# D-084: the camera of a human editor. The frame stands still while the subject stays near its
# centre, then makes one short eased move, or a cut when the way is long.
SAFE_ZONE = 0.12        # share of the crop the subject may drift off centre
TRIGGER_S = 0.5         # ... for this long before the camera reacts (a nod comes back)
SETTLE_S = 1.0          # a move aims at the subject's median place over this long after it
MOVE_S = (0.35, 0.6)    # length of a short and of a long move
CUT_SHARE = 0.35        # a move longer than this share of the crop is a cut
FOLLOW_EVERY_S = 2.5    # more moves than one per this: the subject is walking, follow smoothly
EASE = [(p, p * p * (3 - 2 * p)) for p in (0.15, 0.3, 0.5, 0.7, 0.85)]  # smoothstep


def camera_style() -> str:
    """`CLIPMAKER_CAMERA`: "editor" (default) or "follow" (always the smooth path)."""
    return "follow" if os.environ.get("CLIPMAKER_CAMERA", "").strip().lower() == "follow" else "editor"


def _editor_holds(times: list[float], c: np.ndarray, half: np.ndarray, crop_len: float,
                  max_off: float) -> list[tuple[float, float]] | None:
    """[(time, crop offset held from then on), ...] for one shot, or None when the subject
    moves too much for a standing camera. `half`: half the subject's extent (0 = unknown)."""
    n = len(c)
    step = (times[-1] - times[0]) / (n - 1) if n > 1 else 1.0
    trigger, settle = max(1, round(TRIGGER_S / step)), max(1, round(SETTLE_S / step))

    def offset(center: float) -> float:
        return float(np.clip(center - crop_len / 2, 0, max_off))

    def outside(i: int, off: float) -> bool:
        best = offset(c[i])  # at the frame's edge the camera can't centre any better
        return abs(best - off) > SAFE_ZONE * crop_len

    def lost(i: int, off: float) -> bool:
        fits = 0 < 2 * half[i] <= crop_len
        return bool(fits and (c[i] - half[i] < off - 1 or c[i] + half[i] > off + crop_len + 1))

    holds = [(times[0], offset(float(np.median(c[:settle + 1]))))]
    if lost(0, holds[0][1]):
        holds = [(times[0], offset(c[0]))]
    since = None  # first sample of the current stretch outside the safe zone
    i = 1
    while i < n:
        off = holds[-1][1]
        if not outside(i, off) and not lost(i, off):
            since = None
        else:
            since = i if since is None else since
            if lost(i, off) or i - since + 1 > trigger:
                target = offset(float(np.median(c[i:i + settle + 1])))
                if lost(i, target):  # still on its way: go where it is now
                    target = offset(c[i])
                holds.append((times[since], target))
                since = None
        i += 1
    moves = len(holds) - 1
    return None if moves > 1 and moves * FOLLOW_EVERY_S > times[-1] - times[0] else holds


def camera_keys(start: float, end: float, times: list[float], centers: list[float | None],
                sizes: list[float | None], crop_len: float, frame_len: float,
                cuts: list[float] = ()) -> list[tuple[float, float]]:
    """(source time, crop offset) keyframes of the virtual camera over [start, end)."""
    offs = camera_path(times, centers, sizes, crop_len, frame_len, cuts)
    if camera_style() == "follow" or not offs:
        return _path_keys(start, end, times, offs, cuts)
    max_off = max(frame_len - crop_len, 0.0)
    edges = [start, *[c for c in sorted(cuts) if start < c < end], end]
    keys: list[tuple[float, float]] = []
    for a, b in zip(edges, edges[1:]):
        idx = [i for i, t in enumerate(times) if a <= t < b]
        first = a  # a shot starts exactly on its cut
        last = b if b == end else b - 0.001
        if not idx:  # shorter than a sample step: stay where the camera is
            near = offs[min(range(len(times)), key=lambda i: abs(times[i] - a))]
            keys += [(first, near), (last, near)]
            continue
        seen = [i for i in idx if centers[i] is not None]
        t = [times[i] for i in idx]
        if seen:
            c = np.interp(t, [times[i] for i in seen], [centers[i] for i in seen])
        else:
            c = np.full(len(idx), frame_len / 2)
        half = np.array([(sizes[i] or 0) / 2 if centers[i] is not None else 0.0 for i in idx])
        holds = _editor_holds(t, c, half, crop_len, max_off)
        if holds is None:
            pts = [(first, offs[idx[0]]), *[(times[i], offs[i]) for i in idx], (last, offs[idx[-1]])]
            keys += simplify([p for k, p in enumerate(pts) if k == 0 or p[0] > pts[k - 1][0]])
            continue
        keys.append((first, holds[0][1]))
        for (_, v0), (when, v1) in zip(holds, holds[1:]):
            share = abs(v1 - v0) / crop_len
            when = max(when, keys[-1][0] + 0.002)
            if share > CUT_SHARE:
                keys += [(when - 0.001, v0), (when, v1)]
                continue
            length = MOVE_S[0] + (MOVE_S[1] - MOVE_S[0]) * min(1.0, share / CUT_SHARE)
            length = min(length, max(last - when, 0.01))
            keys.append((when, v0))
            keys += [(when + p * length, v0 + e * (v1 - v0)) for p, e in EASE]
            keys.append((when + length, v1))
        if last > keys[-1][0]:
            keys.append((last, keys[-1][1]))
    return keys


def simplify(points: list[tuple[float, float]], tol: float = 2.0) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker on (t, value) with a vertical tolerance in pixels."""
    if len(points) <= 2:
        return list(points)
    (t0, v0), (t1, v1) = points[0], points[-1]
    worst, wi = -1.0, 0
    for i in range(1, len(points) - 1):
        t, v = points[i]
        lin = v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v0
        if abs(v - lin) > worst:
            worst, wi = abs(v - lin), i
    if worst <= tol:
        return [points[0], points[-1]]
    return simplify(points[: wi + 1], tol)[:-1] + simplify(points[wi:], tol)


def crop_expression(keys: list[tuple[float, float]], t0: float) -> str:
    """ffmpeg expression in clip-local time `t` (source time - t0), piecewise linear."""
    if len(keys) == 1 or all(abs(v - keys[0][1]) < 0.5 for _, v in keys):
        return f"{keys[0][1]:.1f}"
    k = [(t - t0, v) for t, v in keys]
    terms = [f"lt(t,{k[0][0]:.3f})*{k[0][1]:.1f}"]
    for (ta, va), (tb, vb) in zip(k, k[1:]):
        slope = (vb - va) / (tb - ta) if tb > ta else 0.0
        terms.append(f"gte(t,{ta:.3f})*lt(t,{tb:.3f})*({va:.1f}+{slope:.3f}*(t-{ta:.3f}))")
    terms.append(f"gte(t,{k[-1][0]:.3f})*{k[-1][1]:.1f}")
    return expr_sum(terms)


@dataclass
class Reframe:
    crop: Crop                       # w/h fixed; x/y are the first keyframe
    keys: list[tuple[float, float]]  # (source time, offset on the moving axis)
    axis: str                        # "x", "y" or "" (static)
    source: str = "none"             # "face", "speakers" (+"+voice", D-037), "group", "skin" or "none"; "+detail" = sampled at DETAIL_W (D-066)
    panels: list["Reframe"] = field(default_factory=list)  # split screen: top to bottom
    out_h: int = OUT_H // 2          # of a panel: its height on the output frame
    name: str = "split"              # of the layout, when there are panels ("split" or "gaming")
    facecam: object = None           # the `facecam.Facecam` of a "gaming" layout

    @property
    def layout(self) -> str:
        return self.name if self.panels else "single"

    def track(self) -> list[list[float]]:
        """clips.json crop_track: [[t, x, y, w, h], ...] in source time."""
        if not self.axis:
            return [[self.keys[0][0], self.crop.x, self.crop.y, self.crop.w, self.crop.h]]
        return [[round(t, 3), round(v) if self.axis == "x" else self.crop.x,
                 round(v) if self.axis == "y" else self.crop.y, self.crop.w, self.crop.h]
                for t, v in self.keys]

    def filter_xy(self, t0: float) -> tuple[str, str]:
        if not self.axis:
            return str(self.crop.x), str(self.crop.y)
        expr = f"'{crop_expression(self.keys, t0)}'"
        return (expr, str(self.crop.y)) if self.axis == "x" else (str(self.crop.x), expr)

    def panel_filters(self, t0: float) -> list[tuple[Crop, tuple[str, str], int]]:
        """render_clip `panels`: (crop, x/y expressions, output height) per panel, top to bottom."""
        return [(p.crop, p.filter_xy(t0), p.out_h) for p in self.panels]


def _path_keys(start: float, end: float, times: list[float], offs: list[float],
               cuts: list[float]) -> list[tuple[float, float]]:
    pts = [(start, offs[0])] + list(zip(times, offs)) + [(end, offs[-1])]
    # a cut is a jump: insert a point just before it so the linear segment doesn't pan
    for c in cuts:
        if start < c < end:
            before = [p for p in pts if p[0] < c]
            after = [p for p in pts if p[0] > c]
            if before and after:
                pts += [(c - 0.001, before[-1][1]), (c, after[0][1])]
    pts.sort()
    return simplify(pts, tol=2.0)


SPLIT_FACE_SCALE = 4.0  # panel crop height = this x the (detected) face height: head and shoulders
# face centre as a share of each panel's height, top panel first: the top face sits lower so the
# hook title (y 250-360) stays clear of it; captions go on the seam between the two
SPLIT_FACE_Y = (0.58, 0.42)


def _filled(track: list[Box | None]) -> list[Box]:
    seen = [j for j, b in enumerate(track) if b is not None]
    return [b if b is not None else track[min(seen, key=lambda j: abs(j - i))]
            for i, b in enumerate(track)]


def split_panels(tracks: list[list[Box | None]], times: list[float], scale: float,
                 src_w: int, src_h: int, start: float, end: float,
                 cuts: list[float] = ()) -> list[Reframe]:
    """Two stacked 1080x960 panels, one per person (the left one on top). Each panel crop
    has the panel's 9:8 aspect, is sized to the bigger face and follows its person along x."""
    people = sorted((_filled(t) for t in tracks[:2]), key=lambda t: np.median([b.cx for b in t]))
    face_h = max(float(np.median([b.h for b in t])) for t in people) / scale
    aspect = OUT_W / (OUT_H / 2)
    h = min(max(SPLIT_FACE_SCALE * face_h, 0.4 * src_h), src_h, src_w / aspect)
    h = int(h // 2 * 2)
    w = int(round(h * aspect / 2) * 2)
    panels = []
    for t, fy in zip(people, SPLIT_FACE_Y):
        cx = [b.cx / scale for b in t]
        y = int(np.clip(np.median([b.cy for b in t]) / scale - fy * h, 0, src_h - h))
        keys = camera_keys(start, end, times, cx, [b.w / scale for b in t], w, src_w, cuts)
        panels.append(Reframe(Crop(int(keys[0][1]), y, w, h), keys, "x", "face"))
    return panels


def needs_detail(frames: list[np.ndarray], detector: FaceDetector | None, src_w: int,
                 probes: int = 8) -> bool:
    """Whether to sample again at DETAIL_W: the source is much wider than the analysis frames
    and a few probe frames show faces in under half of them, or only tiny faces."""
    if not frames or detector is None or not detector.available or src_w < DETAIL_W * 1.25:
        return False
    step = max(1, len(frames) // probes)
    found = [detector.detect(f) for f in frames[::step][:probes]]
    heights = [b.h for faces in found for b in faces]
    seen = sum(1 for faces in found if faces)
    return seen < len(found) / 2 or (bool(heights) and float(np.median(heights)) < SMALL_FACE_PX)


def plan_reframe(src: Path, start: float, end: float, src_w: int, src_h: int, base: Crop,
                 cuts: list[float] = (), detector: FaceDetector | None = None,
                 layout: str = "single", audio_speakers: bool = True,
                 sampled: tuple | None = None, facecams=None) -> Reframe:
    """Follow the subject inside [start, end); `base` is the centred crop window.

    `layout="split"`: if two people are found who don't fit one crop, show both in
    stacked panels (`Reframe.panels`); otherwise the usual single crop.
    `layout="gaming"` (D-094): the facecam over the game. Without a facecam, the single crop,
    which then only follows real faces (skin-coloured blobs in a game mean nothing).
    `facecams`: the video's `facecam.FacecamMemory`, shared by its clips (D-095).
    `sampled`: this range's `sample_frames`, when `scan_clip` already has them."""
    axis = "x" if base.w < src_w else ("y" if base.h < src_h else "")
    if not axis:
        return Reframe(base, [(start, 0.0)], "")
    times, frames, scale = sampled or sample_frames(src, start, end, src_w, src_h)
    info: dict = {}
    if needs_detail(frames, detector, src_w):
        times, frames, scale = sample_frames(src, start, end, src_w, src_h, width=DETAIL_W)
        info["detail"] = True
    if not frames:
        return Reframe(base, [(start, float(base.x if axis == "x" else base.y))], axis)
    faces = None
    if layout == "gaming" and axis == "x":
        from clipmaker.facecam import FacecamMemory, gaming_plan

        faces = [detector.detect(f) if detector else [] for f in frames]
        cam = (facecams or FacecamMemory()).find(frames, faces, scale, src_w, src_h, detector)
        if cam:
            return gaming_plan(cam, src_w, src_h, start)
    frac = (base.w / src_w) if axis == "x" else (base.h / src_h)
    voices = None
    if audio_speakers:
        from clipmaker import speakers

        if speakers.enabled():
            def voices() -> list[int | None]:
                return speakers.voice_at(speakers.diarize(src, start, end), times)
    boxes = detect_subjects(frames, detector, info, crop_frac=frac, voices=voices, faces=faces)
    if layout == "gaming" and info["source"] == "skin":
        return Reframe(base, [(start, float(base.x if axis == "x" else base.y))], axis)
    scene_cuts = sorted(c for c in cuts if start < c < end)
    if layout == "split" and info.get("source") == "speakers" and axis == "x":
        panels = split_panels(info["tracks"], times, scale, src_w, src_h, start, end, scene_cuts)
        return Reframe(panels[0].crop, panels[0].keys, "x", "split", panels)
    centers = [None if b is None else (b.cx if axis == "x" else b.cy) / scale for b in boxes]
    sizes = [None if b is None else (b.w if axis == "x" else b.h) / scale for b in boxes]
    crop_len, frame_len = (base.w, src_w) if axis == "x" else (base.h, src_h)
    # a change of speaker is a hard cut for the virtual camera, like a scene cut
    switch_ts = [(times[i - 1] + times[i]) / 2 for i in info.get("switches", [])]
    cuts = sorted(scene_cuts + switch_ts)
    keys = camera_keys(start, end, times, centers, sizes, crop_len, frame_len, cuts)
    found = any(b is not None for b in boxes)
    source = (info.get("source", "none") + ("+voice" if info.get("audio") else "")
              + ("+detail" if info.get("detail") else ""))
    return Reframe(base, keys, axis, source if found else "none")
