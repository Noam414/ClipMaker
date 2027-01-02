"""Gaming layout (D-094): find the streamer's facecam in a screen recording, and plan two
stacked panels: the facecam on top, the game below.

A facecam is a small face that stays in one place, near an edge of the picture. Its frame is
found as four straight lines around the face that don't change while the game behind them does.

The facecam's place is remembered for the whole video (`FacecamMemory`, D-095), so a clip in which
the face is hidden or turned away still gets it."""
from __future__ import annotations

import logging
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from clipmaker.reframe import DETAIL_W, Box, Reframe, face_tracks, sample_size
from clipmaker.render import OUT_H, OUT_W, Crop

CAM_PANEL_H = 720               # of the 1920 px frame; the game gets the rest
MIN_SHARE = 0.4                 # of the samples must show the face (people look away)
MAX_FACE_H = 0.3                # of the frame height; a bigger face is a normal camera shot
MAX_DRIFT = 0.8                 # the face stays within this many face sizes of its usual place
OFF_CENTRE = 0.15               # of the frame: closer to the middle than this is the game itself
EDGE_LEVEL = 6.0                # colour step (0-255) that counts as an edge
EDGE_SUPPORT = 0.6              # share of a side that must be such an edge
CAM_ASPECT = (0.6, 2.4)         # width / height of a believable facecam
CAM_H_IN_FACES = (1.3, 6.0)     # its height, in face heights
NO_BORDER_SCALE = 2.2           # crop height in face heights when no frame is found
GAME_SHIFT = 0.1                # the game crop moves at most this share of the width off the facecam
MAX_BORDER = 0.012              # of the frame width: the thickest border drawn around a facecam
MAX_LINES = 8                   # candidate lines kept per side
EDGE_FRAMES = 40                # frames used to find the lines
SCAN_FRAMES = 40                # frames looked at across the whole video (D-095)
SCAN_MIN_SHARE = 0.15           # of them must show the face in its place
KEYFRAME_STEP_S = 15.0          # scan samples further apart than this are the nearest keyframes

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Facecam:
    """In source pixels. `frame` is the facecam's own picture, None if its border wasn't found."""
    face: Box
    frame: Crop | None

    def to_dict(self) -> dict:
        """For clips.json, so that re-rendering an edited clip finds the same facecam."""
        return {"face": [round(v, 1) for v in astuple(self.face)], "frame": list(astuple(self.frame)) if self.frame else None}

    @classmethod
    def from_dict(cls, d: dict) -> "Facecam":
        return cls(Box(*d["face"]), Crop(*d["frame"]) if d.get("frame") else None)


def find_face(faces: list[list[Box]], w: int, h: int, min_share: float = MIN_SHARE) -> Box | None:
    """The median box of the face that looks most like a facecam, or None (analysis pixels)."""
    best, best_share = None, 0.0
    for track in face_tracks(faces, min_share):
        seen = [b for b in track if b is not None]
        cx, cy, fw, fh = (float(np.median([getattr(b, k) for b in seen])) for k in ("cx", "cy", "w", "h"))
        if fh > MAX_FACE_H * h or max(abs(cx / w - 0.5), abs(cy / h - 0.5)) < OFF_CENTRE:
            continue
        near = sum(max(abs(b.cx - cx), abs(b.cy - cy)) <= MAX_DRIFT * max(fw, fh) for b in seen)
        if near < 0.9 * len(seen):  # it moves around: a game character, or a walking person
            continue
        if len(seen) / len(track) > best_share:
            best, best_share = Box(cx, cy, fw, fh), len(seen) / len(track)
    return best


def _steady_edges(frames: list[np.ndarray], axis: int) -> np.ndarray:
    """Per pixel, whether there is a colour step to the next one along `axis` (0 = rows) that
    keeps its sign over time. Moving game textures average out; an overlay's border doesn't."""
    pick = frames[:: max(1, len(frames) // EDGE_FRAMES)]
    diffs = np.stack([np.diff(f.astype(np.int16), axis=axis) for f in pick])
    return np.abs(np.median(diffs, axis=0)).max(axis=2) >= EDGE_LEVEL


def _lines(edges: np.ndarray, lo: int, hi: int, a: int, b: int) -> list[int]:
    """Columns of `edges` in [lo, hi) that are an edge along most of rows a..b, best first.
    A scaled border can be smeared over two columns, so neighbours count together."""
    lo = max(lo, 0)
    strip = edges[max(a, 0):b, lo:hi]
    if strip.size == 0:
        return []
    share = strip.mean(axis=0)
    order = [int(i) for i in np.argsort(-share, kind="stable") if share[i] >= EDGE_SUPPORT]
    return [lo + i for i in order[:MAX_LINES]]


def find_frame(frames: list[np.ndarray], face: Box) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the facecam's picture around `face`, or None. The picture's own
    edges count as sides, since most facecams sit in a corner."""
    if len(frames) < 4:
        return None
    h, w = frames[0].shape[:2]
    vert, horiz = _steady_edges(frames, 1), _steady_edges(frames, 0).T  # horiz: [x, y]
    l, r = int(face.cx - face.w / 2), int(face.cx + face.w / 2)
    t, b = int(face.cy - face.h / 2), int(face.cy + face.h / 2)
    reach_y = int(CAM_H_IN_FACES[1] * face.h)
    reach_x = int(reach_y * CAM_ASPECT[1])
    # an edge at index i lies between pixel i and i + 1
    lefts = [i + 1 for i in _lines(vert, r - reach_x, l, t, b)] + [0]
    rights = [i + 1 for i in _lines(vert, r, min(l + reach_x, w - 1), t, b)] + [w]
    tops = [i + 1 for i in _lines(horiz, b - reach_y, t, l, r)] + [0]
    bottoms = [i + 1 for i in _lines(horiz, b, min(t + reach_y, h - 1), l, r)] + [h]
    found = []
    for y0 in tops:
        for y1 in bottoms:
            ch = y1 - y0
            if not CAM_H_IN_FACES[0] * face.h <= ch <= CAM_H_IN_FACES[1] * face.h:
                continue
            for x0 in lefts:
                for x1 in rights:
                    if not CAM_ASPECT[0] <= (x1 - x0) / ch <= CAM_ASPECT[1]:
                        continue
                    drawn = [vert[y0:y1, x0 - 1].mean()] if x0 else []
                    drawn += [vert[y0:y1, x1 - 1].mean()] if x1 < w else []
                    drawn += [horiz[x0:x1, y0 - 1].mean()] if y0 else []
                    drawn += [horiz[x0:x1, y1 - 1].mean()] if y1 < h else []
                    if len(drawn) >= 2 and min(drawn) >= EDGE_SUPPORT:
                        found.append((float(min(drawn)), ch * (x1 - x0), (x0, y0, x1, y1)))
    if not found:
        return None
    # of the rectangles that are about as clear, the biggest: shelves and doors inside the
    # facecam's picture draw steady lines too
    clear = max(f[0] for f in found) - 0.05
    found = [f for f in found if f[0] >= clear]
    outer = max(found, key=lambda f: f[1])[2]
    # a drawn border has an outer and an inner edge: step in to the inner one
    border = MAX_BORDER * w
    return min((f for f in found if all(abs(p - q) <= border for p, q in zip(f[2], outer))),
               key=lambda f: f[1])[2]


def find_facecam(frames: list[np.ndarray], faces: list[list[Box]], scale: float,
                 src_w: int, src_h: int) -> Facecam | None:
    """`frames` are analysis frames (`scale` x the source) and `faces` the faces in each."""
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    face = find_face(faces, w, h)
    return None if face is None else _measure(frames, face, scale, src_w, src_h)


def _measure(frames: list[np.ndarray], face: Box, scale: float, src_w: int, src_h: int) -> Facecam:
    """The facecam around `face` (analysis pixels), in source pixels."""
    h, w = frames[0].shape[:2]
    frame = find_frame(frames, face)
    crop = None
    if frame:
        # one analysis pixel inside the border on the sides that have one, to leave out its line
        x0, y0, x1, y1 = frame
        x0, y0 = (x0 + 1 if x0 else 0), (y0 + 1 if y0 else 0)
        x1, y1 = (x1 - 1 if x1 < w else w), (y1 - 1 if y1 < h else h)
        sx, sy = round(x0 / scale), round(y0 / scale)
        crop = Crop(sx, sy, min(round(x1 / scale), src_w) - sx, min(round(y1 / scale), src_h) - sy)
    return Facecam(Box(face.cx / scale, face.cy / scale, face.w / scale, face.h / scale), crop)


def still_there(frames: list[np.ndarray], scale: float, cam: Facecam, src_w: int, src_h: int) -> bool:
    """Whether the remembered facecam is on screen in these frames too: its frame's lines are
    there, face or no face. False when its frame isn't known, since nothing can be checked."""
    if cam.frame is None or len(frames) < 4:
        return False
    h, w = frames[0].shape[:2]
    vert, horiz = _steady_edges(frames, 1), _steady_edges(frames, 0).T
    c = cam.frame
    x0, x1 = round(c.x * scale), min(round((c.x + c.w) * scale), w)
    y0, y1 = round(c.y * scale), min(round((c.y + c.h) * scale), h)

    def drawn(edges: np.ndarray, at: int, a: int, b: int) -> float:
        # the crop is a pixel inside the line, and may come from a scan at another scale
        near = edges[a:b, max(at - 4, 0):at + 4]
        return float(near.mean(axis=0).max()) if near.size else 0.0

    sides = [drawn(vert, x0, y0, y1)] if c.x > 0 else []
    sides += [drawn(vert, x1, y0, y1)] if c.x + c.w < src_w else []
    sides += [drawn(horiz, y0, x0, x1)] if c.y > 0 else []
    sides += [drawn(horiz, y1, x0, x1)] if c.y + c.h < src_h else []
    return len(sides) >= 2 and min(sides) >= EDGE_SUPPORT


def scan_frames(src: Path, duration: float, src_w: int, src_h: int,
                n: int = SCAN_FRAMES) -> tuple[list[np.ndarray], float]:
    """(frames, scale): `n` frames spread over the whole video, each with its own fast seek."""
    from clipmaker.media import require_tool

    w, h = sample_size(src_w, src_h, min(DETAIL_W, src_w))
    step = duration / n
    seek = ["-noaccurate_seek"] if step > KEYFRAME_STEP_S else []
    ffmpeg = require_tool("ffmpeg")

    def grab(i: int) -> np.ndarray | None:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-threads", "1", *seek, "-ss", f"{(i + 0.5) * step:.3f}", "-i", str(src),
             "-frames:v", "1", "-vf", f"scale={w}:{h}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            capture_output=True)
        if proc.returncode != 0 or len(proc.stdout) != w * h * 3:
            return None  # a damaged spot costs one sample
        return np.frombuffer(proc.stdout, np.uint8).reshape(h, w, 3)

    with ThreadPoolExecutor(min(os.cpu_count() or 1, 4)) as pool:
        frames = [f for f in pool.map(grab, range(n)) if f is not None]
    return frames, w / src_w


class FacecamMemory:
    """Where the facecam is in this video, shared by its clips (planned in parallel threads).

    A clip that finds the facecam with its frame adds it. A clip that doesn't gets one that is
    already known, if its frame is on screen in that clip; if there is none, the whole video
    (`src`, None when only the clips' sections were downloaded) is looked through, once."""

    def __init__(self, src: Path | None = None, duration: float | None = None,
                 known: list[Facecam] | None = None):
        self.src, self.duration = src, duration
        self.known = [c for c in known or [] if c.frame]
        self._lock = threading.Lock()
        self._scanned = False

    def find(self, frames: list[np.ndarray], faces: list[list[Box]], scale: float,
             src_w: int, src_h: int, detector) -> Facecam | None:
        own = find_facecam(frames, faces, scale, src_w, src_h)
        if own and own.frame:
            self.known.append(own)
            return own
        tried = 0
        for look in (lambda: None, lambda: self._scan(src_w, src_h, detector)):
            look()
            known = list(self.known)
            for cam in known[tried:]:
                if still_there(frames, scale, cam, src_w, src_h):
                    f = cam.frame
                    inside = own and f.x <= own.face.cx <= f.x + f.w and f.y <= own.face.cy <= f.y + f.h
                    return Facecam(own.face if inside else cam.face, f)
            tried = len(known)
        return own

    def _scan(self, src_w: int, src_h: int, detector) -> None:
        with self._lock:  # another clip may be scanning already: wait for what it finds
            if self._scanned or not self.src or not self.duration or detector is None:
                return
            self._scanned = True
            frames, scale = scan_frames(self.src, self.duration, src_w, src_h)
            if not frames:
                log.warning("facecam scan: no frames could be read")
                return
            faces = [detector.detect(f) for f in frames]
            h, w = frames[0].shape[:2]
            face = find_face(faces, w, h, SCAN_MIN_SHARE)
            if face is None:
                return
            # only the samples with the face in its place: the rest may be other scenes
            near = MAX_DRIFT * max(face.w, face.h)
            shown = [f for f, bs in zip(frames, faces)
                     if any(max(abs(b.cx - face.cx), abs(b.cy - face.cy)) <= near for b in bs)]
            cam = _measure(shown, face, scale, src_w, src_h)
            if cam.frame:
                self.known.append(cam)


def _even(v: float) -> int:
    return int(v // 2 * 2)


def cam_crop(cam: Facecam, src_w: int, src_h: int) -> Crop:
    """The largest window with the top panel's shape inside the facecam, around the face."""
    aspect = OUT_W / CAM_PANEL_H
    face, area = cam.face, cam.frame or Crop(0, 0, src_w, src_h)
    h = min(area.h, area.w / aspect)
    if cam.frame is None:
        h = min(h, NO_BORDER_SCALE * face.h)
    h = _even(h)
    w = min(_even(round(h * aspect)), area.w)
    x = int(np.clip(face.cx - w / 2, area.x, area.x + area.w - w))
    y = int(np.clip(face.cy - h / 2, area.y, area.y + area.h - h))
    return Crop(x, y, w, h)


def game_crop(cam: Facecam, seen: Crop, src_w: int, src_h: int) -> Crop:
    """The middle of the game at full height, moved a little if that keeps the facecam out."""
    w = min(_even(round(src_h * OUT_W / (OUT_H - CAM_PANEL_H))), src_w)
    x = (src_w - w) / 2
    area = cam.frame or seen
    border = MAX_BORDER * src_w  # a drawn border is part of what should stay out
    left = cam.face.cx < src_w / 2
    shift = area.x + area.w + border - x if left else area.x - border - (x + w)
    clear = shift > 0 if left else shift < 0  # it reaches into the crop
    if clear and abs(shift) <= GAME_SHIFT * src_w:
        x = float(np.clip(x + shift, 0, src_w - w))
    return Crop(round(x), 0, w, src_h)


def gaming_plan(cam: Facecam, src_w: int, src_h: int, start: float) -> Reframe:
    """Facecam over game. Both stand still: a facecam doesn't move, and the action in a game
    is in the middle of the screen."""
    top = cam_crop(cam, src_w, src_h)
    panels = [Reframe(c, [(start, float(c.x))], "", "facecam", out_h=ph)
              for c, ph in ((top, CAM_PANEL_H), (game_crop(cam, top, src_w, src_h), OUT_H - CAM_PANEL_H))]
    return Reframe(top, panels[0].keys, "x", "facecam", panels, name="gaming", facecam=cam)
