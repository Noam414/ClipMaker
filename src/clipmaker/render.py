"""Render clips with ffmpeg: frame-accurate cut, crop to the output aspect ratio (9:16 by
default, or 1:1 / 16:9, M6) and scale to the output size (1080x1920 for 9:16)."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from clipmaker.media import MediaError, require_tool

OUT_W, OUT_H = 1080, 1920
# M6 (D-034): output aspect ratio -> output size. 9:16 stays the default everywhere.
ASPECTS: dict[str, tuple[int, int]] = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}


def output_size(aspect: str | None) -> tuple[int, int]:
    """(width, height) for an aspect name; unknown or empty means 9:16."""
    return ASPECTS.get(aspect or "9:16", (OUT_W, OUT_H))


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    w: int
    h: int


def center_crop(src_w: int, src_h: int, out_w: int = OUT_W, out_h: int = OUT_H) -> Crop:
    """Largest centered window with the output aspect ratio. A 9:16 input is left whole."""
    target = out_w / out_h
    if abs(src_w / src_h - target) < 0.01:
        return Crop(0, 0, src_w, src_h)
    if src_w / src_h > target:  # too wide: crop the sides
        w = int(round(src_h * target / 2) * 2)
        return Crop((src_w - w) // 2, 0, w, src_h)
    h = int(round(src_w / target / 2) * 2)  # too tall: crop top and bottom
    return Crop(0, (src_h - h) // 2, src_w, h)


def crop_filter(crop: Crop, xy: tuple[str, str] | None = None) -> str:
    """crop filter; `xy` are optional per-frame x/y expressions in clip-local time t."""
    x, y = xy if xy else (crop.x, crop.y)
    return f"crop={crop.w}:{crop.h}:{x}:{y}"


Panel = tuple  # (crop, x/y expressions or None[, height on the output frame])


def panels_filter(panels: list[Panel]) -> str:
    """Split screen (D-032): crop each panel from the same input, scale it to a 1080-wide
    strip (of equal height, unless the panel says its own, D-094) and stack the strips top to
    bottom into the 1080x1920 frame."""
    n = len(panels)
    parts = [f"split={n}" + "".join(f"[pin{i}]" for i in range(n))]
    for i, (c, xy, *own) in enumerate(panels):
        h = own[0] if own else OUT_H // n
        parts.append(f"[pin{i}]{crop_filter(c, xy)},scale={OUT_W}:{h}:flags={SCALE_FLAGS},setsar=1[pout{i}]")
    return ";".join(parts) + ";" + "".join(f"[pout{i}]" for i in range(n)) + f"vstack=inputs={n}"


def fit_box(src_w: int, src_h: int, out_w: int = OUT_W, out_h: int = OUT_H) -> Crop | None:
    """Where the whole source picture sits on the output frame when nothing is cropped
    (layout "fit", D-091): as large as fits, centred. None if it already fills the frame."""
    if abs(src_w / src_h - out_w / out_h) < 0.01:
        return None
    k = min(out_w / src_w, out_h / src_h)
    w, h = min(out_w, int(round(src_w * k / 2) * 2)), min(out_h, int(round(src_h * k / 2) * 2))
    return Crop((out_w - w) // 2, (out_h - h) // 2, w, h)


BLUR_SHRINK = 8     # the background is blurred at 1/8 size: same look, a fraction of the work
BLUR_SIGMA = 5      # at that size; about 40 px on the full frame
BLUR_DARKEN = 0.6   # keeps the picture and the white captions standing out


def fit_filter(box: Crop, size: tuple[int, int] = (OUT_W, OUT_H)) -> str:
    """The whole picture in `box` over a blurred, darker copy of itself that fills the frame."""
    w, h = size
    bw, bh = round(w / BLUR_SHRINK / 2) * 2, round(h / BLUR_SHRINK / 2) * 2
    return (f"split=2[fbg][ffg];"
            f"[fbg]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=area,crop={bw}:{bh},format=gbrp,"
            f"gblur=sigma={BLUR_SIGMA},colorchannelmixer=rr={BLUR_DARKEN}:gg={BLUR_DARKEN}:bb={BLUR_DARKEN},"
            f"scale={w}:{h}:flags=bilinear,format=yuv420p,setsar=1[fback];"
            f"[ffg]scale={box.w}:{box.h}:flags={SCALE_FLAGS},setsar=1[ffront];"
            f"[fback][ffront]overlay=x={box.x}:y={box.y}")


def frame_filter(crop: Crop, xy: tuple[str, str] | None = None,
                 panels: list[Panel] | None = None, fit: Crop | None = None,
                 size: tuple[int, int] = (OUT_W, OUT_H)) -> str:
    """Source frame to the output picture: one (moving) crop, stacked panels, or the whole
    picture at `fit` over a blurred background."""
    if fit:
        return fit_filter(fit, size)
    return panels_filter(panels) if panels else crop_filter(crop, xy)


def build_filter(crop: Crop, subtitles: Path | None = None, fonts_dir: Path | None = None,
                 xy: tuple[str, str] | None = None, with_crop: bool = True,
                 zoom: str | None = None, fps: float | None = None,
                 panels: list[Panel] | None = None,
                 size: tuple[int, int] = (OUT_W, OUT_H), fit: Crop | None = None) -> str:
    w, h = size
    chain = ([frame_filter(crop, xy, panels, fit, size)] if with_crop else []) + [f"scale={w}:{h}:flags={SCALE_FLAGS}"]
    if zoom:
        chain.append(zoom_filter(zoom, fps, size))
    chain.append("setsar=1")
    if subtitles is not None:
        chain.append(f"subtitles=filename='{_escape(subtitles)}'" + (f":fontsdir='{_escape(fonts_dir)}'" if fonts_dir else ""))
    chain.append("format=yuv420p")
    return ",".join(chain)


ZOOM_ANCHOR_Y = 0.35  # zoom towards the upper part of the frame, where faces usually are


def zoom_filter(zoom: str, fps: float | None = None, size: tuple[int, int] = (OUT_W, OUT_H)) -> str:
    """Per-frame zoom (punch-ins) on the output frame (`size`, 1080x1920 by default). `zoom` is an expression of
    `it`, the output time in seconds; the frame scales about (centre, 35 % height)."""
    rate = f"{fps:.6g}" if fps and fps > 0 else "30"
    return (f"zoompan=z='{zoom}':x='0.5*iw*(1-1/zoom)':y='{ZOOM_ANCHOR_Y}*ih*(1-1/zoom)'"
            f":d=1:s={size[0]}x{size[1]}:fps={rate}")


def _escape(path: Path) -> str:
    # ffmpeg filter args: escape backslash, colon and quote (Windows paths need this)
    return str(Path(path).as_posix()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


@dataclass(frozen=True)
class Overlay:
    """A still image (e.g. a colour emoji PNG) shown at output time [start, end)."""
    image: Path
    x: int  # top-left corner on the output frame, at full size
    y: int
    size: int
    start: float
    end: float
    pop: bool = True  # pop-in: grow from 40 % to 115 % and settle at 100 % (like the glyphs)
    h: int | None = None  # height when not square (a brand logo, D-036)
    opacity: float = 1.0


# pop-in scale over the overlay's own time t (s): 0.40 -> 1.15 in 160 ms, -> 1.00 at 260 ms
POP_SCALE = "if(lt(t,0.16),0.4+0.75*t/0.16,if(lt(t,0.26),1.15-1.5*(t-0.16),1))"


def overlay_inputs(overlays: list[Overlay], fps: float | None = None) -> list[str]:
    """ffmpeg input args for the overlays: a popping image is a looped still lasting its
    window (so it can be rescaled per frame); a static one is a single frame."""
    rate = f"{fps:.6g}" if fps and fps > 0 else "30"
    args: list[str] = []
    for o in overlays:
        if o.pop:
            args += ["-loop", "1", "-framerate", rate, "-t", f"{max(o.end - o.start, 0.05):.3f}"]
        args += ["-i", str(o.image)]
    return args


def overlay_graph(base: str, overlays: list[Overlay], first_input: int = 1) -> str:
    """filter_complex tail: draw each overlay (input `first_input + i`) on stream `[base]`
    while it is enabled; ends in `[vout]`. A popping overlay grows about its bottom centre."""
    parts, cur = [], base
    for i, o in enumerate(overlays):
        win = f"enable='between(t,{o.start:.3f},{o.end:.3f})'"
        if o.pop:
            k = POP_SCALE
            parts.append(f"[{first_input + i}:v]format=rgba,scale=w='max(2,{o.size}*{k})':h='max(2,{o.size}*{k})'"
                         f":eval=frame:flags=bilinear,setpts=PTS+{o.start:.3f}/TB[em{i}]")
            cx, bottom = o.x + o.size // 2, o.y + o.size
            parts.append(f"[{cur}][em{i}]overlay=x='{cx}-overlay_w/2':y='{bottom}-overlay_h'"
                         f":eval=frame:eof_action=pass:{win}[ov{i}]")
        else:
            fade = f",colorchannelmixer=aa={o.opacity:.3f}" if o.opacity < 1 else ""
            parts.append(f"[{first_input + i}:v]scale={o.size}:{o.h or o.size}:flags=lanczos,format=rgba{fade}[em{i}]")
            parts.append(f"[{cur}][em{i}]overlay=x={o.x}:y={o.y}:eof_action=repeat:{win}[ov{i}]")
        cur = f"ov{i}"
    parts.append(f"[{cur}]format=yuv420p[vout]")
    return ";".join(parts)


X264_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium")
# D-065: bicubic for the big crop -> 1080x1920 scale (lanczos cost 12 % more render time for
# SSIM 0.9996 against it); emoji overlays keep lanczos (small images, sharp edges).
SCALE_FLAGS = "bicubic"


def x264_preset() -> str:
    """`CLIPMAKER_X264_PRESET`, default ultrafast (D-065: with bicubic scaling 29 % faster than
    superfast + lanczos on a 1440p source, SSIM 0.9994 against it; files ~2x larger, about
    1.9 Mbit/s at 1080x1920, which the platforms re-encode anyway). M5.5 had superfast."""
    preset = os.environ.get("CLIPMAKER_X264_PRESET", "ultrafast").strip().lower()
    return preset if preset in X264_PRESETS else "ultrafast"


def render_clip(src: Path, dst: Path, start: float, end: float, crop: Crop,
                subtitles: Path | None = None, fonts_dir: Path | None = None,
                ranges: list[list[float]] | None = None, xy: tuple[str, str] | None = None,
                zoom: str | None = None, fps: float | None = None,
                panels: list[Panel] | None = None, overlays: list[Overlay] | None = None,
                size: tuple[int, int] = (OUT_W, OUT_H), fit: Crop | None = None,
                mute: list[list[float]] | None = None) -> Path:
    """Cut [start, end) from src with re-encoding (not keyframe-snapped).

    With several source-time `ranges` inside [start, end], only those parts are
    kept and joined (dead-air removal). Subtitles must be timed on the output timeline.
    `xy` crop expressions use t = source time - start (the crop runs before trimming).
    `zoom` (punch-ins) is an expression of output time `it`; `fps` is the source frame rate.
    `panels` (split screen) replaces `crop`/`xy` with stacked panel crops.
    `overlays` (colour emoji) are drawn last, on the output timeline.
    `mute` lists source-time spans whose sound is silenced (clean language, D-093).
    The sound is brought to an even loudness (`loudness.py`).
    `size` is the output (width, height); `crop` must have the same aspect ratio, unless
    `fit` (`fit_box`) places the whole picture on a blurred background instead of cropping.
    """
    ffmpeg = require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    from clipmaker.loudness import gain_filter
    from clipmaker.profanity import mute_filter

    loudness = gain_filter(src, start, ranges or [[start, end]])
    silence = mute_filter(mute or [], start)
    sound = ",".join(f for f in (silence, loudness) if f)
    if ranges and len(ranges) > 1:
        look = build_filter(crop, subtitles, fonts_dir, with_crop=False, zoom=zoom, fps=fps, size=size)
        n = len(ranges)
        parts = [f"[0:v]{frame_filter(crop, xy, panels, fit, size)},split={n}" + "".join(f"[s{i}]" for i in range(n))]
        labels = []
        for i, (a, b) in enumerate(ranges):
            a, b = a - start, b - start
            parts.append(f"[s{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
            parts.append(f"[0:a]{silence + "," if silence else ""}atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}]")
            labels.append(f"[v{i}][a{i}]")
        vlabel = "base" if overlays else "vout"
        graph = ";".join(parts) + f";{''.join(labels)}concat=n={len(ranges)}:v=1:a=1[cv][ca];[cv]{look}[{vlabel}]"
        if loudness:
            graph += f";[ca]{loudness}[aout]"
        if overlays:
            graph += ";" + overlay_graph("base", overlays)
        filter_args = ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]" if loudness else "[ca]"]
    elif overlays:
        look = build_filter(crop, subtitles, fonts_dir, xy=xy, zoom=zoom, fps=fps, panels=panels, size=size, fit=fit)
        graph = f"[0:v]{look}[base];" + overlay_graph("base", overlays)
        filter_args = ["-filter_complex", graph, "-map", "[vout]", "-map", "0:a?", *(["-af", sound] if sound else [])]
    else:
        filter_args = ["-vf", build_filter(crop, subtitles, fonts_dir, xy=xy, zoom=zoom, fps=fps,
                                                panels=panels, size=size, fit=fit),
                       *(["-af", sound] if sound else [])]
    images = overlay_inputs(overlays or [], fps)
    cmd = [
        ffmpeg, "-v", "error", "-y",
        "-ss", f"{start:.3f}", "-i", str(src), *images, "-t", f"{max(end - start, 0.1):.3f}",
        *filter_args,
        "-c:v", "libx264", "-preset", x264_preset(), "-crf", "20",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-movflags", "+faststart", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"ffmpeg render failed, full output:\n{proc.stderr}\ncommand: {cmd}", file=sys.stderr, flush=True)
        raise MediaError(f"ffmpeg render failed: {ffmpeg_error(proc.stderr)}")
    return dst


def ffmpeg_error(stderr: str, limit: int = 600) -> str:
    """The useful part of ffmpeg's error output: the first lines name the cause (a filter
    with a bad size, an unreadable stream); the last ones only say that threads stopped."""
    lines = [ln.strip() for ln in (stderr or "").strip().splitlines() if ln.strip()]
    if not lines:
        return "no error output"
    noise = ("Terminating thread", "Task finished with error", "Could not open encoder before EOF",
             "Nothing was written into output file", "Conversion failed")
    cause = [ln for ln in lines if not any(n in ln for n in noise)]
    text = " | ".join((cause or lines)[:3])
    return text if len(text) <= limit else text[:limit - 1] + "…"
