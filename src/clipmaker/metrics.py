"""Eval metrics: compare pipeline output (clips.json) with fixture ground truth.

clips.json fields the metrics read (all optional except clips[].start/end):
    transcript.text                       full transcript text (for WER)
    scene_cuts: [seconds, ...]            detected hard cuts in the source
    clips[]: start, end                   source-time range of the clip
             file                         rendered clip, relative to out_dir
             kept_ranges: [[s, e], ...]   source ranges actually kept (after dead-air removal)
             crop_track: [[t, x, y, w, h], ...]  source-time crop window
             punch_ins: [[s, e], ...]     output-time zoom windows (scaled by punch_in_scale)
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from bisect import bisect_left
from pathlib import Path

from clipmaker.loudness import TARGET_LUFS, measure

BOUNDARY_TOL = 0.5
SCENE_TOL = 0.2
MIN_CLIP_S, MAX_CLIP_S = 5.0, 90.0


# ----------------------------------------------------------------- text / WER
_EN_NUMBERS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
               "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
_DIGIT_WORDS = {str(i): w for i, w in enumerate(_EN_NUMBERS)}


def normalize_words(text: str) -> list[str]:
    """Lowercase, drop punctuation, spell out small English numbers ("5" -> "five")."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text)  # \w covers Hebrew letters
    words = [w.strip("'") for w in text.split() if w.strip("'")]
    return [_DIGIT_WORDS.get(w, w) for w in words]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


# ------------------------------------------------------------ timing metrics
def sentence_boundaries(segments: list[dict]) -> tuple[list[float], list[float]]:
    return sorted(s["start"] for s in segments), sorted(s["end"] for s in segments)


def _near(value: float, points: list[float], tol: float) -> bool:
    i = bisect_left(points, value)
    return any(abs(points[k] - value) <= tol for k in (i - 1, i) if 0 <= k < len(points))


def boundary_accuracy(clips: list[dict], segments: list[dict], tol: float = BOUNDARY_TOL) -> float | None:
    if not clips or not segments:
        return None
    starts, ends = sentence_boundaries(segments)
    ok = sum(_near(c["start"], starts, tol) and _near(c["end"], ends, tol) for c in clips)
    return ok / len(clips)


def hook_start_rate(clips: list[dict], segments: list[dict], tol: float = BOUNDARY_TOL) -> float | None:
    hooks = sorted(s["start"] for s in segments if s.get("kind") == "hook")
    if not clips or not segments:
        return None
    return sum(_near(c["start"], hooks, tol) for c in clips) / len(clips)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def dead_air_remaining(clips: list[dict], dead_air: list[dict]) -> float | None:
    if not clips:
        return None
    total = 0.0
    for c in clips:
        ranges = c.get("kept_ranges") or [[c["start"], c["end"]]]
        for s, e in ranges:
            total += sum(_overlap(s, e, d["start"], d["end"]) for d in dead_air)
    return round(total, 3)


def scene_cut_pr(detected: list[float] | None, truth: list[float], tol: float = SCENE_TOL):
    if detected is None or not truth:
        return None, None
    truth_s = sorted(truth)
    det_s = sorted(detected)
    tp_det = sum(_near(d, truth_s, tol) for d in det_s)
    tp_truth = sum(_near(t, det_s, tol) for t in truth_s)
    precision = tp_det / len(det_s) if det_s else 1.0
    return precision, tp_truth / len(truth_s)


def _interp_track(track: list[list[float]], t: float) -> list[float] | None:
    if not track:
        return None
    if t <= track[0][0]:
        return track[0][1:]
    for (t0, *a), (t1, *b) in zip(track, track[1:]):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return [x + (y - x) * f for x, y in zip(a, b)]
    return track[-1][1:]


def _visible_crop(crop: list[float], zoom: float) -> list[float]:
    """Source window actually visible when the 1080x1920 output is zoomed by `zoom`
    about (centre, ZOOM_ANCHOR_Y), as render.zoom_filter does."""
    from clipmaker.render import ZOOM_ANCHOR_Y

    x, y, w, h = crop
    if zoom <= 1.0:
        return [x, y, w, h]
    k = 1 - 1 / zoom
    return [x + 0.5 * w * k, y + ZOOM_ANCHOR_Y * h * k, w / zoom, h / zoom]


def _zoom_at(clip: dict, t: float) -> float | None:
    """Punch-in zoom at source time t, or None if t was cut out of the clip."""
    from clipmaker.trim import map_time

    ranges = clip.get("kept_ranges") or [[clip["start"], clip["end"]]]
    ot = map_time(ranges, t)
    if ot is None:
        return None
    for a, b in clip.get("punch_ins") or []:
        if a <= ot <= b:
            return float(clip.get("punch_in_scale", 1.12))
    return 1.0


def face_inside_rate(clips: list[dict], face_track: list[list[float]] | None,
                     face_box: list[float] | None) -> float | None:
    """Share of face_track samples (inside the kept parts of each clip) whose face box sits
    fully inside the visible frame: the crop, narrowed during zoom punch-ins."""
    if not clips or not face_track or not face_box:
        return None
    fw, fh = face_box
    total = inside = 0
    for c in clips:
        crop = c.get("crop_track")
        if not crop:
            return None
        for t, cx, cy in face_track:
            if not (c["start"] <= t <= c["end"]):
                continue
            zoom = _zoom_at(c, t)
            if zoom is None:
                continue
            x, y, w, h = _visible_crop(_interp_track(crop, t), zoom)
            total += 1
            inside += (cx - fw / 2 >= x - 1 and cx + fw / 2 <= x + w + 1
                       and cy - fh / 2 >= y - 1 and cy + fh / 2 <= y + h + 1)
    return inside / total if total else None


def camera_still_share(clips: list[dict]) -> float | None:
    """Share of the clips' time in which the crop doesn't move (D-084)."""
    still = total = 0.0
    for c in clips:
        rows = c.get("crop_track") or []
        for a, b in zip(rows, rows[1:]):
            total += b[0] - a[0]
            still += (b[0] - a[0]) * (abs(b[1] - a[1]) + abs(b[2] - a[2]) <= 1)
    return round(still / total, 4) if total else None


def split_faces_rate(clips: list[dict], faces: list[list[float]] | None,
                     face_box: list[float] | None, step: float = 0.5) -> float | None:
    """Split screen (D-032): share of (sample time, person) pairs where that person's face box
    sits fully inside its own panel (people ordered left to right, panels top to bottom).
    `faces` are static face centres. A clip that isn't split counts as all misses."""
    if not clips or not faces or not face_box:
        return None
    fw, fh = face_box
    faces = sorted(faces)
    total = inside = 0
    for c in clips:
        panels = c.get("panel_tracks") or []
        for a, b in c.get("kept_ranges") or [[c["start"], c["end"]]]:
            t = a
            while t <= b:
                for i, (cx, cy) in enumerate(faces):
                    total += 1
                    if i < len(panels):
                        x, y, w, h = _interp_track(panels[i], t)
                        inside += (cx - fw / 2 >= x - 1 and cx + fw / 2 <= x + w + 1
                                   and cy - fh / 2 >= y - 1 and cy + fh / 2 <= y + h + 1)
                t += step
    return inside / total if total else None


# ------------------------------------------------------------ output checks
def check_output(path: Path, size: tuple[int, int] = (1080, 1920)) -> dict:
    """ffprobe passes, the expected output `size` (1080x1920 unless another aspect was
    chosen), audio present, duration within limits."""
    from clipmaker.media import MediaError, probe

    try:
        info = probe(path)
    except MediaError as exc:
        return {"valid": False, "reason": str(exc)[:200]}
    problems = []
    if (info.width, info.height) != tuple(size):
        problems.append(f"size {info.width}x{info.height}")
    if not info.has_audio:
        problems.append("no audio")
    if not (MIN_CLIP_S <= info.duration <= MAX_CLIP_S):
        problems.append(f"duration {info.duration:.1f}s")
    return {"valid": not problems, "reason": ", ".join(problems) or None, "duration": round(info.duration, 2)}


def fit_picture_error(src: Path, out: Path, clip: dict, t: float = 1.0) -> float:
    """Layout "fit" (D-091): mean absolute difference (0-255) between the source frame shown
    `t` seconds into the clip and the picture inside `clip["fit_box"]`. A cropped, stretched or
    misplaced picture scores high; the same picture scores a few units (compression)."""
    import numpy as np

    x, y, w, h = clip["fit_box"]

    def grab(path: Path, at: float, vf: str):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
                              "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).astype(int)

    shown = grab(out, t, f"crop={w}:{h}:{x}:{y}")
    want = grab(src, clip["kept_ranges"][0][0] + t, f"scale={w}:{h}:flags=bicubic")
    return float(np.abs(shown - want).mean())


def facecam_purity(clips: list[dict], cam: list[float] | None) -> float | None:
    """Layout "gaming" (D-094): mean share of the top panel's picture that is really the
    facecam `cam` (x, y, w, h), not the game around it. A clip without the layout counts 0."""
    if not clips or not cam:
        return None
    shares = []
    for c in clips:
        if c.get("layout") != "gaming":
            shares.append(0.0)
            continue
        _, x, y, w, h = c["panel_tracks"][0][0]
        iw = min(x + w, cam[0] + cam[2]) - max(x, cam[0])
        ih = min(y + h, cam[1] + cam[3]) - max(y, cam[1])
        shares.append(max(iw, 0) * max(ih, 0) / (w * h))
    return sum(shares) / len(shares)


def contact_sheet(clip: Path, out_png: Path, tiles: int = 6) -> bool:
    from clipmaker.media import probe

    try:
        dur = probe(clip).duration
    except Exception:
        return False
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fps = tiles / max(dur, 0.1)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(clip),
         "-vf", f"fps={fps:.4f},scale=270:-2,tile={tiles}x1:padding=8:color=white", "-frames:v", "1", str(out_png)],
        capture_output=True,
    )
    return proc.returncode == 0


# ------------------------------------------------------------ speed (M5.5, D-013)
SPEED_TARGET_S = 300.0
SPEED_TARGET_MINUTES = 60.0
PER_CLIP_STAGES = ("render_seconds",)
FIRST_PREVIEW_TARGET_S = 15.0  # M10: the owner's target for the first playable clip
# milestones (seconds since start), not stages: they must not be summed with the stages
NON_STAGE_TIMINGS = ("total_seconds", "clips_chosen_seconds", "first_clip_seconds",
                     "preview_ready_seconds")


def speed_report(result: dict | None, elapsed: float, duration: float,
                 target_minutes: float = SPEED_TARGET_MINUTES) -> dict | None:
    """Wall-clock time to all clips, per-stage timings, and an extrapolation to a
    `target_minutes` input: stages that scale with input length (everything except
    rendering, model loading included) are scaled linearly; per-clip stages are kept
    as they are, since the number of clips is capped (max_clips) regardless of length.
    Scene detection counts as per-clip when it only scanned the selected ranges."""
    if result is None or not duration:
        return None
    timings = dict(result.get("timings") or {})
    if timings.get("refine_in_render"):  # D-070: runs while clips render; don't count it twice
        timings.pop("refine_seconds", None)
    per_clip_keys = list(PER_CLIP_STAGES)
    if result.get("scene_cuts_scope") == "clips":  # scene detection only decodes the clips (D-013)
        per_clip_keys.append("scenes_seconds")
    per_clip = sum(timings.get(k) or 0.0 for k in per_clip_keys)
    per_input = max(0.0, elapsed - per_clip)
    factor = target_minutes * 60.0 / duration
    stages = {k.removesuffix("_seconds"): v for k, v in timings.items()
              if k not in NON_STAGE_TIMINGS and v is not None and not isinstance(v, bool)}
    stages["other"] = round(max(0.0, elapsed - sum(stages.values())), 3)
    extrapolated = per_input * factor + per_clip
    return {
        "time_to_all_clips_s": round(elapsed, 1),
        "input_minutes": round(duration / 60.0, 2),
        "stages_s": {k: round(v, 1) for k, v in stages.items()},
        f"extrapolated_{int(target_minutes)}min_s": round(extrapolated, 1),
        "target_s": SPEED_TARGET_S,
        "meets_target": extrapolated <= SPEED_TARGET_S,
        **first_preview_report(result, factor),
    }


def first_preview_report(result: dict, factor: float = 1.0) -> dict:
    """M10 (docs/SPEED_PLAN.md): time until the first clip can be watched.

    `time_to_first_preview_s` is what the product does: since D-069 the page plays a clip
    from the source as soon as its preview data exists (`preview_ready`; server side, the
    page's 2 s polling comes on top). Older records have no such data; for them, and in
    every history line before 2026-12-22, it is the first MP4, now `first_mp4_s`.
    `preview_floor_s` is what a preview-first page would reach with the current
    stages: every clip's start/end and words are known (`clips_chosen`) plus the camera
    path of the fastest clip; refine, scenes and encoding move off the critical path.
    Both are also extrapolated to the target input length (`factor`): the time up to
    clip choice scales with the input, the per-clip part does not."""
    timings = result.get("timings") or {}
    chosen, first = timings.get("clips_chosen_seconds"), timings.get("first_clip_seconds")
    if chosen is None:
        return {}
    reframes = [(c.get("timings") or {}).get("reframe_seconds") for c in result.get("clips") or []]
    reframes = [r for r in reframes if r is not None]
    camera = min(reframes) if reframes else 0.0
    out = {"clips_chosen_s": round(chosen, 1),
           "preview_floor_s": round(chosen + camera, 1),
           f"preview_floor_{int(SPEED_TARGET_MINUTES)}min_s": round(chosen * factor + camera, 1)}
    ready = timings.get("preview_ready_seconds")
    if ready is not None:
        out["preview_ready_s"] = round(ready, 1)
        out[f"preview_ready_{int(SPEED_TARGET_MINUTES)}min_s"] = round(chosen * factor + (ready - chosen), 1)
    if first is not None:
        out["first_mp4_s"] = round(first, 1)
        out[f"first_mp4_{int(SPEED_TARGET_MINUTES)}min_s"] = round(chosen * factor + (first - chosen), 1)
    playable = ready if ready is not None else first
    if playable is not None:
        out["time_to_first_preview_s"] = round(playable, 1)
        out[f"first_preview_{int(SPEED_TARGET_MINUTES)}min_s"] = round(chosen * factor + (playable - chosen), 1)
    out["first_preview_target_s"] = FIRST_PREVIEW_TARGET_S
    return out


# ------------------------------------------------------------ per fixture
def score_fixture(gt: dict, result: dict | None, out_dir: Path, elapsed: float,
                  frames_dir: Path | None = None) -> dict:
    duration = gt.get("probed_duration") or gt.get("duration") or 0
    metrics: dict = {
        "wer": None, "boundary_accuracy": None, "hook_start_rate": None,
        "dead_air_remaining_s": None, "face_inside_rate": None,
        "scene_cut_precision": None, "scene_cut_recall": None,
        "valid_output_rate": None, "clip_count": 0,
        "seconds_per_input_minute": round(elapsed / (duration / 60), 2) if duration else None,
    }
    metrics["time_to_all_clips_s"] = round(elapsed, 1)
    if result is None:
        return {"metrics": metrics, "clips": []}
    speed = speed_report(result, elapsed, duration) if gt.get("speed_fixture") else None
    segments = gt.get("speech_segments") or []
    clips = result.get("clips") or []
    metrics["clip_count"] = len(clips)

    transcript = (result.get("transcript") or {}).get("text")
    if transcript is not None and segments:
        metrics["wer"] = round(wer(" ".join(s["text"] for s in segments), transcript), 4)
    metrics["boundary_accuracy"] = boundary_accuracy(clips, segments)
    metrics["clip_caption_wer"] = clip_caption_wer(clips, segments)
    metrics["hook_start_rate"] = hook_start_rate(clips, segments)
    metrics["dead_air_remaining_s"] = dead_air_remaining(clips, gt.get("dead_air") or [])
    metrics["face_inside_rate"] = face_inside_rate(clips, gt.get("face_track"), gt.get("face_box_size"))
    metrics["camera_still_share"] = camera_still_share(clips)
    p, r = scene_cut_pr(result.get("scene_cuts"), gt.get("scene_cuts") or [])
    metrics["scene_cut_precision"], metrics["scene_cut_recall"] = p, r

    clip_reports = []
    for c in clips:
        rep = {"start": c["start"], "end": c["end"]}
        if c.get("error"):  # a clip the pipeline gave up on is an invalid output
            rep.update(valid=False, error=c["error"])
        elif c.get("file"):
            path = out_dir / c["file"]
            rep.update(check_output(path, (c.get("width", 1080), c.get("height", 1920))))
            if path.is_file():
                rep["lufs"] = measure(path, 0.0, [[0.0, c.get("output_duration") or 600.0]])
            if frames_dir is not None and path.is_file():
                contact_sheet(path, frames_dir / (Path(c["file"]).stem + ".png"))
        clip_reports.append(rep)
    levels = [rep["lufs"] for rep in clip_reports if rep.get("lufs") is not None]
    if levels:  # how far the worst clip is from the target
        metrics["loudness_error_db"] = round(max(abs(v - TARGET_LUFS) for v in levels), 2)
    checked = [c for c in clip_reports if "valid" in c]
    if checked:
        metrics["valid_output_rate"] = sum(c["valid"] for c in checked) / len(checked)
    report = {"metrics": metrics, "clips": clip_reports}
    if speed:
        report["speed"] = speed
    return report


def aggregate(per_fixture: dict[str, dict]) -> dict:
    keys = ["wer", "boundary_accuracy", "hook_start_rate", "dead_air_remaining_s", "face_inside_rate",
            "scene_cut_precision", "scene_cut_recall", "valid_output_rate", "seconds_per_input_minute",
            "split_faces_inside_rate", "fit_picture_error", "gaming_face_inside_rate", "facecam_purity",
            "aspect_valid_rate", "aspect_face_inside_rate",
            "clip_caption_wer", "camera_still_share", "loudness_error_db"]
    summary: dict = {"fixtures": len(per_fixture),
                     "clip_count": sum(r["metrics"]["clip_count"] for r in per_fixture.values()),
                     "errors": sum(1 for r in per_fixture.values() if r.get("error"))}
    # The speed fixture loops the same script; keep it out of the quality averages so the
    # summary stays comparable with earlier runs. Its own metrics stay in its fixture entry.
    quality = [r for r in per_fixture.values() if not r.get("speed")]
    for k in keys:
        vals = [r["metrics"][k] for r in quality if r["metrics"].get(k) is not None]
        if k == "dead_air_remaining_s":
            summary[k] = round(sum(vals), 3) if vals else None
        else:
            summary[k] = round(sum(vals) / len(vals), 4) if vals else None
    speed = next((r["speed"] for r in per_fixture.values() if r.get("speed")), None)
    if speed:
        summary["time_to_all_clips_s"] = speed["time_to_all_clips_s"]
        summary["extrapolated_60min_s"] = speed.get("extrapolated_60min_s")
        summary["speed_stages_s"] = speed["stages_s"]
        for k in ("time_to_first_preview_s", "first_preview_60min_s", "preview_floor_s",
                  "preview_floor_60min_s", "preview_ready_s", "preview_ready_60min_s",
                  "first_mp4_s", "first_mp4_60min_s"):
            if k in speed:
                summary[k] = speed[k]
    return summary


def clip_caption_wer(clips: list[dict], speech_segments: list[dict]) -> float | None:
    """WER of the clips' own text (what the captions show) against the ground-truth sentences
    whose middle lies inside each clip; the clips are pooled, so it is weighted by words."""
    ref, hyp = [], []
    for c in clips:
        inside = [s["text"] for s in speech_segments if c["start"] <= (s["start"] + s["end"]) / 2 <= c["end"]]
        if inside:
            ref.append(" ".join(inside))
            hyp.append(c.get("text") or "")
    return round(wer(" ".join(ref), " ".join(hyp)), 4) if ref else None


def stray_speech(segments, speech_segments, tolerance: float = 0.5) -> dict:
    """Transcript lines outside the ground-truth speech (audio-only fixtures, D-043).

    `segments` are transcript segments (dicts with start/end/text). Returns the seconds and
    count of lines that overlap no ground-truth speech segment widened by `tolerance`."""
    stray = [s for s in segments
             if not any(s["start"] < g["end"] + tolerance and s["end"] > g["start"] - tolerance
                        for g in speech_segments)]
    return {"stray_speech_s": round(sum(s["end"] - s["start"] for s in stray), 2),
            "stray_lines": len(stray)}


def clip_recall(reference: list[dict], found: list[dict], min_overlap: float = 0.5) -> float | None:
    """Share of `reference` clips (dicts with start/end) matched by a `found` clip that covers
    at least `min_overlap` of the shorter of the two (D-045: pre-scan vs a full transcription)."""
    if not reference:
        return None
    hits = 0
    for r in reference:
        for f in found:
            inter = min(r["end"], f["end"]) - max(r["start"], f["start"])
            shorter = min(r["end"] - r["start"], f["end"] - f["start"])
            if shorter > 0 and inter >= min_overlap * shorter:
                hits += 1
                break
    return hits / len(reference)


def _seconds_by_kind(spans: list[tuple[float, float]], stretches: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for start, end in spans:  # each span is credited to the stretch holding its midpoint
        mid = (start + end) / 2
        kind = next((s["kind"] for s in stretches if s["start"] <= mid < s["end"]), "other")
        out[kind] = out.get(kind, 0.0) + (end - start)
    return out


def prescan_stretch_metrics(kept: list[tuple[float, float]], found: list[tuple[float, float]],
                            stretches: list[dict], hot: str = "hot") -> dict:
    """Pre-scan ranking against labelled stretches (D-045 part 4b). `found` are the (start, end)
    of all speech chunks VAD found, `kept` those the pre-scan kept. Returns the share of the hot
    stretches' speech that was kept (recall), the share of the kept speech that came from hot
    stretches (precision) and the kept seconds per kind."""
    per_kind = _seconds_by_kind(kept, stretches)
    hot_total = _seconds_by_kind(found, stretches).get(hot, 0.0)
    kept_total = sum(per_kind.values())
    return {"prescan_hot_recall": round(min(per_kind.get(hot, 0.0) / hot_total, 1.0), 3) if hot_total else None,
            "prescan_hot_precision": round(per_kind.get(hot, 0.0) / kept_total, 3) if kept_total else None,
            "kept_s_by_kind": {k: round(v, 1) for k, v in sorted(per_kind.items())}}
