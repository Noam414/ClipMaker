"""End-to-end pipeline: input video -> clips + clips.json.

Stages (D-013 order): probe, transcribe (audio only), sentence segmentation + clip selection,
scene-cut detection on the selected ranges only, dead-air removal, frame-accurate cut with a
speaker-following 9:16 crop and burned-in captions.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from clipmaker.media import probe

CLIPS_SCHEMA_VERSION = 1


def render_workers(n_clips: int) -> int:
    """Parallel clip renders: `CLIPMAKER_RENDER_WORKERS`, else one per CPU core (max 4)."""
    env = os.environ.get("CLIPMAKER_RENDER_WORKERS", "").strip()
    wanted = int(env) if env.isdigit() and int(env) > 0 else min(4, os.cpu_count() or 1)
    return max(1, min(wanted, n_clips))


def run_pipeline(input_path: str | Path, out_dir: str | Path, language: str | None = None,
                 transcribe: bool = True, max_clips: int | None = None,
                 clip_cap: int | None = None,
                 render: bool = True, captions: bool = True,
                 remove_dead_air: bool = True, reframe: bool = True,
                 caption_style: str = "bold", keywords: bool = True, emoji: bool = False,
                 hook_title: bool = True, progress_bar: bool = True, zoom: bool = True,
                 layout: str = "single", aspect: str = "9:16", brand: dict | None = None,
                 thorough: bool = False, refine: str | bool | None = None,
                 progress: Callable[[str, float], None] | None = None,
                 on_clip: Callable[[dict], None] | None = None,
                 on_preview: Callable[[dict], None] | None = None,
                 video_source: Callable[[dict], tuple[Path, float]] | None = None) -> dict:
    """`progress(stage, fraction)` is called as the stages advance (fraction 0..1).
    `on_clip(clip)` is called with each clip's clips.json entry as soon as that clip is
    rendered (from the calling thread), so a UI can show clips one by one.
    `on_preview(clip)` (M10) is called from the render worker as soon as a clip's camera
    path, kept ranges and caption words are known, before its MP4 is encoded; the entry
    then has a `preview` dict (see `preview_entry`) and no `file` yet.

    `video_source(clip)` (M5.5 sections mode): `input_path` is then audio only, and the
    video of each selected clip comes from `video_source`, which returns a local file and
    that file's start time in the source (e.g. a platform link's padded section). Scene
    detection, reframing and render then run on that file, with times shifted back."""
    started = time.perf_counter()
    report = progress or (lambda stage, frac: None)
    report("probe", 0.0)
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe(input_path)
    result = {
        "schema_version": CLIPS_SCHEMA_VERSION,
        "input": {"file": input_path.name, **asdict(info)},
        "transcript": None,
        "scene_cuts": None,
        "clips": [],
        "timings": {},
    }
    t0 = time.perf_counter()
    info_ok = info.has_audio and transcribe
    if info_ok:
        from clipmaker.transcribe import transcribe as run_asr

        report("transcribe", 0.02)

        # inputs over an hour are pre-scanned unless `thorough` (D-045)
        result["transcript"] = run_asr(input_path, language=language,
                                       prescan=False if thorough else None).to_dict()
    result["timings"]["transcribe_seconds"] = round(time.perf_counter() - t0, 3) if info_ok else None
    if result["transcript"] and result["transcript"].get("cached"):
        result["timings"]["transcript_cached"] = True
    if result["transcript"]:
        from dataclasses import asdict as _asdict

        from clipmaker.segment import candidate_clips, select_clips, split_sentences

        report("highlights", 0.5)
        sentences = split_sentences(result["transcript"]["segments"])
        result["sentences"] = [_asdict(x) for x in sentences]
        from clipmaker.highlights import rescore

        candidates = candidate_clips(sentences)
        parts = rescore(candidates, sentences)
        from clipmaker.llm_scoring import blend_scores, scorer_from_env

        for cid, llm in blend_scores(candidates, scorer_from_env()).items():
            parts[cid]["llm"] = round(llm, 3)
        if not max_clips or max_clips < 1:
            from clipmaker.segment import auto_max_clips

            # duration of the speech span when the container reports none (e.g. bare audio)
            span = info.duration or (sentences[-1].end if sentences else 0.0)
            max_clips = auto_max_clips(span)
        if clip_cap and clip_cap > 0:  # the visitor's clips left today (D-054)
            max_clips = min(max_clips, clip_cap)
        result["max_clips"] = max_clips
        # M10: the moment start/end and words of every clip are known; with a preview-first
        # page this (plus the clip's camera path) is the floor for time-to-first-preview.
        result["timings"]["clips_chosen_seconds"] = round(time.perf_counter() - started, 3)
        for n, c in enumerate(select_clips(candidates, max_clips=max_clips), 1):
            result["clips"].append({
                "id": f"clip_{n:02d}", "start": round(c.start, 3), "end": round(c.end, 3),
                "duration": round(c.duration, 3), "text": c.text, "score": c.score,
                "score_parts": parts[id(c)],
            })
        from clipmaker.refine import refine_model, refine_clips

        if refine_model(refine) and result["clips"]:
            # D-049: the chosen clips only, re-transcribed with a stronger model (opt-in)
            report("refine", 0.51)
            t_refine = time.perf_counter()
            result["refine"] = refine_clips(input_path, result["transcript"], result["clips"],
                                            model=refine)
            result["timings"]["refine_seconds"] = round(time.perf_counter() - t_refine, 3)
    if info.has_video and not video_source:
        # D-013 order: clips are chosen from the audio/transcript alone, so scene detection
        # only decodes the chosen ranges (+ padding). Without clips (no speech) the whole
        # video is scanned, so scene cuts are still reported.
        from clipmaker.scenes import detect_scene_cuts, detect_scene_cuts_in

        t0 = time.perf_counter()
        report("scenes", 0.52)
        spans = [(c["start"], c["end"]) for c in result["clips"]]
        result["scene_cuts"] = detect_scene_cuts_in(input_path, spans, info.duration) if spans \
            else detect_scene_cuts(input_path)
        result["scene_cuts_scope"] = "clips" if spans else "full"
        result["timings"]["scenes_seconds"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    if video_source:
        result["scene_cuts"], result["scene_cuts_scope"] = [], "sections"
        result["video_source"] = "sections"
    if render and result["clips"] and (info.has_video or video_source):
        from clipmaker.reframe import FaceDetector
        from clipmaker.scenes import detect_scene_cuts

        cuts = result["scene_cuts"] or []
        all_words = [w for seg in result["transcript"]["segments"] for w in seg["words"]]
        opts = dict(remove_dead_air=remove_dead_air, captions=captions, reframe=reframe,
                    caption_style=caption_style, keywords=keywords, emoji=emoji,
                    hook_title=hook_title, progress_bar=progress_bar, zoom=zoom, layout=layout,
                    aspect=aspect, brand=brand or {})
        preview_lock = threading.Lock()

        def preview_ready(clip: dict) -> None:
            with preview_lock:  # M10: the first clip that could play in a preview-first page
                result["timings"].setdefault("preview_ready_seconds",
                                             round(time.perf_counter() - started, 3))
            if on_preview:
                on_preview(clip)

        opts["on_preview"] = preview_ready
        local = threading.local()  # one face detector per worker: cv2 detectors aren't thread-safe

        def render_one(clip: dict) -> None:
            if reframe and not hasattr(local, "detector"):
                local.detector = FaceDetector()
            detector = getattr(local, "detector", None)
            t_fetch = time.perf_counter()
            if video_source:  # sections mode: this clip's video only, starting at `off`
                src, off = video_source(clip)
                src, off = Path(src), float(off)
                vinfo = probe(src)
                clip_cuts = [round(t + off, 3) for t in detect_scene_cuts(src)]
                result["scene_cuts"].extend(clip_cuts)  # list.extend is atomic under the GIL
                clip["source_offset"] = round(off, 3)
            else:
                src, off, vinfo, clip_cuts = input_path, 0.0, info, cuts
            fetch_seconds = time.perf_counter() - t_fetch
            render_clip_entry(clip, src, off, vinfo, all_words, result["transcript"]["segments"],
                              clip_cuts, out_dir, detector, opts)
            if video_source:
                clip["timings"]["fetch_seconds"] = round(fetch_seconds, 3)

        # Clips render in parallel (M5.5): ffmpeg's filter chain is mostly single-threaded,
        # so two clips at once use the cores better than one. Progress is reported from
        # this thread only, as clips finish.
        clips = result["clips"]
        workers = render_workers(len(clips))
        result["render_workers"] = workers
        report(f"render 0/{len(clips)}", 0.55)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(render_one, c): c for c in clips}
            for done, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if done == 1:  # M10: today a clip is first playable once its MP4 exists
                    result["timings"]["first_clip_seconds"] = round(time.perf_counter() - started, 3)
                if on_clip:
                    on_clip(futures[fut])
                report(f"render {done}/{len(clips)}", 0.55 + 0.43 * done / len(clips))
    if video_source and result["scene_cuts"]:
        result["scene_cuts"] = sorted(set(result["scene_cuts"]))
    result["timings"]["render_seconds"] = round(time.perf_counter() - t0, 3)
    result["timings"]["total_seconds"] = round(time.perf_counter() - started, 3)
    (out_dir / "clips.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def preview_entry(track: list[list[float]], off: float, ranges: list[list[float]],
                  words: list[dict], size: tuple[int, int], source_size: tuple[int, int],
                  captions: dict | None = None) -> dict:
    """What a browser needs to play a clip from the source before its MP4 exists (M10, D-068):
    the crop window over time in source seconds ([t, x, y, w, h], linear between rows), the
    source ranges that are kept (dead air removed), and the caption words on the output
    timeline ([word, start, end]). `offset` is the source time at which the played file starts
    (sections mode); `captions` holds the lines and look (`captions.preview_captions`)."""
    return {
        "offset": round(off, 3),
        "crop_track": [[round(row[0] + off, 3), *row[1:]] for row in track],
        "kept_ranges": [[round(a, 3), round(b, 3)] for a, b in ranges],
        "words": [[w["word"], w["start"], w["end"]] for w in words],
        "size": list(size),
        "source_size": list(source_size),
        "captions": captions,
    }


def emoji_overlays(events: list[dict]) -> list | None:
    """Colour emoji image overlays for write_ass `emoji_events` (D-033); None when any
    image can't be had, so the caller falls back to symbol glyphs for the whole clip."""
    from clipmaker.keywords import TWEMOJI
    from clipmaker.models import twemoji
    from clipmaker.render import Overlay

    out = []
    for e in events:
        image = twemoji(TWEMOJI.get(e["symbol"], ""))
        if image is None:
            return None
        out.append(Overlay(image, e["x"] - e["size"] // 2, e["bottom"] - e["size"], e["size"],
                           e["start"], e["end"]))
    return out


RENDER_OPTIONS = ("remove_dead_air", "captions", "reframe", "caption_style", "keywords", "emoji",
                  "hook_title", "progress_bar", "zoom", "layout", "emoji_style", "aspect", "brand")
LAYOUTS = ("single", "split")  # split: two stacked panels when two people don't fit (D-032)


def render_clip_entry(clip: dict, src: Path, off: float, vinfo, all_words: list[dict],
                      segments: list[dict], clip_cuts: list[float], out_dir: Path, detector,
                      opts: dict, words: list[dict] | None = None, title: str | None = None,
                      name: str | None = None) -> dict:
    """Render one clip entry (`clip["start"]..clip["end"]` in source time) from `src`, whose
    time 0 is `off` in the source, and fill in its clips.json fields. Shared by the pipeline
    and by re-rendering an edited clip (M5): `words` replaces the transcript's words for the
    captions (edited text, source times) and `title` the automatic hook title."""
    from clipmaker.brand import apply_brand, fonts_dir_for, logo_box
    from clipmaker.captions import (STYLES, SPLIT_MARGIN_V, caption_keywords, clip_words, group_words,
                                    preview_captions, write_ass)
    from clipmaker.keywords import PUNCH_IN_SCALE, punch_ins, zoom_expression
    from clipmaker.keywords import hook_title as make_title
    from clipmaker.reframe import plan_reframe
    from clipmaker.render import ASPECTS, center_crop, output_size, render_clip
    from clipmaker.trim import cut_spans, drop_words_in, filler_spans, kept_ranges, output_duration, remap_words

    o = {"remove_dead_air": True, "captions": True, "reframe": True, "caption_style": "bold",
         "keywords": True, "emoji": False, "hook_title": True, "progress_bar": True, "zoom": True,
         "layout": "single", "emoji_style": "color", "aspect": "9:16", "brand": {},
         **{k: v for k, v in opts.items() if k in RENDER_OPTIONS}}
    o["on_preview"] = opts.get("on_preview")  # a callable, not a stored render option
    name = name or f"{clip['id']}.mp4"
    aspect = o["aspect"] if o["aspect"] in ASPECTS else "9:16"
    out_w, out_h = output_size(aspect)
    if aspect != "9:16":  # the split panels are 9:8 halves of a 9:16 frame (D-032)
        o["layout"] = "single"
    crop = center_crop(vinfo.width, vinfo.height, out_w, out_h)
    brand = o["brand"] or {}
    ranges = kept_ranges(segments, clip["start"], clip["end"]) \
        if o["remove_dead_air"] else [[clip["start"], clip["end"]]]
    fillers = filler_spans(all_words, clip["start"], clip["end"]) if o["remove_dead_air"] else []
    if fillers:  # "um"/"uh" inside sentences, only where the refine pass gave real word times (D-051)
        ranges = cut_spans(ranges, fillers)
    t_clip = time.perf_counter()
    s0, s1 = clip["start"] - off, clip["end"] - off  # times inside `src`
    plan = plan_reframe(src, s0, s1, vinfo.width, vinfo.height, crop,
                        [c - off for c in clip_cuts], detector,
                        layout=o["layout"] if o["layout"] in LAYOUTS else "single") if o["reframe"] else None
    t_render = time.perf_counter()
    split = bool(plan and plan.panels)
    subs = None
    zoom_expr = None
    overlays = None
    if o["captions"]:
        source_words = words if words is not None else all_words
        cw = remap_words(drop_words_in(clip_words(source_words, clip["start"], clip["end"]), fillers), ranges)
        caps = group_words(cw, 0.0)
        if title is None:
            title = make_title(clip["text"]) if o["hook_title"] else ""
        style = apply_brand(STYLES.get(o["caption_style"], STYLES["bold"]), brand)
        ass_args = dict(style=style, keywords=o["keywords"], emoji=o["emoji"],
                        title=title or None, margin_v=SPLIT_MARGIN_V if split else None,
                        progress_duration=output_duration(ranges) if o["progress_bar"] else None)
        ass_path = Path(out_dir) / f"{Path(name).stem}.ass"
        events: list[dict] | None = [] if o["emoji"] and o["emoji_style"] == "color" else None
        ass_args.update(width=out_w, height=out_h)
        subs = write_ass(caps, ass_path, emoji_events=events, **ass_args)
        overlays = emoji_overlays(events or [])
        if events and overlays is None:  # an image is missing (offline?): symbol glyphs instead
            subs = write_ass(caps, ass_path, **ass_args)
        if events:  # output-time windows of the colour emoji
            clip["emoji"] = [[e["symbol"], e["start"], e["end"]] for e in events]
        clip["emoji_style"] = ("color" if events is not None and overlays is not None else "symbols") \
            if o["emoji"] else None
        clip["title"] = title
        clip["progress_bar"] = o["progress_bar"]
        windows = punch_ins(caps) if o["zoom"] and not split else []  # no zoom across the seam
        zoom_expr = zoom_expression(windows)
        clip["punch_ins"] = [list(w) for w in windows]
        clip["punch_in_scale"] = PUNCH_IN_SCALE
        clip["captions_file"] = subs.name
        clip["caption_style"] = o["caption_style"]
        clip["caption_keywords"] = caption_keywords(caps) if (o["keywords"] or o["emoji"]) else []
    box = logo_box(brand, out_w, out_h)
    if box:  # brand watermark for the whole clip, drawn last (D-036)
        from clipmaker.render import Overlay

        x, y, w, h = box
        overlays = (overlays or []) + [Overlay(Path(brand["logo"]), x, y, w, 0.0,
                                               output_duration(ranges) + 1.0, pop=False, h=h,
                                               opacity=brand.get("logo_opacity", 1.0))]
    if brand:
        clip["brand"] = {k: (Path(v).name if k in ("logo", "font_file") else v) for k, v in brand.items()}
    if o.get("on_preview"):
        track = plan.track() if plan else [[s0, crop.x, crop.y, crop.w, crop.h]]
        clip["preview"] = preview_entry(track, off, ranges, cw if o["captions"] else [],
                                        (out_w, out_h), (vinfo.width, vinfo.height),
                                        preview_captions(caps, style, out_w, out_h,
                                                         SPLIT_MARGIN_V if split else None)
                                        if o["captions"] else None)
        clip["layout"] = "split" if split else "single"
        o["on_preview"](clip)
    t_caps = time.perf_counter()
    render_clip(src, Path(out_dir) / name, s0, s1,
                plan.crop if plan else crop, subtitles=subs,
                ranges=[[a - off, b - off] for a, b in ranges],
                xy=plan.filter_xy(s0) if plan else None,
                zoom=zoom_expr, fps=vinfo.fps, panels=plan.panel_filters(s0) if split else None,
                overlays=overlays or None, size=(out_w, out_h),
                fonts_dir=fonts_dir_for(brand, out_dir) if subs else None)
    clip["aspect"] = aspect
    clip["width"], clip["height"] = out_w, out_h
    clip["timings"] = {"reframe_seconds": round(t_render - t_clip, 3),
                       "encode_seconds": round(time.perf_counter() - t_caps, 3)}
    clip["output_duration"] = round(output_duration(ranges), 3)
    clip["file"] = name
    clip["kept_ranges"] = ranges
    if fillers:
        clip["fillers_cut"] = len(fillers)
    track = plan.track() if plan else [[s0, crop.x, crop.y, crop.w, crop.h]]
    clip["crop_track"] = [[round(row[0] + off, 3), *row[1:]] for row in track]
    clip["reframe"] = f"follow-{plan.axis}:{plan.source}" if plan and plan.axis else "static"
    clip["layout"] = "split" if split else "single"
    if split:  # one source-time crop track per panel, top to bottom
        clip["panel_tracks"] = [[[round(r[0] + off, 3), *r[1:]] for r in p.track()] for p in plan.panels]
    return clip
