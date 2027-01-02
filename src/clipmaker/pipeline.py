"""End-to-end pipeline: input video -> clips + clips.json.

Stages (D-013 order): probe, transcribe (audio only), sentence segmentation + clip selection,
scene-cut detection on the selected ranges only and a speaker-following 9:16 crop (enough for
a preview in the page), accurate captions, dead-air removal, frame-accurate cut and render.
"""
from __future__ import annotations

import heapq
import itertools
import json
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from clipmaker.media import ProbeResult, probe

log = logging.getLogger(__name__)

CLIPS_SCHEMA_VERSION = 1


BACKGROUND_NICE = 10  # the clips after the best one (D-072)
REFINE_NICE = 5


def render_workers(n_clips: int) -> int:
    """Parallel clip renders: `CLIPMAKER_RENDER_WORKERS`, else one per CPU core (max 4)."""
    env = os.environ.get("CLIPMAKER_RENDER_WORKERS", "").strip()
    wanted = int(env) if env.isdigit() and int(env) > 0 else min(4, os.cpu_count() or 1)
    return max(1, min(wanted, n_clips))


def run_pipeline(input_path: str | Path | None, out_dir: str | Path, language: str | None = None,
                 transcribe: bool = True, max_clips: int | None = None,
                 clip_length: str = "auto",
                 clip_cap: int | None = None,
                 render: bool = True, captions: bool = True,
                 remove_dead_air: bool = True, reframe: bool = True,
                 caption_style: str = "bold", keywords: bool = True, emoji: bool = False,
                 hook_title: bool = True, progress_bar: bool = True, zoom: bool = True,
                 layout: str = "single", aspect: str = "9:16", brand: dict | None = None,
                 clean: bool = False,
                 thorough: bool = False, refine: str | bool | None = None,
                 progress: Callable[[str, float], None] | None = None,
                 on_clip: Callable[[dict], None] | None = None,
                 on_preview: Callable[[dict], None] | None = None,
                 video_source: Callable[[dict], tuple[Path, float]] | None = None,
                 selection: dict | None = None, asr_memo=None,
                 wanted: Callable[[], list[str]] | None = None) -> dict:
    """`progress(stage, fraction)` is called as the stages advance (fraction 0..1).
    `on_clip(clip)` is called with each clip's clips.json entry as soon as that clip is
    rendered (from the calling thread), so a UI can show clips one by one.
    `on_preview(clip)` (M10) is called from a worker thread as soon as a clip can be watched
    in the page, before refine and before its MP4 is encoded: a copy of the entry with a
    `preview` dict (see `preview_entry`) and no `file` yet.

    `video_source(clip)` (M5.5 sections mode): `input_path` is then audio only, and the
    video of each selected clip comes from `video_source`, which returns a local file and
    that file's start time in the source (e.g. a platform link's padded section). Scene
    detection, reframing and render then run on that file, with times shifted back.

    `selection` (D-076, with `video_source` only; `input_path` may be None): a transcript that
    only chooses where the clips are (`ytcaptions.selection_from`). Each clip's section is
    then transcribed here: its exact start/end and all its words come from that.

    `clip_length` (D-089): "auto" (15-60 s), "short", "medium" or "long" (`segment.CLIP_LENGTHS`).

    `clean` (D-093): swear words masked in captions and titles, and silenced.

    `asr_memo` (D-081): `transcribe` results from while the audio was downloading.

    `wanted()` (D-087): ids of the clips the user is waiting for, asked about once a second
    while clips are made; their remaining work goes before the other clips'."""
    from clipmaker.segment import CLIP_LENGTHS

    if clip_length not in CLIP_LENGTHS:
        raise ValueError(f"clip_length must be one of {list(CLIP_LENGTHS)}")
    started = time.perf_counter()
    report = progress or (lambda stage, frac: None)
    report("probe", 0.0)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if selection:
        if not (video_source and render):
            raise ValueError("selection needs a video_source and rendering")
        info = ProbeResult(selection["duration"], None, None, False, True, None)
    else:
        input_path = Path(input_path)
        info = probe(input_path)
    result = {
        "schema_version": CLIPS_SCHEMA_VERSION,
        "input": {"file": input_path.name if input_path else None, **asdict(info)},
        "selection_source": selection["source"] if selection else "asr",
        "transcript": None,
        "scene_cuts": None,
        "clips": [],
        "timings": {},
    }
    t0 = time.perf_counter()
    info_ok = info.has_audio and transcribe and not selection
    if selection:
        from clipmaker.refine import preload

        preload(refine, selection["language"])
        result["selection"] = {k: v for k, v in selection.items() if k not in ("source", "segments")}
        result["transcript"] = {"language": selection["language"], "model": "sections",
                                "segments": selection["segments"]}
    if info_ok:
        from clipmaker.transcribe import transcribe as run_asr

        report("transcribe", 0.02)
        from clipmaker.refine import available as refine_available
        from clipmaker.refine import preload, refine_model

        # D-072: with accurate captions on, the fast words only choose the clips
        selection_only = bool(refine_model(refine) and refine_available())
        if render:  # M10: the refine model loads while the main transcription runs
            preload(refine, language)

        # inputs over an hour are pre-scanned unless `thorough` (D-045)
        result["transcript"] = run_asr(input_path, language=language,
                                       prescan=False if thorough else None,
                                       selection_only=selection_only, memo=asr_memo).to_dict()
    result["timings"]["transcribe_seconds"] = round(time.perf_counter() - t0, 3) if info_ok else None
    if result["transcript"] and result["transcript"].get("cached"):
        result["timings"]["transcript_cached"] = True
    if result["transcript"]:
        from dataclasses import asdict as _asdict

        from clipmaker.segment import candidates_for_length, select_clips, split_sentences

        report("highlights", 0.5)
        sentences = split_sentences(result["transcript"]["segments"])
        result["sentences"] = [_asdict(x) for x in sentences]
        from clipmaker.highlights import rescore

        candidates, used = candidates_for_length(sentences, clip_length)
        result["clip_length"] = {"wanted": clip_length, "used": used}
        parts = rescore(candidates, sentences, CLIP_LENGTHS[used].ideal_s)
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
        if selection:
            if not result["clips"]:
                raise ValueError("The captions gave no clip.")
            # from here on the transcript is ours; `render_clips` fills it in clip by clip
            result["transcript"]["segments"] = []
    # M10 (D-070): when clips are rendered, refine and scene detection run per clip in
    # `render_clips`, off the path to the first preview; otherwise here.
    rendering = bool(render and result["clips"] and (info.has_video or video_source))
    if result["clips"] and not rendering:
        from clipmaker.refine import refine_model, refine_clips

        if refine_model(refine):
            # D-049: the chosen clips only, re-transcribed with a stronger model (opt-in)
            report("refine", 0.51)
            t_refine = time.perf_counter()
            result["refine"] = refine_clips(input_path, result["transcript"], result["clips"],
                                            model=refine)
            result["timings"]["refine_seconds"] = round(time.perf_counter() - t_refine, 3)
    if info.has_video and not video_source and not rendering:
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
    if rendering:
        opts = dict(remove_dead_air=remove_dead_air, captions=captions, reframe=reframe,
                    caption_style=caption_style, keywords=keywords, emoji=emoji,
                    hook_title=hook_title, progress_bar=progress_bar, zoom=zoom, layout=layout,
                    aspect=aspect, brand=brand or {}, clean=clean)
        render_clips(result, input_path, info, out_dir, opts, refine, video_source,
                     started, report, on_clip, on_preview, wanted)
    result["timings"]["render_seconds"] = round(time.perf_counter() - t0, 3)
    result["timings"]["total_seconds"] = round(time.perf_counter() - started, 3)
    (out_dir / "clips.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def lower_thread_priority(nice: int) -> None:
    """Make the calling thread (and the ffmpeg processes it starts, which inherit it) yield
    the CPU to normal-priority work. Linux only; elsewhere a no-op."""
    if nice <= 0 or not hasattr(os, "setpriority") or not hasattr(threading, "get_native_id"):
        return
    try:
        current = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), min(19, current + nice))
    except OSError:
        pass


def lowest_priority(tid: int) -> None:
    """nice 19 for one of our threads and for every thread of the processes it started. Linux only."""
    if not hasattr(os, "setpriority"):
        return
    try:
        children = Path(f"/proc/self/task/{tid}/children").read_text().split()
        threads = [int(t.name) for pid in children for t in Path(f"/proc/{pid}/task").iterdir()]
    except (OSError, ValueError):  # finished meanwhile, or no such file on this kernel
        threads = []
    for t in [tid, *threads]:
        try:
            os.setpriority(os.PRIO_PROCESS, t, 19)
        except OSError:
            pass


class Workers:
    """`n` threads running tasks by priority (lowest first, then in order of submission), so a
    clip that can be finished (encoded) goes before one that is only being planned. `nice`
    lowers the threads' OS priority, so they use only the CPU other work leaves free."""

    def __init__(self, n: int, name: str = "clip", nice: int = 0):
        self.nice = nice
        self.running: dict[int, object] = {}  # native thread id -> the function it is in
        self.tasks: queue.PriorityQueue = queue.PriorityQueue()
        self.order = itertools.count()
        self.threads = [threading.Thread(target=self._run, name=f"{name}-{i}", daemon=True)
                        for i in range(n)]
        for t in self.threads:
            t.start()

    def submit(self, priority: tuple, fn) -> None:
        self.tasks.put((priority, next(self.order), fn))

    def withdraw(self, match: Callable[[object], bool]) -> list:
        """Take back the tasks that haven't started and whose function `match`es."""
        with self.tasks.mutex:
            taken = [t for t in self.tasks.queue if t[2] is not None and match(t[2])]
            self.tasks.queue[:] = [t for t in self.tasks.queue if t not in taken]
            heapq.heapify(self.tasks.queue)
        return [t[2] for t in taken]

    def step_back(self, keep: Callable[[object], bool]) -> None:
        """Lowest OS priority for these threads and the processes they are running, except
        for functions to `keep`. For good: a normal user can't raise a priority again."""
        for tid, fn in list(self.running.items()):
            if not (fn is not None and keep(fn)):
                lowest_priority(tid)

    def _run(self) -> None:
        lower_thread_priority(self.nice)
        tid = threading.get_native_id()
        while True:
            self.running[tid] = None
            _, _, fn = self.tasks.get()
            if fn is None:
                return
            self.running[tid] = fn
            fn()

    def shutdown(self) -> None:
        """Drop the tasks that haven't started, wait for the running ones."""
        try:
            while True:
                self.tasks.get_nowait()
        except queue.Empty:
            pass
        for _ in self.threads:
            self.tasks.put(((-1,), next(self.order), None))
        for t in self.threads:
            t.join()


def render_clips(result: dict, input_path: Path, info, out_dir: Path, opts: dict,
                 refine: str | bool | None, video_source, started: float,
                 report: Callable[[str, float], None], on_clip: Callable[[dict], None] | None,
                 on_preview: Callable[[dict], None] | None,
                 wanted: Callable[[], list[str]] | None = None) -> None:
    """Every clip goes plan -> refine -> encode on its own, all clips in parallel (M10, D-072).
    Fills in `result`.

    - Plan: scene cuts, camera path and a preview with the fast transcript's words, so the
      clip can be watched in the page. The best clip is planned first, with the planning
      workers to itself; then the others (in sections mode all at once: they mostly wait for
      the network).
    - Refine (accurate captions, when on): the best clip's starts with its planning; the
      others' once it is planned, on their own workers (`refine.refine_parallelism`).
    - Encode: as soon as a clip is planned and refined. Encodes go before plans.
    The best clip runs at normal priority, the rest at a lower one (`BACKGROUND_NICE`,
    `REFINE_NICE`): its MP4 comes first, and the others use the cores it leaves free.
    A clip in `wanted()` (D-087) goes before every task that hasn't started, on the best
    clip's normal-priority thread, and what already runs for other clips steps back."""
    from clipmaker.reframe import FaceDetector, scan_clip
    from clipmaker.refine import ClipRefiner, refine_model, refine_parallelism
    from clipmaker.scenes import detect_scene_cuts, detect_scene_cuts_in, merge_cuts

    clips, timings, segments = result["clips"], result["timings"], result["transcript"]["segments"]
    ranked = sorted(clips, key=lambda c: -c["score"])
    rank = {c["id"]: i for i, c in enumerate(ranked)}
    # D-076: the clips were chosen from captions; each clip's words come from its own section
    located: dict[str, tuple] | None = {} if result.get("selection_source", "asr") != "asr" else None
    refiner = ClipRefiner(input_path, result["transcript"], refine,
                          audio_of=(lambda c: located[c["id"]][:2]) if located is not None else None) \
        if refine_model(refine) else None
    if refiner is not None and not refiner.usable:
        refiner = None
    local = threading.local()  # one face detector per worker: cv2 detectors aren't thread-safe
    events: queue.SimpleQueue = queue.SimpleQueue()  # (kind, clip, value) for this thread
    sources: dict[str, tuple] = {}  # clip id -> (file, its offset, probe info, scene cuts, plan)
    spent: dict[str, dict] = {}
    raw = [{**s, "words": list(s["words"])} for s in segments]  # the fast words, for previews

    facecams = None
    if clip_options(opts)[0]["layout"] == "gaming":
        from clipmaker.facecam import FacecamMemory

        # sections mode has no whole video to look through: only what other clips found
        facecams = FacecamMemory(None if video_source else input_path, info.duration)

    seg_lock = refiner.lock if refiner else threading.Lock()
    if located is not None:
        from clipmaker.refine import available
        from clipmaker.ytcaptions import clip_limits

        limits = clip_limits(clips, info.duration)
        fast_only = bool(refiner and available())

    def locate(clip: dict, src: Path, off: float, vinfo) -> None:
        """Our own words for this clip's section, and its exact start and end from them."""
        from clipmaker.transcribe import transcribe
        from clipmaker.segment import CLIP_LENGTHS
        from clipmaker.ytcaptions import snap_clip, trim_segments

        length = CLIP_LENGTHS[result["clip_length"]["used"]]

        found = transcribe(src, language=result["transcript"]["language"], selection_only=fast_only).to_dict()
        ours = [{**s, "start": round(s["start"] + off, 3), "end": round(s["end"] + off, 3),
                 "words": [{**w, "start": round(w["start"] + off, 3), "end": round(w["end"] + off, 3)}
                           for w in s["words"]]} for s in found["segments"]]
        lo, hi = limits[clip["id"]]
        clip["selected"] = [clip["start"], clip["end"]]
        clip["start"], clip["end"] = snap_clip(clip["start"], clip["end"], ours,
                                               (off, off + vinfo.duration), (lo, hi), info.duration,
                                               (length.min_s, length.max_s))
        clip["duration"] = round(clip["end"] - clip["start"], 3)
        ours = trim_segments(ours, min(lo, clip["start"]), max(hi, clip["end"]))
        clip["text"] = " ".join(w["word"] for s in ours for w in s["words"]
                                if clip["start"] <= (w["start"] + w["end"]) / 2 < clip["end"])
        located[clip["id"]] = (src, off, [{**s, "words": list(s["words"])} for s in ours])
        with seg_lock:
            segments.extend(ours)
            segments.sort(key=lambda s: s["start"])
        events.put(("located", clip, None))

    def plan(clip: dict) -> None:
        if follows(opts) and not hasattr(local, "detector"):
            local.detector = FaceDetector()
        t0 = time.perf_counter()
        if video_source:  # sections mode: this clip's video only, starting at `off`
            src, off = video_source(clip)
            src, off = Path(src), float(off)
            vinfo = probe(src)
            clip["source_offset"] = round(off, 3)
        else:
            src, off, vinfo = input_path, 0.0, info
        t_fetched = t1 = time.perf_counter()
        if located is not None:
            locate(clip, src, off, vinfo)
            t1 = time.perf_counter()
        sampled = None
        if follows(opts):  # one decode for the scene cuts and the camera path's frames (D-082)
            cuts, sampled = scan_clip(src, clip["start"] - off, clip["end"] - off, vinfo.width, vinfo.height,
                                      info.duration, whole=bool(video_source))
            cuts = [round(t + off, 3) for t in cuts]
        elif video_source:
            cuts = [round(t + off, 3) for t in detect_scene_cuts(src)]
        else:
            cuts = detect_scene_cuts_in(src, [(clip["start"], clip["end"])], info.duration)
        t2 = time.perf_counter()
        planned = plan_clip(clip, src, off, vinfo, cuts, getattr(local, "detector", None), opts, sampled, facecams)
        spent[clip["id"]] = {"scenes_seconds": round(t2 - t1, 3),
                             "reframe_seconds": round(time.perf_counter() - t2, 3)}
        if video_source:
            spent[clip["id"]]["fetch_seconds"] = round(t_fetched - t0, 3)
        if located is not None:
            spent[clip["id"]]["transcribe_seconds"] = round(t1 - t_fetched, 3)
        sources[clip["id"]] = (src, off, vinfo, cuts, planned)
        # its own copy: the real entry gets its final words, title and file later
        entry = dict(clip)
        add_preview(entry, off, vinfo, located[clip["id"]][2] if located is not None else raw, planned, opts)
        if on_preview:
            on_preview(entry)

    def refine_one(clip: dict) -> None:
        t0 = time.perf_counter()
        refiner(clip)  # False (no model after all): the clip keeps the fast words
        spent.setdefault(f"refine:{clip['id']}", {})["refine_seconds"] = round(time.perf_counter() - t0, 3)

    def encode(clip: dict) -> None:
        src, off, vinfo, cuts, planned = sources[clip["id"]]
        segs = refiner.snapshot() if refiner else located[clip["id"]][2] if located is not None else raw
        words = [w for seg in segs for w in seg["words"]]
        render_clip_entry(clip, src, off, vinfo, words, segs, cuts, out_dir, None, opts,
                          planned=planned)
        clip["timings"].update(spent[clip["id"]], **spent.get(f"refine:{clip['id']}", {}))

    workers = render_workers(len(clips))
    result["render_workers"] = workers
    # D-072: the best clip runs at normal priority; the other clips' planning and encoding
    # (nice 10) and every refine (nice 5) only take the CPU it leaves free, so the first MP4
    # comes as soon as possible and no core idles meanwhile.
    lead, pool = Workers(1, "lead"), Workers(workers, nice=BACKGROUND_NICE)
    refine_pool = Workers(min(refine_parallelism()[0], len(clips)), "refine",
                          nice=REFINE_NICE) if refiner else None

    first_wanted: dict[str, int] = {}  # clip id -> the order in which the user asked for it

    def pool_for(c: dict) -> Workers:
        return lead if rank[c["id"]] == 0 or c["id"] in first_wanted else pool

    def submit(where: Workers, priority: tuple, kind: str, clip: dict, fn) -> None:
        if clip["id"] in first_wanted:
            priority = (-1, first_wanted[clip["id"]])

        def run() -> None:
            try:
                fn(clip)
            except BaseException as exc:  # handled in the calling thread
                events.put(("error", clip, exc))
            else:
                events.put((kind, clip, None))
        run.clip_id = clip["id"]
        where.submit(priority, run)

    def next_event() -> tuple | None:
        """The next event, or None after a second without one (only when someone may ask for a clip)."""
        try:
            return events.get(timeout=1.0 if wanted else None)
        except queue.Empty:
            return None

    def put_wanted_first() -> None:
        try:
            asked = list(wanted())
        except Exception:  # a database hiccup must not cost the clips
            log.warning("could not read which clips are wanted first", exc_info=True)
            return
        for cid in asked:
            if cid not in rank or cid in first_wanted:
                continue
            first_wanted[cid] = len(first_wanted)
            for where in (refine_pool, pool):
                for task in where.withdraw(lambda fn: fn.clip_id == cid) if where else []:
                    (lead if where is pool else where).submit((-1, first_wanted[cid]), task)
            pool.step_back(keep=lambda fn: fn.clip_id in first_wanted)

    report("preview", 0.52)
    t_refine = time.perf_counter()
    planned_ids: set[str] = set()
    refined: set[str] = set() if refiner else {c["id"] for c in clips}
    encoding: set[str] = set()
    settled: set[str] = set()  # planned or failed while planning
    failed: list[tuple[str, BaseException]] = []
    done = 0
    try:
        first = ranked if video_source else ranked[:1]
        for c in first:
            submit(pool_for(c), (1, rank[c["id"]]), "planned", c, plan)
        if refiner and located is None:  # the best clip's refine runs alongside its planning; the others' after
            for c in (ranked if video_source else ranked[:1]):
                submit(refine_pool, (rank[c["id"]],), "refined", c, refine_one)
        while done < len(clips):
            event = next_event()
            if wanted:
                put_wanted_first()
            if event is None:
                continue
            kind, clip, value = event
            cid = clip["id"]
            if kind == "error":  # one clip failed: keep the others (D-071)
                if cid in [f for f, _ in failed]:
                    continue  # its refine and its plan both failed: counted once
                if len(failed) + 1 == len(clips):  # nothing rendered: the job fails, first error
                    raise failed[0][1] if failed else value
                log.warning("clip %s failed", cid, exc_info=value)
                clip.pop("file", None)
                clip["error"] = clip_error_text(value)
                failed.append((cid, value))
                done += 1
                if on_clip:
                    on_clip(clip)
            if kind in ("planned", "error") and cid not in settled:
                settled.add(cid)
                if len(settled) == 1 and not video_source:  # the best clip is planned; now the others
                    for c in ranked[1:]:
                        submit(pool, (1, rank[c["id"]]), "planned", c, plan)
                        if refiner:
                            submit(refine_pool, (rank[c["id"]],), "refined", c, refine_one)
            if kind == "planned":
                if not planned_ids:  # M10: the first clip that can be watched in the page
                    timings["preview_ready_seconds"] = round(time.perf_counter() - started, 3)
                planned_ids.add(cid)
            elif kind == "located":  # its exact range is known, so its words can be refined
                if refiner:
                    submit(refine_pool, (rank[cid],), "refined", clip, refine_one)
            elif kind == "refined":
                refined.add(cid)
                if refiner and len(refined) == len(clips):
                    timings["refine_seconds"] = round(time.perf_counter() - t_refine, 3)
            elif kind == "encoded":
                done += 1
                if "first_clip_seconds" not in timings:  # the first downloadable MP4
                    timings["first_clip_seconds"] = round(time.perf_counter() - started, 3)
                if on_clip:
                    on_clip(clip)
            failed_ids = {f for f, _ in failed}
            for c in ranked:
                c_id = c["id"]
                if c_id in planned_ids and c_id in refined and c_id not in encoding | failed_ids:
                    encoding.add(c_id)
                    submit(pool_for(c), (0, rank[c_id]), "encoded", c, encode)
            report(f"render {done}/{len(clips)}", 0.55 + 0.43 * done / len(clips))
    finally:  # after an error: drop what hasn't started, wait for what has
        lead.shutdown()
        pool.shutdown()
        if refine_pool:
            refine_pool.shutdown()
    if located is not None:
        from clipmaker.segment import split_sentences

        result["transcript"]["text"] = " ".join(s["text"] for s in segments)
        result["sentences"] = [asdict(x) for x in split_sentences(segments)]
        timings["transcribe_in_render"] = True
    if refiner:
        result["refine"] = refiner.summary()
        timings["refine_in_render"] = True  # it overlaps with, and is part of, render_seconds
    if failed:
        result["failed_clips"] = len(failed)
    result["scene_cuts"] = merge_cuts([t for s in sources.values() for t in s[3]])
    result["scene_cuts_scope"] = "sections" if video_source else "clips"


def clip_error_text(exc: BaseException) -> str:
    """A short, one-line reason for a clip that failed, shown on its card."""
    lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
    return (f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__)[:300]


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
                  "hook_title", "progress_bar", "zoom", "layout", "emoji_style", "aspect", "brand", "clean")
# split: two stacked panels when two people don't fit (D-032); fit: the whole picture over a
# blurred copy of itself, for screens and slides (D-091)
# gaming: the streamer's facecam over the game (D-094)
LAYOUTS = ("single", "split", "fit", "gaming")
PANEL_LAYOUTS = ("split", "gaming")


def follows(opts: dict) -> bool:
    """Whether the clips need a camera path, so face detection and sampled frames."""
    return clip_options(opts)[0]["reframe"]


def clip_options(opts: dict) -> tuple[dict, str, tuple[int, int]]:
    """Render options with defaults, the aspect name and the output size."""
    from clipmaker.render import ASPECTS, output_size

    o = {"remove_dead_air": True, "captions": True, "reframe": True, "caption_style": "bold",
         "keywords": True, "emoji": False, "hook_title": True, "progress_bar": True, "zoom": True,
         "layout": "single", "emoji_style": "color", "aspect": "9:16", "brand": {}, "clean": False,
         **{k: v for k, v in opts.items() if k in RENDER_OPTIONS}}
    o["brand"] = o["brand"] or {}
    aspect = o["aspect"] if o["aspect"] in ASPECTS else "9:16"
    if o["layout"] not in LAYOUTS or (o["layout"] in PANEL_LAYOUTS and aspect != "9:16"):
        o["layout"] = "single"  # the panels are parts of a 9:16 frame (D-032)
    if o["layout"] == "fit":  # nothing is cropped: no camera, no face detection
        o["reframe"] = False
    return o, aspect, output_size(aspect)


def plan_clip(clip: dict, src: Path, off: float, vinfo, clip_cuts: list[float], detector,
              opts: dict, sampled: tuple | None = None, facecams=None) -> tuple:
    """(centred crop, camera plan or None) of a clip; needs its start/end, not its words.
    `facecams`: the video's `FacecamMemory`; without one (an edited clip) it starts from the
    facecam this clip had."""
    from clipmaker.reframe import plan_reframe
    from clipmaker.render import Crop, center_crop

    o, _, (out_w, out_h) = clip_options(opts)
    if facecams is None and o["layout"] == "gaming":
        from clipmaker.facecam import Facecam, FacecamMemory

        facecams = FacecamMemory(None if "source_offset" in clip else src, vinfo.duration,
                                 [Facecam.from_dict(clip["facecam"])] if clip.get("facecam") else None)
    crop = Crop(0, 0, vinfo.width, vinfo.height) if o["layout"] == "fit" \
        else center_crop(vinfo.width, vinfo.height, out_w, out_h)
    plan = plan_reframe(src, clip["start"] - off, clip["end"] - off, vinfo.width, vinfo.height, crop,
                        [c - off for c in clip_cuts], detector, layout=o["layout"], sampled=sampled,
                        facecams=facecams) if o["reframe"] else None
    return crop, plan


def panel_text(plan) -> tuple[int | None, int | None]:
    """(caption margin, title top) for stacked panels; None = the usual place."""
    from clipmaker.captions import GAMING_TITLE_Y, SPLIT_MARGIN_V

    if not plan or not plan.panels:
        return None, None
    return (None, GAMING_TITLE_Y) if plan.layout == "gaming" else (SPLIT_MARGIN_V, None)


def panel_tracks(plan, off: float) -> list[list[list[float]]]:
    """One source-time crop track per panel, top to bottom."""
    return [[[round(r[0] + off, 3), *r[1:]] for r in p.track()] for p in plan.panels]


def fit_layout(o: dict, vinfo, size: tuple[int, int]):
    """(picture box or None, caption margin or None) of the "fit" layout for this source."""
    from clipmaker.captions import STYLES, fit_margin_v
    from clipmaker.render import fit_box

    box = fit_box(vinfo.width, vinfo.height, *size) if o["layout"] == "fit" else None
    if box is None:
        return None, None
    style = STYLES.get(o["caption_style"], STYLES["bold"])
    return box, fit_margin_v(style, size[1], size[1] - box.y - box.h)


def caption_plan(clip: dict, all_words: list[dict], segments: list[dict], o: dict,
                 words: list[dict] | None = None, title: str | None = None) -> tuple:
    """(kept ranges, cut fillers, words on the output timeline, caption lines, title, style)."""
    from clipmaker.brand import apply_brand
    from clipmaker.captions import STYLES, clip_words, group_words
    from clipmaker.keywords import hook_title as make_title
    from clipmaker.profanity import clean_text, clean_words
    from clipmaker.trim import cut_spans, drop_words_in, filler_spans, kept_ranges, remap_words

    ranges = kept_ranges(segments, clip["start"], clip["end"]) \
        if o["remove_dead_air"] else [[clip["start"], clip["end"]]]
    fillers = filler_spans(all_words, clip["start"], clip["end"]) if o["remove_dead_air"] else []
    if fillers:  # "um"/"uh" inside sentences, only where the refine pass gave real word times (D-051)
        ranges = cut_spans(ranges, fillers)
    if not o["captions"]:
        return ranges, fillers, [], [], title, None
    source_words = words if words is not None else all_words
    cw = remap_words(drop_words_in(clip_words(source_words, clip["start"], clip["end"]), fillers), ranges)
    if title is None:
        title = make_title(clip["text"]) if o["hook_title"] else ""
        if o["clean"]:
            title = clean_text(title or "")
    if o["clean"]:
        cw = clean_words(cw)
    style = apply_brand(STYLES.get(o["caption_style"], STYLES["bold"]), o["brand"])
    return ranges, fillers, cw, group_words(cw, 0.0), title, style


def muted_spans(clip: dict, all_words: list[dict], o: dict) -> list[list[float]]:
    """Source-time spans to silence (D-093). Always from the transcript, so editing a caption
    doesn't bring the spoken word back."""
    from clipmaker.profanity import mute_spans

    return mute_spans(all_words, clip["start"], clip["end"]) if o["clean"] else []


def add_preview(clip: dict, off: float, vinfo, segments: list[dict], planned: tuple, opts: dict) -> None:
    """Fill in `clip["preview"]` (and title, layout): what the page plays before the MP4 exists."""
    from clipmaker.captions import preview_captions

    o, _, size = clip_options(opts)
    crop, plan = planned
    split = bool(plan and plan.panels)
    fit, fit_margin = fit_layout(o, vinfo, size)
    panel_margin, title_y = panel_text(plan)
    words = [w for seg in segments for w in seg["words"]]
    ranges, _, cw, caps, title, style = caption_plan(clip, words, segments, o)
    clip["title"], clip["layout"] = title or "", plan.layout if split else "fit" if fit else "single"
    track = plan.track() if plan else [[clip["start"] - off, crop.x, crop.y, crop.w, crop.h]]
    clip["preview"] = preview_entry(
        track, off, ranges, cw, size, (vinfo.width, vinfo.height),
        preview_captions(caps, style, *size, panel_margin if split else fit_margin, title_y) if o["captions"] else None)
    muted = muted_spans(clip, words, o)
    if muted:
        clip["preview"]["muted"] = muted
    if fit:  # where the whole picture sits on the output frame
        clip["preview"]["fit"] = [fit.x, fit.y, fit.w, fit.h]
    if split:
        clip["preview"]["panels"] = [{"height": p.out_h, "track": t}
                                     for p, t in zip(plan.panels, panel_tracks(plan, off))]


def render_clip_entry(clip: dict, src: Path, off: float, vinfo, all_words: list[dict],
                      segments: list[dict], clip_cuts: list[float], out_dir: Path, detector,
                      opts: dict, words: list[dict] | None = None, title: str | None = None,
                      name: str | None = None, planned: tuple | None = None) -> dict:
    """Render one clip entry (`clip["start"]..clip["end"]` in source time) from `src`, whose
    time 0 is `off` in the source, and fill in its clips.json fields. Shared by the pipeline
    and by re-rendering an edited clip (M5): `words` replaces the transcript's words for the
    captions (edited text, source times) and `title` the automatic hook title. `planned` is
    `plan_clip`'s result when the camera path is already known (M10)."""
    from clipmaker.brand import fonts_dir_for, logo_box
    from clipmaker.captions import caption_keywords, write_ass
    from clipmaker.keywords import PUNCH_IN_SCALE, punch_ins, zoom_expression
    from clipmaker.render import render_clip
    from clipmaker.trim import output_duration

    name = name or f"{clip['id']}.mp4"
    t_clip = time.perf_counter()
    crop, plan = planned or plan_clip(clip, src, off, vinfo, clip_cuts, detector, opts)
    o, aspect, (out_w, out_h) = clip_options(opts)
    brand = o["brand"]
    s0, s1 = clip["start"] - off, clip["end"] - off  # times inside `src`
    t_render = time.perf_counter()
    split = bool(plan and plan.panels)
    fit, fit_margin = fit_layout(o, vinfo, (out_w, out_h))
    panel_margin, title_y = panel_text(plan)
    subs = None
    zoom_expr = None
    overlays = None
    ranges, fillers, _, caps, title, style = caption_plan(clip, all_words, segments, o, words, title)
    if o["captions"]:
        ass_args = dict(style=style, keywords=o["keywords"], emoji=o["emoji"],
                        title=title or None, margin_v=panel_margin if split else fit_margin, title_y=title_y,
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
        windows = punch_ins(caps) if o["zoom"] and not split and not fit else []  # no zoom across the seam or off a slide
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
    muted = muted_spans(clip, all_words, o)
    clip.pop("muted", None)
    if muted:
        clip["muted"] = muted
    t_caps = time.perf_counter()
    render_clip(src, Path(out_dir) / name, s0, s1,
                plan.crop if plan else crop, subtitles=subs,
                ranges=[[a - off, b - off] for a, b in ranges],
                xy=plan.filter_xy(s0) if plan else None,
                zoom=zoom_expr, fps=vinfo.fps, panels=plan.panel_filters(s0) if split else None,
                overlays=overlays or None, size=(out_w, out_h), fit=fit,
                mute=[[a - off, b - off] for a, b in muted],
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
    clip["layout"] = plan.layout if split else "fit" if fit else "single"
    if fit:
        clip["fit_box"] = [fit.x, fit.y, fit.w, fit.h]
    if split:
        clip["panel_tracks"] = panel_tracks(plan, off)
    if plan and plan.facecam:
        clip["facecam"] = plan.facecam.to_dict()
    return clip
