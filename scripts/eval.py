#!/usr/bin/env python3
"""Run the ClipMaker pipeline on every fixture and score it against ground truth.

Usage:
    python3 scripts/eval.py                 # all fixtures
    python3 scripts/eval.py --only podcast_landscape

Writes eval/results/latest.json, appends a line to eval/results/history.jsonl,
keeps rendered clips in eval/results/clips/ and contact sheets in
eval/results/frames/ (both git-ignored).

Metrics are null when the pipeline does not support them yet.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clipmaker import __version__  # noqa: E402
from clipmaker.metrics import (aggregate, check_output, contact_sheet, face_inside_rate,  # noqa: E402
                               score_fixture, split_faces_rate, stray_speech, wer)

ASPECT_FIXTURE = "podcast_landscape"  # M6 (D-034): also rendered as 1:1 and 16:9, one clip each
from clipmaker.pipeline import run_pipeline  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "videos"
RESULTS = ROOT / "eval" / "results"


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _aspect_metrics(name: str, gt: dict) -> dict:
    """1:1 and 16:9 renders of one clip: output validity (size, audio, duration) and the
    face-inside-crop rate, both pooled over the two aspects."""
    valid, faces = [], []
    for aspect in ("1:1", "16:9"):
        out = RESULTS / "clips" / f"{name}_{aspect.replace(':', 'x')}"
        try:
            res = run_pipeline(FIXTURES / gt["file"], out, language=gt.get("language"),
                               max_clips=1, aspect=aspect)
        except Exception as exc:
            print(f"{name} ({aspect}): {type(exc).__name__}: {exc}", flush=True)
            valid.append(0.0)
            continue
        for c in res["clips"]:
            valid.append(1.0 if check_output(out / c["file"], (c["width"], c["height"]))["valid"] else 0.0)
            contact_sheet(out / c["file"], RESULTS / "frames" / f"{name}_{aspect.replace(':', 'x')}" / f"{c['id']}.png")
        rate = face_inside_rate(res["clips"], gt.get("face_track"), gt.get("face_box_size"))
        if rate is not None:
            faces.append(rate)
    m = {"aspect_valid_rate": round(sum(valid) / len(valid), 4) if valid else None,
         "aspect_face_inside_rate": round(sum(faces) / len(faces), 4) if faces else None}
    print(f"{name} (1:1 + 16:9): {json.dumps(m)}", flush=True)
    return m


def _fit_metrics(name: str, gt: dict) -> dict:
    """Layout "fit" (D-091) on one clip: how far the shown picture is from the source's."""
    from clipmaker.metrics import fit_picture_error

    out = RESULTS / "clips" / f"{name}_fit"
    try:
        c = run_pipeline(FIXTURES / gt["file"], out, language=gt.get("language"), max_clips=1, layout="fit")["clips"][0]
        contact_sheet(out / c["file"], RESULTS / "frames" / f"{name}_fit" / f"{c['id']}.png")
        ok = check_output(out / c["file"])["valid"] and c["layout"] == "fit"
        # an invalid file counts as a completely wrong picture
        m = {"fit_picture_error": round(fit_picture_error(FIXTURES / gt["file"], out / c["file"], c), 2) if ok else 255.0}
    except Exception as exc:
        print(f"{name} (fit): {type(exc).__name__}: {exc}", flush=True)
        m = {"fit_picture_error": 255.0}
    print(f"{name} (fit): {json.dumps(m)}", flush=True)
    return m


def _gaming_metrics(name: str, gt: dict) -> dict:
    """Layout "gaming" (D-094) on one clip: the streamer's face inside the top panel, and how
    much of that panel is really the facecam."""
    from clipmaker.metrics import facecam_purity

    out = RESULTS / "clips" / f"{name}_gaming"
    m = {"gaming_face_inside_rate": 0.0, "facecam_purity": 0.0}
    try:
        clips = run_pipeline(FIXTURES / gt["file"], out, language=gt.get("language"), max_clips=1, layout="gaming")["clips"]
        c = clips[0]
        contact_sheet(out / c["file"], RESULTS / "frames" / f"{name}_gaming" / f"{c['id']}.png")
        if check_output(out / c["file"])["valid"] and c["layout"] == "gaming":
            m = {"gaming_face_inside_rate": round(face_inside_rate(clips, gt["facecam_track"], gt["face_box_size"]), 4),
                 "facecam_purity": round(facecam_purity(clips, gt["facecam_box"]), 4)}
    except Exception as exc:
        print(f"{name} (gaming): {type(exc).__name__}: {exc}", flush=True)
    print(f"{name} (gaming): {json.dumps(m)}", flush=True)
    return m


def _facecam_memory_metrics(name: str, gt: dict) -> dict:
    """D-095: the streamer leaves partway. Mean share of the top panel that is the facecam, over
    the clips without the face (0 for one that lost the gaming layout), each planned on its own."""
    from clipmaker.metrics import facecam_purity

    out = RESULTS / "clips" / name
    clips = run_pipeline(FIXTURES / gt["file"], out, language=gt.get("language"), layout="gaming")["clips"]
    for c in clips:
        contact_sheet(out / c["file"], RESULTS / "frames" / name / f"{c['id']}.png")
    away = [c for c in clips if c["start"] >= gt["leaves_at"] - 0.5]
    m = {"facecam_purity_away": facecam_purity(away, gt["facecam_box"]), "away_clips": len(away), "clips": len(clips)}
    print(f"{name}: {json.dumps(m)}", flush=True)
    return m


PRESCAN_FIXTURE = "long_talk"
CAPTIONS_FIXTURE = "long_talk"  # D-076
REFINE_FIXTURE = "long_talk"  # D-050: refine pass measured on its 5 clips (no render)


def _prescan_metrics(gt: dict, full: dict) -> dict:
    """D-045: force the pre-scan on (it is automatic only over an hour) and count how many of
    the full run's clips it still finds."""
    from clipmaker.highlights import rescore
    from clipmaker.metrics import clip_recall
    from clipmaker.segment import candidate_clips, select_clips, split_sentences
    from clipmaker.transcribe import transcribe

    t0 = time.perf_counter()
    tr = transcribe(FIXTURES / gt["file"], gt.get("language"), prescan=True)
    elapsed = time.perf_counter() - t0
    sentences = split_sentences(tr.to_dict()["segments"])
    candidates = candidate_clips(sentences)
    rescore(candidates, sentences)
    found = [{"start": c.start, "end": c.end} for c in select_clips(candidates, max_clips=full["max_clips"])]
    info = tr.prescan or {}
    return {"prescan_clip_recall": round(clip_recall(full["clips"], found) or 0.0, 3),
            "prescan_kept_speech_share": round(info.get("kept_speech_s", 0) / max(info.get("total_speech_s", 0), 1e-9), 3),
            "prescan_transcribe_s": round(elapsed, 2),
            "full_transcribe_s": full.get("timings", {}).get("transcribe_seconds")}


def _refine_metrics(gt: dict, full: dict) -> dict:
    """D-049/D-050: the refine pass on one fixture's chosen clips (no render), so the eval shows
    what "Accurate captions" buys: clip caption WER before/after and its cost in seconds."""
    import copy

    from clipmaker.metrics import clip_caption_wer
    from clipmaker.refine import DEFAULT_MODEL, available, refine_clips

    if not available():
        return {"refine_skipped": "faster-whisper not installed"}
    transcript, clips = copy.deepcopy(full["transcript"]), copy.deepcopy(full["clips"])
    t0 = time.perf_counter()
    refine_clips(FIXTURES / gt["file"], transcript, clips, model=DEFAULT_MODEL)
    elapsed = time.perf_counter() - t0
    # D-051: "um"/"uh" the refined word times let the render cut, vs those really spoken in the clips
    from clipmaker.trim import FILLERS, filler_spans
    words = [w for s in transcript["segments"] for w in s.get("words", [])]
    found = sum(len(filler_spans(words, c["start"], c["end"])) for c in clips)
    spoken = sum(1 for c in clips for s in gt["speech_segments"]
                 if c["start"] <= (s["start"] + s["end"]) / 2 <= c["end"]
                 for w in s["text"].lower().split() if w.strip(".,!?") in FILLERS)
    # the chosen clips rarely hold a filler, so also refine two sentences that start with "Um,"
    # and check the cut lands on it: a hit starts within ~0.5 s of the sentence start
    probes = [seg for seg in gt["speech_segments"]
              if seg["text"].lower().split()[0].strip(".,!?") in FILLERS][:2]
    hits = misses = false_cuts = 0
    if probes:
        tr2 = copy.deepcopy(full["transcript"])
        pclips = [{"start": max(0.0, seg["start"] - 0.3), "end": seg["end"], "text": ""} for seg in probes]
        refine_clips(FIXTURES / gt["file"], tr2, pclips, model=DEFAULT_MODEL)
        words2 = [w for s in tr2["segments"] for w in s.get("words", [])]
        for seg, c in zip(probes, pclips):
            spans = filler_spans(words2, c["start"], c["end"])
            ok = [a for a, b in spans if abs(a - seg["start"]) <= 0.5 and b <= seg["start"] + 1.0]
            hits, misses = hits + bool(ok), misses + (not ok)
            false_cuts += len(spans) - len(ok)
    return {"refined_clip_caption_wer": clip_caption_wer(clips, gt["speech_segments"]),
            "refine_s": round(elapsed, 2), "refine_fillers_cut": found, "fillers_in_clips": spoken,
            "filler_probe_hits": hits, "filler_probe_misses": misses, "filler_probe_false_cuts": false_cuts}


def _captions_metrics(name: str, gt: dict) -> dict:
    """D-076: the YouTube path on one fixture. Clips are chosen from YouTube-like captions made
    from the ground truth; cuts and words must come from our ASR on each clip's section."""
    sys.path.insert(0, str(ROOT / "tests"))
    import ytlike

    from clipmaker import ytcaptions

    out = RESULTS / "clips" / f"{name}_captions"
    selection = ytcaptions.selection_from(ytlike.json3(gt), "auto", gt["language"], gt["duration"])
    result = run_pipeline(None, out, language=gt["language"], selection=selection,
                          video_source=ytlike.local_sections(FIXTURES / gt["file"], out / "sections",
                                                             gt["duration"], ytcaptions.SECTION_PAD_S))
    m = score_fixture(gt, result, out, 0.0, RESULTS / "frames" / f"{name}_captions")["metrics"]
    t = result["timings"]
    return {**{f"captions_{k}": m.get(k) for k in ("boundary_accuracy", "hook_start_rate", "dead_air_remaining_s",
                                                   "clip_caption_wer", "face_inside_rate", "valid_output_rate")},
            "captions_preview_ready_s": t.get("preview_ready_seconds"), "captions_first_mp4_s": t.get("first_clip_seconds"),
            "captions_total_s": t["total_seconds"],
            "captions_foreign_words": json.dumps([result["clips"], result["transcript"]]).count('"youtube"')}


def _prescan_ranking_metrics(name: str, gt: dict) -> dict:
    """D-045 part 4b: VAD + the pre-scan's window ranking on a fixture with labelled hot /
    lecture / chat stretches (no transcription, so it's cheap)."""
    from clipmaker import models
    from clipmaker.metrics import prescan_stretch_metrics
    from clipmaker.transcribe import SAMPLE_RATE, drop_blips, load_audio, prescan, vad_chunks

    t0 = time.perf_counter()
    chunks = drop_blips(vad_chunks(load_audio(FIXTURES / gt["file"]), models.silero_vad()))
    kept, info = prescan(chunks)
    spans = lambda cs: [(s, s + len(x) / SAMPLE_RATE) for s, x in cs]  # noqa: E731
    m = prescan_stretch_metrics(spans(kept), spans(chunks), gt["stretches"])
    m.update({"kept_speech_share": round(info["kept_speech_s"] / info["total_speech_s"], 3),
              "seconds": round(time.perf_counter() - t0, 2)})
    print(f"{name} (prescan ranking): {json.dumps(m)}", flush=True)
    return m


def _audio_metrics(name: str, gt: dict) -> dict:
    """Audio-only fixtures (a recorded stream with long non-speech stretches, D-043): WER,
    transcript lines outside the real speech, and transcription seconds per input minute."""
    from clipmaker.transcribe import transcribe

    t0 = time.perf_counter()
    tr = transcribe(FIXTURES / gt["file"], gt.get("language"))
    elapsed = time.perf_counter() - t0
    segs = tr.to_dict()["segments"]
    ref = " ".join(s["text"] for s in gt["speech_segments"])
    m = {"wer": round(wer(ref, tr.text), 4), **stray_speech(segs, gt["speech_segments"]),
         "transcribe_s": round(elapsed, 2),
         "transcribe_s_per_input_min": round(elapsed / (gt["duration"] / 60), 2)}
    print(f"{name} (audio): {json.dumps(m)}", flush=True)
    return m


def main(argv: list[str] | None = None) -> int:
    # measure the real transcription every run: the speed metric would drop on a cache hit (D-035)
    os.environ["CLIPMAKER_TRANSCRIPT_CACHE_HOURS"] = "0"
    from clipmaker.refine import available

    if not available():
        print("WARNING: faster-whisper is missing (pip install -e \".[refine]\"): captions and clip choice "
              "come from other models, so the numbers can't be compared with earlier runs", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", help="fixture name (repeatable)")
    parser.add_argument("--no-history", action="store_true", help="don't append to history.jsonl")
    args = parser.parse_args(argv)

    manifest_path = FIXTURES / "manifest.json"
    if not manifest_path.is_file():
        print("fixtures missing: run python3 scripts/make_test_videos.py", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    per_fixture: dict[str, dict] = {}
    results: dict[str, dict] = {}
    started = time.perf_counter()
    for name, gt in manifest["fixtures"].items():
        if args.only and name not in args.only:
            continue
        out_dir = RESULTS / "clips" / name
        t0 = time.perf_counter()
        error = None
        try:
            result = run_pipeline(FIXTURES / gt["file"], out_dir, language=gt.get("language"))
        except Exception as exc:  # keep evaluating other fixtures
            result, error = None, f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - t0
        if result:
            results[name] = result
        per_fixture[name] = score_fixture(gt, result, out_dir, elapsed, RESULTS / "frames" / name)
        if error:
            per_fixture[name]["error"] = error
        print(f"{name}: {json.dumps(per_fixture[name]['metrics'])}", flush=True)
        if gt.get("speaker_faces") and not error:  # split-screen layout on the same input (D-032)
            split_dir = RESULTS / "clips" / f"{name}_split"
            try:
                split = run_pipeline(FIXTURES / gt["file"], split_dir, language=gt.get("language"),
                                     max_clips=1, layout="split")
                rate = split_faces_rate(split["clips"], gt["speaker_faces"], gt.get("face_box_size"))
                for c in split["clips"]:
                    contact_sheet(split_dir / c["file"], RESULTS / "frames" / f"{name}_split" / f"{c['id']}.png")
            except Exception as exc:
                rate, per_fixture[name]["error"] = None, f"split: {type(exc).__name__}: {exc}"
            per_fixture[name]["metrics"]["split_faces_inside_rate"] = None if rate is None else round(rate, 4)
            print(f"{name} (split): split_faces_inside_rate={rate}", flush=True)
        if gt.get("facecam_box") and not error:
            per_fixture[name]["metrics"].update(_gaming_metrics(name, gt))
        if name == ASPECT_FIXTURE and not error:
            per_fixture[name]["metrics"].update(_aspect_metrics(name, gt))
            per_fixture[name]["metrics"].update(_fit_metrics(name, gt))

    audio: dict[str, dict] = {}
    for name, gt in manifest.get("audio_fixtures", {}).items():
        if args.only and name not in args.only:
            continue
        try:
            audio[name] = (_prescan_ranking_metrics if gt.get("prescan_only") else _audio_metrics)(name, gt)
        except Exception as exc:
            audio[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{name} (audio): {audio[name]['error']}", flush=True)
    layouts: dict[str, dict] = {}
    for name, gt in manifest.get("layout_fixtures", {}).items():
        if args.only and name not in args.only:
            continue
        try:
            layouts[name] = _facecam_memory_metrics(name, gt)
        except Exception as exc:
            layouts[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{name}: {layouts[name]['error']}", flush=True)
    summary = aggregate(per_fixture)
    if "facecam_purity_away" in layouts.get("gaming_away", {}):
        summary["facecam_purity_away"] = layouts["gaming_away"]["facecam_purity_away"]
    if PRESCAN_FIXTURE in results and not (args.only and PRESCAN_FIXTURE not in args.only):
        try:
            scan = _prescan_metrics(manifest["fixtures"][PRESCAN_FIXTURE], results[PRESCAN_FIXTURE])
            per_fixture[PRESCAN_FIXTURE]["metrics"].update(scan)
            summary["prescan_clip_recall"] = scan["prescan_clip_recall"]
            print(f"{PRESCAN_FIXTURE} (prescan): {json.dumps(scan)}", flush=True)
        except Exception as exc:
            per_fixture[PRESCAN_FIXTURE]["error"] = f"prescan: {type(exc).__name__}: {exc}"
    if CAPTIONS_FIXTURE in results:
        try:
            cap = _captions_metrics(CAPTIONS_FIXTURE, manifest["fixtures"][CAPTIONS_FIXTURE])
            per_fixture[CAPTIONS_FIXTURE]["metrics"].update(cap)
            summary.update(cap)
            print(f"{CAPTIONS_FIXTURE} (captions): {json.dumps(cap)}", flush=True)
        except Exception as exc:
            per_fixture[CAPTIONS_FIXTURE]["error"] = f"captions: {type(exc).__name__}: {exc}"
    if REFINE_FIXTURE in results and not (args.only and REFINE_FIXTURE not in args.only):
        try:
            ref = _refine_metrics(manifest["fixtures"][REFINE_FIXTURE], results[REFINE_FIXTURE])
            per_fixture[REFINE_FIXTURE]["metrics"].update(ref)
            if "refined_clip_caption_wer" in ref:
                summary["refine_clip_caption_wer_before"] = per_fixture[REFINE_FIXTURE]["metrics"]["clip_caption_wer"]
                summary["refine_clip_caption_wer_after"] = ref["refined_clip_caption_wer"]
                summary["refine_s"] = ref["refine_s"]
                summary["filler_cut_recall"] = round(ref["filler_probe_hits"] / max(1, ref["filler_probe_hits"] + ref["filler_probe_misses"]), 3)
                summary["filler_false_cuts"] = ref["filler_probe_false_cuts"]
            print(f"{REFINE_FIXTURE} (refine): {json.dumps(ref)}", flush=True)
        except Exception as exc:
            per_fixture[REFINE_FIXTURE]["error"] = f"refine: {type(exc).__name__}: {exc}"
    if "live_stream" in audio and "error" not in audio["live_stream"]:
        live = audio["live_stream"]
        summary.update({"live_wer": live["wer"], "live_stray_speech_s": live["stray_speech_s"],
                        "live_stray_lines": live["stray_lines"]})
    if "hot_cold" in audio and "error" not in audio["hot_cold"]:
        summary.update({k: audio["hot_cold"][k] for k in ("prescan_hot_recall", "prescan_hot_precision")})
    summary["errors"] = summary.get("errors", 0) + sum(1 for r in [*audio.values(), *layouts.values()] if "error" in r)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "version": __version__,
        "eval_seconds": round(time.perf_counter() - started, 1),
        "summary": summary,
        "fixtures": per_fixture,
        "audio_fixtures": audio,
        "layout_fixtures": layouts,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.no_history:
        line = {k: report[k] for k in ("timestamp", "git_sha", "version", "eval_seconds", "summary")}
        with open(RESULTS / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    print("summary:", json.dumps(report["summary"]))
    errors = [n for n, r in [*per_fixture.items(), *audio.items(), *layouts.items()] if r.get("error")]
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
