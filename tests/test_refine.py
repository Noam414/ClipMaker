"""Optional refine pass over the chosen clips (D-049)."""
import json

import pytest

from clipmaker import refine


def _segments():
    return [{"start": 0.0, "end": 4.0, "text": "um so hello word",
             "words": [{"start": 0.0, "end": 1.0, "word": "um"}, {"start": 1.0, "end": 2.0, "word": "so"},
                       {"start": 2.0, "end": 3.0, "word": "hello"}, {"start": 3.0, "end": 4.0, "word": "word"}]},
            {"start": 5.0, "end": 7.0, "text": "next one",
             "words": [{"start": 5.0, "end": 6.0, "word": "next"}, {"start": 6.0, "end": 7.0, "word": "one"}]}]


def test_off_without_faster_whisper_or_when_turned_off(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_REFINE", raising=False)
    monkeypatch.setattr(refine, "available", lambda: False)  # installed: on by default (D-064)
    assert refine.refine_model() is None
    monkeypatch.setattr(refine, "available", lambda: True)
    for off in ("0", "off"):
        monkeypatch.setenv("CLIPMAKER_REFINE", off)
        assert refine.refine_model() is None
    monkeypatch.setenv("CLIPMAKER_REFINE", "small.en")
    assert refine.refine_model() == "small.en"


def test_merge_replaces_only_words_inside_the_range():
    segs = _segments()
    new = [{"start": 0.1, "end": 0.4, "word": "Um,"}, {"start": 0.5, "end": 0.8, "word": "so"},
           {"start": 2.1, "end": 2.6, "word": "hello"}, {"start": 3.0, "end": 3.5, "word": "world."}]
    refine.merge_words(segs, 0.0, 4.5, new)
    assert segs[0]["text"] == "Um, so hello world."
    assert segs[0]["words"][0] == {"start": 0.1, "end": 0.4, "word": "Um,", "exact": True}
    assert segs[1]["text"] == "next one"  # outside the clip: untouched


def test_refine_clips_updates_transcript_and_clip_text(tmp_path):
    import subprocess
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-t", "8", str(wav)], check=True)
    calls = []

    def fake(samples, offset):
        calls.append((round(offset, 2), len(samples)))
        return [{"start": offset + 0.4, "end": offset + 0.9, "word": "Hello"},
                {"start": offset + 1.0, "end": offset + 1.5, "word": "there."}]

    transcript = {"language": "en", "segments": _segments()}
    clips = [{"start": 0.0, "end": 4.0, "text": "um so hello word"}]
    summary = refine.refine_clips(wav, transcript, clips, words_fn=fake)
    assert calls == [(0.0, int(4.3 * 16000))]  # the clip (+ padding) only, not the whole input
    assert clips[0]["text"] == "Hello there."
    assert transcript["refined"] == [[0.0, 4.0]] and summary["clips"] == 1
    assert transcript["segments"][1]["text"] == "next one"
    json.dumps(transcript)  # still serialisable for clips.json


def test_missing_faster_whisper_skips(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_fw(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_fw)
    assert refine.faster_whisper_words("small.en", "en") is None


@pytest.mark.parametrize("clips", [[]])
def test_nothing_to_do(clips, monkeypatch):
    monkeypatch.setenv("CLIPMAKER_REFINE", "small.en")
    assert refine.refine_clips("x.wav", {"segments": []}, clips) is None


def test_first_word_starting_just_before_the_clip_is_kept():
    segs = _segments()
    refine.merge_words(segs, 1.0, 4.0, [{"start": 0.9, "end": 1.3, "word": "So"},
                                        {"start": 0.2, "end": 0.95, "word": "um"}])
    assert [w["word"] for w in segs[0]["words"]] == ["um", "So"]  # old "um" kept, new "um" dropped


def test_per_job_choice_wins_over_env(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_REFINE", raising=False)
    monkeypatch.setattr(refine, "available", lambda: False)
    assert refine.refine_model(True) == refine.DEFAULT_MODEL
    assert refine.refine_model("base.en") == "base.en"
    assert refine.refine_model(None) is None and refine.refine_model(False) is None
    monkeypatch.setenv("CLIPMAKER_REFINE", "medium.en")
    assert refine.refine_model(True) == "medium.en"  # the server's configured model
    assert refine.refine_model(False) is None  # a job can still turn it off
    assert refine.refine_model(None) == "medium.en"


def test_english_only_model_skips_hebrew(tmp_path):
    assert refine.usable_for("small.en", "en") and refine.usable_for("small", "he")
    assert not refine.usable_for("small.en", "he")
    transcript = {"language": "he", "segments": _segments()}
    clips = [{"start": 0.0, "end": 4.0, "text": "x"}]
    assert refine.refine_clips(tmp_path / "none.wav", transcript, clips, model="small.en") is None
    assert clips[0]["text"] == "x" and "refined" not in transcript


def test_clip_caption_wer():
    from clipmaker.metrics import clip_caption_wer
    gt = [{"start": 0, "end": 4, "text": "hello there world"}, {"start": 5, "end": 9, "text": "good night"},
          {"start": 20, "end": 24, "text": "not in any clip"}]
    assert clip_caption_wer([{"start": 0, "end": 9.2, "text": "hello there world good night"}], gt) == 0.0
    # one substitution out of 5 words, pooled over two clips
    clips = [{"start": 0, "end": 4.3, "text": "hello there word"}, {"start": 4.8, "end": 9, "text": "good night"}]
    assert clip_caption_wer(clips, gt) == 0.2
    assert clip_caption_wer([{"start": 30, "end": 40, "text": "x"}], gt) is None
    assert clip_caption_wer([], gt) is None


def test_web_accurate_option(tmp_path, monkeypatch):
    from test_prescan_web import _app

    app, client, seen = _app(tmp_path, {"clips": []})
    monkeypatch.setattr("clipmaker.refine.available", lambda: True)
    monkeypatch.setattr("clipmaker.web.app.refine_available", lambda: True)
    assert 'id="accurate"' in client.get("/").text
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"accurate": "true"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("refine") is True
    client.post("/api/projects", files={"file": ("b.mp4", b"x", "video/mp4")}, data={"accurate": "false"})
    app.state.worker.run_once()
    assert seen.get("refine") is False  # unticked: off, although it's on by default (D-064)
    client.post("/api/projects", files={"file": ("c.mp4", b"x", "video/mp4")})
    app.state.worker.run_once()
    assert "refine" not in seen  # not said: the server's default
    # a server without faster-whisper hides the toggle and refuses the option
    monkeypatch.setattr("clipmaker.refine.available", lambda: False)
    monkeypatch.setattr("clipmaker.web.app.refine_available", lambda: False)
    assert 'id="accurate"' not in client.get("/").text
    r = client.post("/api/projects/link", json={"url": "https://93.184.215.14/v.mp4", "accurate": True})
    assert r.status_code == 400 and "Accurate captions" in r.text


def test_filler_spans_only_on_exact_words():
    from clipmaker.trim import filler_spans
    words = [{"start": 1.0, "end": 1.5, "word": "Hello", "exact": True},
             {"start": 1.4, "end": 2.0, "word": "Um,", "exact": True},  # overlaps "Hello": clamped
             {"start": 1.9, "end": 2.3, "word": "so", "exact": True},  # "so" is not cut
             {"start": 3.0, "end": 3.5, "word": "uh", "exact": True},
             {"start": 3.6, "end": 3.65, "word": "um", "exact": True},  # too short to cut
             {"start": 5.0, "end": 5.5, "word": "um"}]  # estimated times: never cut (D-006)
    assert filler_spans(words, 0.0, 10.0) == [(1.5, 1.9), (3.0, 3.5)]
    assert filler_spans(words, 2.5, 10.0) == [(3.0, 3.5)]


def test_cut_spans_and_caption_words():
    from clipmaker.trim import cut_spans, drop_words_in, output_duration
    ranges = [[0.0, 4.0], [6.0, 10.0]]
    out = cut_spans(ranges, [(1.0, 1.5), (5.0, 6.02), (9.98, 10.5)])
    assert out == [[0.0, 1.0], [1.5, 4.0], [6.02, 9.98]]
    assert round(output_duration(out), 2) == 7.46
    assert cut_spans([[0.0, 1.0]], [(0.0, 1.0)]) == [[0.0, 1.0]]  # never cut a whole clip away
    words = [{"start": 0.5, "end": 0.9, "word": "a"}, {"start": 1.0, "end": 1.5, "word": "um"}]
    assert [w["word"] for w in drop_words_in(words, [(1.0, 1.5)])] == ["a"]


def test_pipeline_cuts_a_refined_filler(tmp_path, monkeypatch):
    """End to end on a fixture: a fake refine model hears "um" in the middle of the clip; the
    rendered clip skips it and its captions don't show it."""
    import json as _json
    from pathlib import Path

    from clipmaker.pipeline import run_pipeline

    root = Path(__file__).parent / "fixtures" / "videos"
    if not (root / "manifest.json").is_file():
        pytest.skip("fixtures missing: run scripts/make_test_videos.py")
    gt = _json.loads((root / "manifest.json").read_text())["fixtures"]["portrait_short"]

    def fake_model(name, language):
        def run(samples, offset):
            dur = len(samples) / 16000
            mid = offset + dur / 2
            ws = [{"start": round(offset + 0.3 + 0.5 * i, 3), "end": round(offset + 0.7 + 0.5 * i, 3), "word": "word"}
                  for i in range(int((dur - 0.6) / 0.5)) if abs(offset + 0.5 + 0.5 * i - mid) > 0.6]
            ws.append({"start": round(mid - 0.2, 3), "end": round(mid + 0.2, 3), "word": "Um,"})
            return sorted(ws, key=lambda w: w["start"])
        return run
    monkeypatch.setattr(refine, "faster_whisper_words", fake_model)
    kw = dict(language="en", max_clips=1, hook_title=False, zoom=False, reframe=False)
    plain = run_pipeline(root / gt["file"], tmp_path / "plain", refine=False, **kw)["clips"][0]
    clip = run_pipeline(root / gt["file"], tmp_path / "refined", refine="fake", **kw)["clips"][0]
    mid = round((clip["start"] - refine.PAD_S + clip["end"] + refine.PAD_S) / 2, 3)
    assert not any(a < mid < b for a, b in clip["kept_ranges"])
    assert clip["output_duration"] < plain["output_duration"] - 0.3
    assert clip["fillers_cut"] == 1


def test_accurate_captions_are_the_default_where_installed(monkeypatch):
    """D-064: refine runs unless turned off, whenever faster-whisper is installed."""
    from clipmaker import refine

    monkeypatch.delenv("CLIPMAKER_REFINE", raising=False)
    monkeypatch.setattr(refine, "available", lambda: True)
    assert refine.refine_model() == "small.en" and refine.refine_model(False) is None
    monkeypatch.setenv("CLIPMAKER_REFINE", "0")
    assert refine.refine_model() is None and refine.refine_model(True) == "small.en"
    monkeypatch.setenv("CLIPMAKER_REFINE", "medium.en")
    assert refine.refine_model() == "medium.en"
    monkeypatch.delenv("CLIPMAKER_REFINE")
    monkeypatch.setattr(refine, "available", lambda: False)
    assert refine.refine_model() is None  # not installed: nothing changes


def test_web_accurate_toggle_is_tri_state(monkeypatch):
    from clipmaker.web import app as web

    monkeypatch.setattr("clipmaker.refine.available", lambda: True)
    assert "refine" not in web._render_options("single", "bold", False, "9:16", False, None)
    assert web._render_options("single", "bold", False, "9:16", False, True)["refine"] is True
    assert web._render_options("single", "bold", False, "9:16", False, False)["refine"] is False
