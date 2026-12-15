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


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_REFINE", raising=False)
    assert refine.refine_model() is None
    for off in ("0", "off", ""):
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
    assert segs[0]["words"][0] == {"start": 0.1, "end": 0.4, "word": "Um,"}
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
    assert "refine" not in seen
    # a server without faster-whisper hides the toggle and refuses the option
    monkeypatch.setattr("clipmaker.refine.available", lambda: False)
    monkeypatch.setattr("clipmaker.web.app.refine_available", lambda: False)
    assert 'id="accurate"' not in client.get("/").text
    r = client.post("/api/projects/link", json={"url": "https://93.184.215.14/v.mp4", "accurate": True})
    assert r.status_code == 400 and "Accurate captions" in r.text
