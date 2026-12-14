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
