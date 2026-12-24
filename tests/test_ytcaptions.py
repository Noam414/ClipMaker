"""D-076: YouTube's captions choose the moments; every word and cut in a clip is ours."""
import json
import subprocess
from pathlib import Path

import pytest

import ytlike
from clipmaker import links, platforms, ytcaptions as yt
from clipmaker.metrics import (boundary_accuracy, check_output, clip_caption_wer, dead_air_remaining,
                               hook_start_rate)
from clipmaker.segment import split_sentences

from conftest import FIXTURES


def _track(ext="json3", url="https://x/t"):
    return [{"ext": ext, "url": url}]


def test_pick_track():
    auto = {"en-orig": _track(), "en": _track(), "he": _track(url="https://x/t?tlang=he")}
    assert yt.pick_track({"language": "en", "automatic_captions": auto}) == ("auto", "en-orig")
    # uploaded ones in the spoken language win; other languages' never do
    subs = {"fr": _track(), "en-GB": _track()}
    assert yt.pick_track({"language": "en-US", "automatic_captions": auto, "subtitles": subs}) == ("uploaded", "en-GB")
    assert yt.pick_track({"language": "en", "subtitles": {"fr": _track()}}) is None
    assert yt.pick_track({"language": "he", "automatic_captions": auto}) is None  # only a translation
    assert yt.pick_track({"language": "iw", "automatic_captions": {"iw": _track()}}, "he") == ("auto", "iw")
    assert yt.pick_track({"language": "en", "automatic_captions": auto}, "he") is None  # the user says Hebrew
    assert yt.pick_track({"automatic_captions": auto}) == ("auto", "en-orig")  # language unknown: -orig tells
    assert yt.pick_track({"automatic_captions": {"en": _track()}}) is None
    assert yt.pick_track({"language": "en", "automatic_captions": {"en": _track("vtt")}}) is None


def test_parse_json3_auto_and_uploaded():
    data = {"events": [
        {"tStartMs": 0, "dDurationMs": 9000, "id": 1},
        {"tStartMs": 1000, "dDurationMs": 5000, "segs": [
            {"utf8": "so"}, {"utf8": " here", "tOffsetMs": 300}, {"utf8": " [Music]", "tOffsetMs": 600},
            {"utf8": " goes", "tOffsetMs": 2000}]},
        {"tStartMs": 2500, "dDurationMs": 3000, "aAppend": 1, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 6000, "dDurationMs": 2000, "segs": [{"utf8": ">> Two whole\nwords."}]}]}
    words = yt.parse_json3(data)
    assert [w["word"] for w in words] == ["so", "here", "goes", "Two", "whole", "words."]
    assert words[0] == {"start": 1.0, "end": 1.3, "word": "so", "source": "youtube"}
    assert words[1]["end"] < 2.0  # the pause before "goes" stays visible
    assert words[3]["start"] == 6.0 and words[-1]["end"] <= 8.0
    assert all(a["end"] <= b["start"] for a, b in zip(words, words[1:]))


def test_unpunctuated_speech_becomes_short_phrases():
    words = [{"start": i * 0.4 + (0.3 if i >= 40 else 0), "end": i * 0.4 + 0.35 + (0.3 if i >= 40 else 0),
              "word": "w", "source": "youtube"} for i in range(60)]
    sentences = split_sentences(yt.phrase_segments(words))
    assert all(s.end - s.start <= yt.MAX_PHRASE_S for s in sentences)
    assert any(abs(s.start - 16.3) < 0.01 for s in sentences)  # cut at the widest pause
    words[10]["word"] = words[30]["word"] = words[59]["word"] = "end."
    assert len(split_sentences(yt.phrase_segments(words))) == 3  # real punctuation is kept as it is


def test_thin_captions_are_refused():
    gt = {"duration": 100.0, "speech_segments": [{"start": 0.0, "end": 40.0, "text": "word " * 80}]}
    assert yt.selection_from(ytlike.json3(gt), "auto", "en", 100.0) is None  # 60 s without captions
    assert yt.selection_from(ytlike.json3(gt), "auto", "en", 42.0)["coverage"] == 1.0
    assert yt.selection_from({"events": []}, "auto", "en", 42.0) is None


def _seg(start, end, text):
    from clipmaker.transcribe import spread_words
    return {"start": start, "end": end, "text": text, "words": [
        {"start": w.start, "end": w.end, "word": w.word} for w in spread_words(text, start, end)]}


def test_snap_clip_uses_whole_sentences():
    segs = [_seg(96.0, 99.0, "tail of something."), _seg(100.4, 110.0, "First one here."),
            _seg(111.0, 121.0, "Second one here."), _seg(122.0, 128.0, "Third one is cut")]
    snap = lambda a, b, limits=(0.0, 500.0): yt.snap_clip(a, b, segs, (96.0, 128.0), limits, 500.0)
    assert snap(101.0, 120.0) == (100.4, 121.0)
    assert snap(97.0, 121.5) == (100.4, 121.0)  # not the sentence the section starts inside
    assert snap(101.0, 127.5) == (100.4, 121.0)  # nor the one it ends inside
    # a neighbouring clip owns everything before 105
    assert snap(101.0, 121.0, (105.0, 500.0)) == (111.0, 121.0)
    with pytest.raises(ValueError):
        yt.snap_clip(101.0, 120.0, [], (96.0, 128.0), (0.0, 500.0), 500.0)


def test_snap_clip_prefers_finished_sentences():
    segs = [_seg(100.0, 108.0, "It started like this."), _seg(109.0, 111.0, "And people were"),
            _seg(112.0, 125.0, "using that kind of thing."), _seg(126.0, 128.0, "So there is")]
    # 112 and 128 are closer to what was asked, but in the middle of a sentence
    assert yt.snap_clip(111.5, 127.5, segs, (90.0, 140.0), (0.0, 500.0), 500.0) == (109.0, 125.0)


def test_clip_limits_and_trim_keep_clips_apart():
    clips = [{"id": "b", "start": 50.0, "end": 80.0}, {"id": "a", "start": 10.0, "end": 40.0}]
    lim = yt.clip_limits(clips, 100.0)
    assert lim == {"a": (0.0, 45.0), "b": (45.0, 100.0)}
    segs = [_seg(40.0, 50.0, "one two three four")]
    left, right = yt.trim_segments(segs, *lim["a"]), yt.trim_segments(segs, *lim["b"])
    assert left[0]["text"] == "one two" and right[0]["text"] == "three four"
    assert left[0]["end"] <= right[0]["start"]


def _selection(name):
    if not (FIXTURES / "manifest.json").is_file():
        pytest.skip("fixtures missing; run python3 scripts/make_test_videos.py")
    gt = json.loads((FIXTURES / "manifest.json").read_text())["fixtures"][name]
    return gt, yt.selection_from(ytlike.json3(gt), "auto", gt["language"], gt["duration"])


@pytest.mark.parametrize("name", ["podcast_landscape", "hebrew_talk"])
def test_captions_path_is_as_good_as_the_audio_path(name, tmp_path):
    from clipmaker.pipeline import run_pipeline

    gt, selection = _selection(name)
    previews = []
    cap = run_pipeline(None, tmp_path / "cap", language=gt["language"], selection=selection, refine=False,
                       on_preview=previews.append,
                       video_source=ytlike.local_sections(FIXTURES / gt["file"], tmp_path / "sec", gt["duration"],
                                                          yt.SECTION_PAD_S))
    asr = run_pipeline(FIXTURES / gt["file"], tmp_path / "asr", language=gt["language"], refine=False, render=False)
    assert cap["selection_source"] == "youtube_captions" and asr["selection_source"] == "asr"
    assert len(cap["clips"]) == len(asr["clips"]) and not cap.get("failed_clips")
    speech = gt["speech_segments"]
    assert boundary_accuracy(cap["clips"], speech) >= boundary_accuracy(asr["clips"], speech)
    assert hook_start_rate(cap["clips"], speech) >= hook_start_rate(asr["clips"], speech)
    # the fast model reads the same sound a little differently when speech chunks shift by ~10 ms
    # (2-3 of the ~50 words here, either way); the eval compares the accurate captions
    assert clip_caption_wer(cap["clips"], speech) <= clip_caption_wer(asr["clips"], speech) + 0.05
    assert dead_air_remaining(cap["clips"], gt.get("dead_air", [])) == 0
    for c in cap["clips"]:
        assert check_output(tmp_path / "cap" / c["file"])["valid"]
        assert c["kept_ranges"][0][0] >= c["start"] - 0.01
    # no caption word anywhere: not in the record, not in the previews
    assert '"youtube"' not in json.dumps([cap["clips"], cap["transcript"], previews])
    assert previews and all(p["preview"]["words"] for p in previews)


def test_run_link_falls_back_to_audio(monkeypatch, tmp_path):
    info = platforms.LinkInfo(tmp_path / "i.json", {})
    info.path.write_text("{}")
    monkeypatch.setattr(platforms, "extract", lambda url, dest: info)
    link = links.Link("https://youtu.be/abcdef", tmp_path, tmp_path / "s")
    monkeypatch.setattr(link, "captions", lambda: {"input_path": None})
    monkeypatch.setattr(link, "audio", lambda: {"input_path": "audio"})
    seen = []

    def run(args):
        seen.append(args["input_path"])
        if args["input_path"] is None:
            raise ValueError("The captions gave no clip.")
        return {"ok": True}
    assert links.run_link(link, run) == {"ok": True} and seen == [None, "audio"]
    assert not info.path.exists()  # signed URLs aren't kept
    with pytest.raises(ValueError):  # a clip was already finished: no second run
        links.run_link(link, run, can_retry=lambda: False)
    monkeypatch.setattr(link, "captions", lambda: None)
    seen.clear()
    assert links.run_link(link, run) == {"ok": True} and seen == ["audio"]


def test_captions_only_for_youtube_and_can_be_turned_off(monkeypatch, tmp_path):
    info = platforms.LinkInfo(tmp_path / "i.json", {"language": "en", "duration": 60,
                                                    "automatic_captions": {"en-orig": _track()}})
    monkeypatch.setattr(platforms, "extract", lambda url, dest: info)
    calls = []

    def subtitles(info, kind, key, dest, config=None):
        calls.append(key)
        raise platforms.FetchError("HTTP 429")
    monkeypatch.setattr(platforms, "fetch_subtitles", subtitles)
    assert links.Link("https://www.twitch.tv/videos/1", tmp_path, tmp_path).captions() is None and not calls
    link = links.Link("https://youtu.be/abcdef", tmp_path, tmp_path)
    assert link.captions() is None and calls == ["en-orig"]  # a failed download isn't an error
    monkeypatch.setenv("CLIPMAKER_YT_CAPTIONS", "0")
    assert link.captions() is None and len(calls) == 1
