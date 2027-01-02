"""Clean language (D-093): swear words masked in captions and titles, silenced in the sound."""
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from clipmaker.pipeline import caption_plan, clip_options
from clipmaker.profanity import clean_text, flags, is_profane, mask, mute_filter, mute_spans
from clipmaker.render import center_crop, render_clip


@pytest.mark.parametrize("word", ["fuck", "Fucking,", "fuckin'", "BULLSHIT!", "mother-fucking", "fucker's", "f***",
                                  "חרא", "והחרא", "בן־זונה", "הזונות", "חָרָא"])
def test_profane(word):
    assert is_profane(word)


@pytest.mark.parametrize("word", ["Dick", "Scunthorpe", "class", "shitake", "assess", "idiot", "hello", "2*3", "",
                                  "אידיוט", "אחראי", "כוס", "זין", "מזון", "מחרוזת", "מזוין"])
def test_harmless(word):
    assert not is_profane(word)


def test_two_word_hebrew_curse():
    assert flags("שתיתי כוס מים".split()) == [False, False, False]
    assert flags("יא כוס אמק!".split()) == [False, True, True]


def test_mask_keeps_first_letter_and_punctuation():
    assert mask('"Fucking,"') == '"F******,"'
    assert mask("חרא.") == "ח**."
    assert clean_text("Oh shit, not again") == "Oh s***, not again"


def _words(*rows, exact=True):
    return [{"word": w, "start": a, "end": b, **({"exact": True} if exact else {})} for w, a, b in rows]


ROWS = [("What", 1.0, 1.3), ("the", 1.3, 1.5), ("fuck", 1.5, 1.9), ("shit", 1.95, 2.3), ("happened.", 2.4, 3.0)]


def test_mute_spans():
    assert mute_spans(_words(*ROWS), 1.0, 3.0) == [[1.46, 2.34]]  # neighbours merge
    assert mute_spans(_words(*ROWS, exact=False), 1.0, 3.0) == [[1.25, 2.55]]  # estimated times: wider
    assert mute_spans(_words(*ROWS), 2.5, 3.0) == []
    assert mute_filter([], 0) is None


def test_caption_plan_masks_only_when_asked():
    clip = {"start": 1.0, "end": 3.0, "text": "What the fuck shit happened."}
    segs = [{"start": 1.0, "end": 3.0, "text": clip["text"], "words": _words(*ROWS)}]
    said = {}
    for clean in (False, True):
        o = clip_options({"clean": clean})[0]
        _, _, cw, caps, title, _ = caption_plan(clip, segs[0]["words"], segs, o)
        said[clean] = " ".join(w["word"] for w in cw)
        assert ("fuck" in (title or "").lower()) == (not clean)
        assert ("fuck" in " ".join(c.text for c in caps)) == (not clean)
    assert said == {False: clip["text"], True: "What the f*** s*** happened."}


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("ranges", [None, [[1.0, 2.0], [3.0, 5.0]]])
def test_sound_is_silent_only_in_the_span(tmp_path, ranges):
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6", "-f", "lavfi",
                    "-i", "sine=f=440:d=6", "-shortest", str(src)], check=True)
    out = render_clip(src, tmp_path / "o.mp4", 1.0, 5.0, center_crop(320, 180), ranges=ranges, mute=[[3.5, 4.0]])

    def level(a, b):
        r = subprocess.run(["ffmpeg", "-i", str(out), "-af", f"atrim={a}:{b},volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        return float(re.search(r"mean_volume: (-?[\d.]+)", r).group(1))

    at = 2.5 if ranges is None else 1.5  # where source second 3.5 lands on the output
    assert level(at + 0.1, at + 0.4) < -60
    assert level(at - 0.4, at - 0.1) > -40 and level(at + 0.6, at + 0.9) > -40


def test_web_option_reaches_the_job(tmp_path):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.clear()
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return {"clips": []}

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data",
                        cache_dir=tmp_path / "cache", host="127.0.0.1", port=0, worker=False)
    app = create_app(settings, runner=runner)
    client = TestClient(app)
    assert 'id="clean"' in client.get("/").text
    for data, want in (({"clean": "true"}, True), ({}, None)):
        assert client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data=data).status_code == 201
        app.state.worker.run_once()
        assert seen.get("clean") is want


def test_preview_carries_the_muted_spans():
    from clipmaker.pipeline import add_preview

    clip = {"start": 1.0, "end": 3.0, "text": "What the fuck shit happened."}
    segs = [{"start": 1.0, "end": 3.0, "text": clip["text"], "words": _words(*ROWS)}]
    info = SimpleNamespace(width=1920, height=1080)
    add_preview(clip, 0.0, info, segs, (center_crop(1920, 1080), None), {"clean": True})
    assert clip["preview"]["muted"] == [[1.46, 2.34]]
    assert "fuck" not in str(clip["preview"]) + clip["title"]
