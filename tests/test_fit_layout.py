"""Layout "fit": the whole picture over a blurred copy of itself, for screens and slides (D-091)."""
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from clipmaker.captions import STYLES, fit_margin_v, fit_style
from clipmaker.pipeline import clip_options, fit_layout, follows
from clipmaker.render import Crop, fit_box

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "videos"


def test_fit_box_keeps_the_whole_picture():
    assert fit_box(1920, 1080) == Crop(0, 656, 1080, 608)
    assert fit_box(1920, 1080, 1080, 1080) == Crop(0, 236, 1080, 608)
    assert fit_box(1080, 1920, 1920, 1080) == Crop(656, 0, 608, 1080)  # a phone video on a wide frame
    assert fit_box(720, 1280) is None  # already 9:16: nothing to add
    for src in ((640, 480), (1366, 768), (2560, 1080), (1080, 1350)):
        b = fit_box(*src)
        assert b.w % 2 == b.h % 2 == 0 and b.x >= 0 and b.y >= 0
        assert abs(b.w / b.h - src[0] / src[1]) < 0.02


def test_options():
    o, aspect, _ = clip_options({"layout": "fit", "aspect": "1:1"})
    assert o["layout"] == "fit" and aspect == "1:1" and not o["reframe"]
    assert clip_options({"layout": "split", "aspect": "1:1"})[0]["layout"] == "single"
    assert follows({"layout": "single"}) and follows({}) and not follows({"layout": "fit"})


@pytest.mark.parametrize("src", [(1920, 1080), (640, 480)])
@pytest.mark.parametrize("aspect", ["9:16", "1:1"])
@pytest.mark.parametrize("style", sorted(STYLES))
def test_captions_sit_below_the_picture(src, aspect, style):
    o, _, size = clip_options({"layout": "fit", "aspect": aspect, "caption_style": style})
    box, margin = fit_layout(o, SimpleNamespace(width=src[0], height=src[1]), size)
    band = size[1] - box.y - box.h
    if band < 200:  # 4:3 on a square: no room under the picture, captions stay where they were
        assert margin is None
        return
    st = STYLES[style] if margin is None else replace(STYLES[style], margin_v=margin)
    st = fit_style(st, size[1])
    assert st.margin_v + 2.2 * st.font_size <= band  # two lines fit between picture and margin
    assert st.margin_v >= 28  # clear of the progress bar


def test_margin_kept_when_the_band_is_thin():
    assert fit_margin_v(STYLES["bold"], 1920, 60) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_shows_the_whole_picture(manifest, tmp_path):
    import cv2

    from clipmaker.metrics import check_output, fit_picture_error
    from clipmaker.pipeline import run_pipeline

    src = FIXTURES / manifest["fixtures"]["podcast_landscape"]["file"]
    previews = []
    result = run_pipeline(src, tmp_path, language="en", max_clips=1, layout="fit",
                          on_preview=lambda c: previews.append(json.loads(json.dumps(c))))
    clip = result["clips"][0]
    assert clip["layout"] == "fit" and clip["fit_box"] == [0, 656, 1080, 608]
    assert clip["reframe"] == "static" and clip["punch_ins"] == []
    assert previews[0]["preview"]["fit"] == clip["fit_box"]
    assert check_output(tmp_path / clip["file"])["valid"]

    error = fit_picture_error(src, tmp_path / clip["file"], clip)
    assert error < 2  # whole, not cropped or stretched
    shifted = {**clip, "fit_box": [0, 600, 1080, 608]}
    assert fit_picture_error(src, tmp_path / clip["file"], shifted) > 3 * error + 2  # and the check can tell
    png = tmp_path / "f.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1", "-i", str(tmp_path / clip["file"]),
                    "-frames:v", "1", str(png)], check=True)
    out = cv2.imread(str(png))
    for band in (out[20:60], out[-80:-40]):  # blurred picture, not black bars
        assert band.mean() > 10
        assert cv2.Laplacian(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20


def test_web_option_reaches_the_job(tmp_path):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return {"clips": []}

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data",
                        cache_dir=tmp_path / "cache", host="127.0.0.1", port=0, worker=False)
    app = create_app(settings, runner=runner)
    client = TestClient(app)
    assert 'name="layout" value="fit"' in client.get("/").text
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"layout": "fit"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("layout") == "fit"
