"""Split-screen layout for two people who don't fit one 9:16 crop (M3, D-032)."""
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from clipmaker.metrics import split_faces_rate
from clipmaker.reframe import Box, split_panels
from clipmaker.render import Crop, OUT_H, OUT_W, build_filter, panels_filter

FIXTURES = __import__("pathlib").Path(__file__).resolve().parent / "fixtures" / "videos"


def _two_tracks(n=8, xs=(120.0, 360.0), cy=70.0, size=40.0):
    """Analysis-pixel tracks (480 px wide = scale 0.25 of 1920x1080), right person listed first."""
    return [[Box(xs[1], cy, size, size)] * n, [Box(xs[0] + (i % 2), cy, size, size) for i in range(n)]]


def test_split_panels_geometry_and_order():
    times = [i / 4 for i in range(8)]
    panels = split_panels(_two_tracks(), times, 0.25, 1920, 1080, 0.0, 2.0)
    assert len(panels) == 2
    top, bottom = panels
    for p in panels:
        assert p.crop.w % 2 == 0 and p.crop.h % 2 == 0
        assert abs(p.crop.w / p.crop.h - OUT_W / (OUT_H / 2)) < 0.01  # 9:8, the panel's aspect
        assert 0 <= p.crop.y and p.crop.y + p.crop.h <= 1080
        for _, x in p.keys:
            assert 0 <= x <= 1920 - p.crop.w
    # left person (x 480 in source) on top, right person (x 1440) below, each inside its panel
    assert top.crop.x <= 480 - 80 and 480 + 80 <= top.crop.x + top.crop.w
    assert bottom.crop.x <= 1440 - 80 and 1440 + 80 <= bottom.crop.x + bottom.crop.w
    # crop height follows the face size: 4 x 160 source px
    assert top.crop.h == 640


def test_split_panels_tolerate_missing_detections():
    tracks = _two_tracks()
    tracks[0][2] = None
    panels = split_panels(tracks, [i / 4 for i in range(8)], 0.25, 1920, 1080, 0.0, 2.0)
    assert len(panels) == 2


def test_panels_filter_stacks_two_strips():
    f = panels_filter([(Crop(0, 0, 976, 868), ("10", "0")), (Crop(0, 0, 976, 868), ("900", "70"))])
    assert f.startswith("split=2[pin0][pin1];")
    assert "crop=976:868:10:0,scale=1080:960" in f and "crop=976:868:900:70" in f
    assert f.endswith("[pout0][pout1]vstack=inputs=2")
    full = build_filter(Crop(0, 0, 608, 1080), panels=[(Crop(0, 0, 976, 868), None)] * 2)
    assert "vstack=inputs=2,scale=1080:1920" in full and "crop=608" not in full


def test_split_faces_rate():
    clip = {"start": 0.0, "end": 1.0, "kept_ranges": [[0.0, 1.0]],
            "panel_tracks": [[[0.0, 0, 0, 900, 800]], [[0.0, 1000, 0, 900, 800]]]}
    assert split_faces_rate([clip], [[1440, 400], [480, 400]], [200, 200]) == 1.0
    clip["panel_tracks"] = list(reversed(clip["panel_tracks"]))  # people in the wrong panels
    assert split_faces_rate([clip], [[480, 400], [1440, 400]], [200, 200]) == 0.0
    assert split_faces_rate([{"start": 0, "end": 1}], [[480, 400]], [200, 200]) == 0.0  # not split
    assert split_faces_rate([], [[480, 400]], [200, 200]) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_split_render_on_two_speakers_fixture(manifest, tmp_path):
    """Real pipeline (YuNet + ffmpeg): both faces stay inside their own panel; the output is a
    valid 1080x1920 MP4; captions move to the seam and punch-ins are off."""
    from clipmaker.metrics import check_output
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["two_speakers"]
    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1, layout="split")
    clip = result["clips"][0]
    assert clip["layout"] == "split" and len(clip["panel_tracks"]) == 2
    assert clip["punch_ins"] == []
    faces = gt.get("speaker_faces") or [[480, 420], [1440, 420]]
    assert split_faces_rate([clip], faces, gt["face_box_size"]) == 1.0
    assert check_output(tmp_path / clip["file"])["valid"]
    ass = (tmp_path / clip["captions_file"]).read_text(encoding="utf-8")
    assert ",860,-1" in ass  # caption style's MarginV = SPLIT_MARGIN_V
    # the seam: the middle rows of the output differ from a single crop's picture (two strips)
    png = tmp_path / "f.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "4", "-i", str(tmp_path / clip["file"]),
                    "-frames:v", "1", str(png)], check=True)
    import cv2
    img = cv2.imread(str(png))
    assert img.shape[:2] == (1920, 1080)
    # a face (skin tone) in each half
    skin = (img[:, :, 2] > 180) & (img[:, :, 1] > 140) & (img[:, :, 0] > 100) & (img[:, :, 0] < 190)
    assert skin[:960].sum() > 5000 and skin[960:].sum() > 5000


def test_single_layout_unchanged_when_people_fit(manifest, tmp_path):
    """layout=split with one person falls back to the normal single crop."""
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["podcast_landscape"]
    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1, layout="split")
    clip = result["clips"][0]
    assert clip["layout"] == "single" and "panel_tracks" not in clip


def test_web_layout_option_reaches_the_job(tmp_path):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return {"clips": []}

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                        data_dir=tmp_path / "data", cache_dir=tmp_path / "cache", host="127.0.0.1", port=0,
                        worker=False)
    app = create_app(settings, runner=runner)
    client = TestClient(app)
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"layout": "split"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("layout") == "split"
    bad = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"layout": "grid"})
    assert bad.status_code == 400
    seen.clear()
    client.post("/api/projects", files={"file": ("b.mp4", b"x", "video/mp4")})
    app.state.worker.run_once()
    assert "layout" not in seen  # default adds no option
    assert 'id="layout"' in client.get("/").text
    seen.clear()
    r = client.post("/api/projects", files={"file": ("c.mp4", b"x", "video/mp4")},
                    data={"caption_style": "pop", "emoji": "true"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("caption_style") == "pop" and seen.get("emoji") is True
    assert client.post("/api/projects", files={"file": ("d.mp4", b"x", "video/mp4")},
                       data={"caption_style": "neon"}).status_code == 400
