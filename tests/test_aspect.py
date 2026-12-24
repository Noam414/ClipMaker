"""Output aspect ratio options: 9:16 (default), 1:1 and 16:9 (M6, D-034)."""
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from clipmaker.captions import STYLES, Caption, fit_style, write_ass
from clipmaker.render import ASPECTS, center_crop, output_size, zoom_filter

FIXTURES = __import__("pathlib").Path(__file__).resolve().parent / "fixtures" / "videos"


def test_output_sizes_and_crops():
    assert output_size(None) == output_size("9:16") == (1080, 1920)
    assert output_size("1:1") == (1080, 1080) and output_size("16:9") == (1920, 1080)
    assert output_size("4:3") == (1080, 1920)  # unknown: the default
    for aspect, (w, h) in ASPECTS.items():
        c = center_crop(1920, 1080, w, h)
        assert abs(c.w / c.h - w / h) < 0.01 and c.w <= 1920 and c.h <= 1080
    assert center_crop(1920, 1080, 1920, 1080) == center_crop(1920, 1080, 1920, 1080)
    sq = center_crop(1920, 1080, 1080, 1080)
    assert (sq.w, sq.h, sq.x) == (1080, 1080, 420)
    land = center_crop(1080, 1920, 1920, 1080)  # vertical source to landscape: crop top/bottom
    assert land.w == 1080 and land.h == 608 and land.y == (1920 - 608) // 2
    assert ":s=1920x1080:" in zoom_filter("1", 30, (1920, 1080))


def test_caption_geometry_scales_with_frame_height(tmp_path):
    st = STYLES["bold"]
    assert fit_style(st, 1920) == st
    small = fit_style(st, 1080)
    assert small.font_size == round(st.font_size * 0.75)
    assert small.margin_v == round(st.margin_v * 1080 / 1920)
    caps = [Caption(0.0, 1.5, "hello world", [(0.0, 0.7, "hello"), (0.7, 1.5, "world")])]
    ass = write_ass(caps, tmp_path / "a.ass", width=1920, height=1080, style="bold", title="Hook",
                    progress_duration=1.5).read_text(encoding="utf-8")
    assert "PlayResX: 1920" in ass and "PlayResY: 1080" in ass
    assert f",{small.margin_v},-1" in ass
    assert "\\pos(960,141)" in ass  # title card moved up with the shorter frame
    assert "\\pos(0,1066)" in ass  # progress bar on the bottom edge


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("aspect", ["1:1", "16:9"])
def test_render_other_aspects(manifest, tmp_path, aspect):
    """Real pipeline: the MP4 has the chosen size, the face stays in the crop, no black bars."""
    from clipmaker.metrics import check_output, face_inside_rate
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["podcast_landscape"]
    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1,
                          aspect=aspect, layout="split")
    clip = result["clips"][0]
    w, h = output_size(aspect)
    assert clip["aspect"] == aspect and (clip["width"], clip["height"]) == (w, h)
    assert clip["layout"] == "single"  # split screen is 9:16 only
    assert check_output(tmp_path / clip["file"], (w, h))["valid"]
    assert not check_output(tmp_path / clip["file"])["valid"]  # not 1080x1920
    assert face_inside_rate([clip], gt["face_track"], gt["face_box_size"]) >= 0.95
    _, _, cw, ch = clip["crop_track"][0][1:]
    assert abs(cw / ch - w / h) < 0.01
    png = tmp_path / "f.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "3", "-i", str(tmp_path / clip["file"]),
                    "-frames:v", "1", str(png)], check=True)
    import cv2
    img = cv2.imread(str(png))
    assert img.shape[:2] == (h, w)
    for edge in (img[:4], img[-20:-16], img[:, :4], img[:, -4:]):  # no black bars
        assert edge.mean() > 20


def test_web_aspect_option_reaches_the_job(tmp_path):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.clear()
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return {"clips": []}

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                        data_dir=tmp_path / "data", cache_dir=tmp_path / "cache", host="127.0.0.1", port=0,
                        worker=False)
    app = create_app(settings, runner=runner)
    client = TestClient(app)
    assert 'id="aspect"' in client.get("/").text
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"aspect": "1:1"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("aspect") == "1:1"
    client.post("/api/projects", files={"file": ("b.mp4", b"x", "video/mp4")}, data={"aspect": "9:16"})
    app.state.worker.run_once()
    assert "aspect" not in seen  # default adds no option
    assert client.post("/api/projects", files={"file": ("c.mp4", b"x", "video/mp4")},
                       data={"aspect": "4:5"}).status_code == 400
    r = client.post("/api/projects/link", json={"url": "https://example.com/v.mp4", "aspect": "21:9"})
    assert r.status_code == 400
