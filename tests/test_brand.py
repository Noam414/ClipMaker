"""Brand kit: caption font, accent/text colours and a logo watermark (M6, D-036)."""
import glob
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipmaker.brand import (BrandError, apply_brand, font_family, hex_to_ass, load_brand, logo_box,
                             normalize_brand)
from clipmaker.captions import STYLES, Caption, write_ass
from clipmaker.render import Overlay, overlay_graph

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "videos"
FONTS = sorted(glob.glob("/usr/share/fonts/truetype/dejavu/DejaVuSans*.ttf"))


def make_logo(path: Path, w: int = 200, h: int = 100) -> Path:
    import cv2

    img = np.zeros((h, w, 4), np.uint8)
    img[10:-10, 10:-10] = (255, 0, 255, 255)  # opaque magenta inside a transparent border
    cv2.imwrite(str(path), img)
    return path


def test_colours_and_style():
    assert hex_to_ass("#FF5A1F") == "&H001F5AFF"
    assert hex_to_ass("00ff00") == "&H0000FF00"
    with pytest.raises(BrandError):
        hex_to_ass("red")
    bold = apply_brand(STYLES["bold"], {"colour": "#00FF00", "text_colour": "#FFFF00", "font": "Inter"})
    assert bold.active_colour == "&H0000FF00" and bold.primary == "&H0000FFFF" and bold.font == "Inter"
    basic = apply_brand(STYLES["basic"], {"colour": "#00FF00"})  # no spoken-word colour: key words
    assert basic.keyword_colour == "&H0000FF00" and basic.active_colour is None
    assert apply_brand(STYLES["bold"], {}) is STYLES["bold"]


def test_ass_uses_brand_font_and_accent(tmp_path):
    st = apply_brand(STYLES["bold"], {"font": "Brand Sans", "colour": "#112233"})
    caps = [Caption(0.0, 1.5, "hello world", [(0.0, 0.7, "hello"), (0.7, 1.5, "world")])]
    ass = write_ass(caps, tmp_path / "a.ass", style=st, title="Hook", progress_duration=1.5).read_text()
    assert "Style: Default,Brand Sans," in ass and "Style: Title,Brand Sans," in ass
    assert ass.count("&H00332211") >= 3  # spoken word, title card edge, progress bar


@pytest.mark.skipif(not FONTS, reason="DejaVu fonts not installed")
def test_font_family_from_file(tmp_path):
    bold = next(f for f in FONTS if f.endswith("DejaVuSans-Bold.ttf"))
    assert font_family(Path(bold)) == "DejaVu Sans"
    bad = tmp_path / "x.ttf"
    bad.write_bytes(b"not a font at all")
    with pytest.raises(BrandError):
        font_family(bad)


def test_normalize_and_load(tmp_path):
    logo = make_logo(tmp_path / "logo.png")
    (tmp_path / "brand.json").write_text(json.dumps({"logo": "logo.png", "color": "#abcdef",
                                                     "logo_size": 2, "logo_opacity": 0.5}))
    b = load_brand(tmp_path / "brand.json")
    assert b["logo"] == str(logo.resolve()) and b["colour"] == "#ABCDEF"
    assert b["logo_size"] == 0.5 and b["logo_opacity"] == 0.5 and b["logo_position"] == "top-right"
    assert normalize_brand(None) == {} and normalize_brand({}) == {}
    for bad in ({"logo": str(tmp_path / "missing.png")}, {"colour": "blue"}, {"wat": 1},
                {"logo": str(logo), "logo_position": "middle"}, {"font_file": str(logo)}):
        with pytest.raises(BrandError):
            normalize_brand(bad)


def test_logo_box_corners_and_sizes(tmp_path):
    logo = make_logo(tmp_path / "logo.png", 200, 100)
    b = normalize_brand({"logo": str(logo)})
    x, y, w, h = logo_box(b, 1080, 1920)
    assert (w, h) == (194, 96) and x + w == 1080 - 48 and y == 90
    for pos in ("top-left", "bottom-left", "bottom-right"):
        x, y, w, h = logo_box({**b, "logo_position": pos}, 1080, 1920)
        assert (x == 48) == pos.endswith("left") and (y + h == 1860) == pos.startswith("bottom")
    for size in ((1080, 1080), (1920, 1080)):  # same logo size on every aspect ratio
        x, y, w, h = logo_box(b, *size)
        assert w == 194 and 0 <= x and x + w <= size[0] and 0 <= y and y + h <= size[1]
    assert logo_box({}, 1080, 1920) is None
    graph = overlay_graph("base", [Overlay(logo, 10, 20, 194, 0, 5, pop=False, h=98, opacity=0.8)])
    assert "scale=194:98" in graph and "colorchannelmixer=aa=0.800" in graph


def _frame(video: Path, t: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(video), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1920, 1080, 3)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_with_brand_kit(manifest, tmp_path):
    """Real pipeline: the logo sits in its corner for the whole clip, the captions use the
    brand font and accent, the font file is handed to libass, and clips.json records it."""
    from clipmaker.metrics import check_output
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["podcast_landscape"]
    brand = {"logo": str(make_logo(tmp_path / "logo.png")), "colour": "#00C853", "logo_opacity": 1.0}
    if FONTS:
        brand["font_file"] = next(f for f in FONTS if f.endswith("DejaVuSans-Bold.ttf"))
    out = tmp_path / "out"
    result = run_pipeline(FIXTURES / gt["file"], out, language="en", max_clips=1, brand=normalize_brand(brand))
    clip = result["clips"][0]
    video = out / clip["file"]
    assert check_output(video)["valid"]
    assert clip["brand"]["logo"] == "logo.png" and clip["brand"]["colour"] == "#00C853"
    ass = (out / clip["captions_file"]).read_text(encoding="utf-8")
    assert "&H0053C800" in ass  # the accent (BGR)
    if FONTS:
        assert (out / "fonts" / "DejaVuSans-Bold.ttf").is_file()
    x, y, w, h = logo_box(normalize_brand(brand), 1080, 1920)
    for t in (0.2, clip["output_duration"] - 0.3):  # start and end of the clip
        f = _frame(video, t).astype(int)
        centre = f[y + h // 2, x + w // 2]
        assert centre[0] > 200 and centre[1] < 60 and centre[2] > 200, centre  # magenta
        outside = f[y + h // 2, x - 30]
        assert not (outside[0] > 200 and outside[1] < 60 and outside[2] > 200)


def test_web_brand_kit_save_use_and_snapshot(tmp_path):
    """Save a kit (colour + logo + font), use it for an upload: the job gets a copy of the
    files inside the project folder, so replacing or deleting the kit later changes nothing."""
    from fastapi.testclient import TestClient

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
    assert client.get("/api/brand").json() == {"brand": {}}
    assert 'id="use_brand"' in client.get("/").text
    # using a kit before saving one is a clear error
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"brand": "true"})
    assert r.status_code == 400 and "brand kit" in r.json()["detail"]
    logo = make_logo(tmp_path / "logo.png").read_bytes()
    files = {"logo": ("my logo.png", logo, "image/png")}
    if FONTS:
        bold = next(f for f in FONTS if f.endswith("DejaVuSans-Bold.ttf"))
        files["font"] = ("brand.ttf", Path(bold).read_bytes(), "font/ttf")
    r = client.post("/api/brand", data={"colour": "#ff0066", "logo_position": "bottom-left"}, files=files)
    assert r.status_code == 200, r.text
    kit = r.json()["brand"]
    assert kit["colour"] == "#FF0066" and kit["logo_position"] == "bottom-left" and "/" not in kit["logo"]
    if FONTS:
        assert kit["font"] == "DejaVu Sans"
    assert client.get("/api/brand").json()["brand"] == kit
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"brand": "true"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    job_logo = Path(seen["brand"]["logo"])
    assert job_logo.is_file() and f"projects{__import__('os').sep}{r.json()['project_id']}" in str(job_logo)
    # saving only a new colour keeps the logo; bad files are refused without touching the kit
    r = client.post("/api/brand", data={"colour": "#00ff00", "logo_position": "top-left"})
    assert r.json()["brand"]["logo"] == kit["logo"] and r.json()["brand"]["logo_position"] == "top-left"
    assert client.post("/api/brand", files={"logo": ("x.gif", b"GIF89a", "image/gif")}).status_code == 400
    assert client.post("/api/brand", files={"logo": ("x.png", b"not a png", "image/png")}).status_code == 400
    assert client.post("/api/brand", files={"font": ("x.ttf", b"not a font", "font/ttf")}).status_code == 400
    assert client.post("/api/brand", data={"colour": "pink"}).status_code == 400
    assert client.get("/api/brand").json()["brand"]["colour"] == "#00FF00"
    # a kit is per visitor
    other = TestClient(app)
    assert other.get("/api/brand").json() == {"brand": {}}
    assert client.delete("/api/brand").json() == {"brand": {}}
    assert client.get("/api/brand").json() == {"brand": {}} and job_logo.is_file()
    seen.clear()  # without the box ticked, no brand option
    client.post("/api/projects", files={"file": ("b.mp4", b"x", "video/mp4")})
    app.state.worker.run_once()
    assert "brand" not in seen


def test_old_brand_kits_expire(tmp_path):
    import os
    import time

    from clipmaker.brand import visitor_brand_dir, write_visitor_brand
    from clipmaker.cleanup import expire_brands

    write_visitor_brand(tmp_path, "old", {"colour": "#000000"})
    write_visitor_brand(tmp_path, "new", {"colour": "#FFFFFF"})
    past = time.time() - 40 * 86400
    os.utime(visitor_brand_dir(tmp_path, "old") / "brand.json", (past, past))
    assert expire_brands(tmp_path, 30) == ["old"]
    assert not visitor_brand_dir(tmp_path, "old").exists() and visitor_brand_dir(tmp_path, "new").exists()
    assert expire_brands(tmp_path, 0) == []
