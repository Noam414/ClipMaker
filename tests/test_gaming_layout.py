"""Layout "gaming": the streamer's facecam over the game (D-094)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from clipmaker.facecam import CAM_PANEL_H, Facecam, cam_crop, find_face, find_facecam, game_crop, gaming_plan
from clipmaker.metrics import facecam_purity
from clipmaker.pipeline import LAYOUTS, clip_options, follows
from clipmaker.reframe import Box
from clipmaker.render import OUT_H, OUT_W, Crop, panels_filter

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "videos"
W, H = 480, 270


def _frames(cam=None, n=24, border=True):
    """A moving noise "game"; `cam` (x0, y0, x1, y1) is a steady picture on top of it."""
    rng = np.random.default_rng(1)
    world = np.repeat(np.repeat(rng.integers(0, 220, (60, 90, 3), np.uint8), 8, 0), 8, 1)
    out = []
    for i in range(n):
        x, y = int(rng.integers(0, 720 - W)), int(rng.integers(0, 480 - H))
        f = world[y:y + H, x:x + W].copy()
        if cam:
            x0, y0, x1, y1 = cam
            if border:
                f[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2] = 240
            f[y0:y1, x0:x1] = (56, 42, 30)
            f[y0 + 8:y0 + 11, x0 + 50:x1 - 4] = (90, 120, 160)  # a shelf in the room
        out.append(f)
    return out


def _still(cx, cy, size=26, n=24):
    return [[Box(cx + i % 2, cy, size, size * 1.2)] for i in range(n)]


def test_finds_the_frame_around_the_face():
    cam = (10, 190, 122, 254)
    found = find_facecam(_frames(cam), _still(66, 222), 0.25, 1920, 1080)
    c = found.frame
    for got, want in zip((c.x, c.y, c.x + c.w, c.y + c.h), (v * 4 for v in cam)):
        assert abs(got - want) <= 8
    assert c.x >= 40 and c.y >= 760 and c.x + c.w <= 488 and c.y + c.h <= 1016  # no border, no game


def test_facecam_touching_the_corner_has_two_drawn_sides():
    cam = (368, 0, 480, 64)
    c = find_facecam(_frames(cam, border=False), _still(424, 34), 0.25, 1920, 1080).frame
    assert c and c.y == 0 and c.x + c.w == 1920
    assert abs(c.x - 1472) <= 8 and abs(c.h - 256) <= 8


def test_no_frame_falls_back_to_the_face():
    found = find_facecam(_frames(), _still(66, 222), 0.25, 1920, 1080)
    assert found.frame is None
    c = cam_crop(found, 1920, 1080)
    assert c.x <= 212 and c.x + c.w >= 316 and c.y + c.h <= 1080  # the whole face, inside the picture


@pytest.mark.parametrize("faces", [
    _still(240, 130),                                                 # the middle: a game character
    _still(100, 150, size=100),                                       # a normal close-up
    [[Box(40 + 12 * i, 200, 26, 30)] for i in range(24)],             # it walks around
    [[Box(66, 222, 26, 30)] if i % 4 == 0 else [] for i in range(24)],  # hardly ever there
    [[] for _ in range(24)],
])
def test_not_a_facecam(faces):
    assert find_face(faces, W, H) is None


def test_picks_the_facecam_among_game_characters():
    walker = [[Box(150 + 8 * i, 120, 30, 36)] for i in range(24)]
    both = [a + b for a, b in zip(walker, _still(66, 222))]
    assert abs(find_face(both, W, H).cx - 66) <= 1


@pytest.mark.parametrize("cam", [Crop(36, 780, 448, 252), Crop(1500, 0, 420, 240), Crop(0, 700, 300, 380)])
@pytest.mark.parametrize("framed", [True, False])
def test_panels_geometry(cam, framed):
    face = Box(cam.x + cam.w / 2, cam.y + cam.h / 2, 90, 110)
    plan = gaming_plan(Facecam(face, cam if framed else None), 1920, 1080, 3.0)
    assert plan.layout == "gaming" and [p.out_h for p in plan.panels] == [CAM_PANEL_H, OUT_H - CAM_PANEL_H]
    for p in plan.panels:
        c = p.crop
        assert abs(c.w / c.h - OUT_W / p.out_h) < 0.02  # not stretched
        assert c.w % 2 == c.h % 2 == 0
        assert c.x >= 0 and c.y >= 0 and c.x + c.w <= 1920 and c.y + c.h <= 1080
    top = plan.panels[0].crop
    assert top.x <= face.cx - 45 and top.x + top.w >= face.cx + 45
    if framed:
        assert top.x >= cam.x and top.x + top.w <= cam.x + cam.w and top.y >= cam.y and top.y + top.h <= cam.y + cam.h
    f = panels_filter(plan.panel_filters(3.0))
    assert "scale=1080:720" in f and "scale=1080:1200" in f and f.endswith("vstack=inputs=2")


def test_game_crop_moves_off_the_facecam():
    def crop(cam, face_x):
        f = Facecam(Box(face_x, 900, 90, 110), cam)
        return game_crop(f, cam, 1920, 1080)

    assert crop(Crop(0, 800, 400, 280), 200) == Crop(474, 0, 972, 1080)  # clear of it: the middle
    assert crop(Crop(0, 700, 600, 380), 300).x == 623                     # moved right, off the facecam and its border
    assert crop(Crop(1380, 700, 540, 380), 1650).x == 1380 - 972 - 23     # and left
    assert crop(Crop(0, 400, 900, 680), 450).x == 474                     # too big to avoid: the middle


def test_options():
    assert "gaming" in LAYOUTS and follows({"layout": "gaming"})
    assert clip_options({"layout": "gaming"})[0]["layout"] == "gaming"
    assert clip_options({"layout": "gaming", "aspect": "1:1"})[0]["layout"] == "single"


def test_facecam_purity():
    clip = {"layout": "gaming", "panel_tracks": [[[0.0, 10, 10, 100, 100]], [[0.0, 0, 0, 1, 1]]]}
    assert facecam_purity([clip], [0, 0, 200, 200]) == 1.0
    assert facecam_purity([clip], [60, 10, 200, 200]) == 0.5
    assert facecam_purity([{"layout": "single"}], [0, 0, 9, 9]) == 0.0
    assert facecam_purity([clip], None) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_gaming_stream_fixture(manifest, tmp_path):
    from clipmaker.metrics import check_output, face_inside_rate
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"].get("gaming_stream")
    if not gt:
        pytest.skip("old fixtures: run scripts/make_test_videos.py --force")
    previews = []
    clip = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1, layout="gaming",
                        on_preview=lambda c: previews.append(json.loads(json.dumps(c))))["clips"][0]
    assert clip["layout"] == "gaming" and clip["punch_ins"] == []
    assert check_output(tmp_path / clip["file"])["valid"]
    assert face_inside_rate([clip], gt["facecam_track"], gt["face_box_size"]) == 1.0
    assert facecam_purity([clip], gt["facecam_box"]) == 1.0
    assert [p["height"] for p in previews[0]["preview"]["panels"]] == [720, 1200]
    assert [p["track"] for p in previews[0]["preview"]["panels"]] == clip["panel_tracks"]
    ass = (tmp_path / clip["captions_file"]).read_text(encoding="utf-8")
    assert "\\pos(540,750)" in ass  # the title sits under the seam, not on the face


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_without_a_facecam_it_is_the_usual_crop(manifest, tmp_path):
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["podcast_landscape"]
    clip = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1, layout="gaming")["clips"][0]
    assert clip["layout"] == "single" and "panel_tracks" not in clip


def test_preview_canvas_is_in_front_of_the_video():
    """The page draws the panels on a canvas; the video under it must not cover it."""
    css = (Path(__file__).resolve().parents[1] / "src/clipmaker/web/static/confetti.css").read_text(encoding="utf-8")
    assert ".preview.panels { isolation: isolate; }" in css
    rule = css.split(".clip .preview.panels video {")[1].split("}")[0]
    assert "z-index: -1" in rule
