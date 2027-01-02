"""The facecam's place is remembered for the whole video (D-095)."""
import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from clipmaker import facecam
from clipmaker.facecam import Facecam, FacecamMemory, still_there
from clipmaker.reframe import Box
from clipmaker.render import Crop
from test_gaming_layout import _frames, _still

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "videos"
CAM = (10, 190, 122, 254)  # analysis pixels, a quarter of the source
NOBODY = [[] for _ in range(24)]
SIZE = (1920, 1080)


class NoDetector:
    def detect(self, frame):
        return []


def _known(cam=CAM) -> Facecam:
    return facecam.find_facecam(_frames(cam), _still((cam[0] + cam[2]) / 2, 222), 0.25, *SIZE)


def test_a_clip_without_the_face_gets_the_known_facecam():
    memory = FacecamMemory()
    first = memory.find(_frames(CAM), _still(66, 222), 0.25, *SIZE, NoDetector())
    assert memory.find(_frames(CAM), NOBODY, 0.25, *SIZE, NoDetector()) == first


def test_not_when_the_facecam_is_off_screen():
    memory = FacecamMemory(known=[_known()])
    assert memory.find(_frames(), NOBODY, 0.25, *SIZE, NoDetector()) is None  # the game alone
    assert memory.find(_frames((368, 0, 480, 64)), NOBODY, 0.25, *SIZE, NoDetector()) is None  # it is elsewhere
    room = [np.full((270, 480, 3), 40, np.uint8) for _ in range(24)]  # the camera in full screen
    assert memory.find(room, NOBODY, 0.25, *SIZE, NoDetector()) is None


def test_a_facecam_without_a_known_frame_is_not_reused():
    bare = Facecam(Box(264, 888, 104, 125), None)
    assert not still_there(_frames(CAM), 0.25, bare, *SIZE)
    assert FacecamMemory(known=[bare]).known == []


def test_same_place_at_another_analysis_scale():
    assert still_there([np.repeat(np.repeat(f, 2, 0), 2, 1) for f in _frames(CAM)], 0.5, _known(), *SIZE)


def test_the_remembered_frame_beats_a_face_without_one():
    """A steady portrait in the game's own display looks like a facecam with no frame."""
    known = _known()
    got = FacecamMemory(known=[known]).find(_frames(CAM), _still(400, 60), 0.25, *SIZE, NoDetector())
    assert got == known
    alone = FacecamMemory().find(_frames(), _still(400, 60), 0.25, *SIZE, NoDetector())
    assert alone.frame is None and abs(alone.face.cx - 1602) < 5  # nothing better: as before


def test_the_video_is_scanned_once_for_all_clips(monkeypatch):
    calls = []

    def scan(*args):
        calls.append(args)
        return _frames(CAM), 0.25

    monkeypatch.setattr(facecam, "scan_frames", scan)

    class Detector:
        n = 0

        def detect(self, frame):  # the streamer is there in a quarter of the samples
            self.n += 1
            return [Box(66, 222, 26, 31)] if self.n % 4 == 0 else []

    memory, found = FacecamMemory(Path("x.mp4"), 60.0), []
    threads = [threading.Thread(target=lambda: found.append(
        memory.find(_frames(CAM), NOBODY, 0.25, *SIZE, Detector()))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(found) == 3
    assert all(c and abs(c.frame.x - 40) <= 8 for c in found)


def test_round_trip_through_clips_json():
    cam = _known()
    back = Facecam.from_dict(json.loads(json.dumps(cam.to_dict())))
    assert back.frame == cam.frame and abs(back.face.cx - cam.face.cx) < 0.1
    assert Facecam.from_dict(Facecam(cam.face, None).to_dict()).frame is None


@pytest.fixture
def away(manifest):
    gt = manifest.get("layout_fixtures", {}).get("gaming_away")
    if not gt or not shutil.which("ffmpeg"):
        pytest.skip("old fixtures: run scripts/make_test_videos.py --force")
    return gt


@pytest.mark.parametrize("sections", [False, True])
def test_a_clip_planned_alone_after_the_streamer_left(away, sections):
    """An edited clip: from the whole video, or (links) from the facecam the clip had."""
    from clipmaker.media import probe
    from clipmaker.pipeline import plan_clip
    from clipmaker.reframe import FaceDetector

    src = FIXTURES / away["file"]
    clip = {"id": "clip_02", "start": away["leaves_at"] + 2, "end": away["leaves_at"] + 12}

    def plan():
        return plan_clip(clip, src, 0.0, probe(src), [], FaceDetector(), {"layout": "gaming"})[1]

    if sections:
        clip["source_offset"] = 0.0
        assert plan().layout == "single"  # no whole video to look through
        x, y, w, h = away["facecam_box"]
        clip["facecam"] = Facecam(Box(x + w / 2, y + 120, 70, 90), Crop(x + 4, y + 4, w - 8, h - 8)).to_dict()
    found = plan()
    assert found.layout == "gaming"
    x, y, w, h = away["facecam_box"]
    c = found.panels[0].crop
    assert c.x >= x and c.y >= y and c.x + c.w <= x + w and c.y + c.h <= y + h
