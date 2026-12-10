"""Active speaker from the voice (M3, D-037)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from clipmaker import speakers
from clipmaker.reframe import Box, detect_subjects
from clipmaker.speakers import (HOP_S, cluster, link_voices, speaker_per_sample, speech_windows,
                                turns_from_labels, voice_at)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "videos"


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_cluster_groups_by_voice():
    rng = np.random.default_rng(0)
    a, b = _unit(rng.normal(size=64)), _unit(rng.normal(size=64))
    emb = np.array([_unit(x + 0.3 * rng.normal(size=64) / 8) for x in (a, b, a, a, b, b, a)])
    assert cluster(emb) == [0, 1, 0, 0, 1, 1, 0]
    assert cluster(emb[[0, 2, 3]]) == [0, 0, 0]
    assert cluster(np.zeros((0, 64))) == []


def test_speech_windows_skip_silence():
    sr = speakers.SR
    t = np.arange(int(2 * sr)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([np.zeros(sr * 2, np.float32), tone, np.zeros(sr * 2, np.float32)])
    wins = speech_windows(audio)
    assert wins and all(1.0 <= a and b <= 4.6 for a, b in wins)
    assert speech_windows(np.zeros(sr * 3, np.float32)) == []


def test_turns_smooth_lone_windows_and_drop_short_voices():
    wins = [(i * HOP_S, i * HOP_S + 1.5) for i in range(16)]
    labels = [0] * 6 + [2] + [0] + [1] * 7 + [3]  # voice 2 is a blip, voice 3 too short
    turns = turns_from_labels(wins, labels, offset=10.0)
    assert [k for _, _, k in turns] == [0, 1]
    assert turns[0][0] == pytest.approx(10.5) and turns[1][0] == pytest.approx(10.0 + 8 * HOP_S + 0.5)
    assert voice_at(turns, [10.6, turns[1][0] + 0.1, 99.0]) == [0, 1, None]


def test_link_voices_by_whole_clip_motion():
    voice = [0] * 10 + [None] * 2 + [1] * 10
    a0 = np.array([0.30] * 10 + [0.2] * 2 + [0.25] * 10)   # moves a bit more while voice 0 talks
    a1 = np.array([0.25] * 10 + [0.2] * 2 + [0.31] * 10)
    assert link_voices(voice, [a0, a1]) == {0: 0, 1: 1}
    assert link_voices(voice, [a1, a0]) == {0: 1, 1: 0}
    flat = np.full(22, 0.25)
    assert link_voices(voice, [flat, flat]) == {}           # no evidence: leave it to the eyes
    assert link_voices([0] * 22, [a0, a1]) == {}             # a single voice adds nothing


def test_speaker_per_sample_holds_through_pauses_and_absorbs_blips():
    voice = [None, 0, 0, None, None, 1, 1, 1, 1, 0, 1, 1, 1, None]
    out = speaker_per_sample(voice, {0: 1, 1: 0}, visual=[0] * 14, hold=3)
    assert out == [0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert speaker_per_sample(voice, {}, visual=[0] * 14) is None


def _still_two_faces(n):
    frames = []
    for i in range(n):
        img = np.zeros((270, 480, 3), np.uint8)
        img[:] = (56, 42, 30)
        for cx in (80, 400):
            img[90:150, cx - 30: cx + 30] = (160, 201, 242)
        frames.append(img)
    return frames


class _Det:
    def detect(self, frame):
        return [Box(80, 120, 60, 60), Box(400, 120, 60, 60)]


def test_detect_subjects_uses_voices_when_faces_barely_move():
    n = 24
    frames = _still_two_faces(n)
    for i in range(n):  # a 1-grey-level flicker on the mouth of whoever talks
        cx = 80 if i < 12 else 400
        if i % 2:
            frames[i][125:140, cx - 10: cx + 10] = (159, 200, 241)
    info = {}
    boxes = detect_subjects(frames, _Det(), info, crop_frac=0.32, voices=lambda: [0] * 12 + [1] * 12)
    assert info["source"] == "speakers" and info["audio"] is True
    assert [b.cx for b in boxes] == [80] * 12 + [400] * 12
    info = {}
    detect_subjects(frames, _Det(), info, crop_frac=0.32, voices=lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert info["audio"] is False  # a failing audio path falls back to the visual pick


def _model_or_skip():
    try:
        from clipmaker.models import speaker_embedding
        return speaker_embedding()
    except Exception as exc:  # offline
        pytest.skip(f"speaker model unavailable: {exc}")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_quiet_speakers_fixture_followed_by_voice():
    manifest = FIXTURES / "manifest.json"
    if not manifest.is_file() or "quiet_speakers" not in json.loads(manifest.read_text())["fixtures"]:
        pytest.skip("fixtures not generated")
    _model_or_skip()
    from clipmaker.reframe import FaceDetector, plan_reframe
    from clipmaker.render import center_crop

    fx = json.loads(manifest.read_text())["fixtures"]["quiet_speakers"]
    turns = speakers.diarize(FIXTURES / fx["file"], 0, fx["duration"])
    assert len({k for _, _, k in turns}) == 2
    det = FaceDetector()
    if not det.available:
        pytest.skip("YuNet unavailable")
    crop = center_crop(1920, 1080, 1080, 1920)

    def inside(plan):
        ts, xs = [k[0] for k in plan.keys], [k[1] for k in plan.keys]
        rows = [(t, x) for t, x, _ in fx["face_track"] if t < fx["duration"] - 0.5]
        return np.mean([np.interp(t, ts, xs) <= x - 110 and x + 110 <= np.interp(t, ts, xs) + crop.w
                        for t, x in rows])

    plan = plan_reframe(FIXTURES / fx["file"], 0, fx["duration"], 1920, 1080, crop, [], det)
    visual = plan_reframe(FIXTURES / fx["file"], 0, fx["duration"], 1920, 1080, crop, [], det,
                          audio_speakers=False)
    assert plan.source == "speakers+voice" and visual.source == "speakers"
    assert inside(plan) >= 0.97 and inside(plan) > inside(visual)
