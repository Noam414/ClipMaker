"""Transcribing while the audio downloads (L6, D-081): the transcript must not change."""
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from clipmaker import early, transcribe as t
from clipmaker.early import EarlyTranscriber, Memo, settled_regions

from conftest import FIXTURES

RATE = t.SAMPLE_RATE
pytestmark = pytest.mark.skipif(os.name == "nt", reason="off on Windows")


def slow_download(src: Path, dest: Path, seconds: float, steps: int = 40) -> None:
    """Write `src` like yt-dlp does: append to `<dest>.part`, then rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    data = src.read_bytes()
    size = len(data) // steps + 1
    with open(part, "wb") as fh:
        for i in range(0, len(data), size):
            fh.write(data[i:i + size])
            fh.flush()
            time.sleep(seconds / steps)
    part.rename(dest)


def audio_file(video: str, tmp_path: Path, kind: str) -> Path:
    src = FIXTURES / video
    if not src.is_file():
        pytest.skip("fixtures missing; run python3 scripts/make_test_videos.py")
    out = tmp_path / f"src.{kind}"
    codec = {"mp4": ["-c:a", "copy", "-movflags", "+faststart"], "ts": ["-c:a", "copy"],
             "webm": ["-c:a", "libopus"]}[kind]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vn", *codec, str(out)], check=True)
    return out


def test_settled_regions_are_the_final_ones():
    """Whatever a prefix calls settled is in the whole file's list, cuts of long runs included."""
    rng = np.random.default_rng(3)
    runs = [(i % 2 == 0, rng.integers(3, 25)) for i in range(40)]  # speech and pauses, 1.5-12 s
    loud = np.repeat([on for on, n in [(True, 960), *runs]], [n * RATE // 2 for on, n in [(True, 960), *runs]])
    audio = np.where(loud, rng.normal(0, 0.1, len(loud)), 0).astype(np.float32)
    final = t.active_regions(audio)
    assert len(final) > 5
    seen = set()
    for cut in range(20, len(audio) // RATE, 17):
        got = settled_regions(audio[:cut * RATE + 1234])
        assert set(got) <= set(final)
        seen |= set(got)
    assert len(seen) >= len(final) - 2


def test_memo_runs_once_per_samples_and_step():
    memo, calls = Memo(), []
    a = np.ones(10, np.float32)
    for samples, step in ((a, ("x",)), (a.copy(), ("x",)), (a * 2, ("x",)), (a, ("y",))):
        memo.run(step, samples, lambda: calls.append(1) or len(calls))
    assert len(calls) == 3 and memo.hits == 1


@pytest.mark.parametrize("video,kind,language", [("podcast_landscape.mp4", "mp4", None),
                                                 ("podcast_landscape.mp4", "ts", "en"),
                                                 ("podcast_landscape.mp4", "webm", "en"),
                                                 ("hebrew_talk.mp4", "mp4", "he")])
def test_same_transcript_and_work_reused(tmp_path, monkeypatch, video, kind, language):
    monkeypatch.setenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "0")
    monkeypatch.setattr(early, "STEP_S", 5.0)
    src = audio_file(video, tmp_path, kind)
    plain = t.transcribe(src, language=language, selection_only=True)

    worker = EarlyTranscriber(language, selection_only=True)
    worker.start(tmp_path / "dl")
    slow_download(src, tmp_path / "dl" / f"audio.{kind}", 8.0)
    worker.stop()
    prepared = worker.memo.misses
    got = t.transcribe(tmp_path / "dl" / f"audio.{kind}", language=language, selection_only=True,
                       memo=worker.memo)
    assert got == plain and plain.segments
    if video.startswith("podcast"):  # (the Hebrew one is 17 s without a long pause: no head start)
        assert prepared and worker.memo.hits


def test_unreadable_and_missing_downloads_are_harmless(tmp_path):
    worker = EarlyTranscriber("en")
    worker.start(tmp_path)  # nothing ever appears
    time.sleep(0.2)
    worker.stop()
    junk = tmp_path / "junk"
    junk.write_bytes(os.urandom(200_000))
    worker = EarlyTranscriber("en")
    worker.start(tmp_path / "dl")
    slow_download(junk, tmp_path / "dl" / "audio.m4a", 0.5, steps=5)
    worker.stop()
    assert worker.memo.hits == worker.memo.misses == 0
    assert not [th for th in threading.enumerate() if th.name == "early-asr"]


def test_link_audio_hands_over_the_memo(tmp_path, monkeypatch):
    from clipmaker import links, media, platforms

    info = platforms.LinkInfo(tmp_path / "i.json", {"duration": 7200})
    monkeypatch.setattr(platforms, "extract", lambda url, d: info)
    monkeypatch.setattr(platforms, "fetch_audio", lambda url, d, info=None: tmp_path / "audio.m4a")
    monkeypatch.setattr(media, "probe", lambda p: type("I", (), {"duration": 7200.0})())
    made = []
    monkeypatch.setattr(early.EarlyTranscriber, "start", lambda self, folder: made.append(self))
    url = "https://www.twitch.tv/videos/1"
    args = links.Link(url, tmp_path, tmp_path / "s", "en").audio()
    assert args["asr_memo"] is made[0].memo and made[0].prescan
    links.Link(url, tmp_path, tmp_path / "s", "en", thorough=True).audio()
    assert not made[1].prescan
    monkeypatch.setenv("CLIPMAKER_EARLY_ASR", "0")
    assert "asr_memo" not in links.Link(url, tmp_path, tmp_path / "s").audio()
