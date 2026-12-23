"""D-072: every clip goes plan -> refine -> encode on its own, in parallel; the best clip runs
at normal priority and the others yield to it."""
import os
import subprocess
import threading
import time

import pytest

from clipmaker import refine, transcribe
from clipmaker.pipeline import Workers, lower_thread_priority


def test_english_engine_is_tiny_when_the_words_only_pick_clips(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_EN_ENGINE", raising=False)
    assert transcribe.english_engine() == "moonshine-base"
    assert transcribe.english_engine(selection_only=True) == "moonshine-tiny"
    assert transcribe.choose_engine("en", "base", selection_only=True) == "moonshine-tiny"
    assert transcribe.choose_engine("he", "base", selection_only=True) == "zipformer-he"
    monkeypatch.setenv("CLIPMAKER_EN_ENGINE", "moonshine-base")  # the owner's choice wins
    assert transcribe.english_engine(selection_only=True) == "moonshine-base"


def test_refine_parallelism(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.delenv("CLIPMAKER_REFINE_WORKERS", raising=False)
    assert refine.refine_parallelism() == (2, 2)
    monkeypatch.setenv("CLIPMAKER_REFINE_WORKERS", "4")
    assert refine.refine_parallelism() == (4, 1)
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    monkeypatch.delenv("CLIPMAKER_REFINE_WORKERS")
    assert refine.refine_parallelism() == (1, 1)


def test_workers_run_the_lowest_priority_first():
    pool, ran, gate = Workers(1), [], threading.Event()
    pool.submit((0,), gate.wait)  # holds the only worker while the others queue up
    for prio, name in [((1, 0), "plan best"), ((1, 1), "plan next"), ((0, 1), "encode next")]:
        pool.submit(prio, lambda name=name: ran.append(name))
    gate.set()
    deadline = time.time() + 5
    while len(ran) < 3 and time.time() < deadline:
        time.sleep(0.01)
    pool.shutdown()
    assert ran == ["encode next", "plan best", "plan next"]


@pytest.mark.skipif(not hasattr(os, "setpriority"), reason="Linux/macOS only")
def test_lower_thread_priority_affects_only_that_thread():
    before, seen = os.getpriority(os.PRIO_PROCESS, 0), {}

    def work():
        lower_thread_priority(10)
        seen["thread"] = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
        # an ffmpeg started from this thread inherits it
        seen["child"] = int(subprocess.run(["sh", "-c", "ps -o ni= -p $$"], capture_output=True,
                                           text=True).stdout.strip() or before)
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen["thread"] == min(19, before + 10) == seen["child"]
    assert os.getpriority(os.PRIO_PROCESS, 0) == before


def test_load_audio_range_decodes_only_the_range(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:r=16000", "-t", "6",
                    "-ac", "1", str(wav)], check=True)
    samples, start = transcribe.load_audio_range(wav, 2.0, 3.5)
    assert start == 2.0 and len(samples) == 24000
    assert samples.dtype.name == "float32" and float(abs(samples).max()) <= 1.0


def test_clip_refiner_is_safe_from_several_threads(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-t", "40", str(wav)], check=True)
    segments = [{"start": float(s), "end": float(s + 4), "text": "old",
                 "words": [{"start": float(s), "end": float(s + 1), "word": "old"}]} for s in range(0, 40, 5)]
    transcript = {"language": "en", "segments": segments}

    def fake(samples, offset):
        time.sleep(0.05)  # overlap the threads
        return [{"start": offset + 0.5, "end": offset + 1.0, "word": f"new{int(offset + 0.3)}"}]

    clips = [{"id": f"c{i}", "start": float(s), "end": float(s + 4), "text": "old"}
             for i, s in enumerate(range(0, 40, 5))]
    refiner = refine.ClipRefiner(wav, transcript, words_fn=fake)
    threads = [threading.Thread(target=refiner, args=(c,)) for c in clips]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [c["text"] for c in clips] == [f"new{int(c['start'])}" for c in clips]
    assert transcript["refined"] == [[c["start"], c["end"]] for c in clips]
    assert refiner.summary()["clips"] == len(clips)
    snap = refiner.snapshot()
    assert all(seg["words"][0]["word"].startswith("new") for seg in snap)
    snap[0]["words"].clear()  # a copy: the transcript keeps its words
    assert transcript["segments"][0]["words"]
