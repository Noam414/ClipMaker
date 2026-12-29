"""The clip whose download the user asked for is made before the others (D-087)."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from clipmaker import pipeline
from clipmaker.jobs import enqueue, wanted_clips
from clipmaker.pipeline import Workers
from clipmaker.store import Clip, Job, Project, session_factory
from clipmaker.web.app import create_app

from test_jobs import _settings


def test_withdraw_takes_only_waiting_tasks():
    pool, gate, ran = Workers(1), threading.Event(), []
    pool.submit((0,), gate.wait)
    time.sleep(0.05)  # the first task is running now
    for name in "abc":
        fn = lambda name=name: ran.append(name)  # noqa: E731
        fn.clip_id = name
        pool.submit((1,), fn)
    [task] = pool.withdraw(lambda fn: fn.clip_id == "c")
    pool.submit((-1, 0), task)
    gate.set()
    deadline = time.time() + 5
    while len(ran) < 3 and time.time() < deadline:
        time.sleep(0.01)
    pool.shutdown()
    assert ran == ["c", "a", "b"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_running_work_steps_back_with_its_processes():
    pool, procs, release = Workers(2), {}, threading.Event()

    def task(name):
        def fn():
            procs[name] = subprocess.Popen(["sleep", "30"])
            release.wait(10)
        fn.clip_id = name
        return fn

    pool.submit((0,), task("other"))
    pool.submit((0,), task("wanted"))
    deadline = time.time() + 5
    while len(procs) < 2 and time.time() < deadline:
        time.sleep(0.01)
    before = os.getpriority(os.PRIO_PROCESS, procs["wanted"].pid)
    try:
        pool.step_back(keep=lambda fn: fn.clip_id == "wanted")
        assert os.getpriority(os.PRIO_PROCESS, procs["other"].pid) == 19
        assert os.getpriority(os.PRIO_PROCESS, procs["wanted"].pid) == before < 19
    finally:
        release.set()
        for p in procs.values():
            p.kill()
            p.wait()
        pool.shutdown()


def _render(tmp_path, monkeypatch, wanted, n=6):
    """`render_clips` with stand-ins for the slow work; the order in which clips are encoded."""
    from clipmaker import scenes

    encoded, all_planned = [], threading.Event()
    previews = []

    def encode(clip, *args, **kwargs):
        encoded.append(clip["id"])
        all_planned.wait(5)  # until every clip is planned, the best clip and one other are "encoding"
        time.sleep(0.05)
        clip.update(file=f"{clip['id']}.mp4", timings={})

    def on_preview(clip):
        previews.append(clip["id"])
        if len(previews) == n:
            threading.Timer(1.5, all_planned.set).start()  # time for `wanted` to be asked

    monkeypatch.setenv("CLIPMAKER_RENDER_WORKERS", "1")
    monkeypatch.setattr(scenes, "detect_scene_cuts_in", lambda *a: [])
    monkeypatch.setattr(pipeline, "plan_clip", lambda *a: None)
    monkeypatch.setattr(pipeline, "add_preview", lambda *a: None)
    monkeypatch.setattr(pipeline, "render_clip_entry", encode)
    clips = [{"id": f"clip_{i:02d}", "start": 20.0 * i, "end": 20.0 * i + 15, "score": 1 - i / 10}
             for i in range(n)]
    result = {"clips": clips, "timings": {}, "transcript": {"segments": [], "language": "en"}}
    pipeline.render_clips(result, Path("x.mp4"), SimpleNamespace(duration=200.0, width=1920, height=1080),
                          tmp_path, {"reframe": False}, False, None, time.perf_counter(), lambda *a: None,
                          None, on_preview, wanted)
    assert all(c["file"] for c in clips)
    return encoded


def test_the_wanted_clip_is_encoded_next(tmp_path, monkeypatch):
    usual = _render(tmp_path, monkeypatch, None)
    assert usual[0] == "clip_00" and usual.index("clip_05") == 5
    asked = _render(tmp_path, monkeypatch, lambda: ["clip_05", "nonsense"])
    assert sorted(asked) == sorted(usual)
    assert asked.index("clip_05") <= 2  # after the best clip and at most one already running


def test_a_failing_question_does_not_cost_the_clips(tmp_path, monkeypatch):
    def broken():
        raise RuntimeError("database is locked")

    assert len(_render(tmp_path, monkeypatch, broken)) == 6


@pytest.fixture()
def site(tmp_path):
    app = create_app(_settings(tmp_path), runner=lambda *a, **k: {"clips": []})
    engine = app.state.worker.engine if getattr(app.state, "worker", None) else None
    if engine is None:
        from clipmaker.db import make_engine

        engine = make_engine(_settings(tmp_path).database_url)
    with session_factory(engine)() as s:
        s.add(Project(name="p", source_file="source.mp4"))
        s.commit()
    job_id = enqueue(engine, 1, {"language": "en"}).id
    with session_factory(engine)() as s:
        s.get(Job, job_id).status = "running"
        for i in (1, 2):
            s.add(Clip(project_id=1, job_id=job_id, key=f"clip_0{i}", start=0, end=20,
                       file="clips/clip_01.mp4" if i == 1 else None,
                       data={"preview": {"size": [1080, 1920]}} if i == 2 else {}))
        s.commit()
    return TestClient(app), engine, job_id


def test_button_and_api(site):
    client, engine, job_id = site
    page = client.get("/projects/1").text
    assert 'data-clip="2">⬇ Download when ready' in page and 'data-clip="1">⬇ Download when' not in page
    assert client.post("/api/clips/2/first").json() == {"clip_id": 2, "ready": False}
    client.post("/api/clips/2/first")  # a second click changes nothing
    assert wanted_clips(engine, job_id) == ["clip_02"]
    assert "Up next" in client.get("/projects/1").text
    assert client.post("/api/clips/1/first").json()["ready"] is True
    assert wanted_clips(engine, job_id) == ["clip_02"]
    assert client.post("/api/clips/99/first").status_code == 404
    with session_factory(engine)() as s:
        assert s.get(Job, job_id).options["language"] == "en"
        s.get(Job, job_id).status = "done"
        s.commit()
    assert client.post("/api/clips/2/first").status_code == 409


def test_another_visitor_cannot_reorder(tmp_path, monkeypatch, site):
    client, engine, job_id = site
    monkeypatch.setenv("CLIPMAKER_PRIVATE", "1")
    assert client.post("/api/clips/2/first").status_code == 404
    assert wanted_clips(engine, job_id) == []


def test_the_job_passes_the_question_on(tmp_path):
    from clipmaker.jobs import claim_next, run_job, want_clip

    seen = []

    def runner(src, out, progress=None, on_clip=None, on_preview=None, wanted=None, **opts):
        assert "wanted" not in opts
        want_clip(app_engine, job_id, "clip_02")
        seen.append(wanted())
        return {"clips": []}

    from clipmaker.db import make_engine
    from clipmaker.store import init_db

    app_engine = make_engine(f"sqlite:///{tmp_path / 'j.db'}")
    init_db(app_engine)
    with session_factory(app_engine)() as s:
        s.add(Project(name="p", source_file="source.mp4"))
        s.commit()
    job_id = enqueue(app_engine, 1, {"wanted": ["clip_01"]}).id  # left from a run a restart cut short
    assert claim_next(app_engine) == job_id
    assert run_job(app_engine, tmp_path / "data", job_id, runner) == "done"
    assert seen == [["clip_01", "clip_02"]]
