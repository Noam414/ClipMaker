"""Daily clip limit per visitor (M9 "Plans and limits", owner decision 2026-12-03, D-054)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from clipmaker.config import Settings
from clipmaker.store import Clip, Job
from clipmaker.web.app import create_app

VIDEO = ("talk.mp4", b"0" * 100, "video/mp4")


def _app(tmp_path):
    return create_app(Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                               data_dir=tmp_path, cache_dir=tmp_path / "cache", host="127.0.0.1",
                               port=0, worker=False))


def _finish(app, job_id: int, n_clips: int, status: str = "done") -> None:
    with Session(app.state.engine) as s:
        job = s.get(Job, job_id)
        for i in range(n_clips):
            s.add(Clip(project_id=job.project_id, job_id=job_id, key=f"clip_{i + 1:02d}", start=0.0, end=1.0))
        job.status = status
        s.commit()


def test_clip_limit_caps_jobs_and_holds_running_share(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPMAKER_DAILY_CLIPS", "5")
    app = _app(tmp_path)
    a = TestClient(app)
    first = a.post("/api/projects", files={"file": VIDEO}).json()
    assert first["clip_cap"] == 5
    with Session(app.state.engine) as s:
        assert s.get(Job, first["job_id"]).options["clip_cap"] == 5  # reaches the pipeline
    # while the first job is queued it holds all 5 clips
    r = a.post("/api/projects", files={"file": VIDEO})
    assert r.status_code == 429 and "5 free clips" in r.json()["detail"]
    _finish(app, first["job_id"], 2)  # it made only 2: the other 3 come back
    second = a.post("/api/projects/link", json={"url": "https://example.com/x.mp4"}).json()
    assert second["clip_cap"] == 3
    _finish(app, second["job_id"], 3)
    assert a.post("/api/projects", files={"file": VIDEO}).status_code == 429
    # clearing cookies doesn't help (same IP), turning the limit off does
    assert TestClient(app).post("/api/projects", files={"file": VIDEO}).status_code == 429
    monkeypatch.setenv("CLIPMAKER_DAILY_CLIPS", "0")
    r = a.post("/api/projects", files={"file": VIDEO})
    assert r.status_code == 201 and "clip_cap" not in r.json()


def test_failed_job_gives_clips_back(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPMAKER_DAILY_CLIPS", "2")
    app = _app(tmp_path)
    a = TestClient(app)
    job = a.post("/api/projects", files={"file": VIDEO}).json()["job_id"]
    _finish(app, job, 0, status="failed")
    assert a.post("/api/projects", files={"file": VIDEO}).json()["clip_cap"] == 2


def test_running_job_counts_clips_already_rendered_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPMAKER_DAILY_CLIPS", "4")
    app = _app(tmp_path)
    a = TestClient(app)
    job = a.post("/api/projects", files={"file": VIDEO}).json()["job_id"]
    _finish(app, job, 2, status="running")  # 2 of its 4 rendered, still running: holds 4 in total
    assert a.post("/api/projects", files={"file": VIDEO}).status_code == 429


def test_home_page_shows_clips_left(tmp_path, monkeypatch):
    app = _app(tmp_path)
    a = TestClient(app)
    assert "clips left today" not in a.get("/").text
    monkeypatch.setenv("CLIPMAKER_DAILY_CLIPS", "5")
    assert "5 of 5 free clips left today" in a.get("/").text


def test_pipeline_respects_clip_cap(manifest, tmp_path):
    from clipmaker.pipeline import run_pipeline

    gt = manifest["fixtures"]["podcast_landscape"]  # 2 clips without a cap; also made in CI
    result = run_pipeline(Path(__file__).parent / "fixtures" / "videos" / gt["file"], tmp_path,
                          language="en", render=False, clip_cap=1)
    assert result["max_clips"] == 1 and len(result["clips"]) == 1
