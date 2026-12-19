"""Pre-scan in the web app (D-045, part 4b): a "thorough" option on the job and a
"quick scan: N %" note on the results page."""
from fastapi.testclient import TestClient

from clipmaker.jobs import prescan_summary


def _app(tmp_path, result):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.clear()
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return result

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                        data_dir=tmp_path / "data", cache_dir=tmp_path / "cache", host="127.0.0.1", port=0,
                        worker=False)
    app = create_app(settings, runner=runner)
    return app, TestClient(app), seen


def test_prescan_summary():
    assert prescan_summary({"clips": []}) is None
    assert prescan_summary({"transcript": {"segments": []}}) is None
    scan = {"kept_speech_s": 1450.0, "total_speech_s": 3600.0, "windows": [[0, 240], [600, 840]]}
    assert prescan_summary({"transcript": {"prescan": scan}}) == {"percent": 40, "windows": 2}
    assert prescan_summary({"transcript": {"prescan": {"kept_speech_s": 0, "total_speech_s": 0}}}) is None


def test_web_thorough_option_reaches_the_job(tmp_path):
    app, client, seen = _app(tmp_path, {"clips": []})
    assert 'id="thorough"' in client.get("/").text
    r = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"thorough": "true"})
    assert r.status_code == 201, r.text
    app.state.worker.run_once()
    assert seen.get("thorough") is True
    client.post("/api/projects", files={"file": ("b.mp4", b"x", "video/mp4")})
    app.state.worker.run_once()
    assert "thorough" not in seen  # default: automatic (quick scan only over an hour)
    r = client.post("/api/projects/link", json={"url": "https://93.184.215.14/v.mp4", "thorough": True})
    assert r.status_code == 201, r.text
    from clipmaker.store import Job
    from sqlalchemy.orm import Session
    with Session(app.state.engine) as s:
        assert s.get(Job, r.json()["job_id"]).options.get("thorough") is True


def test_results_page_shows_quick_scan(tmp_path):
    scan = {"kept_speech_s": 1450.0, "total_speech_s": 3600.0, "windows": [[0, 240]]}
    app, client, _ = _app(tmp_path, {"clips": [], "transcript": {"prescan": scan}})
    pid = client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}).json()["project_id"]
    app.state.worker.run_once()
    page = client.get(f"/projects/{pid}").text
    assert 'id="prescan"' in page and "40 % of the speech" in page
    app2, client2, _ = _app(tmp_path / "b", {"clips": []})
    pid = client2.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}).json()["project_id"]
    app2.state.worker.run_once()
    assert 'id="prescan"' not in client2.get(f"/projects/{pid}").text


def test_prescan_stretch_metrics():
    from clipmaker.metrics import prescan_stretch_metrics

    stretches = [{"start": 0, "end": 120, "kind": "chat"}, {"start": 120, "end": 240, "kind": "hot"},
                 {"start": 240, "end": 360, "kind": "lecture"}]
    found = [(10, 20), (130, 170), (180, 220), (250, 300)]
    m = prescan_stretch_metrics([(130, 170), (250, 300)], found, stretches)
    assert m["prescan_hot_recall"] == 0.5          # 40 of 80 hot seconds
    assert m["prescan_hot_precision"] == round(40 / 90, 3)
    assert m["kept_s_by_kind"] == {"hot": 40.0, "lecture": 50.0}
    assert prescan_stretch_metrics([], found, stretches)["prescan_hot_precision"] is None
