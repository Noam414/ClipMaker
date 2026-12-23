"""M10 / D-068: a clip's preview data (camera path, kept ranges, caption words) is emitted
before its MP4 is encoded, so a page can play it from the source."""
import json
from pathlib import Path

import pytest

from clipmaker.pipeline import preview_entry

FIXTURES = Path(__file__).parent / "fixtures" / "videos"
MANIFEST = FIXTURES / "manifest.json"


def test_preview_entry_shifts_track_and_keeps_output_words():
    track = [[1.0, 100, 0, 608, 1080], [3.5, 140, 0, 608, 1080]]
    words = [{"word": "Hello", "start": 0.0, "end": 0.4, "prob": 0.9},
             {"word": "world.", "start": 0.5, "end": 0.9}]
    p = preview_entry(track, 10.0, [[11.0, 13.0], [14.0, 15.5]], words, (1080, 1920), (1920, 1080))
    assert p["crop_track"] == [[11.0, 100, 0, 608, 1080], [13.5, 140, 0, 608, 1080]]
    assert p["kept_ranges"] == [[11.0, 13.0], [14.0, 15.5]]
    assert p["words"] == [["Hello", 0.0, 0.4], ["world.", 0.5, 0.9]]
    assert p["size"] == [1080, 1920] and p["source_size"] == [1920, 1080]
    json.dumps(p)  # stored as-is in clips.json / the clip row


@pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/make_test_videos.py")
def test_preview_is_emitted_before_the_mp4_exists(tmp_path):
    from clipmaker.metrics import first_preview_report
    from clipmaker.pipeline import run_pipeline

    gt = json.loads(MANIFEST.read_text())["fixtures"]["podcast_landscape"]
    seen = []

    def on_preview(clip):
        # the encode hasn't started: no MP4 on disk, no `file` in the entry yet
        seen.append((clip["id"], (tmp_path / f"{clip['id']}.mp4").exists(), "file" in clip,
                     dict(clip["preview"])))

    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1,
                          on_preview=on_preview)
    clip = result["clips"][0]
    assert [s[:3] for s in seen] == [(clip["id"], False, False)]
    preview = seen[0][3]
    assert preview["crop_track"] == clip["crop_track"]
    assert preview["kept_ranges"] == clip["kept_ranges"]
    assert preview["words"] and all(0.0 <= s <= e <= clip["output_duration"] + 0.5
                                    for _, s, e in preview["words"])
    t = result["timings"]
    assert t["clips_chosen_seconds"] <= t["preview_ready_seconds"] <= t["first_clip_seconds"] <= t["total_seconds"]
    rep = first_preview_report(result)
    assert rep["time_to_first_preview_s"] == rep["preview_ready_s"] <= rep["first_mp4_s"]


def test_preview_captions_lines_and_look():
    from clipmaker.captions import STYLES, group_words, preview_captions

    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
             for i, w in enumerate("One two three. Four five six seven eight".split())]
    p = preview_captions(group_words(words, 0.0), STYLES["bold"], 1080, 1920)
    assert [n for _, _, n in p["lines"]] == [3, 4, 1]
    assert p["look"]["active"] == "rgba(255,229,0,1)"  # &H0000E5FF is BGR
    assert p["look"]["colour"] == "rgba(255,255,255,1)" and p["look"]["box"] is None
    assert 5 < p["look"]["size"] < 12
    box = preview_captions([], STYLES["box"], 1080, 1920)["look"]
    assert box["box"] == "rgba(0,0,0,0.62)" and box["outline"] == 0
    assert preview_captions([], STYLES["basic"], 1080, 1920)["look"]["active"] is None


def _preview_clip(key="clip_01", **extra):
    look = {"size": 8, "bottom": 20, "title_top": 13, "outline": 0.5, "colour": "rgba(255,255,255,1)",
            "outline_colour": "rgba(0,0,0,1)", "box": None, "active": "rgba(255,229,0,1)",
            "active_scale": 1.1, "accent": "rgba(255,229,0,1)", "upper": False}
    return {"id": key, "start": 1.0, "end": 6.0, "score": 0.8, "title": "A title", "text": "Hello there again",
            "preview": {"offset": 0.0, "crop_track": [[1.0, 0, 0, 608, 1080], [6.0, 600, 0, 608, 1080]],
                        "kept_ranges": [[1.0, 2.0], [4.0, 6.0]],
                        "words": [["Hello", 0.0, 0.5], ["there", 0.5, 1.0], ["again", 1.0, 3.0]],
                        "size": [1080, 1920], "source_size": [1920, 1080],
                        "captions": {"lines": [[0.0, 1.0, 2], [1.0, 3.0, 1]], "look": look}}, **extra}


def _app(tmp_path, runner, worker=False, port=8000):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    return create_app(Settings(database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}",
                               data_dir=tmp_path / "data", cache_dir=tmp_path / "cache",
                               host="127.0.0.1", port=port, worker=worker), runner=runner)


def test_preview_is_stored_then_replaced_by_the_mp4(tmp_path):
    from fastapi.testclient import TestClient

    seen = {}

    def runner(src, out, progress=None, on_clip=None, on_preview=None, **opts):
        on_preview(_preview_clip())
        seen["detail"] = client.get("/api/projects/1").json()["clips"]
        seen["page"] = client.get("/projects/1").text
        cid = seen["detail"][0]["id"]
        seen["part"] = client.get(f"/media/1/preview/{cid}", headers={"Range": "bytes=2-5"})
        seen["other"] = client.get("/media/1/preview/999").status_code
        done = _preview_clip(file="clip_01.mp4", output_duration=3.0)
        on_clip(done)
        seen["after"] = client.get(f"/media/1/preview/{cid}").status_code
        return {"clips": [done]}

    app = _app(tmp_path, runner)
    client = TestClient(app)
    client.post("/api/projects", files={"file": ("talk.mp4", b"0123456789", "video/mp4")})
    assert app.state.worker.run_once() == "done"
    assert [c["file"] for c in seen["detail"]] == [None]
    assert 'class="preview"' in seen["page"] and "1 clip to watch, 0 ready to download" in seen["page"]
    assert seen["part"].status_code == 206 and seen["part"].content == b"2345"
    assert seen["other"] == 404 and seen["after"] == 404
    clips = client.get("/api/projects/1").json()["clips"]
    assert [(c["id"], c["file"]) for c in clips] == [(seen["detail"][0]["id"], "clips/clip_01.mp4")]
    assert 'class="preview"' not in client.get("/projects/1").text


def test_failed_job_drops_previews_and_a_rerun_starts_clean(tmp_path):
    from fastapi.testclient import TestClient
    from sqlalchemy import update

    from clipmaker.store import Job

    def runner(src, out, progress=None, on_clip=None, on_preview=None, **opts):
        for key in ("clip_01", "clip_02"):
            on_preview(_preview_clip(key))
        on_clip(_preview_clip("clip_01", file="clip_01.mp4"))
        raise RuntimeError("encoder died")

    app = _app(tmp_path, runner)
    client = TestClient(app)
    client.post("/api/projects", files={"file": ("talk.mp4", b"x", "video/mp4")})
    for _ in range(2):  # the second round is what a restarted server does with the job
        assert app.state.worker.run_once() == "failed"
        assert [c["key"] for c in client.get("/api/projects/1").json()["clips"]] == ["clip_01"]
        with app.state.worker.engine.begin() as conn:
            conn.execute(update(Job).values(status="queued"))


def test_preview_is_private_to_its_owner(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CLIPMAKER_PRIVATE", "1")
    seen = {}

    def runner(src, out, progress=None, on_clip=None, on_preview=None, **opts):
        on_preview(_preview_clip())
        cid = owner.get("/api/projects/1").json()["clips"][0]["id"]
        seen["owner"] = owner.get(f"/media/1/preview/{cid}").status_code
        seen["stranger"] = TestClient(app).get(f"/media/1/preview/{cid}").status_code
        return {"clips": []}

    app = _app(tmp_path, runner)
    owner = TestClient(app)
    owner.get("/")
    owner.post("/api/projects", files={"file": ("talk.mp4", b"x", "video/mp4")})
    app.state.worker.run_once()
    assert seen == {"owner": 200, "stranger": 404}


@pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/make_test_videos.py")
def test_preview_plays_in_the_browser(tmp_path):
    """The page plays the source: crop follows the track, the removed pause is skipped,
    captions advance, and the finished MP4 takes over."""
    import shutil
    import socket
    import threading
    import time

    sync_api = pytest.importorskip("playwright.sync_api")
    uvicorn = pytest.importorskip("uvicorn")
    finish = threading.Event()

    def runner(src, out, progress=None, on_clip=None, on_preview=None, **opts):
        on_preview(_preview_clip())
        finish.wait(60)
        Path(out).mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / "portrait_short.mp4", Path(out) / "clip_01.mp4")
        done = _preview_clip(file="clip_01.mp4", output_duration=3.0)
        on_clip(done)
        return {"clips": [done]}

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = _app(tmp_path, runner, worker=True, port=port)
    app.state.worker.poll = 0.2
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:
                pytest.skip(f"chromium unavailable: {exc}")
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}/")
            page.set_input_files("#file", str(FIXTURES / "podcast_landscape.mp4"))
            page.click("#go")
            page.wait_for_selector(".preview video", timeout=20_000)
            if not page.evaluate("document.createElement('video').canPlayType('video/mp4; codecs=\"avc1.42E01E\"')"):
                pytest.skip("this Chromium build has no H.264")
            page.wait_for_function("Math.abs(document.querySelector('.preview video').currentTime - 1) < 0.1")
            left = "(() => { const b = document.querySelector('.preview'), v = b.querySelector('video');" \
                   " return (b.getBoundingClientRect().left - v.getBoundingClientRect().left) / b.clientWidth; })()"
            first = page.evaluate(left)
            page.evaluate("""() => { const v = document.querySelector('.preview video'); window.seen = [];
                window.lines = new Set();
                v.addEventListener('timeupdate', () => { if (!v.seeking) seen.push(v.currentTime);
                    lines.add(document.querySelector('.pv-line').textContent); }); }""")
            page.click(".pv-play")
            page.wait_for_function("document.querySelector('.preview video').currentTime > 5", timeout=15_000)
            page.click(".pv-play")
            assert page.evaluate(left) > first + 0.6  # the camera moved with the track
            assert not page.evaluate("seen.some(t => t > 2.4 && t < 3.95)")  # the pause was skipped
            assert page.evaluate("[...lines]")[-1] == "again"
            finish.set()
            page.wait_for_function("(document.querySelector('.clip video')?.getAttribute('src') || '')"
                                   ".endsWith('/clips/clip_01.mp4')", timeout=20_000)
            browser.close()
    finally:
        finish.set()
        server.should_exit = True
        thread.join(10)


@pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/make_test_videos.py")
def test_each_clip_is_refined_alongside_planning_and_encoded_after_both(tmp_path, monkeypatch):
    """D-072: refine starts with planning (not after every preview), previews keep the fast
    words, and each MP4 gets its clip's refined words."""
    from clipmaker import refine
    from clipmaker.pipeline import run_pipeline

    log = []
    monkeypatch.setattr(refine, "refine_model", lambda override=None: "fake")

    def fake_words(name, language):
        log.append("refine")

        def words(samples, offset):
            return [{"start": round(offset + 1 + i * 0.4, 3), "end": round(offset + 1.3 + i * 0.4, 3), "word": w}
                    for i, w in enumerate("completely different words".split())]
        return words

    monkeypatch.setattr(refine, "faster_whisper_words", fake_words)
    gt = json.loads(MANIFEST.read_text())["fixtures"]["podcast_landscape"]
    previews = {}

    def on_preview(clip):
        log.append("preview")
        previews[clip["id"]] = clip

    mp4s = []

    def on_clip(clip):
        log.append("mp4")
        mp4s.append(clip["id"])

    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", on_preview=on_preview,
                          on_clip=on_clip)
    assert log.index("refine") < log.index("preview") < log.index("mp4")
    best = max(result["clips"], key=lambda c: c["score"])["id"]
    assert next(iter(previews)) == best  # the best clip is planned alone, before the others
    assert mp4s[0] == best  # and its MP4 is the first one
    assert log.count("preview") == log.count("mp4") == len(result["clips"]) == 2
    for clip in result["clips"]:
        assert clip["text"] == "completely different words"
        assert "different" in (tmp_path / clip["captions_file"]).read_text()
        assert "different" not in [w for w, _, _ in previews[clip["id"]]["preview"]["words"]]
        assert "file" not in previews[clip["id"]] and clip["file"]
    assert result["refine"] == {"model": "fake", "clips": 2}
    assert result["timings"]["refine_in_render"] is True


def test_an_error_while_refining_fails_the_run(tmp_path, monkeypatch):
    if not MANIFEST.exists():
        pytest.skip("run scripts/make_test_videos.py")
    from clipmaker import refine
    from clipmaker.pipeline import run_pipeline

    monkeypatch.setattr(refine, "refine_model", lambda override=None: "fake")

    def broken(name, language):
        raise OSError("model download failed")

    monkeypatch.setattr(refine, "faster_whisper_words", broken)
    with pytest.raises(OSError, match="model download failed"):
        run_pipeline(FIXTURES / "podcast_landscape.mp4", tmp_path, language="en")


def test_merge_cuts_drops_near_duplicates():
    from clipmaker.scenes import merge_cuts

    assert merge_cuts([9.0, 4.033, 4.0, 6.5]) == [4.0, 6.5, 9.0]


def test_speed_report_does_not_count_overlapping_refine_twice():
    from clipmaker.metrics import speed_report

    timings = {"transcribe_seconds": 10.0, "refine_seconds": 15.0, "refine_in_render": True, "render_seconds": 30.0}
    rep = speed_report({"timings": timings, "clips": []}, 41.0, 600.0)
    assert rep["stages_s"] == {"transcribe": 10.0, "render": 30.0, "other": 1.0}
    assert rep["extrapolated_60min_s"] == 96.0  # (41 - 30) * 6 + 30
