"""Found on the live server (2026-12-20): one clip that fails to render no longer fails the
whole job. The good clips are kept, the job is "done, N failed", and the failed clip shows
its own error. Only when every clip fails does the job fail."""
import json
from pathlib import Path

import pytest

from clipmaker.pipeline import clip_error_text

FIXTURES = Path(__file__).parent / "fixtures" / "videos"
MANIFEST = FIXTURES / "manifest.json"
needs_fixtures = pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/make_test_videos.py")


def test_clip_error_text_is_one_short_line():
    exc = RuntimeError("\n  ffmpeg failed (-22)\n[Parsed_crop_0] bad expr\n")
    assert clip_error_text(exc) == "RuntimeError: ffmpeg failed (-22)"
    assert clip_error_text(ValueError()) == "ValueError"
    assert len(clip_error_text(OSError("x" * 1000))) == 300


def _run(tmp_path, monkeypatch, fail_on, what="render_clip_entry"):
    from clipmaker import pipeline

    real = getattr(pipeline, what)

    def flaky(clip, *args, **kwargs):
        if clip["id"] in fail_on(clip):
            raise RuntimeError(f"ffmpeg exited with -22 on {clip['id']}\nmore detail")
        return real(clip, *args, **kwargs)

    monkeypatch.setattr(pipeline, what, flaky)
    gt = json.loads(MANIFEST.read_text())["fixtures"]["podcast_landscape"]
    seen = {"clip": [], "preview": []}
    result = pipeline.run_pipeline(FIXTURES / gt["file"], tmp_path, language="en",
                                   on_clip=lambda c: seen["clip"].append(dict(c)),
                                   on_preview=lambda c: seen["preview"].append(c["id"]))
    return result, seen


@needs_fixtures
def test_one_failed_render_keeps_the_other_clips(tmp_path, monkeypatch):
    worst = []

    def fail_on(clip):  # the lower-scored of the two clips
        return worst

    from clipmaker import pipeline

    real_run = pipeline.render_clips

    def spy(result, *args, **kwargs):
        worst.append(min(result["clips"], key=lambda c: c["score"])["id"])
        return real_run(result, *args, **kwargs)

    monkeypatch.setattr(pipeline, "render_clips", spy)
    result, seen = _run(tmp_path, monkeypatch, fail_on)
    assert len(result["clips"]) == 2 and result["failed_clips"] == 1
    bad = next(c for c in result["clips"] if c["id"] == worst[0])
    good = next(c for c in result["clips"] if c["id"] != worst[0])
    assert "file" not in bad and bad["error"] == f"RuntimeError: ffmpeg exited with -22 on {worst[0]}"
    assert (tmp_path / good["file"]).is_file()
    assert sorted(c["id"] for c in seen["clip"]) == sorted(c["id"] for c in result["clips"])
    assert "first_clip_seconds" in result["timings"]
    saved = json.loads((tmp_path / "clips.json").read_text())
    assert saved["failed_clips"] == 1


@needs_fixtures
def test_a_failed_first_plan_still_plans_the_rest(tmp_path, monkeypatch):
    """The best clip is planned alone first; if that fails, the others must still start."""
    best = []

    def fail_on(clip):
        if not best:
            best.append(clip["id"])  # the first clip planned is the best one
        return best

    result, seen = _run(tmp_path, monkeypatch, fail_on, what="plan_clip")
    assert result["failed_clips"] == 1
    assert [c["id"] for c in result["clips"] if c.get("file")] == [c["id"] for c in result["clips"]
                                                                   if c["id"] != best[0]]
    assert best[0] not in seen["preview"]


@needs_fixtures
def test_every_clip_failing_fails_the_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="ffmpeg exited with -22"):
        _run(tmp_path, monkeypatch, lambda clip: [clip["id"]])


def test_job_is_done_with_failed_clips_and_the_page_says_so(tmp_path):
    from fastapi.testclient import TestClient

    from test_preview import _app, _preview_clip

    def runner(src, out, progress=None, on_clip=None, on_preview=None, **opts):
        on_preview(_preview_clip("clip_01"))
        on_preview(_preview_clip("clip_02", score=0.5))
        good = _preview_clip("clip_01", file="clip_01.mp4")
        bad = {k: v for k, v in _preview_clip("clip_02", score=0.5).items() if k != "preview"}
        bad["error"] = "RuntimeError: ffmpeg exited with -22"
        on_clip(good)
        on_clip(bad)
        return {"clips": [good, bad], "failed_clips": 1}

    app = _app(tmp_path, runner)
    client = TestClient(app)
    client.post("/api/projects", files={"file": ("talk.mp4", b"x", "video/mp4")})
    assert app.state.worker.run_once() == "done"
    project = client.get("/api/projects/1").json()
    assert sorted((c["key"], c["file"]) for c in project["clips"]) == [("clip_01", "clips/clip_01.mp4"),
                                                                     ("clip_02", None)]
    page = client.get("/projects/1").text
    assert "🎉 1 clip from" in page
    assert "1 clip couldn't be made" in page and "RuntimeError: ffmpeg exited with -22" in page
    assert 'class="preview"' not in page  # the failed clip's preview is gone, its MP4 never comes
