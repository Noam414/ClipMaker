"""The clip length a user can ask for (D-089)."""
import pytest
from fastapi.testclient import TestClient

from clipmaker import ytcaptions as yt
from clipmaker.highlights import rescore
from clipmaker.segment import CLIP_LENGTHS, Sentence, candidate_clips, candidates_for_length


def _sentences(n, dur=6.0, gap=0.5):
    return [Sentence(i * (dur + gap), i * (dur + gap) + dur, f"s{i}.") for i in range(n)]


@pytest.mark.parametrize("name", list(CLIP_LENGTHS))
def test_candidates_stay_in_the_wanted_range(name):
    length = CLIP_LENGTHS[name]
    found, used = candidates_for_length(_sentences(40), name)
    assert used == name and found
    assert all(length.min_s <= c.duration <= length.max_s for c in found)


def test_auto_is_what_it_was():
    s = _sentences(20)
    assert candidates_for_length(s) == (candidate_clips(s), "auto")


def test_falls_back_to_auto_when_nothing_fits():
    found, used = candidates_for_length([Sentence(i * 41.0, i * 41.0 + 40, f"s{i}.") for i in range(5)], "short")
    assert used == "auto" and found and all(c.duration == 40 for c in found)


def test_ideal_length_scores_best():
    s = _sentences(40)
    for name in ("short", "medium", "long"):
        length = CLIP_LENGTHS[name]
        found, _ = candidates_for_length(s, name)
        parts = rescore(found, s, length.ideal_s)
        best = max(found, key=lambda c: parts[id(c)]["length"])
        assert abs(best.duration - length.ideal_s) <= 6.5


def test_snap_clip_keeps_the_wanted_length():
    def seg(i):
        a = i * 10.0
        return {"start": a, "end": a + 9, "text": "One more here.", "words": [
            {"start": a + 3 * k, "end": a + 3 * k + 3, "word": w} for k, w in enumerate(["One", "more", "here."])]}
    segs = [seg(i) for i in range(12)]
    args = (segs, (0.0, 120.0), (0.0, 120.0), 120.0)
    assert yt.snap_clip(10.0, 89.0, *args, (60.0, 90.0)) == (10.0, 89.0)
    a, b = yt.snap_clip(10.0, 89.0, *args)  # the default range stops at 60 s
    assert b - a <= 60


def test_pipeline_refuses_an_unknown_length(tmp_path):
    from clipmaker.pipeline import run_pipeline

    with pytest.raises(ValueError, match="clip_length"):
        run_pipeline("x.mp4", tmp_path, clip_length="huge")


def test_web_option_reaches_the_job(tmp_path):
    from clipmaker.config import Settings
    from clipmaker.web.app import create_app

    seen = {}

    def runner(i, o, progress=None, **opts):
        seen.clear()
        seen.update(opts)
        o.mkdir(parents=True, exist_ok=True)
        return {"clips": [], "clip_length": {"wanted": opts.get("clip_length", "auto"), "used": "auto"}}

    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                        data_dir=tmp_path / "data", cache_dir=tmp_path / "cache", host="127.0.0.1", port=0,
                        worker=False)
    app = create_app(settings, runner=runner)
    client = TestClient(app)

    def send(**data):
        return client.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}, data=data)

    assert 'id="clip_length"' in client.get("/").text
    pid = send(clip_length="short").json()["project_id"]
    app.state.worker.run_once()
    assert seen.get("clip_length") == "short"
    assert 'id="length-fallback"' in client.get(f"/projects/{pid}").text
    pid = send(clip_length="auto").json()["project_id"]
    app.state.worker.run_once()
    assert "clip_length" not in seen  # default adds no option
    assert 'id="length-fallback"' not in client.get(f"/projects/{pid}").text
    assert send(clip_length="huge").status_code == 400
    r = client.post("/api/projects/link", json={"url": "https://example.com/v.mp4", "clip_length": "huge"})
    assert r.status_code == 400
