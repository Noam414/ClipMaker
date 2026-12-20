"""TikTok Content Posting API (direct post, FILE_UPLOAD) against a local fake (M8, D-060)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from clipmaker import tiktok

OK = {"code": "ok", "message": "", "log_id": "x"}


class FakeTikTok:
    """creator_info, init, chunked PUTs (206/201, a flaky 503), and status polling."""

    def __init__(self, privacy=("SELF_ONLY",), max_s=600, init_error=None, fail_puts=(),
                 statuses=("PROCESSING_UPLOAD", "PUBLISH_COMPLETE"), fail_reason="", comment_disabled=False):
        self.received = bytearray()
        self.init_body = None
        self.calls, self.ranges, self.auth = [], [], set()
        self.puts = 0
        self.statuses = list(statuses)
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, data=None, error=OK):
                body = json.dumps({"data": data or {}, "error": error}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                fake.calls.append(self.path)
                fake.auth.add(self.headers.get("Authorization"))
                if self.path == tiktok.CREATOR_INFO:
                    return self._json(200, {"creator_nickname": "noam.clips", "privacy_level_options": list(privacy),
                                            "comment_disabled": comment_disabled, "duet_disabled": True,
                                            "stitch_disabled": False, "max_video_post_duration_sec": max_s})
                if self.path == tiktok.INIT:
                    fake.init_body = body
                    if init_error:
                        return self._json(init_error[0], error={"code": init_error[1], "message": "no"})
                    return self._json(200, {"publish_id": "v_pub_file~v2-1.123",
                                            "upload_url": f"http://127.0.0.1:{fake.port}/upload/abc"})
                if self.path == tiktok.STATUS:
                    assert body == {"publish_id": "v_pub_file~v2-1.123"}
                    state = fake.statuses.pop(0) if len(fake.statuses) > 1 else fake.statuses[0]
                    data = {"status": state, "fail_reason": fail_reason if state == "FAILED" else ""}
                    if state == "PUBLISH_COMPLETE" and "PUBLIC_TO_EVERYONE" in privacy:
                        data["publicaly_available_post_id"] = [7340000000000000001]
                    return self._json(200, data)
                self._json(404, error={"code": "not_found"})

            def do_PUT(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.puts += 1
                if fake.puts in set(fail_puts):
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers["Content-Range"]
                fake.ranges.append(rng)
                start = int(rng.split(" ")[1].split("-")[0])
                assert start == len(fake.received), "chunk out of order"
                assert self.headers["Content-Type"] == "video/mp4"
                fake.received += body
                total = int(rng.rsplit("/", 1)[1])
                self.send_response(201 if len(fake.received) == total else 206)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "clip.mp4"
    p.write_bytes(bytes(range(256)) * 4100)  # ~1 MB
    return p


def _use(monkeypatch, fake, chunk=300_000):
    monkeypatch.setattr(tiktok, "API", f"http://127.0.0.1:{fake.port}")
    monkeypatch.setattr(tiktok, "MIN_CHUNK", 100_000)
    monkeypatch.setattr(tiktok, "CHUNK", chunk)


def test_direct_post_in_chunks_then_waits_for_publish(monkeypatch, clip):
    fake = FakeTikTok()
    _use(monkeypatch, fake)
    seen, naps = [], []
    try:
        done = tiktok.upload("act.1", clip, "Why sleep matters 😴 #podcast", "SELF_ONLY", duration_s=42,
                             progress=seen.append, sleep=naps.append)
    finally:
        fake.close()
    size = clip.stat().st_size
    assert bytes(fake.received) == clip.read_bytes()
    assert done.publish_id == "v_pub_file~v2-1.123" and done.status == "PUBLISH_COMPLETE" and done.post_id == ""
    src = fake.init_body["source_info"]
    assert src == {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": 300_000, "total_chunk_count": 3}
    assert fake.ranges[-1] == f"bytes 600000-{size - 1}/{size}"  # the last chunk takes the remainder
    info = fake.init_body["post_info"]
    assert info == {"title": "Why sleep matters 😴 #podcast", "privacy_level": "SELF_ONLY",
                    "disable_comment": False, "disable_duet": True, "disable_stitch": False}
    assert fake.auth == {"Bearer act.1"}
    assert seen == sorted(seen) and seen[-1] == pytest.approx(0.9)
    assert naps == [tiktok.STATUS_WAIT]  # one "still processing" poll


def test_public_post_returns_post_id_and_small_file_is_one_chunk(monkeypatch, clip):
    fake = FakeTikTok(privacy=("PUBLIC_TO_EVERYONE", "SELF_ONLY"), statuses=("PUBLISH_COMPLETE",),
                      comment_disabled=True)
    _use(monkeypatch, fake, chunk=5_000_000)
    try:
        done = tiktok.upload("act.1", clip, "hi", "PUBLIC_TO_EVERYONE", allow_comments=True, sleep=lambda s: None)
    finally:
        fake.close()
    assert done.post_id == "7340000000000000001"
    assert fake.init_body["source_info"]["total_chunk_count"] == 1
    assert fake.init_body["post_info"]["disable_comment"] is True  # the creator turned comments off


def test_flaky_chunk_is_resent_and_gives_up_after_retries(monkeypatch, clip):
    fake = FakeTikTok(fail_puts=(2,))
    _use(monkeypatch, fake)
    try:
        tiktok.upload("a", clip, "t", "SELF_ONLY", sleep=lambda s: None)
    finally:
        fake.close()
    assert bytes(fake.received) == clip.read_bytes()
    fake = FakeTikTok(fail_puts=range(1, 20))
    _use(monkeypatch, fake)
    try:
        with pytest.raises(tiktok.UploadError, match="kept failing"):
            tiktok.upload("a", clip, "t", "SELF_ONLY", sleep=lambda s: None)
    finally:
        fake.close()


@pytest.mark.parametrize("kw,exc,msg", [
    ({"init_error": (401, "access_token_invalid")}, tiktok.TokenExpired, "sign in again"),
    ({"init_error": (403, "unaudited_client_can_only_post_to_private_accounts")}, tiktok.UploadError,
     "private TikTok accounts"),
    ({"init_error": (403, "spam_risk_too_many_posts")}, tiktok.QuotaExceeded, "daily posting limit"),
    ({"init_error": (400, "something_new")}, tiktok.UploadError, r"refused the post \(something_new\)"),
    ({"privacy": ("SELF_ONLY",)}, tiktok.UploadError, "privacy setting"),
    ({"max_s": 30}, tiktok.UploadError, "up to 30 seconds"),
    ({"statuses": ("PROCESSING_UPLOAD", "FAILED"), "fail_reason": "duration_check_failed"}, tiktok.UploadError,
     "too long or too short"),
])
def test_errors_are_readable(monkeypatch, clip, kw, exc, msg):
    fake = FakeTikTok(**kw)
    _use(monkeypatch, fake)
    privacy = "PUBLIC_TO_EVERYONE" if kw.get("privacy") else "SELF_ONLY"
    try:
        with pytest.raises(exc, match=msg):
            tiktok.upload("a", clip, "t", privacy, duration_s=45, sleep=lambda s: None)
    finally:
        fake.close()


def test_still_processing_after_polls_counts_as_sent(monkeypatch, clip):
    fake = FakeTikTok(statuses=("PROCESSING_DOWNLOAD",))
    _use(monkeypatch, fake)
    monkeypatch.setattr(tiktok, "STATUS_POLLS", 3)
    try:
        done = tiktok.upload("a", clip, "t", "SELF_ONLY", sleep=lambda s: None)
    finally:
        fake.close()
    assert done.status == "PROCESSING_DOWNLOAD" and fake.calls.count(tiktok.STATUS) == 3


def test_chunk_plan_follows_tiktok_rules():
    mb = 1024 * 1024
    assert tiktok.chunk_plan(3 * mb) == (3 * mb, 1)  # under 5 MB: one chunk
    assert tiktok.chunk_plan(25 * mb, 10 * mb) == (10 * mb, 2)  # last chunk takes 15 MB
    assert tiktok.chunk_plan(25 * mb, 1 * mb) == (5 * mb, 5)  # clamped to the 5 MB minimum
    assert tiktok.chunk_plan(8 * mb, 10 * mb) == (8 * mb, 1)


# --- The posting flow and the project page (part 2b, D-061) -------------------------------------
from fastapi.testclient import TestClient  # noqa: E402

from clipmaker import accounts as acc  # noqa: E402
from clipmaker import connections as conn  # noqa: E402
from clipmaker import oauth, posting  # noqa: E402
from clipmaker.store import Post, session_factory  # noqa: E402

from test_accounts import _app, _login  # noqa: E402
from test_youtube_upload import _done_project  # noqa: E402


def _tt_web(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "k")
    monkeypatch.setenv("TIKTOK_CLIENT_SECRET", "s")
    app, engine = _app(tmp_path, monkeypatch)
    app.state.post_runner = posting.run  # synchronous in tests
    noam = TestClient(app)
    _login(noam, "noam")
    return app, engine, noam


def test_post_clip_to_tiktok_with_chosen_privacy(tmp_path, monkeypatch):
    app, engine, noam = _tt_web(tmp_path, monkeypatch)
    pid, cid = _done_project(app, noam)
    assert "Post to TikTok" not in noam.get(f"/projects/{pid}").text  # not connected yet
    assert noam.get("/api/connections/tiktok/creator").status_code == 409
    owner = acc.owner_id("noam")
    conn.save(engine, app.state.token_cipher, owner, "tiktok", "noam.clips",
              {"access_token": "old", "refresh_token": "r", "expires_at": 0})
    page = noam.get(f"/projects/{pid}").text
    assert "Post to TikTok" in page and "Post to YouTube" not in page and "Music Usage Confirmation" in page
    monkeypatch.setattr(oauth, "_post_form", lambda url, form: {
        "access_token": "fresh", "refresh_token": "r2", "expires_in": 86400, "scope": "video.publish"})
    monkeypatch.setattr(tiktok, "creator_info", lambda token: tiktok.CreatorInfo(
        "Noam", ["PUBLIC_TO_EVERYONE", "SELF_ONLY"], comment_disabled=True, max_duration_s=600))
    info = noam.get("/api/connections/tiktok/creator").json()
    assert info == {"nickname": "Noam", "comment_disabled": True, "max_duration_s": 600,
                    "privacy": [{"value": "public", "label": "Everyone"}, {"value": "private", "label": "Only me"}]}
    assert conn.tokens(engine, app.state.token_cipher, owner, "tiktok")["refresh_token"] == "r2"  # rotated, saved
    uploads = []

    def fake_upload(token, video, caption, privacy, duration_s=None, allow_comments=True, progress=None):
        uploads.append((token, video.name, caption, privacy, allow_comments, duration_s > 0))
        progress(0.5)
        return tiktok.Posted("v_pub_1", "PUBLISH_COMPLETE")
    monkeypatch.setattr(tiktok, "upload", fake_upload)
    assert noam.post(f"/api/clips/{cid}/post/tiktok", json={"privacy": "unlisted"}).status_code == 400
    r = noam.post(f"/api/clips/{cid}/post/tiktok",
                  json={"title": "Big idea #ai", "description": "more", "privacy": "public", "allow_comments": False})
    assert r.status_code == 202, r.text
    st = noam.get(f"/api/posts/{r.json()['post_id']}").json()
    assert st["status"] == "done" and st["platform"] == "tiktok" and st["privacy"] == "public"
    assert uploads == [("fresh", "clip_01.mp4", "Big idea #ai\n\nmore", "PUBLIC_TO_EVERYONE", False, True)]
    assert "Posted to TikTok (public)" in noam.get(f"/projects/{pid}").text
    dana = TestClient(app)
    _login(dana, "dana")
    assert dana.post(f"/api/clips/{cid}/post/tiktok", json={"privacy": "private"}).status_code == 404


def test_tiktok_daily_count_is_per_user_and_errors_show(tmp_path, monkeypatch):
    app, engine, noam = _tt_web(tmp_path, monkeypatch)
    pid, cid = _done_project(app, noam)
    owner = acc.owner_id("noam")
    conn.save(engine, app.state.token_cipher, owner, "tiktok", "n", {"access_token": "a", "expires_at": 4e9})

    def refuse(*a, **k):
        raise tiktok.UploadError("until TikTok approves ClipMaker, it can only post to private TikTok accounts")
    monkeypatch.setattr(tiktok, "upload", refuse)
    r = noam.post(f"/api/clips/{cid}/post/tiktok", json={"privacy": "private"})
    st = noam.get(f"/api/posts/{r.json()['post_id']}").json()
    assert st["status"] == "failed" and st["error"].startswith("Until TikTok approves")
    with session_factory(engine)() as s:  # 15 posts by someone else don't count against noam
        s.add_all([Post(owner="other", clip_id=999, platform="tiktok", status="done") for _ in range(15)])
        s.commit()
    monkeypatch.setattr(tiktok, "upload", lambda *a, **k: tiktok.Posted("p", "PUBLISH_COMPLETE"))
    assert noam.post(f"/api/clips/{cid}/post/tiktok", json={"privacy": "private"}).status_code == 202
    with session_factory(engine)() as s:
        s.add_all([Post(owner=owner, clip_id=999, platform="tiktok", status="done") for _ in range(14)])
        s.commit()
    r = noam.post(f"/api/clips/{cid}/post/tiktok", json={"privacy": "private"})
    assert r.status_code == 429 and "You can post 15 videos to TikTok a day" in r.json()["detail"]
