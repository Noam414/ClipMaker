"""YouTube resumable upload and token refresh against a local fake (M8 part 2, D-058)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from clipmaker import oauth, youtube


class FakeYouTube:
    """Speaks enough of the resumable upload protocol: 308 + Range, a flaky 503, a lost chunk."""

    def __init__(self, fail_puts=(), lose_puts=(), start_status=200, start_body=b""):
        self.received = bytearray()
        self.meta = None
        self.headers = []
        self.puts = 0
        self.fail_puts, self.lose_puts = set(fail_puts), set(lose_puts)
        self.start_status, self.start_body = start_status, start_body
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, headers=(), body=b""):
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.headers.append(dict(self.headers))
                if fake.start_status != 200:
                    return self._send(fake.start_status, body=fake.start_body)
                fake.meta = json.loads(body)
                fake.total = int(self.headers["X-Upload-Content-Length"])
                self._send(200, [("Location", f"http://127.0.0.1:{fake.port}/session/1")])

            def do_PUT(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.headers.append(dict(self.headers))
                rng = self.headers["Content-Range"]
                if rng.startswith("bytes */"):
                    return self._progress()
                fake.puts += 1
                if fake.puts in fake.fail_puts:
                    return self._send(503)
                start = int(rng.split(" ")[1].split("-")[0])
                assert start == len(fake.received), "client resent from the wrong offset"
                if fake.puts not in fake.lose_puts:
                    fake.received += body
                self._progress()

            def _progress(self):
                if len(fake.received) == fake.total:
                    return self._send(201, body=json.dumps({"id": "abc123XYZ_-"}).encode())
                hdr = [("Range", f"bytes=0-{len(fake.received) - 1}")] if fake.received else []
                self._send(308, hdr)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "clip.mp4"
    p.write_bytes(bytes(range(256)) * 4000)  # ~1 MB
    return p


def _use(monkeypatch, fake, chunk=256 * 1024):
    monkeypatch.setattr(youtube, "UPLOAD_URL", f"http://127.0.0.1:{fake.port}/upload?uploadType=resumable")
    monkeypatch.setattr(youtube, "CHUNK", chunk)


def test_resumable_upload_in_chunks_with_metadata(monkeypatch, clip):
    fake = FakeYouTube()
    _use(monkeypatch, fake)
    seen = []
    try:
        out = youtube.upload("tok", clip, "Big <news> today", "About it", "unlisted", progress=seen.append)
    finally:
        fake.close()
    assert out.video_id == "abc123XYZ_-" and out.url == "https://youtube.com/shorts/abc123XYZ_-"
    assert bytes(fake.received) == clip.read_bytes() and fake.puts == 4
    assert fake.meta["snippet"]["title"] == "Big ‹news› today"
    assert fake.meta["snippet"]["description"].endswith("#Shorts")
    assert fake.meta["status"] == {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": False}
    assert all(h["Authorization"] == "Bearer tok" for h in fake.headers)
    assert seen[-1] == 1.0 and seen == sorted(seen)


def test_upload_recovers_from_503_and_a_lost_chunk(monkeypatch, clip):
    fake = FakeYouTube(fail_puts={2}, lose_puts={3})
    _use(monkeypatch, fake)
    sleeps = []
    try:
        out = youtube.upload("tok", clip, "t", sleep=sleeps.append)
    finally:
        fake.close()
    assert out.video_id and bytes(fake.received) == clip.read_bytes()
    assert sleeps == [2]  # one backoff after the 503, then a status query and resume
    assert any(h["Content-Range"] == f"bytes */{clip.stat().st_size}" for h in fake.headers if "Content-Range" in h)


def test_upload_gives_up_after_retries(monkeypatch, clip):
    fake = FakeYouTube(fail_puts=set(range(1, 50)))
    _use(monkeypatch, fake)
    monkeypatch.setattr(youtube, "_request", _always(503))
    try:
        with pytest.raises(youtube.UploadError, match="kept failing"):
            youtube.upload("tok", clip, "t", sleep=lambda s: None)
    finally:
        fake.close()


def _always(code):
    calls = {"n": 0}

    def req(method, url, headers, body=b""):
        calls["n"] += 1
        if method == "POST":
            return 200, {"location": "http://127.0.0.1:9/session"}, b""
        return code, {}, b""
    return req


@pytest.mark.parametrize("status,body,exc,msg", [
    (401, b"{}", youtube.TokenExpired, "sign in"),
    (403, json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode(), youtube.QuotaExceeded, "quota"),
    (400, json.dumps({"error": {"errors": [{"reason": "uploadLimitExceeded"}]}}).encode(), youtube.QuotaExceeded,
     "daily upload limit"),
    (403, b"not json", youtube.UploadError, "refused"),
])
def test_upload_start_errors(monkeypatch, clip, status, body, exc, msg):
    fake = FakeYouTube(start_status=status, start_body=body)
    _use(monkeypatch, fake)
    try:
        with pytest.raises(exc, match=msg):
            youtube.upload("tok", clip, "t")
    finally:
        fake.close()


def test_metadata_limits_and_privacy():
    m = youtube.metadata("x" * 300, "é" * 4000, "public")
    assert len(m["snippet"]["title"]) == 100
    assert len(m["snippet"]["description"].encode()) <= 5000
    assert youtube.metadata("", "#shorts already")["snippet"]["description"] == "#shorts already"
    assert youtube.metadata("", "")["snippet"]["title"] == "ClipMaker clip"
    with pytest.raises(youtube.UploadError):
        youtube.metadata("t", "", "everyone")


def test_refresh_only_when_needed_and_reconnect_message(monkeypatch):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    calls = []

    def post_form(url, form):
        calls.append(form)
        return {"access_token": "new", "expires_in": 3599}
    monkeypatch.setattr(oauth, "_post_form", post_form)
    fresh = {"access_token": "a", "refresh_token": "r", "expires_at": 10_000}
    assert oauth.refresh("youtube", fresh, now=5_000) == (fresh, False) and not calls
    out, changed = oauth.refresh("youtube", fresh, now=9_950)  # inside the 2-minute margin
    assert changed and out["access_token"] == "new" and out["refresh_token"] == "r"
    assert out["expires_at"] == 9_950 + 3599
    assert calls[0] == {"client_id": "cid", "client_secret": "sec", "refresh_token": "r",
                        "grant_type": "refresh_token"}
    legacy = {"access_token": "a", "refresh_token": "r", "expires_in": 3599}  # saved before expires_at
    assert oauth.refresh("youtube", legacy, now=1)[1] is True

    def refused(url, form):
        raise oauth.OAuthError("the platform refused the request (HTTP 400)")
    monkeypatch.setattr(oauth, "_post_form", refused)
    with pytest.raises(oauth.OAuthError, match="connect it again"):
        oauth.refresh("youtube", legacy, now=1)
    with pytest.raises(oauth.OAuthError, match="expired"):
        oauth.refresh("youtube", {"access_token": "a", "expires_at": 0}, now=1)


# --- web: "Post to YouTube" on the project page -------------------------------------------
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from clipmaker import accounts as acc  # noqa: E402
from clipmaker import connections as conn  # noqa: E402
from clipmaker import posting  # noqa: E402
from clipmaker.store import Clip, Post, session_factory  # noqa: E402

from test_accounts import _app, _login  # noqa: E402


def _done_project(app, client):
    up = client.post("/api/projects", files={"file": ("talk.mp4", b"\x00" * 64, "video/mp4")})
    assert up.status_code == 201, up.text
    assert app.state.worker.run_once() == "done"
    with session_factory(app.state.engine)() as s:
        clip = s.scalar(select(Clip).where(Clip.project_id == up.json()["project_id"]))
        return up.json()["project_id"], clip.id


def _web(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    app, engine = _app(tmp_path, monkeypatch)
    app.state.post_runner = posting.run  # synchronous in tests
    noam = TestClient(app)
    _login(noam, "noam")
    return app, engine, noam


def test_post_clip_to_youtube_refreshes_token_and_records_link(tmp_path, monkeypatch):
    app, engine, noam = _web(tmp_path, monkeypatch)
    pid, cid = _done_project(app, noam)
    page = noam.get(f"/projects/{pid}").text
    assert "Post to YouTube" not in page  # not connected yet
    assert noam.post(f"/api/clips/{cid}/post/youtube", json={}).status_code == 409
    owner = acc.owner_id("noam")
    conn.save(engine, app.state.token_cipher, owner, "youtube", "Noam Talks",
              {"access_token": "old", "refresh_token": "r", "expires_at": 0})
    assert "Post to YouTube" in noam.get(f"/projects/{pid}").text and "Noam Talks" in noam.get(f"/projects/{pid}").text
    monkeypatch.setattr(oauth, "_post_form", lambda url, form: {"access_token": "fresh", "expires_in": 3600})
    uploads = []

    def fake_upload(token, video, title, description, privacy, progress=None):
        uploads.append((token, video.name, title, description, privacy))
        progress(0.5)
        return youtube.Uploaded("vid1", "https://youtube.com/shorts/vid1")
    monkeypatch.setattr(youtube, "upload", fake_upload)
    r = noam.post(f"/api/clips/{cid}/post/youtube", json={"title": "", "description": "d", "privacy": "unlisted"})
    assert r.status_code == 202, r.text
    st = noam.get(f"/api/posts/{r.json()['post_id']}").json()
    assert st["status"] == "done" and st["url"] == "https://youtube.com/shorts/vid1"
    assert uploads == [("fresh", "clip_01.mp4", "Hook", "d", "unlisted")]  # clip title used when empty
    assert conn.tokens(engine, app.state.token_cipher, owner, "youtube")["access_token"] == "fresh"  # saved back
    assert "https://youtube.com/shorts/vid1" in noam.get(f"/projects/{pid}").text
    # Other users can't see the post or post someone else's clip.
    dana = TestClient(app)
    _login(dana, "dana")
    assert dana.get(f"/api/posts/{r.json()['post_id']}").status_code == 404
    assert dana.post(f"/api/clips/{cid}/post/youtube", json={}).status_code == 404
    assert noam.post(f"/api/clips/{cid}/post/youtube", json={"privacy": "everyone"}).status_code == 400


def test_post_failures_quota_and_restart(tmp_path, monkeypatch):
    app, engine, noam = _web(tmp_path, monkeypatch)
    pid, cid = _done_project(app, noam)
    owner = acc.owner_id("noam")
    conn.save(engine, app.state.token_cipher, owner, "youtube", "Ch", {"access_token": "a", "expires_at": 4e9})
    calls = []

    def expired_then_401(token, *a, **k):
        calls.append(token)
        raise youtube.TokenExpired("YouTube asked to sign in again")
    monkeypatch.setattr(youtube, "upload", expired_then_401)
    r = noam.post(f"/api/clips/{cid}/post/youtube", json={})
    st = noam.get(f"/api/posts/{r.json()['post_id']}").json()
    # 401 -> forced refresh, which fails without a refresh token: a clear "connect again".
    assert st["status"] == "failed" and "connect" in st["error"] and calls == ["a"]
    # The app-wide daily quota (6 uploads) counts done/in-progress posts, not failed ones.
    with session_factory(engine)() as s:
        s.add_all([Post(owner="other", clip_id=999, platform="youtube", status="done") for _ in range(6)])
        s.commit()
    r = noam.post(f"/api/clips/{cid}/post/youtube", json={})
    assert r.status_code == 429 and "tomorrow" in r.json()["detail"]
    with session_factory(engine)() as s:
        s.add(Post(owner=owner, clip_id=cid, platform="youtube", status="uploading"))
        s.commit()
    assert posting.fail_interrupted(engine) == 1
    with session_factory(engine)() as s:
        assert s.scalar(select(Post).where(Post.status == "uploading")) is None


def test_posting_needs_sign_in(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_AUTH", raising=False)
    from clipmaker.web.app import create_app
    from test_jobs import _settings, fake_runner
    client = TestClient(create_app(_settings(tmp_path), runner=fake_runner))
    assert client.post("/api/clips/1/post/youtube", json={}).status_code == 401
