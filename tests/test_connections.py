"""Connected social accounts, part 1: encrypted token storage and disconnect (M8, D-056)."""
import pytest
from fastapi.testclient import TestClient

from clipmaker import accounts as acc
from clipmaker import connections as conn
from clipmaker.cli import main
from clipmaker.store import Connection, session_factory

from test_accounts import _app, _login
from test_jobs import _settings

TOKENS = {"access_token": "ya29.secret-access", "refresh_token": "1//secret-refresh", "expires_in": 3599}


def test_tokens_are_encrypted_at_rest_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_TOKEN_KEY", raising=False)
    _, engine = _app(tmp_path, monkeypatch)
    f = conn.fernet(_settings(tmp_path).data_dir)
    owner = acc.owner_id("noam")
    conn.save(engine, f, owner, "youtube", "Noam's channel", TOKENS)
    with session_factory(engine)() as s:
        raw = s.query(Connection).one().tokens
    assert "secret" not in raw and "ya29" not in raw
    assert conn.tokens(engine, f, owner, "youtube") == TOKENS
    assert conn.tokens(engine, f, acc.owner_id("dana"), "youtube") is None
    # Saving again replaces the row instead of adding a second one.
    conn.save(engine, f, owner, "youtube", "Renamed", {**TOKENS, "access_token": "new"})
    with session_factory(engine)() as s:
        assert s.query(Connection).count() == 1
    assert conn.tokens(engine, f, owner, "youtube")["access_token"] == "new"


def test_key_change_reads_as_reconnect_needed_and_rotation(tmp_path, monkeypatch):
    old, new = conn.new_key(), conn.new_key()
    monkeypatch.setenv("CLIPMAKER_TOKEN_KEY", old)
    _, engine = _app(tmp_path, monkeypatch)
    data = _settings(tmp_path).data_dir
    owner = acc.owner_id("noam")
    conn.save(engine, conn.fernet(data), owner, "tiktok", "@noam", TOKENS)
    # A key that can't read the row: no crash, the row shows as broken.
    monkeypatch.setenv("CLIPMAKER_TOKEN_KEY", new)
    st = {s.platform: s for s in conn.statuses(engine, conn.fernet(data), owner)}
    assert st["tiktok"].connected and st["tiktok"].broken and not st["youtube"].connected
    # Rotation: new key first, old key still listed -> re-encrypted, then the old key can go.
    monkeypatch.setenv("CLIPMAKER_TOKEN_KEY", f"{new},{old}")
    monkeypatch.setenv("DATABASE_URL", engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("CLIPMAKER_DATA_DIR", str(data))
    assert main(["connections", "rotate"]) == 0
    monkeypatch.setenv("CLIPMAKER_TOKEN_KEY", new)
    assert conn.tokens(engine, conn.fernet(data), owner, "tiktok") == TOKENS
    monkeypatch.setenv("CLIPMAKER_TOKEN_KEY", "not-a-key")
    assert main(["connections", "rotate"]) == 1


def test_account_page_lists_and_disconnects_only_my_connections(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_TOKEN_KEY", raising=False)
    app, engine = _app(tmp_path, monkeypatch)
    f = app.state.token_cipher
    conn.save(engine, f, acc.owner_id("noam"), "youtube", "Noam Clips", TOKENS)
    conn.save(engine, f, acc.owner_id("dana"), "youtube", "Dana TV", TOKENS)
    noam, dana = TestClient(app), TestClient(app)
    _login(noam, "noam")
    _login(dana, "dana")
    page = noam.get("/account").text
    assert "Connected accounts" in page and "Noam Clips" in page and "Dana TV" not in page
    assert "/account/connections/youtube/disconnect" in page and "secret" not in page
    r = noam.post("/account/connections/youtube/disconnect")
    assert r.status_code == 200 and "Disconnected YouTube" in r.text and "Noam Clips" not in r.text
    assert conn.tokens(engine, f, acc.owner_id("noam"), "youtube") is None
    assert conn.tokens(engine, f, acc.owner_id("dana"), "youtube") == TOKENS  # Dana untouched
    assert "was not connected" in noam.post("/account/connections/youtube/disconnect").text
    assert noam.post("/account/connections/myspace/disconnect").status_code == 404
    # Removing a user forgets their tokens too.
    acc.remove_user(engine, "dana")
    assert conn.tokens(engine, f, acc.owner_id("dana"), "youtube") is None


def test_disconnect_needs_sign_in(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    r = TestClient(app).post("/account/connections/youtube/disconnect", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/login")


# --- YouTube OAuth connect flow (D-057), against a fake Google ---------------------------------
import urllib.parse  # noqa: E402

from clipmaker import oauth  # noqa: E402


def _fake_google(monkeypatch, scope="https://www.googleapis.com/auth/youtube.upload "
                                   "https://www.googleapis.com/auth/youtube.readonly", channels=True):
    calls = []

    def post_form(url, form):
        calls.append((url, dict(form)))
        if url == oauth.GOOGLE_REVOKE:
            return {}
        return {"access_token": "ya29.live", "refresh_token": "1//refresh", "expires_in": 3599,
                "scope": scope, "token_type": "Bearer"}

    def get_json(url, token):
        calls.append((url, token))
        return {"items": [{"id": "UC123", "snippet": {"title": "Noam Talks"}}]} if channels else {"items": []}

    monkeypatch.setattr(oauth, "_post_form", post_form)
    monkeypatch.setattr(oauth, "_get_json", get_json)
    return calls


def _yt_env(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_TOKEN_KEY", raising=False)
    monkeypatch.delenv("CLIPMAKER_PUBLIC_URL", raising=False)
    monkeypatch.setenv("CLIPMAKER_DOMAIN", "clips.example.org")
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid.apps.googleusercontent.com")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "csecret")


def test_youtube_connect_flow_stores_encrypted_tokens_and_disconnect_revokes(tmp_path, monkeypatch):
    _yt_env(monkeypatch)
    calls = _fake_google(monkeypatch)
    app, engine = _app(tmp_path, monkeypatch)
    noam = TestClient(app)
    _login(noam, "noam")
    page = noam.get("/account").text
    assert 'href="/account/connections/youtube/connect"' in page and "still being set up" not in page
    r = noam.get("/account/connections/youtube/connect", follow_redirects=False)
    assert r.status_code == 303
    loc = urllib.parse.urlsplit(r.headers["location"])
    q = dict(urllib.parse.parse_qsl(loc.query))
    assert f"{loc.scheme}://{loc.netloc}{loc.path}" == oauth.GOOGLE_AUTH
    assert q["redirect_uri"] == "https://clips.example.org/account/connections/youtube/callback"
    assert q["access_type"] == "offline" and q["code_challenge_method"] == "S256" and "youtube.upload" in q["scope"]
    # A forged callback (wrong state) is refused and stores nothing.
    bad = noam.get(f"/account/connections/youtube/callback?code=abc&state=forged")
    assert bad.status_code == 400 and "expired" in bad.text
    assert conn.tokens(engine, app.state.token_cipher, acc.owner_id("noam"), "youtube") is None
    # A fresh attempt with the right state connects.
    r = noam.get("/account/connections/youtube/connect", follow_redirects=False)
    state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))["state"]
    ok = noam.get(f"/account/connections/youtube/callback?code=good-code&state={state}")
    assert ok.status_code == 200 and "Connected YouTube: Noam Talks" in ok.text
    exchange = [form for url, form in calls if url == oauth.GOOGLE_TOKEN][-1]
    assert exchange["code"] == "good-code" and exchange["code_verifier"] and exchange["client_secret"] == "csecret"
    stored = conn.tokens(engine, app.state.token_cipher, acc.owner_id("noam"), "youtube")
    assert stored["refresh_token"] == "1//refresh" and stored["channel_id"] == "UC123"
    # The state cookie is single use.
    assert noam.get(f"/account/connections/youtube/callback?code=again&state={state}").status_code == 400
    # Disconnect revokes at Google, then forgets the tokens.
    noam.post("/account/connections/youtube/disconnect")
    assert (oauth.GOOGLE_REVOKE, {"token": "1//refresh"}) in calls
    assert conn.tokens(engine, app.state.token_cipher, acc.owner_id("noam"), "youtube") is None


def test_youtube_connect_errors_and_off_without_credentials(tmp_path, monkeypatch):
    _yt_env(monkeypatch)
    _fake_google(monkeypatch, scope="https://www.googleapis.com/auth/youtube.readonly")
    app, engine = _app(tmp_path, monkeypatch)
    noam = TestClient(app)
    _login(noam, "noam")

    def attempt():
        r = noam.get("/account/connections/youtube/connect", follow_redirects=False)
        state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))["state"]
        return noam.get(f"/account/connections/youtube/callback?code=c&state={state}")

    r = attempt()  # the user unticked the upload permission
    assert r.status_code == 502 and "permission to upload" in r.text
    _fake_google(monkeypatch, channels=False)
    assert "no YouTube channel" in attempt().text
    assert "you cancelled" in noam.get("/account/connections/youtube/callback?error=access_denied").text
    assert conn.tokens(engine, app.state.token_cipher, acc.owner_id("noam"), "youtube") is None
    assert noam.get("/account/connections/tiktok/connect").status_code == 404  # not built yet
    monkeypatch.delenv("YOUTUBE_CLIENT_SECRET")
    assert noam.get("/account/connections/youtube/connect").status_code == 404
    assert "still being set up" in noam.get("/account").text


def _fake_tiktok(monkeypatch, scope="user.info.basic,video.publish", token_error=None, user_error=None):
    calls = []

    def post_form(url, form):
        calls.append((url, dict(form)))
        if url == oauth.TIKTOK_REVOKE:
            return {}
        if token_error:  # TikTok answers some errors with HTTP 200 and an `error` field
            return {"error": token_error, "error_description": "nope"}
        n = sum(1 for u, _ in calls if u == oauth.TIKTOK_TOKEN)
        return {"access_token": f"act.{n}", "refresh_token": f"rft.{n}", "expires_in": 86400,
                "refresh_expires_in": 31536000, "open_id": "open-1", "scope": scope, "token_type": "Bearer"}

    def get_json(url, token):
        calls.append((url, token))
        if user_error:
            return {"data": {}, "error": {"code": user_error, "message": "x"}}
        return {"data": {"user": {"open_id": "open-1", "display_name": "noam.clips"}},
                "error": {"code": "ok", "message": ""}}

    monkeypatch.setattr(oauth, "_post_form", post_form)
    monkeypatch.setattr(oauth, "_get_json", get_json)
    return calls


def _tt_env(monkeypatch):
    _yt_env(monkeypatch)
    monkeypatch.delenv("YOUTUBE_CLIENT_ID")
    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "awkey123")
    monkeypatch.setenv("TIKTOK_CLIENT_SECRET", "ttsecret")


def _tt_attempt(client, code="good-code"):
    r = client.get("/account/connections/tiktok/connect", follow_redirects=False)
    assert r.status_code == 303
    state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))["state"]
    return client.get(f"/account/connections/tiktok/callback?code={code}&state={state}")


def test_tiktok_connect_flow_stores_encrypted_tokens_and_disconnect_revokes(tmp_path, monkeypatch):
    _tt_env(monkeypatch)
    calls = _fake_tiktok(monkeypatch)
    app, engine = _app(tmp_path, monkeypatch)
    noam = TestClient(app)
    _login(noam, "noam")
    page = noam.get("/account").text
    assert 'href="/account/connections/tiktok/connect"' in page
    assert 'href="/account/connections/youtube/connect"' not in page  # YouTube app not configured
    r = noam.get("/account/connections/tiktok/connect", follow_redirects=False)
    loc = urllib.parse.urlsplit(r.headers["location"])
    q = dict(urllib.parse.parse_qsl(loc.query))
    assert f"{loc.scheme}://{loc.netloc}{loc.path}" == oauth.TIKTOK_AUTH
    assert q["client_key"] == "awkey123" and q["response_type"] == "code" and q["state"]
    assert q["redirect_uri"] == "https://clips.example.org/account/connections/tiktok/callback"
    assert set(q["scope"].split(",")) == {"user.info.basic", "video.publish"}
    assert "client_secret" not in q and "ttsecret" not in r.headers["location"]
    assert noam.get("/account/connections/tiktok/callback?code=x&state=forged").status_code == 400
    ok = _tt_attempt(noam)
    assert ok.status_code == 200 and "Connected TikTok: noam.clips" in ok.text
    exchange = [form for url, form in calls if url == oauth.TIKTOK_TOKEN][-1]
    assert exchange == {"client_key": "awkey123", "client_secret": "ttsecret", "code": "good-code",
                        "grant_type": "authorization_code",
                        "redirect_uri": "https://clips.example.org/account/connections/tiktok/callback"}
    assert (oauth.TIKTOK_USER, "act.1") in calls
    owner = acc.owner_id("noam")
    stored = conn.tokens(engine, app.state.token_cipher, owner, "tiktok")
    assert stored["refresh_token"] == "rft.1" and stored["open_id"] == "open-1"
    assert stored["expires_at"] > 0 and stored["refresh_expires_at"] > stored["expires_at"]
    with session_factory(engine)() as s:  # never stored in plain text
        assert all("act.1" not in row.tokens and "rft.1" not in row.tokens for row in s.query(Connection).all())
    noam.post("/account/connections/tiktok/disconnect")
    assert (oauth.TIKTOK_REVOKE, {"client_key": "awkey123", "client_secret": "ttsecret", "token": "act.1"}) in calls
    assert conn.tokens(engine, app.state.token_cipher, owner, "tiktok") is None


def test_tiktok_connect_errors(tmp_path, monkeypatch):
    _tt_env(monkeypatch)
    app, engine = _app(tmp_path, monkeypatch)
    noam = TestClient(app)
    _login(noam, "noam")
    _fake_tiktok(monkeypatch, scope="user.info.basic")  # the user unticked posting
    r = _tt_attempt(noam)
    assert r.status_code == 502 and "permission to post" in r.text
    _fake_tiktok(monkeypatch, token_error="invalid_grant")  # HTTP 200 with an error field
    assert "refused the request (invalid_grant)" in _tt_attempt(noam).text
    _fake_tiktok(monkeypatch, user_error="access_token_invalid")
    assert "TikTok profile" in _tt_attempt(noam).text
    assert "you cancelled" in noam.get("/account/connections/tiktok/callback?error=access_denied").text
    assert conn.tokens(engine, app.state.token_cipher, acc.owner_id("noam"), "tiktok") is None
    monkeypatch.delenv("TIKTOK_CLIENT_SECRET")
    assert noam.get("/account/connections/tiktok/connect").status_code == 404


def test_tiktok_refresh_rotates_tokens_and_asks_to_reconnect(monkeypatch):
    _tt_env(monkeypatch)
    calls = _fake_tiktok(monkeypatch)
    now = 1_000_000.0
    live = {"access_token": "a", "refresh_token": "r", "expires_at": now + 3600, "refresh_expires_at": now + 9e6}
    assert oauth.refresh("tiktok", live, now=now) == (live, False)
    fresh, changed = oauth.refresh("tiktok", dict(live, expires_at=now + 60), now=now)
    assert changed and fresh["access_token"] == "act.1" and fresh["refresh_token"] == "rft.1"
    assert fresh["expires_at"] == int(now) + 86400
    assert calls[-1][1]["grant_type"] == "refresh_token" and calls[-1][1]["refresh_token"] == "r"
    with pytest.raises(oauth.OAuthError, match="connect it again"):  # refresh token past its year
        oauth.refresh("tiktok", dict(live, expires_at=0, refresh_expires_at=now - 1), now=now)
    _fake_tiktok(monkeypatch, token_error="invalid_grant")  # user revoked the app in TikTok
    with pytest.raises(oauth.OAuthError, match="connect it again"):
        oauth.refresh("tiktok", dict(live, expires_at=0), now=now)
