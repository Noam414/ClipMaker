"""Connected social accounts, part 1: encrypted token storage and disconnect (M8, D-056)."""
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
