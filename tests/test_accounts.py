"""Basic auth and multiple users (CLIPMAKER_AUTH, D-052)."""
import io

import pytest
from fastapi.testclient import TestClient

from clipmaker import accounts as acc
from clipmaker.cli import main
from clipmaker.db import make_engine
from clipmaker.store import init_db
from clipmaker.web.app import create_app

from test_jobs import _settings, fake_runner

PW = "correct horse"


def test_password_hash_roundtrip_and_rules():
    h = acc.hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h
    assert acc.verify_password(PW, h)
    assert not acc.verify_password("wrong password", h)
    assert not acc.verify_password(PW, "garbage")
    assert acc.hash_password(PW) != h  # salted
    with pytest.raises(ValueError):
        acc.check_password_rules("short")
    assert acc.normalize_username(" Noam ") == "noam"
    for bad in ("", "-x", "a b", "x" * 33, "ü"):
        with pytest.raises(ValueError):
            acc.normalize_username(bad)


def test_session_cookie_expiry_and_password_change():
    key = b"k" * 32
    h = acc.hash_password(PW)
    cookie = acc.make_session(key, "noam", h, now=1000)
    assert acc.check_session(key, cookie, h, now=1000 + 3600)
    assert not acc.check_session(key, cookie, h, now=1000 + 31 * 86400)  # expired
    assert not acc.check_session(key, cookie, acc.hash_password("new password"), now=1001)  # signed out
    assert not acc.check_session(b"x" * 32, cookie, h, now=1001)
    forged = cookie.replace("noam", "dana", 1)
    assert not acc.check_session(key, forged, h, now=1001)
    assert acc.session_user("a:b") is None and acc.session_user("noam:12x:abc") is None


def test_throttle_blocks_after_limit_and_expires():
    t = acc.LoginThrottle(limit=3, window=60)
    for i in range(3):
        assert not t.blocked("1.2.3.4", now=i)
        t.fail("1.2.3.4", now=i)
    assert t.blocked("1.2.3.4", now=5)
    assert not t.blocked("5.6.7.8", now=5)
    assert not t.blocked("1.2.3.4", now=100)


def _app(tmp_path, monkeypatch, users=("noam", "dana")):
    monkeypatch.setenv("CLIPMAKER_AUTH", "1")
    monkeypatch.delenv("CLIPMAKER_PRIVATE", raising=False)
    settings = _settings(tmp_path)
    engine = make_engine(settings.database_url)
    init_db(engine)
    for u in users:
        acc.add_user(engine, u, PW)
    return create_app(settings, runner=fake_runner), engine


def _login(client, name, password=PW, next="/"):
    return client.post("/login", data={"username": name, "password": password, "next": next},
                       follow_redirects=False)


def test_auth_off_by_default_keeps_old_behaviour(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_AUTH", raising=False)
    client = TestClient(create_app(_settings(tmp_path), runner=fake_runner))
    assert client.get("/").status_code == 200
    assert client.get("/login", follow_redirects=False).status_code == 303
    assert "Sign out" not in client.get("/").text


def test_login_required_and_users_are_separate(tmp_path, monkeypatch):
    app, engine = _app(tmp_path, monkeypatch)
    anon = TestClient(app)
    assert anon.get("/api/health").status_code == 200
    assert anon.get("/static/confetti.css").status_code == 200
    r = anon.get("/projects/1?x=1", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login?next=%2Fprojects%2F1%3Fx%3D1"
    assert anon.get("/api/brand").status_code == 401
    assert anon.post("/api/projects", files={"file": ("a.mp4", b"x", "video/mp4")}).status_code == 401
    page = anon.get("/login")
    assert page.status_code == 200 and 'name="password"' in page.text

    assert _login(anon, "noam", "wrong password").status_code == 401
    assert _login(anon, "nobody").status_code == 401

    noam, dana = TestClient(app), TestClient(app)
    r = _login(noam, "Noam", next="/projects/1")
    assert r.status_code == 303 and r.headers["location"] == "/projects/1"
    assert _login(dana, "dana", next="//evil.example").headers["location"] == "/"
    assert "Sign out (noam)" in noam.get("/").text

    up = noam.post("/api/projects", files={"file": ("talk.mp4", b"\x00" * 64, "video/mp4")})
    assert up.status_code == 201, up.text
    pid = up.json()["project_id"]
    assert noam.get(f"/api/projects/{pid}").status_code == 200
    assert dana.get(f"/api/projects/{pid}").status_code == 404  # private between users
    assert f"/projects/{pid}" in noam.get("/").text and f"/projects/{pid}" not in dana.get("/").text

    # Changing the password signs the user out everywhere.
    acc.set_password(engine, "noam", "another password")
    assert noam.get("/api/brand").status_code == 401
    # Removing a user does too.
    acc.remove_user(engine, "dana")
    assert dana.get("/", follow_redirects=False).status_code == 303

    out = noam.post("/logout", follow_redirects=False)
    assert out.status_code == 303 and out.headers["location"] == "/login"


def test_login_throttle_in_app(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch, users=("noam",))
    client = TestClient(app)
    for _ in range(10):
        assert _login(client, "noam", "wrong password").status_code == 401
    assert _login(client, "noam").status_code == 429  # even the right password waits


def test_daily_limit_does_not_share_ip_between_users(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPMAKER_DAILY_LIMIT", "1")
    app, _ = _app(tmp_path, monkeypatch)
    noam, dana = TestClient(app), TestClient(app)
    _login(noam, "noam")
    _login(dana, "dana")
    f = {"file": ("a.mp4", b"\x00" * 64, "video/mp4")}
    assert noam.post("/api/projects", files=f).status_code == 201
    assert noam.post("/api/projects", files=f).status_code == 429
    assert dana.post("/api/projects", files=f).status_code == 201  # same IP, other user


def test_user_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'u.db').as_posix()}")
    monkeypatch.setenv("CLIPMAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("sys.stdin", io.StringIO(PW + "\n"))
    assert main(["user", "add", "Noam", "--password-stdin"]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(PW + "\n"))
    assert main(["user", "add", "noam", "--password-stdin"]) == 1  # exists
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    assert main(["user", "add", "dana", "--password-stdin"]) == 1
    capsys.readouterr()
    assert main(["user", "list"]) == 0
    assert capsys.readouterr().out.split() == ["noam"]
    monkeypatch.setattr("sys.stdin", io.StringIO("new password!\n"))
    assert main(["user", "passwd", "noam", "--password-stdin"]) == 0
    assert main(["user", "admin", "noam"]) == 0
    assert main(["user", "admin", "noam", "--off"]) == 0
    assert main(["user", "remove", "noam"]) == 0
    assert main(["user", "remove", "noam"]) == 1


def test_change_my_password_keeps_this_browser_signed_in(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch, users=("noam",))
    here, other = TestClient(app), TestClient(app)
    _login(here, "noam")
    _login(other, "noam")
    page = here.get("/account")
    assert page.status_code == 200 and "Change my password" in page.text and "Add a user" not in page.text
    bad = here.post("/account/password", data={"current": "wrong one!", "new": "brand new pw", "again": "brand new pw"})
    assert bad.status_code == 400 and "current password is wrong" in bad.text
    assert here.post("/account/password", data={"current": PW, "new": "brand new pw",
                                                "again": "other new pw"}).status_code == 400
    assert here.post("/account/password", data={"current": PW, "new": "short", "again": "short"}).status_code == 400
    ok = here.post("/account/password", data={"current": PW, "new": "brand new pw", "again": "brand new pw"})
    assert ok.status_code == 200 and "Password changed" in ok.text
    assert here.get("/api/brand").status_code == 200  # this browser got a fresh cookie
    assert other.get("/api/brand").status_code == 401  # the other one is signed out
    assert _login(TestClient(app), "noam", "brand new pw").status_code == 303


def test_admin_adds_and_removes_users(tmp_path, monkeypatch):
    app, engine = _app(tmp_path, monkeypatch, users=("dana",))
    acc.add_user(engine, "noam", PW, admin=True)
    noam, dana = TestClient(app), TestClient(app)
    _login(noam, "noam")
    _login(dana, "dana")
    # Not an admin: no user list, and the admin actions are refused.
    assert dana.post("/account/users", data={"username": "eve", "password": PW}).status_code == 403
    assert dana.post("/account/users/noam/delete").status_code == 403
    page = noam.get("/account")
    assert "Add a user" in page.text and "dana" in page.text
    r = noam.post("/account/users", data={"username": "Eve", "password": PW, "admin": "true"})
    assert r.status_code == 200 and "Added eve" in r.text
    assert acc.list_users(engine) == ["dana", "eve", "noam"]
    assert noam.post("/account/users", data={"username": "eve", "password": PW}).status_code == 400  # exists
    assert noam.post("/account/users", data={"username": "x y", "password": PW}).status_code == 400
    assert noam.post("/account/users/noam/delete").status_code == 400  # not yourself
    assert noam.post("/account/users/dana/delete").status_code == 200
    assert dana.get("/api/brand").status_code == 401
    assert noam.post("/account/users/dana/delete").status_code == 404
    eve = TestClient(app)
    _login(eve, "eve")
    assert "Add a user" in eve.get("/account").text


def test_account_page_off_without_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_AUTH", raising=False)
    client = TestClient(create_app(_settings(tmp_path), runner=fake_runner))
    assert client.get("/account").status_code == 404
