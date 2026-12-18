"""Basic auth and multiple users (M6, D-052).

Off by default. With `CLIPMAKER_AUTH=1` every page and API call needs a login, except the
login page itself, `/api/health` and the static files. Accounts are created on the server with
`clipmaker user add <name>` (there is no public sign-up yet).

- Passwords are stored as scrypt hashes (Python's hashlib, no extra dependency).
- A login sets a signed, HttpOnly session cookie `cm_session` = `<name>:<issued>:<mac>`. The MAC
  covers the user's current password hash, so changing a password or removing the user signs
  out every browser of that user. Sessions last `CLIPMAKER_SESSION_DAYS` (default 30).
- Each user owns their projects and brand kit: the visitor id of a signed-in browser is a
  stable id derived from the user name (`owner_id`), and private mode is always on with auth.
- Admins (`clipmaker user add --admin`, or `clipmaker user admin <name>`) can add and remove
  users on the `/account` page; every user can change their own password there (D-053).
- Failed logins are throttled per IP (in memory): 10 failures in 15 minutes -> 429.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time

COOKIE = "cm_session"
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
MIN_PASSWORD = 8
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}


def auth_enabled() -> bool:
    return os.environ.get("CLIPMAKER_AUTH", "0").strip().lower() in ("1", "true", "yes", "on")


def session_days() -> float:
    return float(os.environ.get("CLIPMAKER_SESSION_DAYS", "30") or 30)


def normalize_username(name: str) -> str:
    """Lower-case user name, or ValueError if it isn't 1-32 of a-z 0-9 _ . - (starting alphanumeric)."""
    name = (name or "").strip().lower()
    if not USERNAME_RE.match(name):
        raise ValueError("user names are 1-32 characters: a-z, 0-9, _ . - (starting with a letter or digit)")
    return name


def check_password_rules(password: str) -> None:
    if len(password or "") < MIN_PASSWORD:
        raise ValueError(f"passwords need at least {MIN_PASSWORD} characters")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        got = hashlib.scrypt((password or "").encode(), salt=bytes.fromhex(salt), dklen=len(digest) // 2,
                             n=int(n), r=int(r), p=int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got.hex(), digest)


# A real hash to compare against when the user doesn't exist, so a login for an unknown name
# takes as long as one with a wrong password (no user-name probing by timing).
_DUMMY_HASH = hash_password(secrets.token_hex(8))


def dummy_verify(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


def owner_id(username: str) -> str:
    """The stable visitor id that owns this user's projects and brand kit."""
    return hashlib.sha256(f"user:{username}".encode()).hexdigest()[:32]


def _mac(key: bytes, username: str, issued: int, password_hash: str) -> str:
    msg = f"{username}:{issued}:{password_hash}".encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:40]


def make_session(key: bytes, username: str, password_hash: str, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    return f"{username}:{issued}:{_mac(key, username, issued, password_hash)}"


def session_user(cookie: str | None) -> tuple[str, int, str] | None:
    """Split a session cookie into (username, issued, mac) without checking it, or None."""
    if not cookie or cookie.count(":") != 2:
        return None
    name, issued, mac = cookie.split(":")
    if not USERNAME_RE.match(name) or not issued.isdigit():
        return None
    return name, int(issued), mac


def check_session(key: bytes, cookie: str | None, password_hash: str, now: float | None = None) -> bool:
    parts = session_user(cookie)
    if parts is None:
        return False
    name, issued, mac = parts
    now = now if now is not None else time.time()
    if issued > now + 60 or now - issued > session_days() * 86400:
        return False
    return hmac.compare_digest(mac, _mac(key, name, issued, password_hash))


class LoginThrottle:
    """At most `limit` failed logins per IP within `window` seconds (memory only)."""

    def __init__(self, limit: int = 10, window: float = 15 * 60):
        self.limit, self.window = limit, window
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, ip: str, now: float) -> list[float]:
        kept = [t for t in self._fails.get(ip, []) if now - t < self.window]
        if kept:
            self._fails[ip] = kept
        else:
            self._fails.pop(ip, None)
        return kept

    def blocked(self, ip: str, now: float | None = None) -> bool:
        with self._lock:
            return len(self._recent(ip, now if now is not None else time.time())) >= self.limit

    def fail(self, ip: str, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        with self._lock:
            self._fails.setdefault(ip, []).append(now)
            self._recent(ip, now)

    def reset(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)


# --- user management (used by the CLI) ---------------------------------------------------------

def add_user(engine, username: str, password: str, admin: bool = False):
    from sqlalchemy import select

    from clipmaker.store import User, session_factory

    username = normalize_username(username)
    check_password_rules(password)
    with session_factory(engine)() as s:
        if s.scalar(select(User).where(User.username == username)):
            raise ValueError(f"user {username!r} already exists")
        s.add(User(username=username, password_hash=hash_password(password), is_admin=admin))
        s.commit()
    return username


def set_password(engine, username: str, password: str) -> None:
    from sqlalchemy import select

    from clipmaker.store import User, session_factory

    check_password_rules(password)
    with session_factory(engine)() as s:
        user = s.scalar(select(User).where(User.username == normalize_username(username)))
        if user is None:
            raise ValueError(f"no user {username!r}")
        user.password_hash = hash_password(password)
        s.commit()


def remove_user(engine, username: str) -> None:
    from sqlalchemy import select

    from clipmaker.store import User, session_factory

    with session_factory(engine)() as s:
        user = s.scalar(select(User).where(User.username == normalize_username(username)))
        if user is None:
            raise ValueError(f"no user {username!r}")
        s.delete(user)
        s.commit()
    from clipmaker import connections

    connections.disconnect_all(engine, owner_id(normalize_username(username)))


def set_admin(engine, username: str, admin: bool) -> None:
    from sqlalchemy import select

    from clipmaker.store import User, session_factory

    with session_factory(engine)() as s:
        user = s.scalar(select(User).where(User.username == normalize_username(username)))
        if user is None:
            raise ValueError(f"no user {username!r}")
        user.is_admin = admin
        s.commit()


def list_users(engine) -> list[str]:
    from sqlalchemy import select

    from clipmaker.store import User, session_factory

    with session_factory(engine)() as s:
        return list(s.scalars(select(User.username).order_by(User.username)))
