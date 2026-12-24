"""Connected social accounts, part 1: encrypted token storage and disconnect (M8, D-056).

No real OAuth yet: the YouTube and TikTok developer apps need the owner (NEEDS_HUMAN H-009).
This module is the storage those flows will write into:

- One row per (owner, platform) in the `connections` table. `owner` is the signed-in user's
  owner id (`accounts.owner_id`), so connections need `CLIPMAKER_AUTH=1`.
- The OAuth tokens (a dict: access/refresh token, expiry, scopes...) are stored only as a
  Fernet token (AES-128-CBC + HMAC-SHA256, from the `cryptography` package). The database never
  holds them in clear text, and backups of the database are safe to keep without the key.
- The key is `CLIPMAKER_TOKEN_KEY` (one or more Fernet keys, comma-separated, newest first, so
  keys can be rotated with `clipmaker connections rotate`), or else one derived from the
  server's secret key (`CLIPMAKER_SECRET_KEY` or `<data>/secret_key`).
- A row whose tokens can't be decrypted (the key changed) reads as "needs reconnecting"
  instead of crashing; the user disconnects and connects again.
- Disconnect revokes the grant at the platform (best effort, `oauth.revoke`) and deletes the row.
- Connecting: `oauth.py` (YouTube, D-057).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

# Platform facts the posting code (part 2) will enforce. Quotas are the platforms' published
# defaults; the owner's own app limits may differ after review.
PLATFORMS: dict[str, dict] = {
    "youtube": {
        "label": "YouTube",
        "what": "Upload clips as Shorts",
        # YouTube Data API: 10,000 units/day per Google Cloud project; videos.insert costs 1,600.
        "daily_posts_app": 10_000 // 1_600,
    },
    "tiktok": {
        "label": "TikTok",
        "what": "Post clips to your TikTok",
        # TikTok Content Posting API: about 15 posts per creator per day; unaudited apps post privately.
        "daily_posts_user": 15,
    },
}

_LABEL = b"clipmaker-connections-v1"


def _derived_key(secret: bytes) -> bytes:
    return base64.urlsafe_b64encode(hmac.new(secret, _LABEL, hashlib.sha256).digest())


def fernet(data_dir: Path | str) -> MultiFernet:
    """The cipher for stored tokens: CLIPMAKER_TOKEN_KEY if set, else derived from the secret key."""
    env = [k.strip() for k in os.environ.get("CLIPMAKER_TOKEN_KEY", "").split(",") if k.strip()]
    if env:
        try:
            return MultiFernet([Fernet(k) for k in env])
        except ValueError as exc:
            raise ValueError("CLIPMAKER_TOKEN_KEY must be Fernet keys (clipmaker connections new-key)") from exc
    from clipmaker import visitor as vis

    return MultiFernet([Fernet(_derived_key(vis.secret_key(Path(data_dir))))])


def new_key() -> str:
    return Fernet.generate_key().decode()


def encrypt(f: MultiFernet, tokens: dict) -> str:
    return f.encrypt(json.dumps(tokens, sort_keys=True).encode()).decode()


def decrypt(f: MultiFernet, blob: str) -> dict | None:
    """The token dict, or None if it can't be read with the current key(s)."""
    try:
        return json.loads(f.decrypt(blob.encode()))
    except (InvalidToken, ValueError):
        return None


@dataclass
class Status:
    platform: str
    label: str
    what: str
    connected: bool = False
    account: str = ""
    since: str = ""
    broken: bool = False  # stored, but the tokens can't be decrypted any more
    can_connect: bool = False  # the platform's OAuth app is configured on this server


def _check_platform(platform: str) -> str:
    if platform not in PLATFORMS:
        raise ValueError(f"unknown platform {platform!r}")
    return platform


def save(engine, f: MultiFernet, owner: str, platform: str, account: str, tokens: dict) -> None:
    """Store (or replace) the owner's connection to `platform`; the OAuth callback calls this."""
    from sqlalchemy import select

    from clipmaker.store import Connection, session_factory, utcnow

    _check_platform(platform)
    with session_factory(engine)() as s:
        row = s.scalar(select(Connection).where(Connection.owner == owner, Connection.platform == platform))
        if row is None:
            row = Connection(owner=owner, platform=platform)
            s.add(row)
        row.account = account[:255]
        row.tokens = encrypt(f, tokens)
        row.updated_at = utcnow()
        s.commit()


def update_tokens(engine, f: MultiFernet, owner: str, platform: str, tokens: dict) -> bool:
    """Store refreshed tokens for an existing connection (keeps the account name)."""
    from sqlalchemy import select

    from clipmaker.store import Connection, session_factory, utcnow

    with session_factory(engine)() as s:
        row = s.scalar(select(Connection).where(Connection.owner == owner, Connection.platform == platform))
        if row is None:  # disconnected meanwhile: don't bring it back
            return False
        row.tokens = encrypt(f, tokens)
        row.updated_at = utcnow()
        s.commit()
        return True


def tokens(engine, f: MultiFernet, owner: str, platform: str) -> dict | None:
    """The decrypted tokens for posting, or None if not connected or unreadable."""
    from sqlalchemy import select

    from clipmaker.store import Connection, session_factory

    with session_factory(engine)() as s:
        row = s.scalar(select(Connection).where(Connection.owner == owner, Connection.platform == platform))
        return decrypt(f, row.tokens) if row else None


def statuses(engine, f: MultiFernet, owner: str) -> list[Status]:
    """One entry per supported platform, for the account page."""
    from sqlalchemy import select

    from clipmaker import oauth
    from clipmaker.store import Connection, session_factory

    with session_factory(engine)() as s:
        rows = {r.platform: r for r in s.scalars(select(Connection).where(Connection.owner == owner))}
        out = []
        for name, info in PLATFORMS.items():
            st = Status(name, info["label"], info["what"], can_connect=oauth.configured(name))
            row = rows.get(name)
            if row is not None:
                st.connected = True
                st.account = row.account
                st.since = (row.updated_at or datetime.min).date().isoformat()
                st.broken = decrypt(f, row.tokens) is None
            out.append(st)
        return out


def disconnect(engine, owner: str, platform: str) -> bool:
    """Forget the owner's tokens for `platform`. True if something was removed."""
    from sqlalchemy import delete

    from clipmaker.store import Connection, session_factory

    _check_platform(platform)
    with session_factory(engine)() as s:
        n = s.execute(delete(Connection).where(Connection.owner == owner, Connection.platform == platform)).rowcount
        s.commit()
        return bool(n)


def disconnect_all(engine, owner: str) -> int:
    """Forget every connection of an owner (used when a user is removed)."""
    from sqlalchemy import delete

    from clipmaker.store import Connection, session_factory

    with session_factory(engine)() as s:
        n = s.execute(delete(Connection).where(Connection.owner == owner)).rowcount
        s.commit()
        return n


def rotate(engine, f: MultiFernet) -> tuple[int, int]:
    """Re-encrypt every stored token with the first key. Returns (rotated, unreadable)."""
    from sqlalchemy import select

    from clipmaker.store import Connection, session_factory

    done = bad = 0
    with session_factory(engine)() as s:
        for row in s.scalars(select(Connection)):
            try:
                row.tokens = f.rotate(row.tokens.encode()).decode()
                done += 1
            except InvalidToken:
                bad += 1
        s.commit()
    return done, bad
