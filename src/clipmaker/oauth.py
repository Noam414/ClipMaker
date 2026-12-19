"""Connect a YouTube account with Google OAuth (M8, D-057). Off until the owner's app exists (H-009).

With `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` set, the Account page's "Connect" button for
YouTube starts the standard web-server flow:

1. `/account/connections/youtube/connect` -> Google's consent page, with a random `state` that is
   also kept in a short-lived HttpOnly cookie (CSRF check) and a PKCE S256 challenge.
2. Google redirects to `/account/connections/youtube/callback?code=...&state=...`; the code is
   exchanged for tokens (offline access, so a refresh token comes back), the channel name is
   read, and `connections.save` stores the tokens encrypted.

Scopes: `youtube.upload` (posting Shorts, part 2) and `youtube.readonly` (the channel name).
The redirect URI is `<public URL>/account/connections/youtube/callback`, where the public URL
is `CLIPMAKER_PUBLIC_URL`, else `https://<CLIPMAKER_DOMAIN>` (the Oracle kit sets it), else the
address the browser used. It must match the one registered in Google Cloud exactly.
HTTP uses the standard library only; tests replace `_post_form` and `_get_json`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

STATE_COOKIE = "cm_oauth"
STATE_MAX_AGE = 600  # seconds to finish the consent screen

GOOGLE_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE = "https://oauth2.googleapis.com/revoke"
YT_CHANNELS = "https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true"
YT_SCOPES = ("https://www.googleapis.com/auth/youtube.upload "
             "https://www.googleapis.com/auth/youtube.readonly")


class OAuthError(Exception):
    """Something the user should see as 'connecting failed'."""


def configured(platform: str) -> bool:
    if platform == "youtube":
        return bool(os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
                    and os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip())
    return False


def public_url(request_base: str) -> str:
    url = os.environ.get("CLIPMAKER_PUBLIC_URL", "").strip()
    if url:
        return url.rstrip("/")
    domain = os.environ.get("CLIPMAKER_DOMAIN", "").strip()
    if domain and domain != "localhost":
        return f"https://{domain}"
    return request_base.rstrip("/")


def redirect_uri(platform: str, request_base: str) -> str:
    return f"{public_url(request_base)}/account/connections/{platform}/callback"


def new_state() -> tuple[str, str]:
    """(state, PKCE verifier) for one connect attempt; both go into the state cookie."""
    return secrets.token_urlsafe(24), secrets.token_urlsafe(48)


def pack_cookie(state: str, verifier: str) -> str:
    return f"{state}.{verifier}"


def unpack_cookie(value: str | None) -> tuple[str, str] | None:
    if not value or value.count(".") != 1:
        return None
    state, verifier = value.split(".")
    return (state, verifier) if state and verifier else None


def _challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def authorize_url(platform: str, request_base: str, state: str, verifier: str) -> str:
    if platform != "youtube":
        raise OAuthError(f"connecting {platform} is not available yet")
    q = {
        "client_id": os.environ["YOUTUBE_CLIENT_ID"].strip(),
        "redirect_uri": redirect_uri(platform, request_base),
        "response_type": "code",
        "scope": YT_SCOPES,
        "access_type": "offline",  # a refresh token, so posting works later without the user
        "prompt": "consent",  # Google only returns the refresh token on consent
        "include_granted_scopes": "true",
        "state": state,
        "code_challenge": _challenge(verifier),
        "code_challenge_method": "S256",
    }
    return f"{GOOGLE_AUTH}?{urllib.parse.urlencode(q)}"


def _post_form(url: str, form: dict) -> dict:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode(), method="POST",
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise OAuthError(f"the platform refused the request (HTTP {exc.code})") from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise OAuthError("could not reach the platform") from exc


def _get_json(url: str, access_token: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise OAuthError(f"the platform refused the request (HTTP {exc.code})") from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise OAuthError("could not reach the platform") from exc


def finish(platform: str, request_base: str, code: str, verifier: str) -> tuple[str, dict]:
    """Exchange the code; returns (account name to show, tokens to store encrypted)."""
    if platform != "youtube":
        raise OAuthError(f"connecting {platform} is not available yet")
    tok = _post_form(GOOGLE_TOKEN, {
        "code": code,
        "client_id": os.environ["YOUTUBE_CLIENT_ID"].strip(),
        "client_secret": os.environ["YOUTUBE_CLIENT_SECRET"].strip(),
        "redirect_uri": redirect_uri(platform, request_base),
        "grant_type": "authorization_code",
        "code_verifier": verifier,
    })
    if not tok.get("access_token"):
        raise OAuthError("the platform sent no access token")
    if "youtube.upload" not in tok.get("scope", ""):
        raise OAuthError("ClipMaker needs permission to upload videos; please allow it")
    items = _get_json(YT_CHANNELS, tok["access_token"]).get("items") or []
    if not items:
        raise OAuthError("this Google account has no YouTube channel yet")
    name = (items[0].get("snippet") or {}).get("title") or "YouTube channel"
    keep = {k: tok[k] for k in ("access_token", "refresh_token", "expires_in", "scope", "token_type") if k in tok}
    keep["expires_at"] = int(time.time()) + int(tok.get("expires_in") or 3600)
    keep["channel_id"] = items[0].get("id", "")
    return name, keep


REFRESH_MARGIN = 120  # seconds: refresh a little before Google's expiry, an upload takes a while


def refresh(platform: str, tokens: dict, now: float | None = None) -> tuple[dict, bool]:
    """Return (tokens with a usable access token, whether they changed and must be saved again).

    Google access tokens live about an hour; the refresh token from the offline grant gets a
    new one. Rows saved before `expires_at` existed are refreshed once. A refused refresh
    (the user revoked ClipMaker in their Google account) raises OAuthError asking to reconnect.
    """
    if platform != "youtube":
        raise OAuthError(f"posting to {platform} is not available yet")
    now = time.time() if now is None else now
    if tokens.get("access_token") and float(tokens.get("expires_at") or 0) > now + REFRESH_MARGIN:
        return tokens, False
    if not tokens.get("refresh_token"):
        raise OAuthError("the connection has expired; please disconnect and connect YouTube again")
    try:
        tok = _post_form(GOOGLE_TOKEN, {
            "client_id": os.environ.get("YOUTUBE_CLIENT_ID", "").strip(),
            "client_secret": os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip(),
            "refresh_token": tokens["refresh_token"],
            "grant_type": "refresh_token",
        })
    except OAuthError as exc:
        if "HTTP 400" in str(exc) or "HTTP 401" in str(exc):  # invalid_grant: revoked or expired
            raise OAuthError("YouTube no longer accepts this connection; please disconnect and "
                             "connect it again") from exc
        raise
    if not tok.get("access_token"):
        raise OAuthError("the platform sent no access token")
    fresh = dict(tokens)
    fresh["access_token"] = tok["access_token"]
    fresh["expires_in"] = int(tok.get("expires_in") or 3600)
    fresh["expires_at"] = int(now) + fresh["expires_in"]
    if tok.get("refresh_token"):  # Google may rotate it
        fresh["refresh_token"] = tok["refresh_token"]
    return fresh, True


def revoke(platform: str, tokens: dict | None) -> None:
    """Best effort: tell the platform to drop the grant on disconnect. Never raises."""
    if platform != "youtube" or not tokens:
        return
    token = tokens.get("refresh_token") or tokens.get("access_token")
    if not token:
        return
    try:
        _post_form(GOOGLE_REVOKE, {"token": token})
    except OAuthError:
        pass
