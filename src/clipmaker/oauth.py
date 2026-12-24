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

TikTok (Login Kit v2, D-059) uses the same routes with `TIKTOK_CLIENT_KEY` and
`TIKTOK_CLIENT_SECRET`: scopes `user.info.basic` (the display name) and `video.publish` (direct
posting, part 2). TikTok's web flow authenticates with the client secret and the state cookie;
its PKCE variant is only for desktop/mobile apps (and hashes differently), so none is sent.
Access tokens live 24 h, refresh tokens a year; TikTok may answer errors with HTTP 200 and an
`error` field, which is treated like a refused request.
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

TIKTOK_AUTH = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_REVOKE = "https://open.tiktokapis.com/v2/oauth/revoke/"
TIKTOK_USER = "https://open.tiktokapis.com/v2/user/info/?fields=open_id,display_name"
TIKTOK_SCOPES = "user.info.basic,video.publish"


class OAuthError(Exception):
    """Something the user should see as 'connecting failed'."""


def configured(platform: str) -> bool:
    if platform == "youtube":
        return bool(os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
                    and os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip())
    if platform == "tiktok":
        return bool(os.environ.get("TIKTOK_CLIENT_KEY", "").strip()
                    and os.environ.get("TIKTOK_CLIENT_SECRET", "").strip())
    return False


def _tiktok_creds() -> tuple[str, str]:
    return (os.environ.get("TIKTOK_CLIENT_KEY", "").strip(),
            os.environ.get("TIKTOK_CLIENT_SECRET", "").strip())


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
    if platform == "tiktok":
        q = {
            "client_key": _tiktok_creds()[0],
            "redirect_uri": redirect_uri(platform, request_base),
            "response_type": "code",
            "scope": TIKTOK_SCOPES,
            "state": state,
        }
        return f"{TIKTOK_AUTH}?{urllib.parse.urlencode(q)}"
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
    if platform == "tiktok":
        return _tiktok_finish(request_base, code)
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


def _tiktok_checked(resp: dict) -> dict:
    """TikTok's token endpoint can say 'no' with HTTP 200 and an `error` field."""
    if resp.get("error") and resp.get("error") != "ok" and not isinstance(resp.get("error"), dict):
        raise OAuthError(f"the platform refused the request ({resp['error']})")
    return resp


def _tiktok_keep(tok: dict, now: float) -> dict:
    keep = {k: tok[k] for k in ("access_token", "refresh_token", "expires_in", "refresh_expires_in",
                                "scope", "token_type", "open_id") if k in tok}
    keep["expires_at"] = int(now) + int(tok.get("expires_in") or 86400)
    if tok.get("refresh_expires_in"):
        keep["refresh_expires_at"] = int(now) + int(tok["refresh_expires_in"])
    return keep


def _tiktok_finish(request_base: str, code: str) -> tuple[str, dict]:
    key, secret = _tiktok_creds()
    tok = _tiktok_checked(_post_form(TIKTOK_TOKEN, {
        "client_key": key,
        "client_secret": secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri("tiktok", request_base),
    }))
    if not tok.get("access_token"):
        raise OAuthError("the platform sent no access token")
    if "video.publish" not in tok.get("scope", "").split(","):
        raise OAuthError("ClipMaker needs permission to post videos; please allow it")
    info = _get_json(TIKTOK_USER, tok["access_token"])
    err = info.get("error") or {}
    if isinstance(err, dict) and err.get("code") not in (None, "", "ok"):
        raise OAuthError(f"could not read the TikTok profile ({err.get('code')})")
    user = (info.get("data") or {}).get("user") or {}
    name = user.get("display_name") or "TikTok account"
    return name, _tiktok_keep(tok, time.time())


REFRESH_MARGIN = 120  # seconds: refresh a little before Google's expiry, an upload takes a while


def refresh(platform: str, tokens: dict, now: float | None = None) -> tuple[dict, bool]:
    """Return (tokens with a usable access token, whether they changed and must be saved again).

    Google access tokens live about an hour; the refresh token from the offline grant gets a
    new one. Rows saved before `expires_at` existed are refreshed once. A refused refresh
    (the user revoked ClipMaker in their Google account) raises OAuthError asking to reconnect.
    """
    if platform not in ("youtube", "tiktok"):
        raise OAuthError(f"posting to {platform} is not available yet")
    now = time.time() if now is None else now
    if tokens.get("access_token") and float(tokens.get("expires_at") or 0) > now + REFRESH_MARGIN:
        return tokens, False
    if platform == "tiktok":
        return _tiktok_refresh(tokens, now), True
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


def _tiktok_refresh(tokens: dict, now: float) -> dict:
    """TikTok rotates the refresh token on every refresh; a refused one means reconnect."""
    again = "TikTok no longer accepts this connection; please disconnect and connect it again"
    if not tokens.get("refresh_token") or (
            tokens.get("refresh_expires_at") and float(tokens["refresh_expires_at"]) <= now):
        raise OAuthError(again)
    key, secret = _tiktok_creds()
    try:
        tok = _tiktok_checked(_post_form(TIKTOK_TOKEN, {
            "client_key": key,
            "client_secret": secret,
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
        }))
    except OAuthError as exc:
        if "HTTP 5" in str(exc) or "could not reach" in str(exc):
            raise
        raise OAuthError(again) from exc
    if not tok.get("access_token"):
        raise OAuthError("the platform sent no access token")
    fresh = dict(tokens)
    fresh.update(_tiktok_keep(tok, now))
    return fresh


def revoke(platform: str, tokens: dict | None) -> None:
    """Best effort: tell the platform to drop the grant on disconnect. Never raises."""
    if platform == "tiktok" and tokens and tokens.get("access_token"):
        key, secret = _tiktok_creds()
        try:
            _post_form(TIKTOK_REVOKE, {"client_key": key, "client_secret": secret,
                                       "token": tokens["access_token"]})
        except OAuthError:
            pass
        return
    if platform != "youtube" or not tokens:
        return
    token = tokens.get("refresh_token") or tokens.get("access_token")
    if not token:
        return
    try:
        _post_form(GOOGLE_REVOKE, {"token": token})
    except OAuthError:
        pass
