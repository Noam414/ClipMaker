"""Post a clip to a connected TikTok account (M8, TikTok part 2a, D-060).

Uses the TikTok Content Posting API, "Direct Post" with `FILE_UPLOAD`:

1. `creator_info/query`: the creator's nickname, the privacy levels this account may use,
   whether comments/duets/stitches are off, and the longest video it may post. TikTok's rules
   say the user must pick the privacy level from these options themselves (no default).
2. `video/init`: the caption, privacy and interaction settings plus the file size and chunk
   plan; TikTok answers with a `publish_id` and an `upload_url`.
3. PUT the file to `upload_url` in chunks with `Content-Range` (206 until the last, then 201).
   A failed chunk (network error, 5xx) is sent again, with backoff, up to `MAX_RETRIES`.
4. Poll `status/fetch` until `PUBLISH_COMPLETE` (or `FAILED`). TikTok processes the video
   after the upload, so this can take a minute; if it's still processing after
   `STATUS_POLLS`, the post counts as sent and TikTok finishes it on its own.

Chunk rules (TikTok's): chunks of 5–64 MB, `total_chunk_count = size // chunk_size`, the last
chunk takes the remainder; a file under 5 MB goes as one chunk. Every API answer has
`error.code`, "ok" on success. Until TikTok audits the app, posts can only be private
(`SELF_ONLY`) and the account must be private (H-009). HTTP reuses `youtube._request`
(`http.client`); tests point `API` at a local fake server.
"""
from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass
from pathlib import Path

from clipmaker.youtube import _request, clean_text

API = "https://open.tiktokapis.com"
CREATOR_INFO = "/v2/post/publish/creator_info/query/"
INIT = "/v2/post/publish/video/init/"
STATUS = "/v2/post/publish/status/fetch/"

MIN_CHUNK = 5 * 1024 * 1024
MAX_CHUNK = 64 * 1024 * 1024
CHUNK = 10 * 1024 * 1024
MAX_RETRIES = 5
STATUS_POLLS = 30
STATUS_WAIT = 4  # seconds between status polls
CAPTION_MAX = 2200  # characters, TikTok's limit for the post caption (title)
# The `posts.privacy` column keeps a short name; TikTok's API uses the long one.
PRIVACY_SHORT = {
    "PUBLIC_TO_EVERYONE": "public",
    "MUTUAL_FOLLOW_FRIENDS": "friends",
    "FOLLOWER_OF_CREATOR": "followers",
    "SELF_ONLY": "private",
}
PRIVACY_LONG = {v: k for k, v in PRIVACY_SHORT.items()}
PRIVACY_LABELS = {
    "PUBLIC_TO_EVERYONE": "Everyone",
    "MUTUAL_FOLLOW_FRIENDS": "Friends",
    "FOLLOWER_OF_CREATOR": "Followers",
    "SELF_ONLY": "Only me",
}


class UploadError(Exception):
    """Something the user should see as 'posting failed'."""


class TokenExpired(UploadError):
    """TikTok said the access token is invalid: refresh it once and try again."""


class QuotaExceeded(UploadError):
    """The account (or the app) may not post more right now."""


@dataclass
class CreatorInfo:
    nickname: str
    privacy_options: list[str]
    comment_disabled: bool = False
    duet_disabled: bool = False
    stitch_disabled: bool = False
    max_duration_s: int = 0


@dataclass
class Posted:
    publish_id: str
    status: str  # PUBLISH_COMPLETE, SEND_TO_USER_INBOX or PROCESSING_* when TikTok is still busy
    post_id: str = ""  # only for public posts once TikTok has published them


_MESSAGES = {
    "unaudited_client_can_only_post_to_private_accounts":
        "until TikTok approves ClipMaker, it can only post to private TikTok accounts",
    "privacy_level_option_mismatch": "TikTok doesn't allow that privacy setting for this account",
    "spam_risk_too_many_posts": "this TikTok account has reached its daily posting limit; try again tomorrow",
    "spam_risk_too_many_pending_share": "this TikTok account has too many posts waiting; try again later",
    "spam_risk_user_banned_from_posting": "TikTok doesn't allow this account to post right now",
    "reached_active_user_cap": "ClipMaker has reached TikTok's daily limit; try again tomorrow",
    "rate_limit_exceeded": "TikTok asked ClipMaker to slow down; try again in a minute",
    "url_ownership_unverified": "TikTok refused the upload source",
    "file_format_check_failed": "TikTok couldn't read the video file",
    "duration_check_failed": "the clip is too long or too short for this TikTok account",
    "frame_rate_check_failed": "TikTok refused the clip's frame rate",
    "picture_size_check_failed": "TikTok refused the clip's picture size",
}
_QUOTA = {"spam_risk_too_many_posts", "spam_risk_too_many_pending_share", "reached_active_user_cap",
          "rate_limit_exceeded"}


def _error(status: int, err: dict) -> UploadError:
    code = (err or {}).get("code") or ""
    if status == 401 or code in ("access_token_invalid", "scope_not_authorized"):
        if code == "scope_not_authorized":
            return UploadError("ClipMaker may not post to this TikTok account; disconnect and connect "
                               "it again, allowing posting")
        return TokenExpired("TikTok asked to sign in again")
    msg = _MESSAGES.get(code) or (f"TikTok refused the post ({code})" if code else
                                  f"TikTok refused the post (HTTP {status})")
    return (QuotaExceeded if code in _QUOTA or status == 429 else UploadError)(msg)


def _call(access_token: str, path: str, body: dict) -> dict:
    """POST JSON to the Content Posting API; returns `data` or raises the mapped error."""
    try:
        status, _, raw = _request("POST", API + path, {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }, json.dumps(body).encode())
    except (OSError, http.client.HTTPException) as exc:
        raise UploadError("could not reach TikTok") from exc
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = {}
    err = payload.get("error") if isinstance(payload.get("error"), dict) else {}
    if status != 200 or err.get("code", "ok") != "ok":
        raise _error(status, err)
    return payload.get("data") or {}


def creator_info(access_token: str) -> CreatorInfo:
    d = _call(access_token, CREATOR_INFO, {})
    return CreatorInfo(
        nickname=d.get("creator_nickname") or d.get("creator_username") or "",
        privacy_options=[p for p in d.get("privacy_level_options") or [] if p in PRIVACY_LABELS],
        comment_disabled=bool(d.get("comment_disabled")),
        duet_disabled=bool(d.get("duet_disabled")),
        stitch_disabled=bool(d.get("stitch_disabled")),
        max_duration_s=int(d.get("max_video_post_duration_sec") or 0),
    )


def chunk_plan(size: int, chunk: int | None = None) -> tuple[int, int]:
    """(chunk_size, total_chunk_count) under TikTok's rules; the last chunk takes the rest."""
    chunk = max(MIN_CHUNK, min(MAX_CHUNK, chunk or CHUNK))
    if size < MIN_CHUNK or size <= chunk:
        return size, 1
    return chunk, size // chunk


def upload(access_token: str, video: Path | str, caption: str, privacy: str, *,
           duration_s: float | None = None, allow_comments: bool = True,
           progress=None, sleep=time.sleep) -> Posted:
    """Post `video` (MP4) to the token's TikTok account; returns TikTok's publish id and status."""
    path = Path(video)
    size = path.stat().st_size
    if size == 0:
        raise UploadError("the clip file is empty")
    info = creator_info(access_token)
    if privacy not in info.privacy_options:
        raise UploadError("TikTok doesn't allow that privacy setting for this account")
    if info.max_duration_s and duration_s and duration_s > info.max_duration_s:
        raise UploadError(f"this TikTok account can post videos up to {info.max_duration_s} seconds")
    chunk_size, count = chunk_plan(size)
    data = _call(access_token, INIT, {
        "post_info": {
            "title": clean_text(caption, CAPTION_MAX),
            "privacy_level": privacy,
            "disable_comment": info.comment_disabled or not allow_comments,
            "disable_duet": info.duet_disabled,
            "disable_stitch": info.stitch_disabled,
        },
        "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk_size,
                        "total_chunk_count": count},
    })
    publish_id, upload_url = data.get("publish_id"), data.get("upload_url")
    if not publish_id or not upload_url:
        raise UploadError("TikTok sent no upload address")
    with path.open("rb") as fh:
        for i in range(count):
            start = i * chunk_size
            end = size - 1 if i == count - 1 else start + chunk_size - 1
            fh.seek(start)
            body = fh.read(end - start + 1)
            failures = 0
            while True:
                try:
                    status, _, _ = _request("PUT", upload_url, {
                        "Content-Type": "video/mp4", "Content-Range": f"bytes {start}-{end}/{size}"}, body)
                except (OSError, http.client.HTTPException):
                    status = 0
                if status in (200, 201, 206):
                    break
                if status == 0 or status >= 500 or status == 429:
                    failures += 1
                    if failures > MAX_RETRIES:
                        raise UploadError("the upload to TikTok kept failing; please try again later")
                    sleep(min(2 ** failures, 30))
                    continue
                raise UploadError(f"TikTok refused the upload (HTTP {status})")
            if progress:
                progress((end + 1) / size * 0.9)  # the last 10 % is TikTok's processing
    return wait(access_token, publish_id, sleep=sleep)


def wait(access_token: str, publish_id: str, sleep=time.sleep) -> Posted:
    """Poll the post's status until TikTok has published it (or gave up on it)."""
    state = "PROCESSING_UPLOAD"
    for _ in range(STATUS_POLLS):
        d = _call(access_token, STATUS, {"publish_id": publish_id})
        state = d.get("status") or state
        if state == "FAILED":
            reason = d.get("fail_reason") or ""
            raise UploadError(_MESSAGES.get(reason) or f"TikTok could not publish the clip ({reason or 'no reason given'})")
        if state in ("PUBLISH_COMPLETE", "SEND_TO_USER_INBOX"):
            ids = d.get("publicaly_available_post_id") or d.get("publicly_available_post_id") or []
            return Posted(publish_id, state, str(ids[0]) if ids else "")
        sleep(STATUS_WAIT)
    return Posted(publish_id, state)
