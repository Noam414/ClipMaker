"""Upload a clip to a connected YouTube channel as a Short (M8 part 2, D-058).

Uses the YouTube Data API v3 resumable upload protocol (`videos.insert`, 1,600 quota units):

1. POST the metadata (title, description, privacy) to the upload URL with
   `uploadType=resumable`; YouTube answers with a session URL in `Location`.
2. PUT the file in chunks (a multiple of 256 KiB) with `Content-Range`; YouTube answers
   308 with `Range: bytes=0-N` until the last chunk, then 200/201 with the video resource.
3. After a network error or a 5xx, ask where the upload stands (`Content-Range: bytes */total`)
   and continue from there, with backoff; give up after `MAX_RETRIES`.

YouTube makes a vertical video of up to 3 minutes a Short by itself; "#Shorts" in the
description is added as a hint. Access tokens are refreshed by `oauth.refresh` before the
upload starts. HTTP uses `http.client` from the standard library (urllib would treat the 308
as a redirect). Tests point `UPLOAD_URL` at a local fake server.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
WATCH_URL = "https://youtube.com/shorts/{id}"
CHUNK = 8 * 1024 * 1024  # multiple of 256 KiB, as the API requires for all but the last chunk
MAX_RETRIES = 5
PRIVACY = ("private", "unlisted", "public")
TITLE_MAX = 100  # characters, YouTube's limit
DESCRIPTION_MAX = 4900  # bytes (limit 5000), with room for the "#Shorts" hint
CATEGORY_PEOPLE_BLOGS = "22"


class UploadError(Exception):
    """A message safe to show the user."""


class TokenExpired(UploadError):
    """YouTube answered 401: refresh the access token and start again."""


class QuotaExceeded(UploadError):
    """The app's daily YouTube API quota is used up."""


@dataclass
class Uploaded:
    video_id: str
    url: str


def clean_text(text: str, limit: int, *, in_bytes: bool = False) -> str:
    """YouTube rejects '<' and '>' in titles and descriptions; cut to its limits."""
    text = (text or "").replace("<", "‹").replace(">", "›").strip()
    if in_bytes:
        return text.encode("utf-8")[:limit].decode("utf-8", "ignore").rstrip()
    return text[:limit].rstrip()


def metadata(title: str, description: str = "", privacy: str = "private") -> dict:
    """The `videos.insert` body; private unless the user picks otherwise."""
    if privacy not in PRIVACY:
        raise UploadError(f"privacy must be one of {', '.join(PRIVACY)}")
    title = clean_text(title, TITLE_MAX) or "ClipMaker clip"
    desc = clean_text(description, DESCRIPTION_MAX, in_bytes=True)
    if "#shorts" not in desc.lower():
        desc = (desc + "\n\n#Shorts").strip()
    return {
        "snippet": {"title": title, "description": desc, "categoryId": CATEGORY_PEOPLE_BLOGS},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


def _request(method: str, url: str, headers: dict, body: bytes = b"") -> tuple[int, dict, bytes]:
    u = urllib.parse.urlsplit(url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = cls(u.hostname, u.port, timeout=120)
    try:
        path = u.path + (f"?{u.query}" if u.query else "")
        conn.request(method, path, body=body, headers={**headers, "Content-Length": str(len(body))})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    finally:
        conn.close()


def _error(status: int, data: bytes) -> UploadError:
    try:
        err = json.loads(data or b"{}").get("error") or {}
    except ValueError:
        err = {}
    reasons = {e.get("reason") for e in err.get("errors") or [] if isinstance(e, dict)}
    if status == 401:
        return TokenExpired("YouTube asked to sign in again")
    if status == 403 and reasons & {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}:
        return QuotaExceeded("ClipMaker has used today's YouTube upload quota; try again tomorrow")
    if status == 400 and "uploadLimitExceeded" in reasons:
        return QuotaExceeded("this YouTube channel has reached its daily upload limit")
    if status == 403:
        return UploadError("YouTube refused the upload (is the channel allowed to upload videos?)")
    return UploadError(f"YouTube refused the upload (HTTP {status})")


def _start(access_token: str, size: int, meta: dict) -> str:
    status, headers, data = _request("POST", UPLOAD_URL, {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(size),
        "X-Upload-Content-Type": "video/mp4",
    }, json.dumps(meta).encode())
    if status not in (200, 201) or not headers.get("location"):
        raise _error(status, data)
    return headers["location"]


def _next_offset(headers: dict) -> int:
    """From a 308's `Range: bytes=0-N` header; no header means nothing was stored yet."""
    rng = headers.get("range", "")
    if rng.startswith("bytes=") and "-" in rng:
        return int(rng.rsplit("-", 1)[1]) + 1
    return 0


def upload(access_token: str, video: Path | str, title: str, description: str = "",
           privacy: str = "private", progress=None, sleep=time.sleep) -> Uploaded:
    """Upload `video` (MP4) to the token's channel; returns the new video's id and link."""
    path = Path(video)
    size = path.stat().st_size
    if size == 0:
        raise UploadError("the clip file is empty")
    session = _start(access_token, size, metadata(title, description, privacy))
    offset, failures = 0, 0
    auth = {"Authorization": f"Bearer {access_token}"}
    with path.open("rb") as fh:
        while True:
            try:
                if failures:  # where did the last attempt stop?
                    status, headers, data = _request("PUT", session, {**auth, "Content-Range": f"bytes */{size}"})
                else:
                    fh.seek(offset)
                    chunk = fh.read(CHUNK)
                    end = offset + len(chunk) - 1
                    status, headers, data = _request("PUT", session, {
                        **auth, "Content-Type": "video/mp4", "Content-Range": f"bytes {offset}-{end}/{size}"}, chunk)
            except (OSError, http.client.HTTPException):
                status, headers, data = 0, {}, b""
            if status in (200, 201):
                try:
                    video_id = json.loads(data).get("id", "")
                except ValueError:
                    video_id = ""
                if not video_id:
                    raise UploadError("YouTube finished the upload but sent no video id")
                if progress:
                    progress(1.0)
                return Uploaded(video_id, WATCH_URL.format(id=video_id))
            if status == 308:
                offset, failures = _next_offset(headers), 0
                if progress:
                    progress(offset / size)
                continue
            if status == 0 or status >= 500:
                failures += 1
                if failures > MAX_RETRIES:
                    raise UploadError("the upload to YouTube kept failing; please try again later")
                sleep(min(2 ** failures, 30))
                continue
            if status == 404:  # the upload session expired
                raise UploadError("the YouTube upload session expired; please try again")
            raise _error(status, data)
