"""Post a finished clip to a connected account (M8 part 2, D-058; TikTok D-061).

Flow: the project page's "Post to YouTube" form -> `POST /api/clips/<id>/post/youtube` ->
`create` checks the connection and the daily quota and adds a `posts` row -> `run` (on a
background thread) refreshes the access token, saves it back encrypted when it changed,
uploads with `youtube.upload` and records the video link or a readable error.

Quota: the YouTube Data API gives a Google Cloud project 10,000 units a day and an upload
costs 1,600, so the whole app gets `connections.PLATFORMS["youtube"]["daily_posts_app"]` (6)
uploads per rolling 24 h, shared by all users. TikTok allows about 15 posts per creator a
day (`daily_posts_user`), counted per user. Failed posts don't count.
A server restart during an upload marks it failed (`fail_interrupted`), so nothing hangs.
"""
from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path

from sqlalchemy import func, select, update

from clipmaker import connections as conn
from clipmaker.store import Post, session_factory, utcnow


class PostError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def used_today(engine, owner: str, platform: str) -> tuple[int, int | None]:
    """(posts counted against the limit in the last 24 h, the limit or None)."""
    facts = conn.PLATFORMS[platform]
    since = utcnow() - timedelta(hours=24)
    q = select(func.count(Post.id)).where(Post.platform == platform, Post.created_at >= since,
                                          Post.status != "failed")
    if "daily_posts_app" in facts:
        limit = facts["daily_posts_app"]
    elif "daily_posts_user" in facts:
        limit = facts["daily_posts_user"]
        q = q.where(Post.owner == owner)
    else:
        return 0, None
    with session_factory(engine)() as s:
        return int(s.scalar(q) or 0), limit


def create(engine, cipher, owner: str, clip_id: int, platform: str, title: str, privacy: str) -> int:
    """Check everything that can be checked before uploading; returns the new post id."""
    from clipmaker import tiktok, youtube

    if platform == "youtube":
        if privacy not in youtube.PRIVACY:
            raise PostError("Choose private, unlisted or public.")
    elif platform == "tiktok":
        if privacy not in tiktok.PRIVACY_LONG:  # TikTok's rules: the user picks it, no default
            raise PostError("Choose who can watch this video on TikTok.")
    else:
        raise PostError("Posting to this platform is not available yet.", 404)
    label = conn.PLATFORMS[platform]["label"]
    if conn.tokens(engine, cipher, owner, platform) is None:
        raise PostError(f"Connect your {label} account on the Account page first.", 409)
    with session_factory(engine)() as s:
        busy = s.scalar(select(Post.id).where(Post.owner == owner, Post.clip_id == clip_id,
                                              Post.platform == platform,
                                              Post.status.in_(("queued", "uploading"))))
    if busy:
        raise PostError("This clip is already being posted.", 409)
    used, limit = used_today(engine, owner, platform)
    if limit is not None and used >= limit:
        who = "ClipMaker" if "daily_posts_app" in conn.PLATFORMS[platform] else "You"
        raise PostError(f"{who} can post {limit} videos to {label} a day, and today's are used up. "
                        "Please try again tomorrow, or download the clip and upload it yourself.", 429)
    with session_factory(engine)() as s:
        post = Post(owner=owner, clip_id=clip_id, platform=platform, title=title[:255], privacy=privacy)
        s.add(post)
        s.commit()
        return post.id


def _set(engine, post_id: int, **values) -> None:
    with session_factory(engine)() as s:
        s.execute(update(Post).where(Post.id == post_id).values(**values))
        s.commit()


def _upload(platform: str, access_token: str, video: Path, title: str, description: str, privacy: str,
            options: dict, progress):
    """One upload attempt; returns (remote id, link to show)."""
    from clipmaker import tiktok, youtube

    if platform == "tiktok":
        caption = f"{title}\n\n{description}".strip() if description.strip() else title
        done = tiktok.upload(access_token, video, caption, tiktok.PRIVACY_LONG[privacy],
                             duration_s=options.get("duration_s"),
                             allow_comments=bool(options.get("allow_comments", True)), progress=progress)
        return done.publish_id, ""  # TikTok links need the @username, which the basic scope doesn't give
    done = youtube.upload(access_token, video, title, description, privacy, progress=progress)
    return done.video_id, done.url


def run(engine, cipher, post_id: int, video: Path, description: str = "", options: dict | None = None) -> None:
    """Upload one post; never raises (the outcome is in the row)."""
    from clipmaker import oauth, tiktok, youtube

    with session_factory(engine)() as s:
        post = s.get(Post, post_id)
        owner, platform, title, privacy = post.owner, post.platform, post.title, post.privacy
    _set(engine, post_id, status="uploading")
    label = conn.PLATFORMS[platform]["label"]
    expired = (youtube.TokenExpired, tiktok.TokenExpired)
    try:
        if not Path(video).is_file():
            raise PostError("The clip file is gone (projects are deleted after a while).")
        for attempt in (1, 2):
            tokens = conn.tokens(engine, cipher, owner, platform)
            if tokens is None:
                raise PostError(f"The {label} connection was removed or can't be read; connect it again.")
            if attempt == 2:
                tokens = {**tokens, "expires_at": 0}  # the platform said 401: force a refresh
            tokens, changed = oauth.refresh(platform, tokens)
            if changed:
                conn.update_tokens(engine, cipher, owner, platform, tokens)
            try:
                remote_id, url = _upload(platform, tokens["access_token"], Path(video), title, description,
                                         privacy, options or {},
                                         lambda f: _set(engine, post_id, progress=min(f, 0.99)))
                break
            except expired:
                if attempt == 2:
                    raise
    except (PostError, oauth.OAuthError, youtube.UploadError, tiktok.UploadError) as exc:
        msg = str(exc)
        _set(engine, post_id, status="failed", error=msg[:1].upper() + msg[1:], finished_at=utcnow())
        return
    except Exception as exc:  # noqa: BLE001 - keep the server alive, show something useful
        _set(engine, post_id, status="failed", error=f"Unexpected error: {type(exc).__name__}",
             finished_at=utcnow())
        return
    _set(engine, post_id, status="done", progress=1.0, remote_id=remote_id[:64], url=url,
         finished_at=utcnow())


def start(engine, cipher, post_id: int, video: Path, description: str = "", options: dict | None = None) -> None:
    threading.Thread(target=run, args=(engine, cipher, post_id, video, description, options),
                     name=f"post-{post_id}", daemon=True).start()


def fail_interrupted(engine) -> int:
    """At server start: uploads that were running when the server stopped can't resume."""
    with session_factory(engine)() as s:
        n = s.execute(update(Post).where(Post.status.in_(("queued", "uploading")))
                      .values(status="failed", error="The server restarted during the upload. Please try again.",
                              finished_at=utcnow())).rowcount
        s.commit()
        return n


def for_clips(engine, owner: str, clip_ids: list[int]) -> dict[int, list[dict]]:
    """The owner's posts per clip, newest first, for the project page."""
    out: dict[int, list[dict]] = {}
    if not clip_ids:
        return out
    with session_factory(engine)() as s:
        for p in s.scalars(select(Post).where(Post.owner == owner, Post.clip_id.in_(clip_ids))
                           .order_by(Post.id.desc())):
            out.setdefault(p.clip_id, []).append(p.to_dict())
    return out
