"""FastAPI application: API + server-rendered pages."""
from __future__ import annotations

import os
import re
import secrets
import shutil
import zipfile
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from urllib.parse import quote

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from sqlalchemy import func, select

from clipmaker import __version__
from clipmaker.brand import (FONT_SUFFIXES, LOGO_SUFFIXES, MAX_FONT_BYTES, MAX_LOGO_BYTES, BrandError,
                             normalize_brand, read_visitor_brand, snapshot_brand, visitor_brand_dir,
                             write_visitor_brand)
from clipmaker.config import Settings, get_settings
from clipmaker.db import make_engine, ping
from clipmaker.refine import available as refine_available
from clipmaker.highlights import PART_LABELS, reasons
from clipmaker.jobs import Runner, Worker, default_runner, enqueue, is_edit_job, main_job, project_dir, want_clip
from clipmaker.store import Clip, Job, Project, User, init_db, session_factory, utcnow

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
TEMPLATES.env.globals.update(clip_reasons=reasons, part_labels=PART_LABELS)
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
CHUNK = 1024 * 1024



def _render_options(layout: str = "single", caption_style: str = "bold", emoji: bool = False,
                    aspect: str = "9:16", thorough: bool = False, accurate: bool | None = None,
                    clip_length: str = "auto", clean: bool = False) -> dict:
    """Job options chosen on the home page (layout D-032, caption style, colour emoji D-033,
    aspect ratio D-034, "thorough" = no pre-scan for long inputs D-045); defaults add nothing,
    so the job runs with the pipeline's own defaults."""
    from clipmaker.captions import STYLES
    from clipmaker.pipeline import LAYOUTS
    from clipmaker.render import ASPECTS
    from clipmaker.segment import CLIP_LENGTHS

    if layout not in LAYOUTS:
        raise HTTPException(400, f"layout must be one of {list(LAYOUTS)}")
    if caption_style not in STYLES:
        raise HTTPException(400, f"caption_style must be one of {sorted(STYLES)}")
    opts: dict = {"layout": layout} if layout != "single" else {}
    if caption_style != "bold":
        opts["caption_style"] = caption_style
    if emoji:
        opts["emoji"] = True
    if aspect not in ASPECTS:
        raise HTTPException(400, f"aspect must be one of {list(ASPECTS)}")
    if aspect != "9:16":
        opts["aspect"] = aspect
    if clip_length not in CLIP_LENGTHS:
        raise HTTPException(400, f"clip_length must be one of {list(CLIP_LENGTHS)}")
    if clip_length != "auto":  # D-089
        opts["clip_length"] = clip_length
    if clean:  # D-093
        opts["clean"] = True
    if thorough:
        opts["thorough"] = True
    if accurate:  # D-050: re-transcribe the chosen clips with faster-whisper (refine pass, D-049)
        from clipmaker.refine import available
        if not available():
            raise HTTPException(400, "Accurate captions aren't installed on this server.")
        opts["refine"] = True
    elif accurate is False:  # on by default where installed (D-064); the user turned it off
        opts["refine"] = False
    return opts

def _safe_name(name: str) -> str:
    stem = re.sub(r"[^\w.\- ]+", "_", Path(name or "video").name, flags=re.UNICODE).strip(" .")
    return stem[:200] or "video"


def create_app(settings: Settings | None = None, runner: Runner = default_runner) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    Session = session_factory(engine)
    worker = Worker(engine, settings.data_dir, runner)
    from clipmaker.cleanup import Janitor, has_room, retention_hours

    janitor = Janitor(engine, settings.data_dir)
    max_upload = int(os.environ.get("CLIPMAKER_MAX_UPLOAD_MB", "4096")) * CHUNK

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.worker:
            from clipmaker.posting import fail_interrupted

            fail_interrupted(engine)  # uploads cut off by a restart can't resume (D-058)
            worker.start()
            if janitor.enabled():
                janitor.start()
        yield
        janitor.stop()
        worker.stop()

    app = FastAPI(title="ClipMaker", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.worker = worker
    app.state.janitor = janitor
    from clipmaker import posting

    app.state.post_runner = posting.start  # tests swap in posting.run (synchronous)
    # Design 2 "Confetti" (D-039): its stylesheet and self-hosted fonts (no font CDN).
    app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

    from clipmaker import visitor as vis

    key = vis.secret_key(settings.data_dir)

    from clipmaker import accounts as acc

    from clipmaker import connections as conn

    cipher = conn.fernet(settings.data_dir)  # social-account tokens at rest (D-056)
    app.state.token_cipher = cipher
    throttle = acc.LoginThrottle()
    app.state.login_throttle = throttle
    open_paths = ("/login", "/logout", "/api/health")

    def _session_user(request: Request) -> tuple[str, bool] | None:
        """(user name, is admin) if the session cookie is valid for a user that still exists."""
        parts = acc.session_user(request.cookies.get(acc.COOKIE))
        if parts is None:
            return None
        with Session() as s:
            user = s.scalar(select(User).where(User.username == parts[0]))
        if user is None or not acc.check_session(key, request.cookies.get(acc.COOKIE), user.password_hash):
            return None
        return user.username, bool(user.is_admin)

    @app.middleware("http")
    async def visitor_cookie(request: Request, call_next):
        request.state.user = None
        request.state.is_admin = False
        if acc.auth_enabled():
            path = request.url.path
            found = await run_in_threadpool(_session_user, request)
            user = found[0] if found else None
            if user is None and not (path in open_paths or path.startswith("/static/")):
                if path.startswith(("/api/", "/media/")) or path.endswith(".zip"):
                    return JSONResponse({"detail": "Please sign in."}, status_code=401)
                nxt = path + (f"?{request.url.query}" if request.url.query else "")
                return RedirectResponse(f"/login?next={quote(nxt, safe='')}", status_code=303)
            if user is not None:
                request.state.user = user
                request.state.is_admin = found[1]
                request.state.visitor = acc.owner_id(user)
                return await call_next(request)
        vid = vis.verify(key, request.cookies.get(vis.COOKIE))
        fresh = vid is None
        request.state.visitor = vid or vis.new_id()
        response = await call_next(request)
        if fresh:
            response.set_cookie(vis.COOKIE, vis.sign(key, request.state.visitor), max_age=vis.MAX_AGE,
                                httponly=True, samesite="lax", secure=request.url.scheme == "https")
        return response

    def _ip(request: Request) -> str:
        return request.client.host if request.client else ""

    def _own(s, project_id: int, request: Request) -> Project:
        """The project, or 404 if it doesn't exist or (private mode) belongs to another visitor."""
        p = s.get(Project, project_id)
        if p is None or (vis.private_mode() and p.owner != request.state.visitor):
            raise HTTPException(404, "no such project")
        return p

    def _who(request: Request):
        who = Project.owner == request.state.visitor
        ip = _ip(request)
        if ip and request.state.user is None:  # signed-in users may share an office IP
            who = who | (Project.client_ip == ip)
        return who

    def _clips_used(s, who, since) -> int:
        """Clips made in the last 24 h, plus the share still held by queued or running jobs
        (each job may make up to its `clip_cap`; once it finishes only its real clips count)."""
        pids = select(Project.id).where(Project.created_at >= since, who)
        used = s.scalar(select(func.count()).select_from(Clip).where(Clip.project_id.in_(pids))) or 0
        for job in s.scalars(select(Job).where(Job.project_id.in_(pids), Job.status.in_(("queued", "running")))):
            cap = int((job.options or {}).get("clip_cap") or 0)
            if cap:
                made = s.scalar(select(func.count()).select_from(Clip).where(Clip.job_id == job.id)) or 0
                used += max(0, cap - made)
        return used

    def _clips_left(request: Request) -> int | None:
        """Clips this visitor may still make today, or None when there is no clip limit."""
        limit = vis.daily_clips()
        if limit <= 0:
            return None
        with Session() as s:
            return max(0, limit - _clips_used(s, _who(request), utcnow() - timedelta(hours=24)))

    def _check_limit(request: Request) -> dict:
        """Raises 429 when a daily limit is used up; else the options that cap the new job."""
        limit = vis.daily_limit()
        if limit > 0:
            since = utcnow() - timedelta(hours=24)
            with Session() as s:
                used = s.scalar(select(func.count()).select_from(Project).where(
                    Project.created_at >= since, _who(request)))
            if used >= limit:
                raise HTTPException(429, f"You've reached today's limit of {limit} videos. "
                                         "Please come back tomorrow.")
        left = _clips_left(request)
        if left is None:
            return {}
        if left <= 0:
            raise HTTPException(429, f"You've used today's {vis.daily_clips()} free clips. If a video is "
                                     "still being processed, its unused clips come back when it finishes. "
                                     "Otherwise, please come back tomorrow.")
        return {"clip_cap": left}

    def _need_room() -> None:
        if not has_room(engine, settings.data_dir):
            raise HTTPException(503, "The server is full right now. Please try again in a few hours.")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "database": ping(engine)}

    def _visitor_kit(request: Request, wanted: bool) -> dict:
        if not wanted:
            return {}
        kit = read_visitor_brand(settings.data_dir, request.state.visitor)
        if not kit:
            raise HTTPException(400, "Save a brand kit first, or untick “Use my brand kit”.")
        (visitor_brand_dir(settings.data_dir, request.state.visitor) / "brand.json").touch()  # in use
        return kit

    def _brand_opts(kit: dict, pid: int) -> dict:
        return {"brand": snapshot_brand(kit, project_dir(settings.data_dir, pid) / "brand")} if kit else {}

    def _public_kit(kit: dict) -> dict:
        return {k: (Path(v).name if k in ("logo", "font_file") else v) for k, v in kit.items()}

    @app.get("/api/brand")
    def get_brand(request: Request) -> dict:
        return {"brand": _public_kit(read_visitor_brand(settings.data_dir, request.state.visitor))}

    @app.post("/api/brand")
    def save_brand(request: Request, colour: str = Form(""), text_colour: str = Form(""),
                   logo_position: str = Form("top-right"), logo: UploadFile | None = File(None),
                   font: UploadFile | None = File(None), remove_logo: bool = Form(False),
                   remove_font: bool = Form(False)) -> dict:
        """Save (replace) this visitor's brand kit. Files left empty keep the saved ones."""
        d = visitor_brand_dir(settings.data_dir, request.state.visitor)
        old = read_visitor_brand(settings.data_dir, request.state.visitor)
        kit: dict = {"colour": colour.strip() or None, "text_colour": text_colour.strip() or None}
        if old.get("logo") and not remove_logo:
            kit["logo"] = old["logo"]
        if old.get("font_file") and not remove_font:
            kit["font_file"] = old["font_file"]
        staged = []
        for up, key, exts, cap, stem in ((logo, "logo", LOGO_SUFFIXES, MAX_LOGO_BYTES, "logo"),
                                         (font, "font_file", FONT_SUFFIXES, MAX_FONT_BYTES, "font")):
            if up is None or not up.filename:
                continue
            ext = Path(up.filename).suffix.lower()
            if ext not in exts:
                raise HTTPException(400, f"The {stem} must be a {' or '.join(exts)} file.")
            data = up.file.read(cap + 1)
            if len(data) > cap:
                raise HTTPException(413, f"The {stem} file is too large (max {cap // (1024 * 1024)} MB).")
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f"upload-{stem}{ext}"
            tmp.write_bytes(data)
            staged.append((tmp, d / f"{stem}-{secrets.token_hex(4)}{ext}"))
            kit[key] = str(tmp)
        if kit.get("logo"):
            kit["logo_position"] = logo_position
        try:
            normalize_brand({k: v for k, v in kit.items() if v})
        except BrandError as exc:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
            raise HTTPException(400, str(exc)) from None
        for tmp, final in staged:
            tmp.replace(final)
            kit = {k: (str(final) if v == str(tmp) else v) for k, v in kit.items()}
        saved = write_visitor_brand(settings.data_dir, request.state.visitor,
                                    {k: v for k, v in kit.items() if v})
        return {"brand": _public_kit(saved)}

    @app.delete("/api/brand")
    def delete_brand(request: Request) -> dict:
        shutil.rmtree(visitor_brand_dir(settings.data_dir, request.state.visitor), ignore_errors=True)
        return {"brand": {}}

    @app.post("/api/projects", status_code=201)
    def upload(request: Request, file: UploadFile = File(...), layout: str = Form("single"),
               caption_style: str = Form("bold"), emoji: bool = Form(False), clean: bool = Form(False),
               aspect: str = Form("9:16"), brand: bool = Form(False),
               thorough: bool = Form(False), accurate: bool | None = Form(None),
               clip_length: str = Form("auto")) -> dict:
        layout_opts = _render_options(layout, caption_style, emoji, aspect, thorough, accurate, clip_length, clean)
        kit = _visitor_kit(request, brand)
        name = _safe_name(file.filename or "video.mp4")
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(400, f"unsupported file type {ext or '(none)'}; use one of {sorted(VIDEO_EXTS)}")
        cap = _check_limit(request)
        _need_room()
        with Session() as s:
            project = Project(name=Path(name).stem, source_file=f"source{ext}",
                              owner=request.state.visitor, client_ip=_ip(request))
            s.add(project)
            s.commit()
            pid = project.id
        pdir = project_dir(settings.data_dir, pid)
        pdir.mkdir(parents=True, exist_ok=True)
        size = 0
        with open(pdir / f"source{ext}", "wb") as out:
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > max_upload:
                    out.close()
                    shutil.rmtree(pdir, ignore_errors=True)
                    with Session() as s:
                        s.delete(s.get(Project, pid))
                        s.commit()
                    raise HTTPException(413, "file too large")
                out.write(chunk)
        job = enqueue(engine, pid, {**layout_opts, **_brand_opts(kit, pid), **cap})
        return {"project_id": pid, "job_id": job.id, "name": Path(name).stem, "bytes": size, **cap}

    @app.post("/api/projects/link", status_code=201)
    def import_link(request: Request, url: str = Body(...), rights: bool = Body(False),
                    layout: str = Body("single"), caption_style: str = Body("bold"),
                    emoji: bool = Body(False), clean: bool = Body(False), aspect: str = Body("9:16"), brand: bool = Body(False),
                    thorough: bool = Body(False), accurate: bool | None = Body(None),
                    clip_length: str = Body("auto")) -> dict:
        layout_opts = _render_options(layout, caption_style, emoji, aspect, thorough, accurate, clip_length, clean)
        kit = _visitor_kit(request, brand)
        from clipmaker.fetch import FetchError, check_url, filename_from_url, is_url
        from clipmaker.platforms import platform_link_ok, platform_of

        url = url.strip()
        if not is_url(url):
            raise HTTPException(400, "Paste a link that starts with http:// or https://.")
        cap = _check_limit(request)
        _need_room()
        who = {"owner": request.state.visitor, "client_ip": _ip(request)}
        platform = platform_of(url)
        if platform:
            if not rights:
                raise HTTPException(400, "Tick “I own this video or have the rights to use it” "
                                         "to import a YouTube or Twitch link.")
            if not platform_link_ok(url):
                raise HTTPException(400, "This doesn't look like a link to one video or VOD. "
                                         "Paste the link of a single video, VOD or clip.")
            with Session() as s:
                project = Project(name=f"{platform.title()} video", source_file="download/audio", **who)
                s.add(project)
                s.commit()
                pid = project.id
            project_dir(settings.data_dir, pid).mkdir(parents=True, exist_ok=True)
            job = enqueue(engine, pid, {"source_url": url, "rights_confirmed": True, **layout_opts,
                                        **_brand_opts(kit, pid), **cap})
            return {"project_id": pid, "job_id": job.id, "name": f"{platform.title()} video", **cap}
        try:
            check_url(url)  # fail fast; the download re-checks every redirect
        except FetchError as exc:
            raise HTTPException(400, str(exc)) from exc
        from clipmaker.hls import is_hls

        name = filename_from_url(url)
        ext = Path(name).suffix.lower() if Path(name).suffix.lower() in VIDEO_EXTS else ".mp4"
        source_file = f"source{ext}"
        if is_hls(url):  # sections mode: only the audio is stored as the project's source
            name, source_file = "HLS stream", "download/audio.m4a"
        with Session() as s:
            project = Project(name=Path(name).stem, source_file=source_file, **who)
            s.add(project)
            s.commit()
            pid = project.id
        project_dir(settings.data_dir, pid).mkdir(parents=True, exist_ok=True)
        job = enqueue(engine, pid, {"source_url": url, **layout_opts, **_brand_opts(kit, pid), **cap})
        return {"project_id": pid, "job_id": job.id, "name": Path(name).stem, **cap}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: int, request: Request) -> dict:
        with Session() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise HTTPException(404, "no such job")
            _own(s, job.project_id, request)
            ready = s.scalar(select(func.count()).select_from(Clip).where(Clip.job_id == job_id))
            extra = {"clips_ready": ready or 0}
            if job.status == "queued":  # jobs that will run before this one
                extra["queue_ahead"] = s.scalar(select(func.count()).select_from(Job).where(
                    (Job.status == "running") | ((Job.status == "queued") & (Job.id < job.id)))) or 0
            return job.to_dict() | extra

    @app.get("/api/projects/{project_id}")
    def project_detail(project_id: int, request: Request) -> dict:
        with Session() as s:
            p = _own(s, project_id, request)
            return {"id": p.id, "name": p.name, "created_at": p.created_at.isoformat(),
                    "jobs": [j.to_dict() for j in p.jobs],
                    "clips": [c.to_dict() | {"url": f"/media/{p.id}/{c.file}" if c.file else None}
                              for c in p.clips]}

    @app.post("/api/clips/{clip_id}/first", status_code=202)
    def clip_first(clip_id: int, request: Request) -> dict:
        """The visitor wants this clip's file: make it before the others (D-087)."""
        with Session() as s:
            clip = s.get(Clip, clip_id)
            if clip is None:
                raise HTTPException(404, "no such clip")
            _own(s, clip.project_id, request)
            job_id, key, ready = clip.job_id, clip.key, bool(clip.file)
            running = s.get(Job, job_id).status == "running"
        if not ready and not running:
            raise HTTPException(409, "This clip isn't being made any more.")
        if not ready:
            want_clip(engine, job_id, key)
        return {"clip_id": clip_id, "ready": ready}

    @app.post("/api/clips/{clip_id}/edit", status_code=202)
    def edit_clip(clip_id: int, request: Request, start: float | None = Body(None),
                  end: float | None = Body(None), text: str | None = Body(None),
                  title: str | None = Body(None)) -> dict:
        """Queue a re-render of one clip with new caption text, title and/or trim (M5, D-031)."""
        from clipmaker.edit import EditError, check_trim, edit_bounds

        with Session() as s:
            clip = s.get(Clip, clip_id)
            if clip is None:
                raise HTTPException(404, "no such clip")
            p = _own(s, clip.project_id, request)
            job = main_job(p)
            if job is None or job.status != "done" or clip.job_id != job.id:
                raise HTTPException(409, "Clips can be edited once processing has finished.")
            edits = [j for j in p.jobs if is_edit_job(j)]
            if any(j.status in ("queued", "running") and j.options["edit"]["clip_row"] == clip_id
                   for j in edits):
                raise HTTPException(409, "This clip is already being re-rendered.")
            limit = int(os.environ.get("CLIPMAKER_MAX_EDITS", "0") or 0)
            if limit > 0 and len(edits) >= limit:
                raise HTTPException(429, f"This project has reached its limit of {limit} edits.")
            data, source_file, pid = dict(clip.data or {}), p.source_file, p.id
        if text is not None and not text.strip():
            raise HTTPException(400, "The caption text is empty.")
        if text is not None and len(text) > 5000 or title is not None and len(title) > 500:
            raise HTTPException(400, "The text is too long.")
        try:
            lo, hi = edit_bounds(project_dir(settings.data_dir, pid), data, source_file)
            check_trim(data["start"] if start is None else start,
                       data["end"] if end is None else end, lo, hi)
        except EditError as exc:
            raise HTTPException(400, str(exc)) from None
        edit = {"clip_row": clip_id, "start": start, "end": end, "text": text, "title": title}
        job = enqueue(engine, pid, {"edit": edit})
        return {"job_id": job.id, "clip_id": clip_id, "bounds": [lo, hi]}

    @app.post("/api/clips/{clip_id}/post/{platform}", status_code=202)
    def post_clip(clip_id: int, platform: str, request: Request, title: str = Body(""),
                  description: str = Body(""), privacy: str = Body("private"),
                  allow_comments: bool = Body(True)) -> dict:
        """Post a finished clip to the signed-in user's connected channel (M8 part 2, D-058)."""
        if request.state.user is None:
            raise HTTPException(401, "Sign in to post clips to your accounts.")
        if len(title) > 500 or len(description) > 5000:
            raise HTTPException(400, "The text is too long.")
        with Session() as s:
            clip = s.get(Clip, clip_id)
            if clip is None:
                raise HTTPException(404, "no such clip")
            p = _own(s, clip.project_id, request)
            if p.owner != request.state.visitor:
                raise HTTPException(404, "no such clip")
            job = main_job(p)
            if job is None or job.status != "done" or clip.job_id != job.id or not clip.file:
                raise HTTPException(409, "Clips can be posted once processing has finished.")
            if any(is_edit_job(j) and j.status in ("queued", "running") and j.options["edit"]["clip_row"] == clip_id
                   for j in p.jobs):
                raise HTTPException(409, "Wait until this clip has been re-rendered.")
            video = project_dir(settings.data_dir, p.id) / clip.file
            title = title.strip() or clip.title or p.name
            options = {"duration_s": max(0.0, clip.end - clip.start), "allow_comments": allow_comments}
        try:
            post_id = posting.create(engine, cipher, request.state.visitor, clip_id, platform, title, privacy)
        except posting.PostError as exc:
            raise HTTPException(exc.status, str(exc)) from None
        app.state.post_runner(engine, cipher, post_id, video, description, options)
        return {"post_id": post_id}

    @app.get("/api/connections/tiktok/creator")
    def tiktok_creator(request: Request) -> dict:
        """What TikTok lets this creator post right now (D-061): the post box asks before showing choices."""
        from clipmaker import oauth, tiktok

        if request.state.user is None:
            raise HTTPException(401, "Sign in to post clips to your accounts.")
        owner = request.state.visitor
        tokens = conn.tokens(engine, cipher, owner, "tiktok")
        if tokens is None:
            raise HTTPException(409, "Connect your TikTok account on the Account page first.")
        try:
            for attempt in (1, 2):
                if attempt == 2:
                    tokens = {**tokens, "expires_at": 0}
                tokens, changed = oauth.refresh("tiktok", tokens)
                if changed:
                    conn.update_tokens(engine, cipher, owner, "tiktok", tokens)
                try:
                    info = tiktok.creator_info(tokens["access_token"])
                    break
                except tiktok.TokenExpired:
                    if attempt == 2:
                        raise
        except (oauth.OAuthError, tiktok.UploadError) as exc:
            msg = str(exc)
            raise HTTPException(502, msg[:1].upper() + msg[1:]) from None
        return {"nickname": info.nickname, "comment_disabled": info.comment_disabled,
                "max_duration_s": info.max_duration_s,
                "privacy": [{"value": tiktok.PRIVACY_SHORT[o], "label": tiktok.PRIVACY_LABELS[o]}
                            for o in info.privacy_options]}

    @app.get("/api/posts/{post_id}")
    def post_status(post_id: int, request: Request) -> dict:
        from clipmaker.store import Post

        with Session() as s:
            post = s.get(Post, post_id)
            if post is None or post.owner != request.state.visitor:
                raise HTTPException(404, "no such post")
            return post.to_dict()

    def _download_name(project_id: int, suffix: str) -> str:
        with Session() as s:
            p = s.get(Project, project_id)
            base = p.name if p else f"project-{project_id}"
        return f"{base}_{suffix}"

    @app.get("/media/{project_id}/clips/{name}")
    def media(project_id: int, name: str, request: Request, download: bool = False):
        if not re.fullmatch(r"[\w\-]+\.mp4", name):
            raise HTTPException(404)
        if vis.private_mode():
            with Session() as s:
                _own(s, project_id, request)
        path = project_dir(settings.data_dir, project_id) / "clips" / name
        if not path.is_file():
            raise HTTPException(404)
        if download:
            return FileResponse(path, media_type="video/mp4", filename=_download_name(project_id, name))
        return FileResponse(path, media_type="video/mp4")

    @app.get("/media/{project_id}/preview/{clip_id}")
    def preview_media(project_id: int, clip_id: int, request: Request):
        """The video a clip is cut from, for the in-page preview while its MP4 renders (D-069)."""
        with Session() as s:
            p = _own(s, project_id, request)
            clip = s.get(Clip, clip_id)
            if clip is None or clip.project_id != project_id or not (clip.data or {}).get("preview"):
                raise HTTPException(404)
            pdir = project_dir(settings.data_dir, project_id)
            path = (pdir / "sections" / f"{clip.key}_source.mp4" if "source_offset" in clip.data
                    else pdir / p.source_file)
        if not path.is_file():
            raise HTTPException(404)
        # .mov is served as MP4 (the same container family; browsers refuse video/quicktime)
        webm = path.suffix.lower() in (".webm", ".mkv")
        return FileResponse(path, media_type="video/webm" if webm else "video/mp4")

    @app.get("/projects/{project_id}/clips.zip")
    def download_all(project_id: int, request: Request):
        with Session() as s:
            p = _own(s, project_id, request)
            job = main_job(p)
            files = [c.file for c in sorted(p.clips, key=lambda c: -c.score)
                     if c.file and job is not None and c.job_id == job.id]
        pdir = project_dir(settings.data_dir, project_id)
        files = [f for f in files if (pdir / f).is_file()]
        if not files:
            raise HTTPException(404, "no clips to download")
        out = pdir / "clips.zip"
        tmp = out.with_suffix(".zip.part")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:  # MP4 is already compressed
            for rank, f in enumerate(files, 1):
                zf.write(pdir / f, arcname=f"{rank:02d}_{Path(f).name}")
            if (pdir / "clips" / "clips.json").is_file():
                zf.write(pdir / "clips" / "clips.json", arcname="clips.json")
        tmp.replace(out)
        return FileResponse(out, media_type="application/zip", filename=_download_name(project_id, "clips.zip"))

    @app.get("/projects/{project_id}", response_class=HTMLResponse)
    def project_page(request: Request, project_id: int):
        with Session() as s:
            p = _own(s, project_id, request)
            job = main_job(p)
            clips = sorted((c for c in p.clips if job is None or c.job_id == job.id),
                           key=lambda c: -c.score)
            keep = retention_hours()
            left = (p.created_at + timedelta(hours=keep) - utcnow()).total_seconds() if keep > 0 else 0
            delete_in = (f"{int(left // 3600)} h" if left >= 3600 else f"{max(1, int(left // 60))} min") if keep else ""
            editing = {j.options["edit"]["clip_row"]: j.id for j in p.jobs
                       if is_edit_job(j) and j.status in ("queued", "running")}
            youtube = tiktok = None
            if request.state.user is not None and p.owner == request.state.visitor:
                linked = {c.platform: c for c in conn.statuses(engine, cipher, request.state.visitor)
                          if c.connected and not c.broken}
                youtube, tiktok = linked.get("youtube"), linked.get("tiktok")
            posts = (posting.for_clips(engine, request.state.visitor, [c.id for c in clips])
                     if youtube or tiktok else {})
            return TEMPLATES.TemplateResponse(request, "project.html",
                                              {"project": p, "job": job, "clips": clips, "editing": editing,
                                               "keep_hours": keep, "delete_in": delete_in,
                                               "youtube": youtube, "tiktok": tiktok, "posts": posts})

    def _safe_next(nxt: str) -> str:
        # Only same-site paths: "/x" but never "//evil.example" or "/\\evil".
        return nxt if nxt.startswith("/") and not nxt.startswith(("//", "/\\")) else "/"

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "/"):
        if not acc.auth_enabled():
            return RedirectResponse("/", status_code=303)
        return TEMPLATES.TemplateResponse(request, "login.html", {"next": _safe_next(next), "error": ""})

    @app.post("/login")
    def login(request: Request, username: str = Form(""), password: str = Form(""), next: str = Form("/")):
        if not acc.auth_enabled():
            return RedirectResponse("/", status_code=303)
        ip = _ip(request)
        nxt = _safe_next(next)
        if throttle.blocked(ip):
            return TEMPLATES.TemplateResponse(request, "login.html", {
                "next": nxt, "error": "Too many attempts. Please wait 15 minutes."}, status_code=429)
        name = (username or "").strip().lower()
        with Session() as s:
            user = s.scalar(select(User).where(User.username == name)) if acc.USERNAME_RE.match(name) else None
        if user is None:
            acc.dummy_verify(password)
        if user is None or not acc.verify_password(password, user.password_hash):
            throttle.fail(ip)
            return TEMPLATES.TemplateResponse(request, "login.html", {
                "next": nxt, "error": "Wrong user name or password."}, status_code=401)
        throttle.reset(ip)
        response = RedirectResponse(nxt, status_code=303)
        response.set_cookie(acc.COOKIE, acc.make_session(key, user.username, user.password_hash),
                            max_age=int(acc.session_days() * 86400), httponly=True, samesite="lax",
                            secure=request.url.scheme == "https")
        return response

    @app.post("/logout")
    def logout() -> RedirectResponse:
        response = RedirectResponse("/login" if acc.auth_enabled() else "/", status_code=303)
        response.delete_cookie(acc.COOKIE)
        return response

    def _signed_in(request: Request) -> str:
        if not acc.auth_enabled() or not request.state.user:
            raise HTTPException(404, "Sign-in is off on this server.")
        return request.state.user

    def _account_page(request: Request, message: str = "", error: str = "", status_code: int = 200):
        users = []
        if request.state.is_admin:
            with Session() as s:
                users = [{"name": u.username, "admin": u.is_admin, "since": u.created_at.date().isoformat()}
                         for u in s.scalars(select(User).order_by(User.username))]
        return TEMPLATES.TemplateResponse(request, "account.html", {
            "users": users, "message": message, "error": error, "min_password": acc.MIN_PASSWORD,
            "connections": conn.statuses(engine, cipher, request.state.visitor)},
            status_code=status_code)

    @app.get("/account", response_class=HTMLResponse)
    def account(request: Request):
        _signed_in(request)
        return _account_page(request)

    @app.post("/account/password", response_class=HTMLResponse)
    def change_password(request: Request, current: str = Form(""), new: str = Form(""), again: str = Form("")):
        name = _signed_in(request)
        with Session() as s:
            user = s.scalar(select(User).where(User.username == name))
            if not acc.verify_password(current, user.password_hash):
                return _account_page(request, error="Your current password is wrong.", status_code=400)
            if new != again:
                return _account_page(request, error="The new passwords don't match.", status_code=400)
            try:
                acc.check_password_rules(new)
            except ValueError as exc:
                return _account_page(request, error=str(exc).capitalize() + ".", status_code=400)
            user.password_hash = acc.hash_password(new)
            s.commit()
            fresh = acc.make_session(key, name, user.password_hash)
        # Other browsers are signed out (their cookie is bound to the old hash); this one stays in.
        response = _account_page(request, message="Password changed. Your other devices are signed out.")
        response.set_cookie(acc.COOKIE, fresh, max_age=int(acc.session_days() * 86400), httponly=True,
                            samesite="lax", secure=request.url.scheme == "https")
        return response

    @app.post("/account/connections/{platform}/disconnect", response_class=HTMLResponse)
    def disconnect_platform(request: Request, platform: str):
        _signed_in(request)
        if platform not in conn.PLATFORMS:
            raise HTTPException(404, "unknown platform")
        from clipmaker import oauth

        stored = conn.tokens(engine, cipher, request.state.visitor, platform)
        oauth.revoke(platform, stored)
        removed = conn.disconnect(engine, request.state.visitor, platform)
        label = conn.PLATFORMS[platform]["label"]
        return _account_page(request, message=f"Disconnected {label}. ClipMaker no longer keeps its keys."
                             if removed else f"{label} was not connected.")

    @app.get("/account/connections/{platform}/connect")
    def connect_platform(request: Request, platform: str):
        from clipmaker import oauth

        _signed_in(request)
        if platform not in conn.PLATFORMS or not oauth.configured(platform):
            raise HTTPException(404, "Connecting this platform is not set up on this server.")
        state, verifier = oauth.new_state()
        response = RedirectResponse(oauth.authorize_url(platform, str(request.base_url), state, verifier),
                                    status_code=303)
        response.set_cookie(oauth.STATE_COOKIE, oauth.pack_cookie(state, verifier), max_age=oauth.STATE_MAX_AGE,
                            httponly=True, samesite="lax", secure=request.url.scheme == "https",
                            path=f"/account/connections/{platform}/")
        return response

    @app.get("/account/connections/{platform}/callback", response_class=HTMLResponse)
    def connect_callback(request: Request, platform: str, code: str = "", state: str = "", error: str = ""):
        from clipmaker import oauth

        _signed_in(request)
        if platform not in conn.PLATFORMS or not oauth.configured(platform):
            raise HTTPException(404, "Connecting this platform is not set up on this server.")
        label = conn.PLATFORMS[platform]["label"]
        saved = oauth.unpack_cookie(request.cookies.get(oauth.STATE_COOKIE))
        if error:
            response = _account_page(request, error=f"{label} was not connected (you cancelled or it refused).",
                                     status_code=400)
        elif saved is None or not state or not secrets.compare_digest(saved[0], state) or not code:
            response = _account_page(request, error=f"Connecting {label} expired. Please try again.",
                                     status_code=400)
        else:
            try:
                account, tokens = oauth.finish(platform, str(request.base_url), code, saved[1])
            except oauth.OAuthError as exc:
                response = _account_page(request, error=f"Connecting {label} failed: {exc}.", status_code=502)
            else:
                conn.save(engine, cipher, request.state.visitor, platform, account, tokens)
                response = _account_page(request, message=f"Connected {label}: {account}.")
        response.delete_cookie(oauth.STATE_COOKIE, path=f"/account/connections/{platform}/")
        return response

    def _need_admin(request: Request) -> None:
        _signed_in(request)
        if not request.state.is_admin:
            raise HTTPException(403, "Only admins can manage users.")

    @app.post("/account/users", response_class=HTMLResponse)
    def admin_add_user(request: Request, username: str = Form(""), password: str = Form(""),
                       admin: bool = Form(False)):
        _need_admin(request)
        try:
            name = acc.add_user(engine, username, password, admin=admin)
        except ValueError as exc:
            return _account_page(request, error=str(exc).capitalize() + ".", status_code=400)
        return _account_page(request, message=f"Added {name}. Give them their password yourself.")

    @app.post("/account/users/{username}/delete", response_class=HTMLResponse)
    def admin_remove_user(request: Request, username: str):
        _need_admin(request)
        if username == request.state.user:
            return _account_page(request, error="You can't remove yourself.", status_code=400)
        try:
            acc.remove_user(engine, username)
        except ValueError as exc:
            return _account_page(request, error=str(exc).capitalize() + ".", status_code=404)
        return _account_page(request, message=f"Removed {username}. Their videos are deleted with the usual clean-up.")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        with Session() as s:
            q = select(Project).order_by(Project.id.desc()).limit(20)
            if vis.private_mode():  # a public server shows each visitor only their own projects
                q = q.where(Project.owner == request.state.visitor)
            projects = s.scalars(q).all()
            recent = [{"id": p.id, "name": p.name, "status": main_job(p).status if main_job(p) else "-",
                       "clips": len(p.clips)} for p in projects]
        return TEMPLATES.TemplateResponse(request, "index.html", {"version": __version__, "recent": recent,
                                                                "accurate_available": refine_available(),
                                                                "clips_left": _clips_left(request),
                                                                "clips_daily": vis.daily_clips()})

    return app
