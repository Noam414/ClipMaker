"""Platform links (YouTube, Twitch) through yt-dlp, with optional anti-bot settings (D-019).

YouTube often answers server/datacenter IPs with "Sign in to confirm you're not a bot".
Three optional, independent settings help yt-dlp past that; all come from the
environment and none is needed for the code to run:

- `CLIPMAKER_YTDLP_POT_URL`: base URL of a running bgutil PO-token HTTP provider
  (e.g. `http://127.0.0.1:4416`, the Docker image `brainicism/bgutil-ytdlp-pot-provider`).
  It needs the yt-dlp plugin `bgutil-ytdlp-pot-provider` installed next to yt-dlp.
- `CLIPMAKER_YTDLP_COOKIES`: path to a Netscape-format cookies.txt exported from an
  account the owner controls. It is copied per run, because yt-dlp rewrites the file.
- `CLIPMAKER_YTDLP_PROXY`: a proxy URL (`http://user:pass@host:port`), for YouTube only. `{session}`
  in it becomes a new ID per link, for services that pick the address by one (D-085).
- `CLIPMAKER_YTDLP_JS_RUNTIME`: JavaScript runtime yt-dlp uses for YouTube's player
  challenges (`deno`, yt-dlp's default, or `node`).

yt-dlp runs as a separate process (`python -m yt_dlp`): the GPL-3.0 PO-token plugin is
loaded by yt-dlp only, never imported by ClipMaker. Only the YouTube and Twitch
extractors are enabled, so a platform link can't be used to make the server fetch
arbitrary hosts (the generic extractor stays off unless a caller asks for it in tests).
"""
from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from clipmaker.fetch import MAX_BYTES, FetchError, limit_seconds, limit_text

PLATFORM_HOSTS = {
    "youtube": ("youtube.com", "youtu.be", "youtube-nocookie.com"),
    "twitch": ("twitch.tv",),
}
# yt-dlp matches these against full extractor names: a bare "twitch" matches none of them, which
# refused every Twitch link until 2026-12-24 (D-078)
EXTRACTORS = ("youtube", "twitch:vod", "twitch:clips")
POT_PLUGIN_MODULE = "yt_dlp_plugins.extractor.getpot_bgutil_http"
TIMEOUT_S = 30 * 60
log = logging.getLogger(__name__)

LIVE_NOW_MESSAGE = ("This stream is still live. Wait until it ends, then paste the link to the "
                    "recording (the past broadcast / VOD).")
LIVE_UPCOMING_MESSAGE = ("This stream or premiere hasn't started yet. Wait until it has ended, "
                         "then paste the link to the recording.")
_LIVE_TAG = "clipmaker-live-status:"

# yt-dlp error text -> message that is safe and useful to show users.
_ERRORS = (
    (("sign in to confirm your age", "age-restricted", "inappropriate for some users"),
     "This video is age-restricted, so it can't be imported without signing in. Upload the file instead."),
    (("confirm you're not a bot", "confirm you’re not a bot", "sign in to confirm"),
     "YouTube is blocking downloads from this server right now (bot check). "
     "Try again later, or upload the video file instead."),
    (("http error 429", "too many requests"),
     "The site is rate-limiting this server. Try again in a few minutes, or upload the file instead."),
    (("private video", "members-only", "join this channel"),
     "This video is private or members-only, so it can't be imported. Upload the file instead."),
    (("video unavailable", "this video has been removed", "does not exist"),
     "The video is unavailable (removed, region-locked or a wrong link)."),
    (("this live event will begin", "premieres in", "premiere will begin", "is_upcoming"),
     LIVE_UPCOMING_MESSAGE),
    (("is offline", "the channel is not currently live"),
     "The stream is offline. Use a link to a past broadcast (VOD) or a clip."),
    (("http error 500", "http error 502", "http error 503", "http error 504"),
     "The site had a server error. Try again in a few minutes, or upload the file instead."),
    (("unable to connect to proxy", "proxyerror", "tunnel connection failed"),
     "The download proxy isn't reachable. Check CLIPMAKER_YTDLP_PROXY."),
)


def platform_of(url: str) -> str | None:
    """'youtube' or 'twitch' for links to those sites, else None."""
    host = (urllib.parse.urlsplit(str(url)).hostname or "").lower()
    for name, domains in PLATFORM_HOSTS.items():
        if any(host == d or host.endswith("." + d) for d in domains):
            return name
    return None


_VIDEO_PATHS = {
    "youtube": (r"/shorts/[\w-]+", r"/live/[\w-]+", r"/embed/[\w-]+"),
    "twitch": (r"/videos/\d+", r"/[\w-]+/clip/[\w-]+"),
}


def platform_link_ok(url: str) -> bool:
    """True for a link to one video/VOD/clip (not a channel, playlist or search page)."""
    parts = urllib.parse.urlsplit(str(url))
    host, path = (parts.hostname or "").lower(), parts.path.rstrip("/") or "/"
    name = platform_of(url)
    if name == "youtube":
        if host.endswith("youtu.be"):
            return re.fullmatch(r"/[\w-]{6,}", path) is not None
        if path == "/watch":
            return bool(urllib.parse.parse_qs(parts.query).get("v"))
        return any(re.fullmatch(p, path) for p in _VIDEO_PATHS["youtube"])
    if name == "twitch":
        if host == "clips.twitch.tv":
            return re.fullmatch(r"/[\w-]+", path) is not None
        return any(re.fullmatch(p, path) for p in _VIDEO_PATHS["twitch"])
    return False


SESSION = "{session}"
PROXY_SESSIONS = 4  # addresses of the proxy service to try for one link


@dataclass
class YtdlpConfig:
    pot_url: str | None = None
    cookies_file: Path | None = None
    proxy: str | None = None
    proxy_template: str | None = None  # `proxy` before its `{session}` was filled in
    js_runtime: str | None = None
    extractors: tuple[str, ...] = EXTRACTORS
    extra_args: list[str] = field(default_factory=list)
    # YouTube clients to switch to when the default ones hit the bot check (D-062): from
    # datacenter IPs the `tv` and `web_embedded` clients are still served (web_embedded: HLS up
    # to 1080p with audio). "" turns the fallback off (CLIPMAKER_YTDLP_FALLBACK_CLIENTS).
    fallback_clients: str = "tv,web_embedded"
    retries: int = 2  # extra attempts after a transient failure (CLIPMAKER_YTDLP_RETRIES)
    retry_wait: float = 10.0  # seconds before the first retry; x3 for each next one

    def for_link(self, url: str) -> "YtdlpConfig":
        """The config for one link (D-085). Only YouTube blocks servers, so only YouTube goes
        through the (paid) proxy. `{session}` in the proxy URL becomes an ID of this link's own,
        so that the proxy service keeps one address for it: YouTube's media URLs only work from
        the address that extracted them."""
        if self.proxy and platform_of(url) not in (None, "youtube"):
            return replace(self, proxy=None)
        return self.new_session()

    @property
    def rotating(self) -> bool:
        return SESSION in (self.proxy_template or "")

    def new_session(self) -> "YtdlpConfig":
        """The same config on another address of the proxy service, when it has any."""
        template = self.proxy_template or self.proxy
        if not template or SESSION not in template:
            return self
        return replace(self, proxy=template.replace(SESSION, secrets.token_hex(6)), proxy_template=template)

    @classmethod
    def from_env(cls, env=None) -> "YtdlpConfig":
        env = os.environ if env is None else env
        cookies = env.get("CLIPMAKER_YTDLP_COOKIES") or None
        return cls(
            pot_url=(env.get("CLIPMAKER_YTDLP_POT_URL") or None),
            cookies_file=Path(cookies) if cookies else None,
            proxy=(env.get("CLIPMAKER_YTDLP_PROXY") or None),
            js_runtime=(env.get("CLIPMAKER_YTDLP_JS_RUNTIME") or None),
            fallback_clients=env.get("CLIPMAKER_YTDLP_FALLBACK_CLIENTS", "tv,web_embedded").strip(),
            retries=max(0, int(env.get("CLIPMAKER_YTDLP_RETRIES") or 2)),
            retry_wait=max(0.0, float(env.get("CLIPMAKER_YTDLP_RETRY_WAIT") or 10)),
        )


def ytdlp_args(config: YtdlpConfig, cookies_copy: Path | None = None) -> list[str]:
    """The yt-dlp command-line options that the config turns on (no URL, no format)."""
    args = ["--no-playlist", "--no-cache-dir", "--socket-timeout", "30", "--retries", "3",
            "--use-extractors", ",".join(config.extractors)]
    if config.pot_url:
        args += ["--extractor-args", f"youtubepot-bgutilhttp:base_url={config.pot_url.rstrip('/')}"]
    if config.cookies_file:
        args += ["--cookies", str(cookies_copy or config.cookies_file)]
    if config.proxy:
        args += ["--proxy", config.proxy]
    if config.js_runtime:
        args += ["--js-runtimes", config.js_runtime]
    return args + list(config.extra_args)


def stderr_digest(stderr: str, limit: int = 3000) -> str:
    """yt-dlp's stderr for the log, without Python traceback frames (with --verbose they
    filled the whole tail and hid ffmpeg's own error lines and command line)."""
    keep = [ln for ln in stderr.splitlines()
            if ln.strip() and not ln.startswith("  ") and not ln.startswith("Traceback")]
    text = re.sub(r"://[^/@\s]+@", "://***@", "\n".join(keep))  # a proxy's user name and password
    return text if len(text) <= limit else text[:limit // 3] + "\n…\n" + text[-(2 * limit) // 3:]


# Failures worth another try after a pause: rate limits, server errors, network hiccups and
# the bot check (the PO-token provider hands out a fresh token on the next run).
# Private/removed/age-restricted/too-long are final.
_TRANSIENT = ("http error 429", "too many requests", "http error 500", "http error 502",
              "http error 503", "http error 504", "timed out", "connection reset",
              "temporarily unavailable", "remote end closed connection", "not a bot")
_FINAL = ("confirm your age", "private video", "members-only", "video unavailable",
          "has been removed", "does not exist", "is offline", "not currently live",
          "this live event will begin", "premieres in", "premiere will begin")


def is_transient(stderr: str) -> bool:
    text = (stderr or "").lower()
    return any(n in text for n in _TRANSIENT) and not any(n in text for n in _FINAL)


def is_bot_check(stderr: str) -> bool:
    text = (stderr or "").lower().replace("’", "'")
    return "not a bot" in text


def with_fallback_clients(cmd: list[str], config: "YtdlpConfig") -> list[str] | None:
    """`cmd` asking YouTube through the fallback player clients, or None when there's nothing
    to switch to (fallback off, or already in use)."""
    if not config.fallback_clients or any("player_client=" in a for a in cmd) or "--" not in cmd:
        return None
    i = len(cmd) - 1 - cmd[::-1].index("--")
    return cmd[:i] + ["--extractor-args", f"youtube:player_client={config.fallback_clients}"] + cmd[i:]


def _run_ytdlp(cmd: list[str], config: "YtdlpConfig", what: str) -> subprocess.CompletedProcess:
    """Run yt-dlp; retry transient failures `config.retries` times with growing pauses
    (`config.retry_wait` s, then 3x that, ...). Raises FetchError on a timeout.

    A bot check switches to the fallback YouTube clients at once (no pause, not counted as
    a retry); the rest of the run keeps using them (D-062)."""
    import time

    attempt = 0
    while True:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise FetchError(f"{what} took too long. Upload the file instead.") from exc
        if proc.returncode != 0 and is_bot_check(proc.stderr):
            switched = with_fallback_clients(cmd, config)
            if switched is not None:
                log.info("yt-dlp hit YouTube's bot check (%s); retrying with player clients %s",
                         what, config.fallback_clients)
                cmd = switched
                continue
        if proc.returncode == 0 or attempt == config.retries or not is_transient(proc.stderr):
            return proc
        wait = config.retry_wait * 3 ** attempt
        log.warning("yt-dlp failed (%s; transient, attempt %d of %d), retrying in %.0f s: %s",
                    what, attempt + 1, config.retries + 1, wait,
                    stderr_digest(proc.stderr, 600))
        time.sleep(wait)
        attempt += 1


def friendly_error(stderr: str) -> str:
    text = (stderr or "").lower()
    for needles, message in _ERRORS:
        if any(n in text for n in needles):
            return message
    return "Couldn't download this link. Upload the video file instead."


@dataclass
class LinkInfo:
    """One yt-dlp extraction of a link, reused for its captions, audio and every section (L1)."""
    path: Path  # yt-dlp's info JSON; signed URLs, so it is only kept while the job runs
    data: dict
    clients: str | None = None  # the fallback YouTube clients, when the default ones were blocked
    config: YtdlpConfig | None = None  # what extracted it; its URLs only work from the same address


def _target(url: str, info: LinkInfo | None) -> list[str]:
    """The end of a yt-dlp command: the link, or its saved extraction. When a saved URL no
    longer works (expired), yt-dlp extracts the link again by itself."""
    if info is None:
        return ["--", url]
    clients = ["--extractor-args", f"youtube:player_client={info.clients}"] if info.clients else []
    return [*clients, "--load-info-json", str(info.path), "--"]


@contextmanager
def _cookies(config: YtdlpConfig, copy: Path):
    """A private copy of the configured cookies file (yt-dlp rewrites it), or None."""
    if not config.cookies_file:
        yield None
        return
    if not config.cookies_file.is_file():
        raise FetchError("The configured cookies file is missing (CLIPMAKER_YTDLP_COOKIES).")
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config.cookies_file, copy)
    try:
        yield copy
    finally:
        copy.unlink(missing_ok=True)


def extract(url: str, dest_dir: Path, config: YtdlpConfig | None = None,
            max_seconds: float | None = None) -> LinkInfo:
    """Extract a platform link once, without downloading media. Raises FetchError for links
    that can't be imported (blocked, private, live, too long), like `fetch_audio`."""
    import json

    max_seconds = limit_seconds(max_seconds)
    config = (config or YtdlpConfig.from_env()).for_link(url)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(PROXY_SESSIONS if config.rotating else 1):
        if attempt:  # some of the service's addresses are blocked or slow too: take another
            log.info("trying the link from another proxy address (%d of %d)", attempt + 1, PROXY_SESSIONS)
            config = config.new_session()
        runs = replace(config, retries=0) if config.rotating else config  # a new address beats waiting
        with _cookies(config, dest_dir / ".extract.cookies.txt") as cookies:
            proc = _run_ytdlp([sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies), "--skip-download",
                               "-f", SECTION_FORMAT, "-J", "--", url], runs, "Reading the link")
        if proc.returncode == 0 or not (is_transient(proc.stderr) or "proxy" in proc.stderr.lower()):
            break
    try:
        data = json.loads(proc.stdout) if proc.returncode == 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        log.warning("yt-dlp extraction failed (exit %s): %s", proc.returncode, stderr_digest(proc.stderr))
        raise FetchError(friendly_error(proc.stderr))
    if data.get("live_status") == "is_live" or data.get("is_live"):
        raise FetchError(LIVE_NOW_MESSAGE)
    if data.get("live_status") == "is_upcoming":
        raise FetchError(LIVE_UPCOMING_MESSAGE)
    if (data.get("duration") or 0) > max_seconds:
        raise FetchError(f"The video is too long (limit {limit_text(max_seconds)}).")
    path = dest_dir / ".link.info.json"
    path.touch(mode=0o600)
    path.write_text(proc.stdout, encoding="utf-8")
    used = next((a.split("player_client=", 1)[1] for a in proc.args if "youtube:player_client=" in a), None)
    return LinkInfo(path, data, used, config)


def fetch_subtitles(info: LinkInfo, kind: str, key: str, dest_dir: Path,
                    config: YtdlpConfig | None = None) -> Path:
    """One caption track (`ytcaptions.pick_track`) of an extracted link as a json3 file."""
    config = replace(config or info.config or YtdlpConfig.from_env(), retries=0)  # the audio path is the retry
    dest_dir = Path(dest_dir)
    with _cookies(config, dest_dir / ".captions.cookies.txt") as cookies:
        proc = _run_ytdlp([sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies), "--skip-download",
                           "--write-subs" if kind == "uploaded" else "--write-auto-subs",
                           "--sub-langs", re.escape(key), "--sub-format", "json3", "--no-progress",
                           "-o", str(dest_dir / "captions"), *_target("", info)], config, "Reading the captions")
    out = dest_dir / f"captions.{key}.json3"
    if proc.returncode != 0 or not out.is_file():
        raise FetchError(f"no captions file: {stderr_digest(proc.stderr, 400)}")
    return out


def fetch_audio(url: str, dest_dir: Path, config: YtdlpConfig | None = None,
                max_bytes: int = MAX_BYTES, max_seconds: float | None = None,
                info: LinkInfo | None = None) -> Path:
    """Download only the audio of a platform link into `dest_dir`; returns the file path.
    `info` is the link's saved extraction (`extract`), which saves extracting it again.

    Raises FetchError with a user-safe message (bot check, private video, too long...).
    """
    max_seconds = limit_seconds(max_seconds)
    # Streams that are still live are refused (no live capture, D-041). The live status is
    # printed at the pre_process stage, which runs before the match filter, so a rejection
    # can be told apart from "too long".
    match = "!is_live" if max_seconds == float("inf") else f"duration <=? {int(max_seconds)} & !is_live"
    config = config or (info.config if info else None) or YtdlpConfig.from_env().for_link(url)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with _cookies(config, dest_dir / ".cookies.txt") as cookies:
        proc = _run_ytdlp([sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies),
                           "-f", AUDIO_FORMAT, "--max-filesize", str(max_bytes),
                           "--match-filters", match,
                           "--print", f"pre_process:{_LIVE_TAG}%(live_status)s",
                           "-o", str(dest_dir / "audio.%(ext)s"), "--no-progress",
                           "--print", "after_move:filepath", *_target(url, info)], config, "The download")
    if proc.returncode != 0:
        log.warning("yt-dlp audio download failed (exit %s): %s", proc.returncode, stderr_digest(proc.stderr))
        raise FetchError(friendly_error(proc.stderr))
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    status = next((ln[len(_LIVE_TAG):] for ln in lines if ln.startswith(_LIVE_TAG)), "")
    lines = [ln for ln in lines if not ln.startswith(_LIVE_TAG)]
    if status == "is_live":
        for ln in lines:  # nothing should have been written; never keep a partial capture
            if Path(ln).is_file():
                Path(ln).unlink(missing_ok=True)
        raise FetchError(LIVE_NOW_MESSAGE)
    if status == "is_upcoming":
        raise FetchError(LIVE_UPCOMING_MESSAGE)
    if not lines or not Path(lines[-1]).is_file():
        # yt-dlp skips (exit 0, no file) when a match filter or the size limit rejects it
        if "does not pass filter" in proc.stdout + proc.stderr:
            raise FetchError(f"The video is too long (limit {limit_text(max_seconds)}).")
        if "larger than max-filesize" in (proc.stdout + proc.stderr).lower():
            raise FetchError(f"The file is too big (limit {max_bytes // 1024 ** 2} MB).")
        raise FetchError(friendly_error(proc.stderr))
    out = Path(lines[-1])
    # the site may not report a duration up front, so check the file itself too
    from clipmaker.media import probe
    try:
        media = probe(out)
    except Exception as exc:
        out.unlink(missing_ok=True)
        raise FetchError("The downloaded file isn't audio or video ffmpeg can read.") from exc
    if media.duration > max_seconds:
        out.unlink(missing_ok=True)
        raise FetchError(f"The video is too long (limit {limit_text(max_seconds)}).")
    return out


SECTION_PAD_S = 2.0
# Audio only when the site offers it; else YouTube's small 360p file (18), else the smallest
# file with sound (the fallback clients of D-062 serve only muxed HLS).
AUDIO_FORMAT = "bestaudio/18/worst"
SECTION_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b"


def fetch_section(url: str, start: float, end: float, dest: Path, config: YtdlpConfig | None = None,
                  max_bytes: int = MAX_BYTES, info: LinkInfo | None = None) -> Path:
    """Download only [start, end) of a platform video (video + audio) into `dest` (.mp4).

    `--force-keyframes-at-cuts` makes the cut frame-accurate, so the file's t=0 is exactly
    `start` in the source (checked by PSNR against a local cut, D-020). Without it yt-dlp
    copies from the previous keyframe and the offset would be unknown.
    """
    config = config or (info.config if info else None) or YtdlpConfig.from_env().for_link(url)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _cookies(config, dest.parent / f".{dest.stem}.cookies.txt") as cookies:
        proc = _run_ytdlp([sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies),
                           "-f", SECTION_FORMAT, "--merge-output-format", "mp4", "--max-filesize", str(max_bytes),
                           "--download-sections", f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts",
                           "-o", str(dest.with_suffix("")) + ".%(ext)s", "--no-progress",
                           "--print", "after_move:filepath", *_target(url, info)],
                          config, "Downloading a clip's video")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines or not Path(lines[-1]).is_file():
        log.warning("yt-dlp section download failed (exit %s): %s", proc.returncode, stderr_digest(proc.stderr))
        raise FetchError(friendly_error(proc.stderr))
    return Path(lines[-1])


COPY_TIMEOUT_S = 60
EARLIER_STARTS_S = (0.0, 3.0, 6.0)
LATE_VIDEO = "the video doesn't start at 0"
MAX_OFFSET_S = 0.04  # one frame at 25 fps
_COPY_PROTOCOLS = ("https", "http", "m3u8", "m3u8_native")


def _copy_formats(info: LinkInfo) -> list[dict]:
    """The formats a section is copied from: yt-dlp's choice, except that a plain-https video
    stream is swapped for the same encoding served as HLS. YouTube slows down long https
    reads (20 s for 38 s of video, against 4 s from HLS)."""
    formats = list(info.data.get("requested_formats") or [info.data])
    video = formats[0]
    if len(formats) > 1 and video.get("protocol") == "https":
        same = [f for f in info.data.get("formats") or [] if f.get("protocol") == "m3u8_native" and f.get("url")
                and all(f.get(k) == video.get(k) for k in ("vcodec", "width", "height"))
                and abs((f.get("fps") or 0) - (video.get("fps") or 0)) < 1]
        formats[:1] = same[:1] or [video]
    return formats


def copy_section(info: LinkInfo, start: float, end: float, dest: Path, config: YtdlpConfig | None = None,
                 max_bytes: int = MAX_BYTES, audio: Path | None = None) -> tuple[Path, float] | None:
    """[start, end) of the link's video as a stream copy from its extracted URLs (L2, D-077),
    in seconds and with no re-encode: (file, the source time of its t=0). The cut is exact:
    ffmpeg copies from the previous keyframe and marks the frames before the start as not
    shown (MP4 edit list). Every file is checked (`section_problem`; `audio` is the source's
    whole audio when the job has it). An HLS seek sometimes lands one segment late; then a
    slightly earlier start is tried. None = use `fetch_section`."""
    config = config or info.config or YtdlpConfig.from_env()
    formats = _copy_formats(info)
    if not all(f.get("url") and f.get("protocol") in _COPY_PROTOCOLS for f in formats):
        return None
    if config.proxy and not config.proxy.startswith("http://"):
        return None  # ffmpeg only speaks to HTTP proxies
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    problem = None
    for earlier in EARLIER_STARTS_S:
        a = max(0.0, start - earlier)
        copy = _copy_twitch if is_twitch(info) else _copy_range
        problem = copy(formats, a, end, dest, config, max_bytes) or section_problem(dest, a, end, audio)
        if problem is None:
            return dest, a
        if problem != LATE_VIDEO or a == 0:
            break
    log.warning("copying a clip's section failed (%s); downloading it through yt-dlp", problem)
    dest.unlink(missing_ok=True)
    return None


def _copy_range(formats: list[dict], start: float, end: float, dest: Path, config: YtdlpConfig,
                max_bytes: int) -> str | None:
    """Run the copy; the reason when it failed."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    for f in formats:
        headers = "".join(f"{k}: {v}\r\n" for k, v in (f.get("http_headers") or {}).items())
        cmd += ["-protocol_whitelist", "http,https,httpproxy,tls,tcp,crypto", "-rw_timeout", "30000000"]
        cmd += ["-headers", headers] if headers else []
        cmd += ["-http_proxy", config.proxy] if config.proxy else []
        cmd += ["-ss", f"{start:.3f}", "-i", f["url"]]
    cmd += ["-map", "0:v:0", "-map", f"{len(formats) - 1}:a:0", "-t", f"{end - start:.3f}",
            "-c", "copy", "-fs", str(max_bytes), "-movflags", "+faststart", str(dest)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COPY_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "timed out"
    if proc.returncode != 0 or "failed to open segment" in proc.stderr.lower():
        # signed URLs never go to the log
        return "ffmpeg: " + re.sub(r"https?://\S+", "<url>", stderr_digest(proc.stderr, 400))
    return None


def is_twitch(info: LinkInfo | None) -> bool:
    """A Twitch VOD (HLS). Twitch clips are plain MP4 files and need nothing special."""
    return bool(info and str(info.data.get("extractor") or "").startswith("twitch")
                and info.data.get("protocol") == "m3u8_native")


def _copy_twitch(formats: list[dict], start: float, end: float, dest: Path, config: YtdlpConfig,
                 max_bytes: int) -> str | None:
    """Twitch VODs: ffmpeg can't seek in their playlists, so our own HLS reader does (D-079)."""
    from clipmaker import hls

    if config.proxy:
        return "the HLS reader doesn't use CLIPMAKER_YTDLP_PROXY"
    try:
        hls.copy_section(formats[0]["url"], start, end, dest, max_bytes)
    except (FetchError, OSError, subprocess.TimeoutExpired) as exc:
        return re.sub(r"https?://\S+", "<url>", str(exc))
    return None


def section_problem(path: Path, start: float, end: float, audio: Path | None = None) -> str | None:
    """Why a copied section can't be trusted, or None: both streams there, starting at 0 and
    long enough, and (with the source's `audio`) at the right place to within a frame."""
    import json

    proc = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
                          capture_output=True, text=True)
    streams = {s.get("codec_type"): s for s in json.loads(proc.stdout or "{}").get("streams", [])}
    if not {"video", "audio"} <= set(streams):
        return "a stream is missing"
    for kind in ("video", "audio"):
        if abs(float(streams[kind].get("start_time") or 0)) > 0.1:
            return LATE_VIDEO if kind == "video" else "the audio doesn't start at 0"
        if float(streams[kind].get("duration") or 0) < end - start - 0.5:
            return f"the {kind} is too short"
    if audio is not None:
        offset = audio_offset(path, audio, start, end)
        if offset is None or abs(offset) > MAX_OFFSET_S:
            return "its place in the source can't be checked" if offset is None else f"it is off by {offset:+.3f} s"
    return None


def audio_offset(section: Path, audio: Path, start: float, end: float, reach: float = 1.0) -> float | None:
    """Seconds by which `section` (cut at `start`) lags the source's `audio`, by
    cross-correlation; None when there's no clear match (silence, different sound)."""
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE, load_audio_range

    length = min(20.0, end - start - 2 * reach)
    if length < 2.0:
        return None
    a, _ = load_audio_range(section, reach, reach + length)
    b, _ = load_audio_range(audio, start, start + length + 2 * reach)
    if len(a) < SAMPLE_RATE or len(b) <= len(a):
        return None
    n = 1 << (len(a) + len(b)).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[:len(b) - len(a) + 1]
    peak = int(np.argmax(corr))
    energy = np.sqrt(float((a ** 2).sum()) * float((b[peak:peak + len(a)] ** 2).sum()))
    if energy <= 1e-6 or corr[peak] / energy < 0.6:  # different encodes of the same sound: ~0.95+
        return None
    return reach - peak / SAMPLE_RATE


def section_source(url: str, dest_dir: Path, duration: float | None = None,
                   config: YtdlpConfig | None = None, pad: float = SECTION_PAD_S,
                   info: LinkInfo | None = None, audio: Path | None = None):
    """A `video_source` for run_pipeline: fetches each selected clip's range (+ `pad` s on
    both sides) and returns (local file, its start time in the source). With the link's
    `info` it is copied straight from the extracted URLs when possible (`copy_section`)."""
    dest_dir = Path(dest_dir)
    config = config or (info.config if info else None) or YtdlpConfig.from_env().for_link(url)

    def source(clip: dict) -> tuple[Path, float]:
        a = max(0.0, float(clip["start"]) - pad)
        b = float(clip["end"]) + pad
        if duration:
            b = min(b, float(duration))
        dest = dest_dir / f"{clip['id']}_source.mp4"
        copied = copy_section(info, a, b, dest, config, audio=audio) if info else None
        if copied is None and is_twitch(info) and not config.proxy:
            from clipmaker import hls  # yt-dlp's section download would read the VOD to its end

            return hls.fetch_section(info.data["url"], a, b, dest), a
        return copied or (fetch_section(url, a, b, dest, config, info=info), a)

    return source


def diagnose(config: YtdlpConfig | None = None) -> dict:
    """What anti-bot help is configured and working (for `clipmaker platform-check`)."""
    import importlib.util

    config = config or YtdlpConfig.from_env()
    report = {"yt_dlp": importlib.util.find_spec("yt_dlp") is not None,
              "pot_plugin": False, "pot_server": None, "cookies": None, "proxy": bool(config.proxy),
              "js_runtime": config.js_runtime or "deno",
              "js_runtime_found": shutil.which(config.js_runtime or "deno") is not None}
    try:
        report["pot_plugin"] = importlib.util.find_spec(POT_PLUGIN_MODULE) is not None
    except ModuleNotFoundError:
        pass
    if report["yt_dlp"]:
        from yt_dlp.version import __version__
        report["yt_dlp_version"] = __version__
    if config.pot_url:
        try:
            with urllib.request.urlopen(config.pot_url.rstrip("/") + "/ping", timeout=5) as resp:
                report["pot_server"] = resp.status == 200
        except OSError:
            report["pot_server"] = False
    if config.cookies_file:
        report["cookies"] = config.cookies_file.is_file()
    return report


def probe(url: str, config: YtdlpConfig | None = None, timeout: float = 120) -> dict:
    """`_probe_once`, from up to PROXY_SESSIONS addresses of a proxy service, like `extract`."""
    config = (config or YtdlpConfig.from_env()).for_link(url)
    for attempt in range(PROXY_SESSIONS if config.rotating else 1):
        report = _probe_once(url, config.new_session() if attempt else config, timeout)
        if config.proxy:
            report["proxy_addresses_tried"] = attempt + 1
        if report["status"] == "ok":
            break
    return report


def _probe_once(url: str, config: YtdlpConfig, timeout: float) -> dict:
    """Metadata-only check of one real platform link (`clipmaker platform-check --probe`):
    no media is downloaded. `status` is "ok", "bot_check", "rate_limited" or "error"; the
    nightly agent runs it on a public link to see whether its IP hits YouTube's bot check."""
    import json
    import tempfile
    import time

    report: dict = {"url": url, "status": "error", "seconds": None}
    with tempfile.TemporaryDirectory(prefix="clipmaker-probe-") as tmp:
        cookies_copy = None
        if config.cookies_file and config.cookies_file.is_file():
            cookies_copy = Path(tmp) / "cookies.txt"  # yt-dlp may rewrite it; keep the owner's
            shutil.copyfile(config.cookies_file, cookies_copy)
        cmd = [sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies_copy), "--skip-download",
               "--print", "%(.{duration,live_status,extractor_key,format_id})j", "--", url]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            switched = with_fallback_clients(cmd, config) if proc.returncode and is_bot_check(proc.stderr) else None
            if switched is not None:  # the same switch a real download makes (D-062)
                report["default_clients"] = "bot_check"
                report["clients"] = config.fallback_clients
                proc = subprocess.run(switched, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            report.update(status="error", message="timed out")
            return report
        report["seconds"] = round(time.monotonic() - t0, 1)
    text = (proc.stderr or "").lower()
    if proc.returncode == 0:
        try:
            report.update(json.loads(proc.stdout.strip().splitlines()[-1]))
            report["status"] = "ok"
        except (ValueError, IndexError):
            report["message"] = "yt-dlp printed no metadata"
        return report
    if "not a bot" in text or "not a bot" in text.replace("’", "'"):
        report["status"] = "bot_check"
    elif "429" in text or "too many requests" in text:
        report["status"] = "rate_limited"
    report["message"] = friendly_error(proc.stderr)
    return report
