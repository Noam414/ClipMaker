"""Platform links (YouTube, Twitch) through yt-dlp, with optional anti-bot settings (D-019).

YouTube often answers server/datacenter IPs with "Sign in to confirm you're not a bot".
Three optional, independent settings help yt-dlp past that; all come from the
environment and none is needed for the code to run:

- `CLIPMAKER_YTDLP_POT_URL`: base URL of a running bgutil PO-token HTTP provider
  (e.g. `http://127.0.0.1:4416`, the Docker image `brainicism/bgutil-ytdlp-pot-provider`).
  It needs the yt-dlp plugin `bgutil-ytdlp-pot-provider` installed next to yt-dlp.
- `CLIPMAKER_YTDLP_COOKIES`: path to a Netscape-format cookies.txt exported from an
  account the owner controls. It is copied per run, because yt-dlp rewrites the file.
- `CLIPMAKER_YTDLP_PROXY`: a proxy URL (`http://user:pass@host:port`, `socks5://…`).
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
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from clipmaker.fetch import MAX_BYTES, FetchError, limit_seconds, limit_text

PLATFORM_HOSTS = {
    "youtube": ("youtube.com", "youtu.be", "youtube-nocookie.com"),
    "twitch": ("twitch.tv",),
}
EXTRACTORS = ("youtube", "twitch")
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
    import re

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


@dataclass
class YtdlpConfig:
    pot_url: str | None = None
    cookies_file: Path | None = None
    proxy: str | None = None
    js_runtime: str | None = None
    extractors: tuple[str, ...] = EXTRACTORS
    extra_args: list[str] = field(default_factory=list)
    # YouTube clients to switch to when the default ones hit the bot check (D-062): from
    # datacenter IPs the `tv` and `web_embedded` clients are still served (web_embedded: HLS up
    # to 1080p with audio). "" turns the fallback off (CLIPMAKER_YTDLP_FALLBACK_CLIENTS).
    fallback_clients: str = "tv,web_embedded"
    retries: int = 2  # extra attempts after a transient failure (CLIPMAKER_YTDLP_RETRIES)
    retry_wait: float = 10.0  # seconds before the first retry; x3 for each next one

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
    text = "\n".join(keep)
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


def fetch_audio(url: str, dest_dir: Path, config: YtdlpConfig | None = None,
                max_bytes: int = MAX_BYTES, max_seconds: float | None = None) -> Path:
    """Download only the audio of a platform link into `dest_dir`; returns the file path.

    Raises FetchError with a user-safe message (bot check, private video, too long...).
    """
    max_seconds = limit_seconds(max_seconds)
    # Streams that are still live are refused (no live capture, D-041). The live status is
    # printed at the pre_process stage, which runs before the match filter, so a rejection
    # can be told apart from "too long".
    match = "!is_live" if max_seconds == float("inf") else f"duration <=? {int(max_seconds)} & !is_live"
    config = config or YtdlpConfig.from_env()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cookies_copy = None
    if config.cookies_file:
        if not config.cookies_file.is_file():
            raise FetchError("The configured cookies file is missing (CLIPMAKER_YTDLP_COOKIES).")
        cookies_copy = dest_dir / ".cookies.txt"
        shutil.copyfile(config.cookies_file, cookies_copy)
    cmd = [sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies_copy),
           "-f", AUDIO_FORMAT, "--max-filesize", str(max_bytes),
           "--match-filters", match,
           "--print", f"pre_process:{_LIVE_TAG}%(live_status)s",
           "-o", str(dest_dir / "audio.%(ext)s"), "--no-progress",
           "--print", "after_move:filepath", "--", url]
    try:
        proc = _run_ytdlp(cmd, config, "The download")
    finally:
        if cookies_copy:
            cookies_copy.unlink(missing_ok=True)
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
        info = probe(out)
    except Exception as exc:
        out.unlink(missing_ok=True)
        raise FetchError("The downloaded file isn't audio or video ffmpeg can read.") from exc
    if info.duration > max_seconds:
        out.unlink(missing_ok=True)
        raise FetchError(f"The video is too long (limit {limit_text(max_seconds)}).")
    return out


SECTION_PAD_S = 2.0
# Audio only when the site offers it; else YouTube's small 360p file (18), else the smallest
# file with sound (the fallback clients of D-062 serve only muxed HLS).
AUDIO_FORMAT = "bestaudio/18/worst"
SECTION_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b"


def fetch_section(url: str, start: float, end: float, dest: Path, config: YtdlpConfig | None = None,
                  max_bytes: int = MAX_BYTES) -> Path:
    """Download only [start, end) of a platform video (video + audio) into `dest` (.mp4).

    `--force-keyframes-at-cuts` makes the cut frame-accurate, so the file's t=0 is exactly
    `start` in the source (checked by PSNR against a local cut, D-020). Without it yt-dlp
    copies from the previous keyframe and the offset would be unknown.
    """
    config = config or YtdlpConfig.from_env()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cookies_copy = None
    if config.cookies_file:
        if not config.cookies_file.is_file():
            raise FetchError("The configured cookies file is missing (CLIPMAKER_YTDLP_COOKIES).")
        cookies_copy = dest.parent / f".{dest.stem}.cookies.txt"
        shutil.copyfile(config.cookies_file, cookies_copy)
    cmd = [sys.executable, "-m", "yt_dlp", *ytdlp_args(config, cookies_copy),
           "-f", SECTION_FORMAT, "--merge-output-format", "mp4", "--max-filesize", str(max_bytes),
           "--download-sections", f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts",
           "-o", str(dest.with_suffix("")) + ".%(ext)s", "--no-progress",
           "--print", "after_move:filepath", "--", url]
    try:
        proc = _run_ytdlp(cmd, config, "Downloading a clip's video")
    finally:
        if cookies_copy:
            cookies_copy.unlink(missing_ok=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines or not Path(lines[-1]).is_file():
        log.warning("yt-dlp section download failed (exit %s): %s", proc.returncode, stderr_digest(proc.stderr))
        raise FetchError(friendly_error(proc.stderr))
    return Path(lines[-1])


def section_source(url: str, dest_dir: Path, duration: float | None = None,
                   config: YtdlpConfig | None = None, pad: float = SECTION_PAD_S):
    """A `video_source` for run_pipeline: fetches each selected clip's range (+ `pad` s on
    both sides) and returns (local file, its start time in the source)."""
    dest_dir = Path(dest_dir)

    def source(clip: dict) -> tuple[Path, float]:
        a = max(0.0, float(clip["start"]) - pad)
        b = float(clip["end"]) + pad
        if duration:
            b = min(b, float(duration))
        return fetch_section(url, a, b, dest_dir / f"{clip['id']}_source.mp4", config), a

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
    """Metadata-only check of one real platform link (`clipmaker platform-check --probe`):
    no media is downloaded. `status` is "ok", "bot_check", "rate_limited" or "error"; the
    nightly agent runs it on a public link to see whether its IP hits YouTube's bot check."""
    import json
    import tempfile
    import time

    config = config or YtdlpConfig.from_env()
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
