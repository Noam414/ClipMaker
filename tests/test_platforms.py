"""Platform-link fetcher (yt-dlp) against a local fake site; youtube.com is blocked in the VM."""
import http.server
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from clipmaker import platforms
from clipmaker.fetch import FetchError
from clipmaker.platforms import (YtdlpConfig, diagnose, fetch_audio, friendly_error, platform_of,
                                 stderr_digest,
                                 ytdlp_args)

pytest.importorskip("yt_dlp")


@pytest.mark.parametrize("url,name", [
    ("https://www.youtube.com/watch?v=abc", "youtube"), ("https://youtu.be/abc", "youtube"),
    ("https://m.youtube.com/shorts/abc", "youtube"), ("https://www.twitch.tv/videos/123", "twitch"),
    ("https://clips.twitch.tv/Name", "twitch"), ("https://notyoutube.com/watch", None),
    ("https://youtube.com.evil.example/watch", None), ("https://cdn.example.com/a.mp4", None),
])
def test_platform_of(url, name):
    assert platform_of(url) == name


def test_config_from_env_and_args(tmp_path):
    env = {"CLIPMAKER_YTDLP_POT_URL": "http://127.0.0.1:4416/", "CLIPMAKER_YTDLP_COOKIES": "/c/cookies.txt",
           "CLIPMAKER_YTDLP_PROXY": "socks5://p:1080", "CLIPMAKER_YTDLP_JS_RUNTIME": "node"}
    cfg = YtdlpConfig.from_env(env)
    args = ytdlp_args(cfg, cookies_copy=tmp_path / "copy.txt")
    joined = " ".join(args)
    assert "--extractor-args youtubepot-bgutilhttp:base_url=http://127.0.0.1:4416" in joined
    assert f"--cookies {tmp_path / 'copy.txt'}" in joined  # the copy, never the owner's file
    assert "--proxy socks5://p:1080" in joined and "--js-runtimes node" in joined
    assert "--use-extractors youtube,twitch:vod,twitch:clips" in joined


def test_defaults_add_nothing_optional():
    args = ytdlp_args(YtdlpConfig.from_env({}))
    assert not {"--cookies", "--proxy", "--extractor-args", "--js-runtimes"} & set(args)


def test_installed_ytdlp_knows_every_option():
    help_text = subprocess.run([sys.executable, "-m", "yt_dlp", "--help"], capture_output=True,
                               text=True, check=True).stdout
    cfg = YtdlpConfig(pot_url="http://x", cookies_file=Path("c"), proxy="http://p", js_runtime="node")
    for opt in [a for a in ytdlp_args(cfg) if a.startswith("--")] + ["--match-filters", "--max-filesize"]:
        assert opt in help_text, opt


@pytest.mark.parametrize("stderr,needle", [
    ("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you’re not a bot. Use --cookies-from-browser "
     "or --cookies for the authentication.", "bot check"),
    ("ERROR: [youtube] x: Sign in to confirm you're not a bot. This helps protect our community.", "bot check"),
    ("ERROR: unable to download webpage: HTTP Error 429: Too Many Requests", "rate-limiting"),
    ("ERROR: [youtube] x: Private video. Sign in if you've been granted access", "private"),
    ("ERROR: [youtube] x: Video unavailable. This video has been removed by the uploader", "unavailable"),
    ("ERROR: [twitch:stream] somebody: The channel is not currently live", "offline"),
    ("ERROR: [youtube] x: Sign in to confirm your age. This video may be inappropriate", "age-restricted"),
    ("ERROR: something new and strange", "Upload the video file"),
])
def test_friendly_errors(stderr, needle):
    assert needle in friendly_error(stderr)


class _FakeSite(http.server.BaseHTTPRequestHandler):
    """Serves /talk.m4a; also acts as a plain HTTP proxy (absolute-URL requests)."""
    body = b""
    seen: list = []
    fail_next = 0  # answer this many requests with `fail_code` first (a flaky or blocking site)
    fail_code = 503

    def do_GET(self):
        type(self).seen.append({"path": self.path, "cookie": self.headers.get("Cookie", "")})
        if type(self).fail_next > 0:
            type(self).fail_next -= 1
            self.send_error(type(self).fail_code)
            return
        if self.path.endswith("/live.m3u8"):
            # a live HLS playlist: segments, no #EXT-X-ENDLIST (yt-dlp then reports is_live)
            body = (b"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:7\n"
                    b"#EXTINF:4.0,\nseg7.ts\n#EXTINF:4.0,\nseg8.ts\n")
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.apple.mpegurl")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.path.endswith("/talk.m4a"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/mp4")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def fake_site(tmp_path_factory):
    audio = tmp_path_factory.mktemp("site") / "talk.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:a", "aac", str(audio)], check=True)
    _FakeSite.body = audio.read_bytes()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeSite)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _local_config(**kw):
    # the generic extractor is off in production; tests turn it on to reach the fake site
    return YtdlpConfig(extractors=("generic",), **kw)


def test_fetch_audio_with_cookies_and_proxy(fake_site, tmp_path, monkeypatch):
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    cookies = tmp_path / "cookies.txt"
    original = "# Netscape HTTP Cookie File\n127.0.0.1\tFALSE\t/\tFALSE\t2147483647\tSID\towner-session\n"
    cookies.write_text(original)
    _FakeSite.seen.clear()
    out = fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job",
                      _local_config(cookies_file=cookies, proxy=fake_site))
    assert out.is_file() and out.stat().st_size == len(_FakeSite.body)
    media = [r for r in _FakeSite.seen if r["path"].endswith("/talk.m4a")]
    assert media and all(r["path"].startswith("http://") for r in media)  # went through the proxy
    assert any("SID=owner-session" in r["cookie"] for r in media)  # cookies were sent
    assert cookies.read_text() == original  # the owner's file is untouched
    assert not (tmp_path / "job" / ".cookies.txt").exists()  # the per-run copy is removed


def test_fetch_audio_too_long(fake_site, tmp_path):
    with pytest.raises(FetchError, match="too long"):
        fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job", _local_config(), max_seconds=1)


def test_missing_cookies_file(tmp_path):
    with pytest.raises(FetchError, match="cookies file"):
        fetch_audio("https://www.youtube.com/watch?v=x", tmp_path, YtdlpConfig(cookies_file=tmp_path / "no.txt"))


def test_platform_extractors_refuse_other_hosts(fake_site, tmp_path):
    # with the production extractor list, a non-platform link is not fetched at all
    _FakeSite.seen.clear()
    with pytest.raises(FetchError):
        fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job", YtdlpConfig())
    assert _FakeSite.seen == []


def test_diagnose_reports_settings(tmp_path):
    report = diagnose(YtdlpConfig(pot_url="http://127.0.0.1:9", cookies_file=tmp_path / "none.txt"))
    assert report["yt_dlp"] is True and report["pot_server"] is False and report["cookies"] is False


def test_platform_check_cli(monkeypatch, tmp_path, capsys):
    from clipmaker.cli import main
    monkeypatch.setenv("CLIPMAKER_YTDLP_COOKIES", str(tmp_path / "missing.txt"))
    assert main(["platform-check"]) == 1
    assert "missing file" in capsys.readouterr().err


@pytest.mark.parametrize("url,ok", [
    ("https://www.youtube.com/watch?v=abc", True), ("https://youtu.be/dQw4w9WgXcQ", True),
    ("https://www.youtube.com/shorts/abc", True), ("https://www.youtube.com/@chan", False),
    ("https://www.youtube.com/playlist?list=x", False), ("https://www.youtube.com/watch", False),
    ("https://www.twitch.tv/videos/123", True), ("https://www.twitch.tv/user/clip/Abc-1", True),
    ("https://clips.twitch.tv/Name", True), ("https://www.twitch.tv/user", False),
    ("https://cdn.example.com/a.mp4", False),
])
def test_platform_link_ok(url, ok):
    from clipmaker.platforms import platform_link_ok

    assert platform_link_ok(url) is ok


def test_cli_platform_link_needs_rights(tmp_path, capsys):
    from clipmaker.cli import main

    assert main(["https://youtu.be/abcdefg", "--out", str(tmp_path)]) == 2
    assert "--rights" in capsys.readouterr().err
    assert main(["https://www.twitch.tv/someone", "--rights", "--out", str(tmp_path)]) == 2
    assert "single video" in capsys.readouterr().err


def test_stderr_digest_drops_traceback_keeps_ffmpeg_lines():
    err = ("[debug] ffmpeg command line: ffmpeg -ss 1 -i http://x\n"
           "[in#0] Error opening input: Invalid data found when processing input\n"
           "Traceback (most recent call last):\n"
           + '  File "/x/yt_dlp/YoutubeDL.py", line 1, in f\n    f()\n' * 200
           + "ERROR: ffmpeg exited with code 183\n")
    out = stderr_digest(err)
    assert "File \"" not in out and len(out) < 1000
    assert "ffmpeg command line" in out and "Invalid data" in out and "code 183" in out
    long = "\n".join(f"line {i}" for i in range(5000))
    d = stderr_digest(long)
    assert len(d) < 3100 and d.startswith("line 0") and d.endswith("line 4999")


def test_transient_failure_is_retried_then_succeeds(fake_site, tmp_path, caplog):
    _FakeSite.fail_next, _FakeSite.fail_code = 3, 503  # each yt-dlp run fails on its first request
    try:
        out = fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job",
                          _local_config(retries=5, retry_wait=0))
    finally:
        left, _FakeSite.fail_next = _FakeSite.fail_next, 0
    assert out.is_file() and left == 0
    assert "retrying" in caplog.text


def test_permanent_failure_is_not_retried(fake_site, tmp_path):
    _FakeSite.fail_next, _FakeSite.fail_code = 100, 404
    _FakeSite.seen.clear()
    try:
        with pytest.raises(FetchError, match="Upload the"):
            fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job", _local_config(retries=3, retry_wait=0))
    finally:
        _FakeSite.fail_next, _FakeSite.fail_code = 0, 503
    assert len(_FakeSite.seen) <= 3  # one yt-dlp run, no repeats


def test_retries_give_up_with_a_clear_message(fake_site, tmp_path):
    _FakeSite.fail_next, _FakeSite.fail_code = 1000, 429
    try:
        with pytest.raises(FetchError, match="rate-limiting"):
            fetch_audio(f"{fake_site}/talk.m4a", tmp_path / "job", _local_config(retries=1, retry_wait=0))
    finally:
        _FakeSite.fail_next, _FakeSite.fail_code = 0, 503


@pytest.mark.parametrize("stderr,transient", [
    ("ERROR: [youtube] x: Sign in to confirm you’re not a bot", True),
    ("ERROR: unable to download video data: HTTP Error 503: Service Unavailable", True),
    ("ERROR: [youtube] x: Sign in to confirm your age", False),
    ("ERROR: [youtube] x: Private video. Sign in if you've been granted access", False),
    ("ERROR: [youtube] x: Video unavailable", False),
])
def test_is_transient(stderr, transient):
    from clipmaker.platforms import is_transient

    assert is_transient(stderr) is transient


def test_still_live_stream_is_refused_with_a_clear_message(fake_site, tmp_path):
    from clipmaker.platforms import LIVE_NOW_MESSAGE

    _FakeSite.seen.clear()
    with pytest.raises(FetchError) as err:
        fetch_audio(f"{fake_site}/live.m3u8", tmp_path / "job", _local_config(retries=0))
    assert str(err.value) == LIVE_NOW_MESSAGE
    assert not any(p["path"].endswith(".ts") for p in _FakeSite.seen)  # nothing was captured
    assert not list((tmp_path / "job").glob("audio*"))


def test_still_live_without_a_length_limit(fake_site, tmp_path):
    from clipmaker.platforms import LIVE_NOW_MESSAGE

    with pytest.raises(FetchError, match="still live"):
        fetch_audio(f"{fake_site}/live.m3u8", tmp_path / "job", _local_config(retries=0),
                    max_seconds=float("inf"))
    assert LIVE_NOW_MESSAGE.startswith("This stream is still live")


@pytest.mark.parametrize("stderr", ["ERROR: [youtube] abc: This live event will begin in 3 hours.",
                                    "ERROR: [youtube] abc: Premieres in 20 minutes"])
def test_upcoming_stream_message_and_no_retry(stderr):
    from clipmaker.platforms import LIVE_UPCOMING_MESSAGE, friendly_error, is_transient

    assert friendly_error(stderr) == LIVE_UPCOMING_MESSAGE
    assert not is_transient(stderr + " HTTP Error 503")


def test_probe_reads_metadata_without_downloading(fake_site):
    from clipmaker.platforms import probe
    _FakeSite.seen.clear()
    report = probe(f"{fake_site}/talk.m4a", _local_config())
    assert report["status"] == "ok" and report["seconds"] is not None
    assert report["extractor_key"] == "Generic"  # the generic extractor reports no duration
    assert len(_FakeSite.seen) == 1  # one metadata request, nothing downloaded


@pytest.mark.parametrize("stderr,status", [
    ("ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies", "bot_check"),
    ("ERROR: HTTP Error 429: Too Many Requests", "rate_limited"),
    ("ERROR: Sign in to confirm your age", "error"),
])
def test_probe_classifies_failures(monkeypatch, stderr, status):
    from clipmaker import platforms
    monkeypatch.setattr(platforms.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", stderr))
    report = platforms.probe("https://www.youtube.com/watch?v=x", YtdlpConfig())
    assert report["status"] == status and report["message"]


def test_platform_check_probe_cli_usage(capsys):
    from clipmaker.cli import main
    assert main(["platform-check", "--probe"]) == 2


BOT = "ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies-from-browser"


def test_bot_check_switches_to_fallback_clients_at_once(monkeypatch):
    """D-062: from a datacenter IP the default clients hit the bot check, tv/web_embedded don't."""
    import time

    from clipmaker import platforms
    seen = []

    def run(cmd, **k):
        seen.append(list(cmd))
        ok = any("player_client=" in a for a in cmd)
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, "file\n" if ok else "", "" if ok else BOT)
    monkeypatch.setattr(platforms.subprocess, "run", run)
    monkeypatch.setattr(time, "sleep", lambda s: pytest.fail("no pause before switching clients"))
    cmd = ["yt-dlp", "--extractor-args", "youtubepot-bgutilhttp:base_url=http://pot:4416", "-f", "b",
           "--", "https://www.youtube.com/watch?v=x"]
    proc = platforms._run_ytdlp(cmd, YtdlpConfig(retries=0), "The download")
    assert proc.returncode == 0 and len(seen) == 2
    assert seen[1][-4:] == ["--extractor-args", "youtube:player_client=tv,web_embedded",
                            "--", "https://www.youtube.com/watch?v=x"]
    assert "youtubepot-bgutilhttp:base_url=http://pot:4416" in seen[1]  # the PO token stays on


def test_fallback_clients_off_or_also_blocked(monkeypatch):
    from clipmaker import platforms
    seen = []
    monkeypatch.setattr(platforms.subprocess, "run",
                        lambda cmd, **k: seen.append(cmd) or subprocess.CompletedProcess(cmd, 1, "", BOT))
    cmd = ["yt-dlp", "--", "https://youtu.be/x"]
    platforms._run_ytdlp(cmd, YtdlpConfig(retries=0, fallback_clients=""), "x")
    assert len(seen) == 1  # off: no switch
    seen.clear()
    proc = platforms._run_ytdlp(cmd, YtdlpConfig(retries=0), "x")
    assert len(seen) == 2 and proc.returncode == 1  # switched once, then gave up
    assert "bot check" in platforms.friendly_error(proc.stderr)
    assert YtdlpConfig.from_env({"CLIPMAKER_YTDLP_FALLBACK_CLIENTS": ""}).fallback_clients == ""
    assert YtdlpConfig.from_env({}).fallback_clients == "tv,web_embedded"


def test_probe_reports_the_fallback_clients(monkeypatch):
    from clipmaker import platforms

    def run(cmd, **k):
        if any("player_client=" in a for a in cmd):
            return subprocess.CompletedProcess(cmd, 0, '{"duration": 634, "format_id": "301"}\n', "")
        return subprocess.CompletedProcess(cmd, 1, "", BOT)
    monkeypatch.setattr(platforms.subprocess, "run", run)
    report = platforms.probe("https://www.youtube.com/watch?v=x", YtdlpConfig())
    assert report["status"] == "ok" and report["default_clients"] == "bot_check"
    assert report["clients"] == "tv,web_embedded" and report["format_id"] == "301"


@pytest.mark.parametrize("url", ["https://www.youtube.com/watch?v=aqz-KE-bpKQ", "https://youtu.be/aqz-KE-bpKQ",
                                 "https://www.youtube.com/shorts/aqz-KE-bpKQ", "https://www.twitch.tv/videos/2929921638",
                                 "https://clips.twitch.tv/FaintLightGullWholeWheat",
                                 "https://www.twitch.tv/twitch/clip/FaintLightGullWholeWheat"])
def test_every_accepted_link_has_an_allowed_extractor(url):
    """D-078: the allowlist must name extractors yt-dlp really has (offline: URL patterns only)."""
    import re

    from yt_dlp.extractor import gen_extractor_classes

    from clipmaker import platforms

    assert platforms.platform_link_ok(url)
    allowed = [e for e in gen_extractor_classes()
               if any(re.fullmatch(name, e.IE_NAME, re.I) for name in platforms.EXTRACTORS)]
    assert any(e.suitable(url) for e in allowed)


SERVICE = "http://me__sessid.{session}:pw@gw.example:823"


def test_only_youtube_goes_through_the_proxy_with_one_session_per_link():
    cfg = YtdlpConfig.from_env({"CLIPMAKER_YTDLP_PROXY": SERVICE})
    first, second = (cfg.for_link("https://youtu.be/aqz-KE-bpKQ") for _ in range(2))
    assert "{session}" not in first.proxy and first.proxy != second.proxy
    assert first.new_session().proxy not in (first.proxy, second.proxy) and first.rotating
    assert cfg.for_link("https://www.twitch.tv/videos/1").proxy is None
    fixed = YtdlpConfig(proxy="http://p:1").for_link("https://youtu.be/aqz-KE-bpKQ")
    assert fixed.proxy == "http://p:1" and not fixed.rotating


def _proxy_of(cmd):
    return cmd[cmd.index("--proxy") + 1]


def test_a_blocked_proxy_address_is_replaced_and_the_good_one_kept(monkeypatch, tmp_path):
    """The media URLs are bound to the address that extracted them, so audio and sections
    must leave from the same one."""
    seen = []

    def run(cmd, **k):
        seen.append(cmd)
        ok = len({_proxy_of(c) for c in seen}) == 3  # the third address works
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, '{"id": "x", "duration": 9}' if ok else "",
                                           "" if ok else "ERROR: Sign in to confirm you're not a bot")

    monkeypatch.setattr(platforms.subprocess, "run", run)
    monkeypatch.setenv("CLIPMAKER_YTDLP_PROXY", SERVICE)
    info = platforms.extract("https://youtu.be/aqz-KE-bpKQ", tmp_path)
    good = _proxy_of(seen[-1])
    assert len({_proxy_of(c) for c in seen}) == 3 and info.config.proxy == good
    copied = []
    monkeypatch.setattr(platforms, "_copy_formats", lambda i: [{"url": "https://m/x", "protocol": "https"}])
    monkeypatch.setattr(platforms, "_copy_range", lambda f, a, b, d, cfg, m: copied.append(cfg.proxy))
    monkeypatch.setattr(platforms, "section_problem", lambda *a: None)
    platforms.section_source("https://youtu.be/aqz-KE-bpKQ", tmp_path, info=info)({"id": "c", "start": 1, "end": 5})
    with pytest.raises(FetchError):
        monkeypatch.setattr(platforms.subprocess, "run", lambda cmd, **k: seen.append(cmd) or
                            subprocess.CompletedProcess(cmd, 1, "", "ERROR: x"))
        fetch_audio("https://youtu.be/aqz-KE-bpKQ", tmp_path, info=info)
    assert copied == [good] and _proxy_of(seen[-1]) == good


def test_all_addresses_blocked_gives_up_without_waiting(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(platforms.subprocess, "run", lambda cmd, **k: seen.append(_proxy_of(cmd)) or
                        subprocess.CompletedProcess(cmd, 1, "", "ERROR: Sign in to confirm you're not a bot"))
    monkeypatch.setattr("time.sleep", lambda s: pytest.fail("no pauses between addresses"))
    monkeypatch.setenv("CLIPMAKER_YTDLP_PROXY", SERVICE)
    with pytest.raises(FetchError, match="bot"):
        platforms.extract("https://youtu.be/aqz-KE-bpKQ", tmp_path)
    assert len(set(seen)) == platforms.PROXY_SESSIONS


def test_proxy_password_never_reaches_the_log():
    assert "secret" not in stderr_digest("ERROR: can't reach http://me:secret@gw.example:823 now")
