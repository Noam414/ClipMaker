"""Command line entry point.

    clipmaker serve [--host H] [--port P]   run the web app
    clipmaker probe <file>                  print media info as JSON
    clipmaker platform-check                show the YouTube/Twitch (yt-dlp) anti-bot setup
    clipmaker platform-check --probe <url>  metadata-only test of one real link (bot check?)
    clipmaker backup [--out D] [--keep N]   gzipped copy of the SQLite database (safe while running)
    clipmaker user add|passwd|remove|list|admin  accounts for CLIPMAKER_AUTH=1 (password prompt or stdin)
    clipmaker <input.mp4> --out <dir>       make clips (pipeline; grows through M1)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from clipmaker import __version__


def _serve(argv: list[str]) -> int:
    from clipmaker.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(prog="clipmaker serve")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    args = parser.parse_args(argv)

    import uvicorn

    from clipmaker.web.app import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


def _platform_check(argv: list[str]) -> int:
    from clipmaker.platforms import diagnose, probe

    if argv[:1] == ["--probe"]:
        if len(argv) != 2:
            print("usage: clipmaker platform-check --probe <public video link>", file=sys.stderr)
            return 2
        result = probe(argv[1])  # metadata only, nothing is downloaded
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "ok" else 1
    report = diagnose()
    print(json.dumps(report, indent=2))
    problems = []
    if not report["yt_dlp"]:
        problems.append("yt-dlp isn't installed: pip install yt-dlp")
    if report["pot_server"] is False:
        problems.append("CLIPMAKER_YTDLP_POT_URL is set but the PO-token server doesn't answer /ping")
    if report["pot_server"] and not report["pot_plugin"]:
        problems.append("PO-token server is up but the plugin is missing: pip install bgutil-ytdlp-pot-provider")
    if report["cookies"] is False:
        problems.append("CLIPMAKER_YTDLP_COOKIES points to a missing file")
    if not report["js_runtime_found"]:
        problems.append(f"JavaScript runtime {report['js_runtime']!r} not found; YouTube needs one "
                        "(set CLIPMAKER_YTDLP_JS_RUNTIME=node if Node is installed)")
    for line in problems:
        print("problem:", line, file=sys.stderr)
    return 1 if problems else 0


def _backup(argv: list[str]) -> int:
    from clipmaker.backup import backup_sqlite, restore_sqlite, sqlite_path
    from clipmaker.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(prog="clipmaker backup",
                                     description="Copy the SQLite database safely while the app runs.")
    parser.add_argument("--out", default=str(settings.data_dir / "backups"), help="backup directory")
    parser.add_argument("--keep", type=int, default=14, help="how many backups to keep (default 14)")
    parser.add_argument("--restore", metavar="FILE", help="restore this backup instead (stop the app first)")
    args = parser.parse_args(argv)
    try:
        db_file = sqlite_path(settings.database_url)
        if args.restore:
            restore_sqlite(Path(args.restore), db_file)
            print(f"restored {args.restore} -> {db_file}")
        else:
            print(backup_sqlite(db_file, Path(args.out), keep=args.keep))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"clipmaker backup: {exc}", file=sys.stderr)
        return 1
    return 0


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    import getpass

    first = getpass.getpass("Password: ")
    if getpass.getpass("Again: ") != first:
        raise ValueError("the passwords don't match")
    return first


def _user(argv: list[str]) -> int:
    from clipmaker import accounts
    from clipmaker.config import get_settings
    from clipmaker.db import make_engine
    from clipmaker.store import init_db

    parser = argparse.ArgumentParser(prog="clipmaker user",
                                     description="Manage sign-in accounts (used when CLIPMAKER_AUTH=1).")
    parser.add_argument("action", choices=["add", "passwd", "remove", "list", "admin"])
    parser.add_argument("name", nargs="?", help="user name (not for list)")
    parser.add_argument("--password-stdin", action="store_true", help="read the password from stdin")
    parser.add_argument("--admin", action="store_true", help="add: the new user manages users on /account")
    parser.add_argument("--off", action="store_true", help="admin: take the admin role away")
    args = parser.parse_args(argv)
    if args.action != "list" and not args.name:
        parser.error("a user name is needed")
    engine = make_engine(get_settings().database_url)
    init_db(engine)
    try:
        if args.action == "list":
            for name in accounts.list_users(engine):
                print(name)
        elif args.action == "add":
            name = accounts.add_user(engine, args.name, _read_password(args.password_stdin), admin=args.admin)
            print(f"added {name}" + (" (admin)" if args.admin else ""))
            if not accounts.auth_enabled():
                print("note: sign-in is off; set CLIPMAKER_AUTH=1 to require it", file=sys.stderr)
        elif args.action == "admin":
            accounts.set_admin(engine, args.name, not args.off)
            print(f"{args.name} is {'no longer' if args.off else 'now'} an admin")
        elif args.action == "passwd":
            accounts.set_password(engine, args.name, _read_password(args.password_stdin))
            print(f"password changed; {args.name} is signed out everywhere")
        else:
            accounts.remove_user(engine, args.name)
            print(f"removed {args.name} (their projects stay until the usual clean-up)")
    except ValueError as exc:
        print(f"clipmaker user: {exc}", file=sys.stderr)
        return 1
    return 0


def _connections(argv: list[str]) -> int:
    from clipmaker import connections
    from clipmaker.config import get_settings
    from clipmaker.db import make_engine
    from clipmaker.store import init_db

    parser = argparse.ArgumentParser(prog="clipmaker connections",
                                     description="Encrypted social-account tokens (D-056).")
    parser.add_argument("action", choices=["new-key", "rotate"],
                        help="new-key: print a key for CLIPMAKER_TOKEN_KEY; rotate: re-encrypt "
                             "stored tokens with the first key in CLIPMAKER_TOKEN_KEY")
    args = parser.parse_args(argv)
    if args.action == "new-key":
        print(connections.new_key())
        return 0
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    try:
        done, bad = connections.rotate(engine, connections.fernet(settings.data_dir))
    except ValueError as exc:
        print(f"clipmaker connections: {exc}", file=sys.stderr)
        return 1
    print(f"re-encrypted {done} connection(s)" + (f"; {bad} unreadable (reconnect needed)" if bad else ""))
    return 0


def _probe(argv: list[str]) -> int:
    from clipmaker.media import probe

    parser = argparse.ArgumentParser(prog="clipmaker probe")
    parser.add_argument("file")
    args = parser.parse_args(argv)
    print(json.dumps(asdict(probe(args.file)), indent=2))
    return 0


def _process(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="clipmaker", description="Turn a long video into short vertical clips.")
    parser.add_argument("input", help="input video file, a direct http(s) link to one (or to an HLS .m3u8), "
                                      "or a YouTube/Twitch video link (with --rights)")
    parser.add_argument("--rights", action="store_true",
                        help="confirm you own the linked YouTube/Twitch video or have the rights to use it")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--language", default=None, help="speech language code, e.g. en or he (default: auto-detect)")
    parser.add_argument("--no-transcribe", action="store_true", help="skip speech-to-text")
    parser.add_argument("--no-captions", action="store_true", help="don't burn in captions")
    parser.add_argument("--max-clips", type=int, default=None,
                        help="most clips to make (default: by length, 5 up to 30 min, up to 15 for 4 h; "
                             "or CLIPMAKER_MAX_CLIPS)")
    parser.add_argument("--clip-length", choices=("auto", "short", "medium", "long"), default="auto",
                        help="short: 15-30 s, medium: 30-60 s, long: 60-90 s (default auto: 15-60 s); dead air "
                             "is cut afterwards, so a clip can come out a little shorter")
    parser.add_argument("--thorough", action="store_true",
                        help="transcribe all the speech of inputs over an hour (slower; default: a quick "
                             "pre-scan keeps the best ~40%%; or CLIPMAKER_THOROUGH=1)")
    parser.add_argument("--refine", nargs="?", const=True, default=None, metavar="MODEL",
                        help="re-transcribe the chosen clips with faster-whisper for accurate captions "
                             "(default model small.en; needs pip install \".[refine]\"; or CLIPMAKER_REFINE). "
                             "On by default when faster-whisper is installed (D-064)")
    parser.add_argument("--no-refine", dest="refine", action="store_const", const=False,
                        help="skip the accurate-captions pass (a few seconds faster per clip)")
    parser.add_argument("--keep-pauses", action="store_true", help="don't shorten long pauses")
    parser.add_argument("--caption-style", choices=["basic", "bold", "box", "pop"], default="bold",
                        help="caption look; all but 'basic' highlight the spoken word")
    parser.add_argument("--no-keywords", action="store_true", help="don't colour the key word of each caption line")
    parser.add_argument("--emoji", action="store_true", help="pop a matching symbol above key words")
    parser.add_argument("--no-title", action="store_true", help="no hook title card in the first 3 s")
    parser.add_argument("--no-progress-bar", action="store_true", help="no progress bar at the bottom")
    parser.add_argument("--clean", action="store_true",
                        help="mask strong swear words in the captions and silence them (English, Hebrew)")
    parser.add_argument("--no-zoom", action="store_true", help="no zoom punch-ins on strong key words")
    parser.add_argument("--static-crop", action="store_true", help="centre crop instead of following the speaker")
    parser.add_argument("--layout", choices=("single", "split", "fit", "gaming"), default="single",
                        help="split: two people who don't fit one crop are shown in stacked panels; "
                             "fit: the whole picture over a blurred background, for screens and slides; "
                             "gaming: the streamer's facecam over the game")
    parser.add_argument("--aspect", choices=("9:16", "1:1", "16:9"), default="9:16",
                        help="output aspect ratio: 9:16 (1080x1920), 1:1 (1080x1080) or 16:9 (1920x1080)")
    brand_g = parser.add_argument_group("brand kit (D-036)")
    brand_g.add_argument("--brand", metavar="FILE", help="brand kit JSON (font, colours, logo; see README)")
    brand_g.add_argument("--logo", metavar="PNG", help="logo watermark image (overrides the brand file)")
    brand_g.add_argument("--logo-position", choices=("top-left", "top-right", "bottom-left", "bottom-right"))
    brand_g.add_argument("--brand-colour", metavar="#RRGGBB", help="accent colour for captions, title and progress bar")
    brand_g.add_argument("--font-file", metavar="TTF", help="caption font file (.ttf or .otf)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    from clipmaker.brand import BrandError, load_brand, normalize_brand
    from clipmaker.pipeline import run_pipeline

    try:
        brand = load_brand(args.brand) if args.brand else {}
        for key, value in (("logo", args.logo), ("logo_position", args.logo_position),
                           ("colour", args.brand_colour), ("font_file", args.font_file)):
            if value:
                brand[key] = str(Path(value).resolve()) if key in ("logo", "font_file") else value
                if key == "font_file":
                    brand.pop("font", None)
        brand = normalize_brand(brand)
    except BrandError as exc:
        print(f"clipmaker: {exc}", file=sys.stderr)
        return 2

    source = args.input
    from clipmaker.fetch import FetchError, download, filename_from_url, is_url

    from clipmaker.hls import is_hls
    from clipmaker.platforms import platform_link_ok, platform_of

    video_source = link = None
    if is_url(source) and platform_of(source):
        if not args.rights:
            print("clipmaker: add --rights to confirm you own this video or have the rights to use it",
                  file=sys.stderr)
            return 2
        if not platform_link_ok(source):
            print("clipmaker: paste the link of a single video, VOD or clip", file=sys.stderr)
            return 2
        from clipmaker.links import Link

        try:  # only the selected clips' video is downloaded (M5.5)
            link = Link(source, Path(args.out) / "source", Path(args.out) / "source" / "sections", args.language,
                        args.thorough, args.refine)
        except FetchError as exc:
            print(f"clipmaker: {exc}", file=sys.stderr)
            return 2
    elif is_url(source) and is_hls(source):
        from clipmaker import hls

        try:  # HLS: audio first, then only the selected clips' segments (D-024)
            url = source
            source = hls.fetch_audio(url, Path(args.out) / "source" / "audio.m4a")
            video_source = hls.section_source(url, Path(args.out) / "source" / "sections")
        except FetchError as exc:
            print(f"clipmaker: {exc}", file=sys.stderr)
            return 2
    elif is_url(source):
        try:
            source = download(source, Path(args.out) / "source" / filename_from_url(source))
        except FetchError as exc:
            print(f"clipmaker: {exc}", file=sys.stderr)
            return 2
    def run(inputs: dict) -> dict:
        return run_pipeline(inputs.pop("input_path"), args.out, language=args.language,
                            transcribe=not args.no_transcribe, captions=not args.no_captions, max_clips=args.max_clips,
                            clip_length=args.clip_length,
                            remove_dead_air=not args.keep_pauses, reframe=not args.static_crop,
                            caption_style=args.caption_style, keywords=not args.no_keywords,
                            emoji=args.emoji, clean=args.clean, hook_title=not args.no_title,
                            progress_bar=not args.no_progress_bar, zoom=not args.no_zoom,
                            layout=args.layout, aspect=args.aspect, brand=brand,
                            thorough=args.thorough, refine=args.refine, **inputs)

    if link:
        from clipmaker.links import run_link

        try:
            result = run_link(link, run)
        except FetchError as exc:
            print(f"clipmaker: {exc}", file=sys.stderr)
            return 2
    else:
        result = run({"input_path": source, "video_source": video_source})
    print(json.dumps({"clips": len(result["clips"]), "out": str(args.out)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        return _serve(argv[1:])
    if argv and argv[0] == "platform-check":
        return _platform_check(argv[1:])
    if argv and argv[0] == "probe":
        return _probe(argv[1:])
    if argv and argv[0] == "backup":
        return _backup(argv[1:])
    if argv and argv[0] == "user":
        return _user(argv[1:])
    if argv and argv[0] == "connections":
        return _connections(argv[1:])
    if argv and argv[0] in ("--version", "-V"):
        print(__version__)
        return 0
    return _process(argv)


if __name__ == "__main__":
    raise SystemExit(main())
