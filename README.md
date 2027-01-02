# ClipMaker

Turn long videos into short vertical clips with smart highlights, speaker-tracking
reframing and animated captions (English and Hebrew).

This project is developed by an autonomous Claude Code agent that runs every night
on branch `claude/nightly`. Its progress is reviewed through a pull request.

- What it's building and how it works: [`CLAUDE.md`](CLAUDE.md)
- Plan: [`docs/ROADMAP.md`](docs/ROADMAP.md)
- Technical decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Nightly log (Hebrew): [`docs/NIGHTLY_LOG.md`](docs/NIGHTLY_LOG.md)
- Things that need the owner: [`docs/NEEDS_HUMAN.md`](docs/NEEDS_HUMAN.md)

## Test videos

```
python3 scripts/make_test_videos.py
```

Generates synthetic fixtures with exact ground truth in `tests/fixtures/videos/`.
Requires `ffmpeg` and `espeak-ng`. This includes `long_talk`, an ~11-minute video for the
speed eval (about 2 extra minutes to generate); add `--no-long` to skip it.

`python3 scripts/eval.py` scores every fixture and reports `time_to_all_clips_s` and
`extrapolated_60min_s` (the goal is all clips of a 60-minute video within 300 s).

## Running locally

You need [ffmpeg](https://ffmpeg.org/download.html) on your PATH (Windows: `winget install Gyan.FFmpeg`).

### Option A: Docker (any OS)

```
docker compose up --build
```

Then open http://localhost:8000.

### On a server (Oracle Cloud free tier or any Ubuntu 24.04 box)

```
git clone https://github.com/Noam414/ClipMaker.git && cd ClipMaker
sudo deploy/oracle/setup.sh
```

This installs Docker, opens ports 80/443, and starts ClipMaker behind Caddy (free automatic HTTPS) with
the YouTube PO-token helper. Without a domain the site gets `https://<your-ip-with-dashes>.sslip.io`;
set `CLIPMAKER_DOMAIN` in `deploy/oracle/.env` to use your own. Update: `git pull && sudo deploy/oracle/setup.sh`.
Check a running site: `python scripts/smoke_live.py https://<site> --video short.mp4 --edit` (prints `SMOKE OK`).
The database is backed up nightly to `<data>/backups` (`clipmaker backup`, `clipmaker backup --restore <file>`).
Members-only server: set `CLIPMAKER_AUTH=1` and add accounts with `clipmaker user add <name>` (each user sees only their own videos). Signed-in users see **Connected accounts** on the Account page (encrypted token storage and Disconnect; YouTube connects once `YOUTUBE_CLIENT_ID`/`YOUTUBE_CLIENT_SECRET` are set, TikTok once `TIKTOK_CLIENT_KEY`/`TIKTOK_CLIENT_SECRET` are set, H-009). With YouTube connected, each finished clip gets **▶ Post to YouTube** (title, description, private/unlisted/public; uploaded as a Short, D-058). With TikTok connected, each clip gets **♪ Post to TikTok** (caption, who can watch from TikTok's allowed options, allow comments; D-060/D-061).
Full self-hosting guide (requirements, settings, guardrails, backups, troubleshooting): [`docs/SELF_HOSTING.md`](docs/SELF_HOSTING.md).

### Option B: Python 3.11+ (Windows PowerShell shown; same on macOS/Linux)

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env           # optional; macOS/Linux: cp
clipmaker serve                  # web app on http://127.0.0.1:8000
clipmaker input.mp4 --out clips  # make clips from a video
```

`clipmaker input.mp4 --out clips` transcribes the video, picks up to 5 clips (more for long videos: 7 for 1 h, up to 15 for 4 h; `CLIPMAKER_MAX_CLIPS` fixes the number) of
15–60 s on sentence boundaries ranked by hook strength, shortens long pauses, reframes to 9:16 following the speaker's face (who talks is told by mouth motion and by voice), and writes `clip_01.mp4`… (1080x1920, captions burned in)
plus `clips.json` with timings, text and scores. Options: `--language en|he`
(default: auto-detect), `--max-clips N`, `--clip-length short|medium|long` (15–30, 30–60 or 60–90 s; default 15–60 s; in the web app: "Clip length"), `--thorough` (inputs over an hour are quick-scanned by default and only the best ~40 % of the speech is transcribed; this transcribes all of it, slower; or `CLIPMAKER_THOROUGH=1`; in the web app: the "Thorough (long videos)" toggle, and the results page says how much was transcribed), `--no-captions`, `--keep-pauses` (don't shorten pauses over 1 s), `--static-crop` (centre crop, no face following), `--caption-style bold|box|pop|basic` (all but `basic` highlight the spoken word), `--no-keywords` (don't colour the key word of each caption line), `--emoji` (pop a matching full-colour emoji above key words; Twemoji images, downloaded once and cached, with symbol glyphs as the offline fallback), `--clean` (strong swear words are masked in the captions and silenced, English and Hebrew; "Clean language" in the web app), `--no-title` (no hook title card in the first 3 s), `--no-progress-bar`, `--no-zoom` (no zoom punch-ins on strong key words), `--layout split` (two people who don't fit one 9:16 crop are shown in two stacked panels; also "Split screen" under "Framing" in the web app), `--layout fit` (the whole picture over a blurred background, for screens and slides; "Full picture" in the web app), `--layout gaming` (the streamer's facecam on top, the game below; "Gaming" in the web app; a clip where no facecam is found gets the usual crop), `--aspect 9:16|1:1|16:9` (output 1080x1920, 1080x1080 or 1920x1080; also "Aspect ratio" in the web app; split screen and gaming are 9:16 only), and a **brand kit**: `--logo logo.png` (watermark in a corner, `--logo-position top-left|top-right|bottom-left|bottom-right`), `--brand-colour "#FF5A1F"` (spoken word, title card and progress bar), `--font-file MyFont.ttf` (caption font), or all of it in one file with `--brand brand.json` (keys: `font_file` or `font`, `colour`, `text_colour`, `logo`, `logo_position`, `logo_size` = share of the frame width, `logo_opacity`; relative paths are relative to the JSON file; in the web app: the "Brand kit" panel on the home page, then tick "Use my brand kit"). The input can also be a direct
link to a video file (`clipmaker https://example.com/talk.mp4 --out clips`; up to 4 hours (`CLIPMAKER_MAX_MINUTES`) and 4 GB, public
addresses only), or an HLS stream link (`….m3u8`, not live or encrypted): then only the audio is fetched first and,
after the clips are picked, only the stream segments they cover. The first run downloads the speech models (Whisper base ~200 MB for Hebrew and language detection,
Moonshine base ~240 MB for English) and a small face detector (~230 KB) into `.cache/models`.
With accurate captions on, English clips are picked from a Moonshine tiny transcript and their
captions come from the refine pass (D-072); `CLIPMAKER_EN_ENGINE=moonshine-base` keeps base for picking too.
`CLIPMAKER_EN_ENGINE=whisper` uses Whisper for English too; `CLIPMAKER_WHISPER_MODEL=tiny` picks a smaller,
less accurate Whisper.

YouTube and Twitch links work too, for videos you own or have the rights to use:
`clipmaker "https://www.youtube.com/watch?v=…" --rights --out clips`. For YouTube, the video's own captions choose the
moments when it has them (`CLIPMAKER_YT_CAPTIONS=0` turns that off); otherwise only the audio is downloaded first, and transcribed while it downloads. Then only each
clip's part of the video is downloaded, and every word in a clip comes from ClipMaker's own transcription. `clipmaker platform-check` shows the
optional anti-bot settings (PO-token provider, cookies, proxy) from `.env.example`; `clipmaker platform-check --probe <link>`
tests one real link without downloading anything and says whether the server hits YouTube's bot check. `--refine` (or `CLIPMAKER_REFINE=small.en`, after `pip install ".[refine]"`)
re-transcribes only the chosen clips with a stronger model for more accurate captions (slower, D-049); in the web app it is
the "🎯 Accurate captions" toggle, shown when faster-whisper is installed (the Docker image: build arg `WITH_REFINE=1`, D-050). `CLIPMAKER_ASR_WORKERS`
sets how many speech recognizers run in parallel (default: one per CPU core).

**Web app:** `clipmaker serve`, then open http://127.0.0.1:8000, drop a video on the page (or paste a
direct link to a video file, or a YouTube/Twitch link and tick the rights box) and watch the progress bar; each clip can be watched
in the page as soon as it is chosen, played from your video, and its MP4 link appears when it has rendered.
Uploads and clips are stored under `CLIPMAKER_DATA_DIR/projects/<id>/`. The web process runs
one background worker; set `CLIPMAKER_WORKER=0` to turn it off. The database schema is created
and upgraded automatically on start (Alembic migrations in `src/clipmaker/migrations`).

Settings live in environment variables or `.env` (see `.env.example`). The database
defaults to a local SQLite file; set `DATABASE_URL` to use PostgreSQL.

## Tests and eval

```
pip install -e ".[dev]"
python -m pytest -q
python scripts/eval.py            # needs the test videos above
```

The browser end-to-end test (`tests/test_e2e_web.py`) is skipped unless Playwright is set up:
`pip install -e ".[dev,e2e]"` and `python -m playwright install chromium`.

The eval writes `eval/results/latest.json` and appends to `eval/results/history.jsonl`.
`python scripts/bench_speed.py long_talk --runs 2` times one fixture end to end (transcript cache off), for A/B speed comparisons on the same machine.

## Credits

Colour emoji graphics: [Twemoji](https://github.com/jdecked/twemoji) (jdecked fork of Twitter's Twemoji), licensed CC-BY 4.0.

Hebrew speech recognition: [zipformer2-66m-streaming-he](https://huggingface.co/ivrit-ai/zipformer2-66m-streaming-he) by Yakov Kolani, mirrored by [ivrit.ai](https://www.ivrit.ai), licensed CC-BY 4.0 (downloaded at runtime, not redistributed). Hebrew test speech for `scripts/eval_hebrew.py`: [Google FLEURS](https://huggingface.co/datasets/google/fleurs) he_il, CC-BY 4.0 (downloaded at runtime).
