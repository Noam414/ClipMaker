# Self-hosting ClipMaker

ClipMaker is one Python web app (FastAPI) with its job worker in the same process, a SQLite
database and a data folder. It needs no GPU and no paid service. Three ways to run it:

| Where | Command | For |
|---|---|---|
| Your computer, Docker | `docker compose up --build` → http://localhost:8000 | trying it, private use |
| Your computer, Python | `pip install -e .` then `clipmaker serve` | development (README "Option B") |
| A public server | `sudo deploy/oracle/setup.sh` | a website for other people (HTTPS, limits) |

## What the machine needs

- **CPU and RAM:** 2 cores and 4 GB work; 8–12 GB for videos over two hours. x86_64 or ARM64
  (the Docker image builds natively on both, D-027).
- **Disk:** the source video plus ~1–3 MB per clip second; a 1-hour upload with its clips is
  typically 1–3 GB. The server kit deletes projects after 24 h (see "Guardrails").
- **ffmpeg** on the PATH (included in the Docker image).
- **Network on first use:** speech, VAD, face and speaker models are downloaded once from GitHub
  release assets into `CLIPMAKER_CACHE_DIR` (up to ~450 MB). The optional "Accurate captions" model
  comes from huggingface.co (~0.5 GB). Nothing phones home after that.

## A public server (recommended: Oracle Cloud Always Free)

The step-by-step guide for a fresh Oracle Ampere A1 server (2 ARM cores, 12 GB, free) is
**H-002 in `docs/NEEDS_HUMAN.md`**. Any Ubuntu 24.04 machine with ports 80 and 443 open works the
same way:

```
git clone https://github.com/Noam414/ClipMaker.git && cd ClipMaker
sudo deploy/oracle/setup.sh
```

`setup.sh` installs Docker, opens ports 80/443 in the server's firewall, writes
`deploy/oracle/.env` from `deploy/oracle/env.example`, and starts three containers
(`deploy/oracle/compose.yml`):

- **clipmaker**: the app (built on the server, no registry), data in `CLIPMAKER_DATA_PATH`
  (default `/srv/clipmaker/data`), with the "Accurate captions" option built in (`WITH_REFINE=1`)
- **caddy**: HTTPS with free automatic certificates. Without a domain the site is
  `https://<ip-with-dashes>.sslip.io`; for your own domain point its DNS A record at the server
  and set `CLIPMAKER_DOMAIN`, then run `setup.sh` again
- **pot-provider**: the free PO-token helper for YouTube links (H-007 step 1)

Check it: `python scripts/smoke_live.py https://<site> --video short.mp4 --edit` ends with
`SMOKE OK`. Update: `git pull && sudo deploy/oracle/setup.sh`.

## Settings

All settings are environment variables; the full commented list is `.env.example` (local) and
`deploy/oracle/env.example` (server). The ones you are most likely to change:

| Setting | Default (server kit) | What it does |
|---|---|---|
| `CLIPMAKER_DOMAIN` | sslip.io name | public hostname for HTTPS |
| `DATABASE_URL` | SQLite in the data folder | any SQLAlchemy URL, e.g. PostgreSQL |
| `CLIPMAKER_MAX_MINUTES` | 240 | longest video, uploads and links |
| `CLIPMAKER_MAX_UPLOAD_MB` | 2048 | largest upload |
| `CLIPMAKER_MAX_CLIPS` | by length (5–15) | clips per video |
| `CLIPMAKER_RENDER_WORKERS` / `CLIPMAKER_ASR_WORKERS` | auto / auto | parallel encoders / recognizers; auto = one per CPU core (up to 4) |
| `CLIPMAKER_REFINE` | unset | model for "Accurate captions" (`small.en` when unset) or to force it on for every job |
| `CLIPMAKER_LLM_SCORING` + `ANTHROPIC_API_KEY` | off | optional LLM re-ranking of clips (H-004) |
| `CLIPMAKER_YT_CAPTIONS` | `1` | YouTube's captions choose the moments, ClipMaker transcribes only the chosen clips; `0` transcribes the whole audio (D-076) |
| `CLIPMAKER_EARLY_ASR` | `1` | transcribe while the audio of a link downloads; same transcript, sooner (D-081) |
| `CLIPMAKER_YTDLP_COOKIES` / `CLIPMAKER_YTDLP_PROXY` | unset | only if YouTube keeps showing its bot check (H-007) |

## Guardrails for a public site

The server kit turns these on (D-029, D-030, D-031); a private install can leave them off:

- `CLIPMAKER_RETENTION_HOURS=24`: projects (video and clips) are deleted 24 h after upload
- `CLIPMAKER_MIN_FREE_GB=10`: the oldest projects go first when the disk runs low; new jobs wait if still full
- `CLIPMAKER_PRIVATE=1`: each visitor sees only their own projects
- `CLIPMAKER_AUTH=1` (off in the kit): a members-only server. Every page needs a sign-in; create accounts on the server with `clipmaker user add <name>` (in Docker: `docker compose exec app clipmaker user add <name>`), change a password with `clipmaker user passwd <name>` (signs that user out everywhere), `user remove`, `user list`. Make yourself an admin (`clipmaker user add <name> --admin`) to add and remove users in the browser on the **Account** page, where every user can also change their own password. Each user has their own projects, brand kit and daily limit
- `CLIPMAKER_TOKEN_KEY` (optional): the key that encrypts connected YouTube/TikTok accounts (Account page → Connected accounts, D-056). Without it the key is derived from the site's secret key, so keep `data/secret_key` with your backups. Make one with `clipmaker connections new-key`; to change it, set `new,old`, run `clipmaker connections rotate`, then keep only `new`.
- `CLIPMAKER_DAILY_LIMIT=5`: videos per visitor per 24 h (per browser cookie and per IP)
- `CLIPMAKER_DAILY_CLIPS=5`: the free plan's clips per visitor per 24 h. A new video makes only the clips still left today (the home page shows how many); a video still in progress holds its share until it finishes, then unused clips come back
- `CLIPMAKER_MAX_EDITS=20`: re-renders of edited clips per project

## Backups and restore

The database is copied every night at 03:30 to `<data>/backups` (14 kept). By hand:
`docker compose -f deploy/oracle/compose.yml exec clipmaker clipmaker backup`, and
`clipmaker backup --restore <file>` to restore. Uploaded videos and clips are not backed up
(they expire after 24 h on the public server anyway).

## Troubleshooting

- **Health:** `curl https://<site>/api/health` answers `{"status": "ok", ...}`.
- **Logs:** `docker compose -f deploy/oracle/compose.yml logs -f clipmaker`.
- **YouTube links fail with "bot check":** `docker compose -f deploy/oracle/compose.yml exec clipmaker clipmaker platform-check --probe <link>`
  shows the status without downloading anything; follow H-007.
- **"Accurate captions" toggle missing:** faster-whisper isn't installed; rebuild the image with
  build arg `WITH_REFINE=1` (the server kit does), or `pip install ".[refine]"`.
- **Out of capacity when creating the Oracle server:** retry later or in another availability domain.
