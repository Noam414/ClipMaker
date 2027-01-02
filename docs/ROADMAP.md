# Roadmap

The nightly agent ticks items as they're completed and may split, reorder or add
items, with a note in `DECISIONS.md` when the change is significant. Work top-down.

**Priority (owner, 2026-12-23): speed without any loss of quality, on the CPUs we have.** No paid GPU
(too expensive). Next nights work through `docs/SPEED_PLAN.md` → "Owner decision 2026-12-23", items 1–9
in order (the "Links first" items L1–L8 before items 1–9), one or two per night, each measured A/B on the same VM (`scripts/bench_speed.py`) and kept only
if every quality metric stays the same. These come before every other item below.

**Priority (owner, 2026-12-03): (1) build Design 2 "Confetti" into the web app (M6.5), (2) long videos from links:**
recorded live streams (Twitch VODs, finished YouTube lives) are often longer than an hour, and the owner wants them
accepted. Today links are capped at 60 minutes (`fetch.MAX_SECONDS`, D-013) and the server kit caps uploads at 60.
See the new M5.5 item "Long videos". Both come before the remaining M6 items.

**Priority (owner, 2026-11-30): 5 website designs at the end of the core work.** Once the remaining
"brain" items are done (unchecked items in M2, M3, M4 and M6 brand kit), do milestone **M6.5** below:
deliver 5 attractive, clearly different designs for the website for the owner to choose from. The current
site looks too basic. Do M6.5 before the remaining M6 items (self-hosting docs, auth) and before M8/M9.

**Priority (owner, 2026-11-22): next run starts with the YouTube bot-check research item in M5.5** (search GitHub for
tools that get yt-dlp past YouTube's "confirm you're not a bot" block on server IPs). Then continue as below.

**Priority (owner, 2026-11-21):** first M5.5 (link to clips in ≤ 5 minutes), then the M7 preparation
items (ARM check, image, deploy kit, guardrails), then the remaining unchecked items top-down.
M8 and M9 are later: start them only after M7 is deployed.

## M10: First clip in 15 seconds — **(owner request 2026-12-20, DO FIRST)**
Plan, target definition and research questions: `docs/SPEED_PLAN.md`. The owner allows extended research time for this milestone.
- [x] Night 1: add `time_to_first_preview_s` to the eval, answer research questions 1–3, record the design in DECISIONS.md (D-067)
- [ ] Measure the live server with `scripts/speed_report.py` on real job records (needs the M10 build deployed) and ASR threads 1/2/4 on ARM
- [x] Preview first, part 1: each clip's preview data (camera path, kept ranges, caption words) is emitted before its MP4 is encoded; `preview_ready_s` in the eval (D-068)
- [x] Preview first, part 2: store the preview on the clip row as it arrives; the project page plays it from the source (crop by CSS transform, kept ranges, live captions) before the MP4 exists (D-069)
- [x] Preview first, part 3: refine and scene detection after the previews; MP4 render in the background (D-070)
- [x] Each clip on its own (owner request 2026-12-23): plan → refine → encode per clip in parallel, refine model loaded once and preloaded, best clip at normal priority and the rest at lower `nice`, Moonshine tiny for picking when refine is on, analysis decodes without deblocking (D-072). long_talk: first MP4 38.0 → 21.6 s, all 63.4 → 42.8 s
- [ ] **Links first (owner 2026-12-23, DO BEFORE the list below; SPEED_PLAN.md "Links first"):** most users paste YouTube/Twitch links
  - [x] L0. (Owner decision, FIRST) YouTube links: pick moments from YouTube's captions (no audio download, no full transcription); then each clip's section is transcribed by our ASR, its start/end re-snapped to our sentences, and all clip words/captions are ours. Fallback to the audio path (no captions, Twitch, low coverage) (D-075, built in D-076)
  - [x] L1. Extract once per job (yt-dlp `-J` saved; ~4.1 s saved per section, fewer bot-check requests)
  - [x] L2. Sections by `ffmpeg -c copy` from the stored URL, offset checked by audio cross-correlation, fallback to re-encode (measured 38.8 s → 1.7 s per 30-s 1080p section, frame-exact) (L1, L2: D-077)
  - [x] L3. Twitch the same way: VOD sections copied by our HLS reader in ~3.5 s; Twitch links were refused altogether before (D-078, D-079)
  - [ ] L4. Parallel HLS segments for a section (only if ≥ 3 % on top of L2)
  - [x] L5. All sections start downloading as soon as the clips are chosen: up to 5 already do; separate download threads gave only 2 %, not kept (D-080)
  - [x] L6. Transcribe while the audio downloads, identical transcript: 7.1 s → 2.2–2.9 s of transcription left after the download of an 11-min talk; over an hour only speech detection runs early, 6.0 → 4.8 s (D-081). Not yet for direct `.m3u8` links
  - [x] L7. Audio kept by video ID for the retention window; the transcript cache covers the rest. The extraction isn't cached (D-086)
  - [ ] L8. Section codec: H.264 vs AV1/VP9 decode cost on ARM, only if the clip is as good
- [ ] **Speed without quality loss (owner 2026-12-23, DO FIRST after the link items; details and quality checks in SPEED_PLAN.md):**
  - [x] 1. The MP4 a user asks to download goes first, and downloads by itself (D-087)
  - [x] 2. Decode each clip once for scene detection + face sampling: identical cuts, frames and crop paths; first preview 11.3 → 10.2 s, all clips 38.1 → 35.7 s on long_talk (D-082)
  - [x] 3. Cap x264 threads per parallel encode: measured, not kept. 2 threads gave 1.8 % on all clips and 2.4 % on the first MP4, under the 3 % bar (D-088)
  - [x] 4. libass startup: measured, not built. ~5 ms per clip to win (D-088)
  - [x] 5. Refine all clips in one batch: measured, not built. All clips 9.6 → 8.8 s, but the first one waits 3.2 → 8.8 s and the text changes on some clips (D-088)
  - [x] 6. Faster VAD: looked at, not adopted; VAD is only 1.25 s on an 11-min video and the package ships no model (D-092)
  - [ ] 7. ARM server: onnxruntime/KleidiAI and CTranslate2 backends, measured in the CI ARM job
  - [ ] 8. Research: Moonshine v2 streaming models (adopt only if faster and as accurate)
  - [ ] 9. Re-check D-072's Moonshine tiny for picking clips; back to base if selection is worse anywhere
- [ ] (Owner decision only, lowers quality) refine with base.en: 2.3x faster, caption WER 0.013 → 0.038 on espeak
- [ ] Audio-first, pipelined processing for links: first preview while the rest is still being transcribed
- [ ] Browser-side audio extraction for uploads (upload audio first, video in the background)
- [ ] (Refine and scene detection are off the critical path since D-070.) Re-measure T_first for 10/30/60-min Hebrew and English videos on the server

## Lessons from the owner's old project (owner request 2026-12-28; see OLD_PROJECT_LESSONS.md)
- [ ] YouTube access from the server (H-007): every client is blocked there since 2026-12-28; waits for the owner's choice of route
- [ ] Hype curve from YouTube live-chat replay + loudness: picks the pre-scan windows and adds to the ranking
- [ ] LLM picks clips from the whole transcript, with first/last-word quote matching (needs a key, H-004)
- [ ] Twitch viewer clips as a ranking signal (needs a free Twitch developer app)
- [x] Gaming split layout: facecam on top, game below (`--layout gaming`, "Gaming" in the web app, D-094)
- [x] Gaming layout, part 2: remember the facecam's place for the whole video, so a clip where the face is hidden or turned away still gets it (D-095)
- [ ] Gaming layout, part 3: check on a real stream (owner, or a stream with a free license); a scene switch inside a clip (game to full-screen camera)
- [x] Even loudness on every clip: about 7 dB too quiet before, within 1-3 dB of -14 LUFS now (D-083)
- [x] Camera like an editor: stands still, short eased moves, cuts instead of long pans; same `face_inside_rate` (D-084)
- [x] Clip length choice: Auto (15–60 s), Short 15–30, Medium 30–60, Long 60–90, in the web app and CLI (`--clip-length`, D-089)
- [x] Score breakdown and the reason a clip was picked, on its card (D-090)
- [ ] Post text: description + hashtags with a Copy button (needs a key, H-004)
- [x] Profanity: masked captions and muted audio, EN + HE, off by default: "Clean language", `--clean` (D-093)
- [x] Blurred-background layout for screens and slides: "Full picture" in the web app, `--layout fit` in the CLI (D-091)
- [ ] (Owner decision: audio leaves the server) Groq Whisper as an optional engine

## M0: Foundation
- [x] Choose the stack (backend, frontend, job queue, database) and record it in `DECISIONS.md`
- [x] Project skeleton, dependency files, `.env.example`, a one-command local run that works on Windows
- [x] Test runner with a first passing test
- [x] CI that runs tests on pull requests. If pushing `.github/workflows/` is rejected, keep the file in `docs/ci/` and add an item to `NEEDS_HUMAN.md`.
- [x] Eval harness skeleton (`scripts/eval.py`) that reads `tests/fixtures/videos/manifest.json` and writes `eval/results/latest.json`

## M1: Core pipeline (CLI)
- [x] Transcription with word timestamps (English and Hebrew), using a CPU-friendly model with runtime download and caching
- [x] Sentence segmentation and candidate clips of 15–60 s on sentence boundaries
- [x] Cut clips accurately with re-encoding, not keyframe-snapped
- [x] Center-crop to 1080x1920, leaving vertical inputs uncropped
- [x] Burned-in captions, basic style
- [x] `clipmaker <input.mp4> --out <dir>` produces clips and a `clips.json` with timings, text and scores
- [x] Eval metrics: WER, boundary accuracy, output validity, speed

## M2: Smart highlights
- [x] Highlight scoring heuristics: hook phrases, questions, numbers, emotion words, completeness, pacing
- [x] Optional LLM scoring behind an interface, off by default; the API key is a NEEDS_HUMAN item
- [x] Dead-air removal: long pauses shortened, filler-only chunks ("um") dropped
- [x] Filler words inside sentences ("um", "uh"): cut where the refine pass gave real word times (D-051). "so"/"like" stay (often real words); without refine nothing is cut (D-006)
- [x] Eval: share of clips starting on a hook, dead air remaining

## M3: Reframing
- [x] Face and speaker detection (CPU), with a smoothed camera path and no jitter (YuNet + skin fallback, D-005)
- [x] Scene-cut detection (ffmpeg scdet), reported in `clips.json`
- [x] Reset the camera path at scene cuts (with face tracking)
- [x] Eval fixture with a real-looking face, so YuNet itself is exercised (not only the skin fallback)
- [x] Multiple speakers: follow the active speaker (lower-face motion), or frame the group when everyone fits (D-007)
- [x] Split-screen layout option for two speakers who don't fit one crop (`--layout split`, web "Layout" select, D-032)
- [x] Active speaker from audio too: CAM++ speaker embeddings, voices clustered and linked to faces by whole-clip motion; falls back to mouth motion (`speakers.py`, `quiet_speakers` fixture, D-037)
- [ ] Voice-only fallback: when faces don't move at all, link voices to faces by who appears alone on screen or by stereo position (only if real inputs need it)
- [x] Eval: face-inside-crop rate, scene-cut precision and recall

## M4: Captions and effects
- [x] Animated word-by-word captions (karaoke highlight), 3+ style presets (D-008)
- [x] Correct Hebrew right-to-left shaping, word order and punctuation (pixel test in `test_captions.py`)
- [x] Keyword emphasis (color or scale) and optional emoji (symbol glyphs, D-009)
- [x] Full-colour emoji as PNG overlays (Twemoji v16.0.1, CC-BY, attribution in README and the web footer; glyph fallback, D-033)
- [x] Web app: "Caption style" and "Emoji" choices next to "Layout" on the home page (job options)
- [x] Colour emoji: pop-in animation (the glyphs had one): looped still rescaled per frame, 40 % → 115 % → 100 % in 260 ms, growing from its bottom centre
- [x] Progress bar and hook title card in the first 3 s (D-010)
- [x] Zoom punch-ins on emphasis (D-011)
- [x] Eval: account for punch-in zoom in the face-inside-crop metric
- [x] Visual review of contact sheets in the nightly log (a fixed section in the log template)

## M5.5: Link to clips in under 5 minutes (owner request 2026-11-21, D-013) — **do this before the rest of M5**
Goal: from a pasted link to all clips ready in **≤ 5 minutes** for a video of up to 60 minutes, on the
Oracle free server (2 ARM cores, 12 GB). Flow: download **audio only** → transcribe → pick clips from
the text → download **only the selected video ranges** → reframe and render. Today's baseline (2 x86
cores): ~26 s of processing per input minute, i.e. ~26 min for a 60-min video; transcription ~7 s/min,
scene detection ~4 s/min (on the whole video), render ~10 s per clip.
- [x] Speed eval: a 10-min synthetic fixture, a `time_to_all_clips_s` metric with per-stage timings, and the value extrapolated to 60 min; target ≤ 300 s (`long_talk`, D-015)
- [x] Reorder the pipeline: audio first (extract with `-vn`), transcribe and select clips from the audio alone; scene detection, face tracking and render only on the selected ranges (+2 s padding) (D-015)
- [x] Faster transcription: benchmark Whisper tiny vs base and other sherpa-onnx models for English; choose by WER vs speed (Hebrew stays on Whisper) — Moonshine base for English, language ID when none is given (D-016)
- [x] Decode VAD chunks in parallel workers (D-021: 2 single-threaded recognizers ~1.9x faster than 1 with 2 threads; `decode_streams` batching gave nothing). Re-measure on ARM in M7
- [x] Render the clips in parallel (one ffmpeg per core) with a faster x264 preset; check quality on the contact sheets (D-017)
- [x] Results appear as they come: each clip shows up in the gallery as soon as it's rendered (`on_clip` callback, `clips_ready` in `/api/jobs/<id>`)
- [x] URL import of direct media links (`http(s)://…/video.mp4`) in the CLI: size and length limits, block private/internal addresses incl. on redirects (SSRF) (D-018)
- [x] URL import in the web app: a "paste a link" field next to upload; the download runs in the job with progress (`POST /api/projects/link`; YouTube/Twitch links get a clear "not yet" until the item below)
- [x] Pin the checked IP for link downloads to close DNS rebinding (before the public server goes live) (D-022)
- [x] HLS `.m3u8` links: every playlist/segment URL fetched by us with the same SSRF rules; ffmpeg reads local files only (`hls.py`, D-024)
- [x] Direct links, part 1: a loopback relay (`relay.py`, D-023) so ffmpeg reads the link only through the checked, pinned opener; `relay.fetch_audio` (audio track only to disk) and `relay.fetch_section` (Range seek, frame-accurate) with tests against a local Range server that counts bytes
- [x] ~~Direct links, part 2/3 (sections mode for single-file links)~~ dropped after measuring (D-024): audio-only from an interleaved MP4 reads 100 % of the file, so it would cost the full file plus the sections. Single-file links keep the plain checked download
- [x] Audio-only for HLS sources (separate audio rendition, else the lowest variant) and only the selected clips' segments (D-024)
- [x] Long videos, part 1: one length setting `CLIPMAKER_MAX_MINUTES` (default 240 = 4 h, 0 = no limit) for links, HLS, platforms and uploads alike; the server kit sets 240; the older `CLIPMAKER_MAX_UPLOAD_MINUTES` still overrides uploads (D-040)
- [x] Long videos, part 2: more clips for long inputs (5 up to 30 min, +1 per 15 min, max 15; `CLIPMAKER_MAX_CLIPS`), links to streams that are **still live** refused with "wait until the stream ends" (no live capture), speed/RAM measured at 2 h with `scripts/bench_long.py` (~1.4 s per input minute from audio to the clip list, 1.6 GB peak RAM) and the new target recorded: 2 h ≈ 5 min, 4 h ≈ 10 min to all clips (D-041)
- [ ] Long videos, part 3: re-measure `scripts/bench_long.py --hours 4` and a real 2–4 h job on the Oracle ARM server once it is up (H-002); check its disk use per long job
- [x] Filter the audio for long lives, part 1 (owner request 2026-12-03): audio no longer held in RAM — decoded audio memory-mapped from a deleted temp file, VAD chunks are views into it, VAD buffer bounded; 2 h anonymous RAM peak 1549 → 780 MB, same clips and speed (D-042, `bench_long.py` now reports `peak_anon_mb`)
- [x] Filter the audio for long lives, part 2: isolated speech blips (< 1 s, no speech within 5 s) dropped after VAD; new audio-only `live_stream` fixture (room tone, music, game sounds, two lone shouts) with `live_wer` / `live_stray_lines` in the eval: stray lines 2 → 0 (D-043)
- [x] Filter the audio for long lives, part 3: energy gate (near-silent stretches >= 2 s below -50 dBFS skipped before VAD) and VAD in ~5-min blocks on parallel threads: VAD 1.5–1.7x faster, speech found unchanged, eval WER 0.282 → 0.275 (D-044)
- [x] **(owner request 2026-12-03) Filter the audio before transcription for long lives, part 4a: pre-scan.** Silence is already skipped (Silero VAD before decoding, D-002: on `long_talk` VAD 5.3 s + decode ~15 s for 655 s of audio, 78 % speech). Next steps, measured on a new 2–4 h fixture with long silent/music/game stretches: (1) ~~stream the audio through VAD in blocks~~ done in part 1 (D-042); (2) ~~energy gate~~ and (3) ~~drop isolated blips~~ done in parts 2 and 3 (D-043, D-044); (4) for inputs over 60 min, a pre-scan **on by default (owner 2026-12-03: "fast is better, people want clips ready as fast as possible")**, with a "thorough" option to turn it off, that ranks windows by speech density and loudness/excitement and fully transcribes only the best ~40 %, with an eval metric for how many of the full run's top clips are still found. Record speed before/after in the log Done 2026-12-09 (D-045): `transcribe.prescan`, `--thorough` / `CLIPMAKER_THOROUGH=1`, eval `prescan_clip_recall`, `bench_long.py --prescan`
- [x] Pre-scan, part 4b: a "thorough" toggle in the web upload form (and the link job), "⚡ Quick scan: N % of the speech transcribed" on the results page, and a 20-min `hot_cold` fixture (hot / lecture / chat stretches) with eval `prescan_hot_recall` / `prescan_hot_precision`: 1.0 / 1.0 with the D-045 score unchanged (D-046)
- [ ] Pre-scan, part 4c (only if a real 2–4 h recording shows missed moments): excitement features beyond loudness (laughter, pitch range, chat-like bursts), checked on that recording
- [x] (H-001 resolved 2026-12-09) Hugging Face is reachable: try faster-whisper / CTranslate2 Whisper with real word timestamps against today's sherpa-onnx path (WER, boundary accuracy, speed on 2 CPUs, licence); switch only if no metric regresses (D-002). Unblocks filler-word removal inside sentences (D-006). Done 2026-12-14 (D-047): not adopted as the main engine — base.en same WER as Moonshine but ~7x slower, small.en WER 0.038 vs 0.094 and word times ±0.04 s but ~20x slower; `scripts/bench_asr.py`
- [x] Clip refine pass, part 1 (D-047, D-049): `CLIPMAKER_REFINE=small.en` re-transcribes only the selected clips with faster-whisper for caption text and real word times (opt-in, `pip install ".[refine]"`); `long_talk` clip WER 0.130 → 0.013 for +17 s
- [x] Clip refine pass, part 2: an eval metric for clip caption WER (`clip_caption_wer`; refine measured on `long_talk` only: 0.130 → 0.013, +30 s), a web toggle "🎯 Accurate captions (slower)" and CLI `--refine` (D-050)
- [ ] Clip refine pass, part 3: measure the cost on the 2-core ARM server (H-002); default on only if the 5-minute target still holds
- [x] In-sentence filler removal (D-006) on the refined word times: "um"/"uh" cut inside clips when refine ran, also on re-render after an edit; eval `filler_cut_recall` 1.0, `filler_false_cuts` 0 (D-051)
- [x] (H-006 resolved 2026-12-09) YouTube/Twitch are reachable: a nightly check of the yt-dlp path on one real public link (metadata + a short audio section, deleted right after; no copyrighted file kept or committed), and note whether the VM hits the bot check. Done 2026-12-14 (D-048): `clipmaker platform-check --probe <url>` (metadata only); the VM **hits the bot check** on YouTube without the H-007 helpers. Run it each night on `https://www.youtube.com/watch?v=aqz-KE-bpKQ` (CC-BY) and log the status
- [ ] Try the PO-token provider (H-007 step 1) against a real YouTube link from a datacenter IP: in CI or on the Oracle server once it is up (the agent VM could not build it, D-048)
- [ ] DASH `.mpd` links (same approach as HLS; only if real sources need it)
- [x] **(owner request 2026-11-22, do first)** YouTube bot checks on server IPs: search GitHub (`gh api search/repositories`) for maintained tools that work with yt-dlp, e.g. PO-token provider plugins (such as `bgutil-ytdlp-pot-provider`), yt-dlp's cookie support (cookies from an account the owner controls), an optional proxy setting. Compare stars/activity/licence, pick one, record it in `DECISIONS.md`, add it behind config in the fetcher module, test it against the local fake site, and put whatever needs the owner (cookies, proxy account) in `NEEDS_HUMAN.md`. Out of scope: getting around the agent VM's own network block on youtube.com — that's only opened by the owner (H-006). Done: `platforms.py`, `clipmaker platform-check`, D-019, H-007
- [x] YouTube and Twitch links (owner decision H-005, D-014) through yt-dlp: audio-only format first, then only the selected sections (`--download-sections`); Twitch VODs and clips; a "I own or have the rights to this video" checkbox before processing (D-020; CLI `--rights`; tested against a local site only, since youtube.com is blocked in the VM, H-006)
- [x] Platform-link fallbacks: clear error messages when a platform blocks the server ("upload the file instead"), retries, and a nightly-safe test with a local fake site (youtube.com/twitch.tv are blocked in the agent's VM) (D-025)

## M5: Web app
- [x] Upload a video, background job queue, live progress (polling, D-012)
- [x] Clip gallery with score, transcript and preview player (`/projects/<id>`)
- [x] Edit caption text and trim clip start and end, then re-render (`/api/clips/<id>/edit`, an edit job, D-031)
- [x] Download a single clip or all clips (zip)
- [x] Database models for projects, jobs and clips, with migrations (Alembic, D-012)
- [x] End-to-end test of the web flow (headless browser) on fixtures (`tests/test_e2e_web.py`, Playwright)

## M6: Polish
- [x] Aspect ratio options (9:16, 1:1, 16:9): `--aspect`, web "Aspect ratio" select, captions scaled to the frame, eval `aspect_valid_rate`/`aspect_face_inside_rate` (D-034)
- [x] Brand kit: font file, accent/text colours, logo watermark in a chosen corner; CLI `--brand`/`--logo`/`--brand-colour`/`--font-file`, web "Brand kit" panel saved per visitor and copied into each project (D-036)
- [x] Performance: caching transcripts (audio hash + settings, `CLIPMAKER_TRANSCRIPT_CACHE_HOURS`, expires with the projects on the server; D-035) (parallel rendering moved to M5.5)
- [x] Docs for self-hosting (`docs/SELF_HOSTING.md`; the image itself is in M7)
- [x] Basic auth and multiple users, part 1: `CLIPMAKER_AUTH=1`, `users` table, `clipmaker user add|passwd|remove|list`, `/login`/`/logout`, per-user projects, brand kit and daily limit, login throttle (D-052)
- [x] Basic auth and multiple users, part 2: admin role, user list page in the browser (add/remove), "change my password" (`/account`, D-053)

## M6.5: Website redesign — 5 designs for the owner to choose (owner request 2026-11-30)
Start after the remaining M2–M4 items and the M6 brand kit. Split across nights if needed.
- [x] Design 1–5 as static mockups in `docs/design/<n>-<name>/`: the home page (upload, link, job options), the project page (clip gallery with real clips/posters from the eval) and a phone view. Each design has its own name, colour palette, typography (free fonts with open licences, self-hosted, no font CDNs that phone home), layout and mood, e.g. dark studio, bright and playful, minimal editorial, bold creator-style, glass/gradient. ClipMaker's own identity only: no OpusClip names, layouts, copy or assets
- [x] Screenshots (desktop + phone) of each design committed as small PNGs (well under 5 MB in total) and a comparison page `docs/design/README.md`; show them in the PR description; add a NEEDS_HUMAN item "pick a design (1–5), or mix parts of several" (done 2026-12-03: Night Studio, Confetti, Broadsheet, Loud, Aurora; `scripts/design_mockups.py`, D-038, H-008)
- [x] **Owner picked Design 2 "Confetti" (2026-12-03, H-008).** Implement it in `web/templates` (both pages, mobile-friendly, accessible contrast), keeping all existing features and tests green; Playwright screenshots in the log (done 2026-12-04, D-039; screenshots `docs/design/screenshots/web-confetti-*.png`)

## M7: Deployment on the Oracle Cloud free tier (D-013, H-002)
- [x] Pick hosting: Oracle Cloud Always Free, Ampere A1 (2 ARM cores, 12 GB RAM, 200 GB disk), SQLite on the server's disk to start
- [x] ARM check: install and run the tests on linux/arm64 (sherpa-onnx, opencv, onnx wheels); a CI job that builds the Docker image for arm64 (native arm64 runners in CI, D-026)
- [x] Multi-arch Docker image (amd64 + arm64): one arch-neutral Dockerfile, built and smoke-tested natively on both in CI; the server builds it itself, no registry (D-027)
- [x] Deploy kit in `deploy/oracle/`: production compose file, Caddy for free automatic HTTPS, a setup script for a fresh Ubuntu instance, backups of the database (D-028; `clipmaker backup`; CI starts the stack on amd64 + arm64)
- [x] Free-tier guardrails, part 1: auto-delete projects 24 h after upload (`CLIPMAKER_RETENTION_HOURS`), a free-disk floor that deletes the oldest projects first and refuses new jobs when still full (`CLIPMAKER_MIN_FREE_GB`), the deletion time shown in the gallery (D-029). Max length (60 min) and upload size already exist (fetch limits, `CLIPMAKER_MAX_UPLOAD_MB`)
- [x] Free-tier guardrails, part 2: per-visitor daily limit (`CLIPMAKER_DAILY_LIMIT`, per browser cookie **or** IP behind Caddy), visible queue position ("2 videos ahead of you"), and private projects (`CLIPMAKER_PRIVATE`): the home page lists only the visitor's own projects and other visitors get 404 on project pages, clips, zips and job status (D-030)
- [x] Free-tier guardrails, part 3: max length for uploaded files (`CLIPMAKER_MAX_UPLOAD_MINUTES`, the kit sets 60; checked with ffprobe at the start of the job, links were already capped) (D-029)
- [x] Step-by-step guide in H-002 so the owner deploys with one command (`sudo deploy/oracle/setup.sh`)
- [x] Smoke test script: `scripts/smoke_live.py <url> [--video f.mp4] [--edit]` checks health, uploads, waits for the clips, checks one is a 1080x1920 MP4 with audio, optionally edits it; stdlib only, keeps the visitor cookie (tested against a local private-mode server)
- [ ] Run the smoke test against the live site (H-002 done 2026-12-20: https://130-61-176-207.sslip.io/)

## Found on the live server (2026-12-20)
- [x] Render failed on a real 1440p video with ffmpeg 7+ (`Parsed_crop_0`, -22): camera-path and zoom expressions are now a balanced sum (`media.expr_sum`); render errors show ffmpeg's first lines
- [x] One failed clip fails the whole job and hides the clips that did render: keep the good clips, mark the job "done with N failed", show the error on the failed clip only (D-071)
- [x] CI/VM test with ffmpeg 7+ (e.g. the imageio-ffmpeg static binary from PyPI) so version-only bugs are caught before the server (CI job `ffmpeg-new`, ffmpeg 9.0.2 from imageio-ffmpeg 0.8.2: render tests green in the VM)

## Owner requests 2026-12-20: YouTube without help, follow the speaker, accurate captions by default, much faster
- [x] YouTube from datacenter IPs without cookies: switch to the tv/web_embedded clients on a bot check; matching yt-dlp-ejs solver (D-062)
- [x] Hebrew transcription: ivrit.ai Zipformer2 (WER 1.045 -> 0.196 on real Hebrew, 9x faster), real word times, FLEURS Hebrew eval `scripts/eval_hebrew.py` (D-063)
- [x] Accurate captions on by default where faster-whisper is installed (D-064)
- [x] Faster renders: x264 ultrafast + bicubic scaling, -26 % render time (D-065)
- [x] Wide shots: a second look at 960 px when faces are tiny/missing; new fixture `wide_shot` (D-066)
- [x] Use all 4 OCPUs of the live server: the kit pinned 2 render workers and 2 recognizers (written for the 2-OCPU shape); now `auto` = one per core, and setup.sh upgrades the old pinned 2 once
- [ ] Measure all of the above on the live 4-OCPU ARM server (time to first clip and to all clips for a real 30-60 min Hebrew video)
- [ ] Optional cloud transcription for "seconds, not minutes" (an OpenAI-compatible Whisper API such as Groq, key from env; needs the owner's key)
- [ ] Hebrew "extra accurate" refine with ivrit.ai whisper-large-v3-turbo on the chosen clips, only if the server is fast enough

## M8: Publish to social accounts (later, after M7; D-014)
- [ ] User accounts (builds on M6 "basic auth and multiple users")
- [x] Connect a YouTube account, part 1 (D-057): Google OAuth with PKCE and state cookie, channel name, encrypted tokens, revoke on disconnect; on when `YOUTUBE_CLIENT_ID`/`SECRET` are set (H-009)
- [x] Connect a YouTube account, part 2: upload a clip as a Short (YouTube Data API resumable upload), with title, description and privacy setting; refresh expired access tokens ("▶ Post to YouTube" on each clip, `posts` table, app-wide daily quota of 6, D-058)
- [ ] Connect a YouTube account, part 3 (needs H-002/H-009): try a real upload to the owner's test channel; check the private-until-audit behaviour and the quota numbers
- [x] Connect a TikTok account, part 1 (D-059): Login Kit v2 OAuth (connect with `video.publish`, display name, encrypted tokens with rotation on refresh, reconnect message, revoke on disconnect); on when `TIKTOK_CLIENT_KEY`/`SECRET` are set (H-009)
- [x] Connect a TikTok account, part 2a (D-060): `tiktok.py` direct post (`creator_info/query` for allowed privacy levels and limits, `video/init` with FILE_UPLOAD chunks, chunk retries, poll `status/fetch`, readable errors); tested against a fake TikTok
- [x] Connect a TikTok account, part 2b (D-061): posting flow and UI — `posting.create/run` for TikTok (token refresh, per-user daily count of 15), "♪ Post to TikTok" box on each clip with the creator's nickname, privacy chosen by the user from creator info (no default), allow-comments switch and TikTok's consent line
- [ ] Connect a TikTok account, part 3 (needs H-002/H-009): a real post from the owner's test account
- [x] Tokens stored encrypted, disconnect button, part 1 (D-056): `connections` table with Fernet-encrypted tokens, key rotation CLI, "Connected accounts" on the Account page with Disconnect, tokens deleted with the user
- [x] Per-platform quota handling, part 2 (with the first real posting code): count posts per user/app per day against `connections.PLATFORMS` limits, refresh expired access tokens, revoke at the platform on disconnect (YouTube, D-057/D-058; TikTok counts per user once its posting exists)
- [ ] NEEDS_HUMAN: developer apps, OAuth consent screen, and the platforms' app reviews/audits (until approved, posts may be private-only or limited to test users)

## M9: Subscriptions and automation (later, after M8; D-014)
- [x] Plans and limits, part 1: the Free plan's daily *clip* limit (`CLIPMAKER_DAILY_CLIPS`, the kit sets 5; a new video makes only the clips left today; shown on the home page) (done 2026-12-17, D-054)
- [ ] Plans and limits, part 2 (needs accounts on the public site and payments). **Owner decision 2026-12-03:** only three levels — **Free**: a trial of about 5 clips per day, nothing more (today's server limit counts 5 *videos* per visitor per day, `CLIPMAKER_DAILY_LIMIT`; switch it to clips); **Basic** (paid): cheaper LLM; **Pro** (paid, costs more): Claude. Per tier: video length, clips per month, watermark
- [x] LLM by plan tier, part 1: provider backends Anthropic + Google Gemini + xAI Grok behind the existing scorer (`CLIPMAKER_LLM_PROVIDER`, keys from env only), excerpt/token cap per video, tokens logged per request (done 2026-12-17, D-055)
- [ ] LLM by plan tier, part 2: the tier → provider/model mapping once plans exist, cost per video in the job record, and an eval comparing the providers' picks with the heuristic ranking (needs keys, H-004). Original request: **(owner request 2026-12-03, later) LLM by plan tier:** the clip-ranking LLM (`llm_scoring.py`, D-004, already behind an interface) gets one provider per tier, per the owner's plan structure below: free = heuristics only (no LLM cost), Basic = a low-cost API (Gemini Flash or Grok mini), Pro = Claude. Needs: a provider interface with Anthropic + Google + xAI backends (plain HTTPS, keys from env only), the tier → provider/model mapping in config, a per-tier cost cap per video (token budget, cut the transcript to the top candidates first), cost per video logged, and an eval comparing the providers' picks with the heuristic ranking. API keys and billing accounts are NEEDS_HUMAN items when this starts
- [ ] Payments through a payment provider (NEEDS_HUMAN: business details, account)
- [ ] Automation for the top tier: watch a YouTube channel or Twitch streamer, make clips from every new video/VOD automatically, and optionally auto-post the best ones on a schedule to the connected accounts
- [ ] Capacity: paid tiers need paid servers; plan the move beyond the single free server
