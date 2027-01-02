# Needs the owner

Things the nightly agent can't do alone. Each item says exactly what to do. The agent
re-checks open items every night and moves resolved ones to the bottom.

## Open

### H-003: (Optional) A short Hebrew speech recording for the eval
- **Why:** the Hebrew test video is voiced by espeak-ng, which pronounces Hebrew so poorly that no speech model can transcribe it (WER ~0.97), so Hebrew transcription quality can't be measured.
- **Steps:** record yourself (or use audio you own the rights to) reading 4–6 Hebrew sentences, about 20–40 s. Commit it as `tests/fixtures/audio/hebrew_owner.m4a` (under ~2 MB) with the exact text in `tests/fixtures/audio/hebrew_owner.txt`, one sentence per line. The agent will turn it into a fixture with ground truth.
- **Agent check:** the two files exist on `main` or `claude/nightly`.

### H-004: (Optional) Anthropic API key for LLM clip ranking
- **Why:** ClipMaker can re-rank its top candidate clips with an LLM (`clipmaker/llm_scoring.py`). It is off by default and the heuristic ranking works without it. When on, clip transcripts are sent to Anthropic's API, which costs a little per video.
- **Steps:** create a key at console.anthropic.com, then locally put `CLIPMAKER_LLM_SCORING=1` and `ANTHROPIC_API_KEY=...` in `.env`. For the nightly eval, add `ANTHROPIC_API_KEY` as an environment variable/secret of the cloud environment **and** allow `api.anthropic.com` in its network settings; tell the agent in `NEEDS_HUMAN.md` that it's there.
- **Also possible (D-055, for the future Basic plan):** a Google Gemini key (aistudio.google.com → `GEMINI_API_KEY`, host `generativelanguage.googleapis.com`) or an xAI key (console.x.ai → `XAI_API_KEY`, host `api.x.ai`), with `CLIPMAKER_LLM_PROVIDER=google` or `xai`. With two keys the agent can build the eval that compares the providers' picks (M9).
- **Agent check:** `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `XAI_API_KEY` is set in the environment.

### H-007: (Server is up — try now) Help ClipMaker past YouTube's "confirm you're not a bot" (D-019)
- **Why:** YouTube often blocks downloads from cloud servers like the Oracle one. ClipMaker can use three helpers; the first is free and needs no account, the other two need you.
- **Measured 2026-12-14 (D-048):** from the agent's cloud VM, YouTube already refuses plain metadata requests with the bot check, so a server will very likely need step 1 at least. `clipmaker platform-check --probe <youtube link>` shows the status without downloading anything.
- **Measured on the live server 2026-12-20:** `platform-check` all green (yt-dlp 2026.12.12, PO-token plugin and `pot` server reachable, Node found), but `platform-check --probe` still says **`bot_check`** — YouTube blocks the Oracle IP even with PO tokens. **Fixed without the owner (D-062):** on a bot check ClipMaker now switches to YouTube's `tv`/`web_embedded` clients, which still work from blocked IPs (tested from the blocked agent VM: probe ok, audio and a 1080p section downloaded), and the JS solver version mismatch is fixed. Owner: just update the server (`git pull && sudo deploy/oracle/setup.sh`). Step 2 below is only needed if this stops working.
- **2026-12-28: blocked completely.** On the live server all 6 player clients fail with the bot check, with and without the PO-token server, so the D-062 fallback no longer helps. The owner is choosing a route: run at home, tunnel through home, cookies (step 2) or a paid proxy (step 3); see OLD_PROJECT_LESSONS.md.
- **Step 1 — nothing to do now:** the M7 deploy kit will run the free PO-token provider (Docker image `brainicism/bgutil-ytdlp-pot-provider`) next to ClipMaker and set `CLIPMAKER_YTDLP_POT_URL`. Try YouTube links on the live site first with only this.
- **Step 2 — only if links still fail with the bot message:** create a **separate** Google account just for this (YouTube may flag or ban it — never use your main account). Sign in to YouTube with it in a private browser window, export cookies for youtube.com in Netscape format (e.g. with the open-source "Get cookies.txt LOCALLY" extension), then close that window without signing out. Copy the file to the server (e.g. `/data/secrets/youtube-cookies.txt`, readable only by ClipMaker), set `CLIPMAKER_YTDLP_COOKIES` to that path in the server's `.env`, and **never commit it to git**. Cookies expire after weeks or months; repeat when the bot message returns.
- **Step 3 — costs money (ready in the code since 2026-12-28, D-085):** a residential proxy. The cheapest found is DataImpulse ($1 per GB, $5 to start, the traffic doesn't expire). In the server's `deploy/oracle/.env` set `CLIPMAKER_YTDLP_PROXY=http://USER__sessid.{session}:PASSWORD@gw.dataimpulse.com:823` (keep `{session}` as it is), then `sudo docker compose -f deploy/oracle/compose.yml up -d` and run `platform-check --probe <link>`. Never put the password in git or in a chat.
- **Check:** on the server, `clipmaker platform-check` should print no `problem:` lines.
- **Agent check:** this section says which steps were done.

### H-009: (Later, after H-002) Developer apps for posting to YouTube and TikTok (M8, D-014, D-056)
- **Why:** to let users connect their channels and post clips, ClipMaker needs its own registered apps. The encrypted token storage and the Disconnect button are ready; "Connect" stays disabled until these exist.
- **When:** not now — after the server is live (H-002), since both need a public HTTPS address for the OAuth redirect.
- **Steps (YouTube, ~30 min + Google review):** console.cloud.google.com → new project → enable "YouTube Data API v3" → OAuth consent screen (External; scopes `youtube.upload` and `youtube.readonly`; add yourself as a test user) → Credentials → OAuth client ID (Web), redirect URI `https://<site>/account/connections/youtube/callback`. Put the client ID and secret in the server's `deploy/oracle/.env` as `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET` (never in git). The **Connect** button for YouTube turns on by itself once both are set (restart the app). Until Google verifies the app, only test users you list can connect, and uploads may be private.
- **Steps (TikTok):** developers.tiktok.com → create an app → add "Login Kit" (scope `user.info.basic`) and "Content Posting API" (scope `video.publish`, turn on "Direct Post"), redirect URI `https://<site>/account/connections/tiktok/callback` (Web). Put `TIKTOK_CLIENT_KEY` / `TIKTOK_CLIENT_SECRET` in the server's `.env`; the TikTok **Connect** button turns on by itself (D-059, connecting is built; posting is next). Until TikTok's audit passes, posts are private-only.
- **Note on public videos (D-058):** Google locks videos uploaded through an *unverified* API project to **private**. Posting already works for you as a test user (the clip lands private on your channel); to let users post public/unlisted Shorts, the project needs Google's "YouTube API Services" audit (a form in the Google Cloud console, a few days to weeks).
- **Optional now:** set `CLIPMAKER_TOKEN_KEY` on the server to a key from `clipmaker connections new-key`, so the tokens don't depend on the site's secret key.
- **Agent check:** `YOUTUBE_CLIENT_ID` or `TIKTOK_CLIENT_KEY` is mentioned here as set on the server.

## Resolved

### H-010: Give the nightly agent write access to GitHub again — resolved 2026-12-28
- **Why:** on 2026-12-28 every push failed with 403, "Permission to Noam414/ClipMaker.git denied to achiyaso": the GitHub account connected to Claude is `achiyaso`, which can only read this repository. Without a push nothing from a night is kept. (A 403 on 2026-12-23 was also solved by reconnecting GitHub.)
- **Steps:** connect GitHub again at https://claude.ai/connect-github while signed in to GitHub as **Noam414**. Or, if `achiyaso` should do the work, add that account as a collaborator with **Write** access (repository → Settings → Collaborators) and accept the invitation.
- **Agent check:** `gh api repos/Noam414/ClipMaker -q .permissions.push` prints `true`.
- **Resolved:** write access works again; the night's commits were pushed and PR #2 opened.

### H-002: Oracle Cloud free server for the live website (M7, D-013) — resolved 2026-12-20
- **Done 2026-12-20:** the owner created the server (Oracle Cloud, VM.Standard.A1.Flex with **4 OCPU / 24 GB**, Ubuntu 24.04, pay-as-you-go account using Always Free resources) and ran `deploy/oracle/setup.sh`. Live at **https://130-61-176-207.sslip.io/** (public IP 130.61.176.207). The first real job found a render bug on ffmpeg 7+ (fixed the same day, see the 2026-12-20 log).
- **Updates:** `cd ~/ClipMaker && git pull && sudo deploy/oracle/setup.sh`. Logs: `sudo docker compose -f deploy/oracle/compose.yml logs -f --tail 100 clipmaker`.
- Original steps (for a re-install):
- **Why:** the website must run on a server so visitors don't depend on their own computers. Oracle's "Always Free" tier gives one 2-core ARM server with 12 GB RAM and 200 GB disk at no cost; the agent can't sign up or deploy for you.
- **When:** now. The deploy kit (2026-11-27, `deploy/oracle/`, tested in CI on ARM) already turns on the public-site guardrails (auto-delete after 24 h, private projects, 5 videos/day per visitor, upload/length limits, edit limit). A server that sits idle for about a week may be reclaimed by Oracle, so start ClipMaker on it right away (step 5).
- **Steps (~20 min):**
  1. Sign up at cloud.oracle.com/free (a credit card is needed for identity verification; Always Free resources are not charged). Pick a home region close to your users; it can't be changed later.
  2. Compute → Instances → Create instance: image **Ubuntu 24.04**, shape **VM.Standard.A1.Flex** with **2 OCPU / 12 GB**. Upload or generate an SSH key and keep the private key. If it says "out of capacity", retry later or in another availability domain.
  3. Networking → the instance's subnet → Security list: add ingress rules for TCP **80** and **443** from 0.0.0.0/0.
  4. Write here, under "Resolved", that the server exists and its public IP (never the SSH key).
  5. Connect: `ssh -i <your-key> ubuntu@<public-ip>`, then run:
     ```
     git clone https://github.com/Noam414/ClipMaker.git && cd ClipMaker
     git checkout claude/nightly      # until this PR is merged into main
     sudo deploy/oracle/setup.sh
     ```
     The first run takes ~10–15 min (Docker, image build). At the end it prints `ClipMaker is live: https://<ip-with-dashes>.sslip.io` — a free HTTPS address, no domain needed. Own domain: point its DNS A record to the IP, set `CLIPMAKER_DOMAIN=clips.yourdomain.com` in `deploy/oracle/.env`, run `sudo deploy/oracle/setup.sh` again.
  5b. Check it works, from your own computer (any short video you own, ~1 min): `python scripts/smoke_live.py https://<ip-with-dashes>.sslip.io --video my_clip.mp4 --edit` should end with `SMOKE OK`. It uses 1 of the site's 5 videos per day.
  6. Updates later: `cd ClipMaker && git pull && sudo deploy/oracle/setup.sh`.
  7. Backups: the database is copied every night at 03:30 to `/srv/clipmaker/data/backups` (14 kept). Uploaded videos and clips are not backed up.
- **Agent check:** this section says the server exists.


### H-001: (Optional) Allow Hugging Face in the cloud environment — resolved 2026-12-09
- **Why:** Most open speech and vision models are hosted on huggingface.co, which the default network allowlist blocks. The agent can work around this with models published on GitHub releases, but allowing Hugging Face gives it far more choice.
- **Steps:** "ClipMaker nightly" is the name of the scheduled task, not of the environment. At claude.ai/code, open that scheduled task and note which environment it runs in (if none is named, it is your default environment, often called "Default"). Then open the environment selector, edit that environment, set **Network access** to **Custom**, check **Also include default list of common package managers**, and add:
  ```
  huggingface.co
  *.huggingface.co
  *.hf.co
  ```
- **Agent check:** `curl -sI https://huggingface.co` returns 200 or 3xx.
- **Resolved:** checked 2026-12-09: huggingface.co (site, API and `/resolve/` model files) returns 200. Using it is a new ROADMAP item (faster-whisper with real word timestamps, D-002).

### H-006: (Optional) Let the nightly agent reach YouTube and Twitch — resolved 2026-12-09
- **Why:** youtube.com and twitch.tv are blocked in the agent's cloud environment, so it can only test platform links against a fake local site. Opening them lets it check real links nightly.
- **Steps:** same place as H-001 (the scheduled task's environment → Network access → Custom, keep the default package-manager list), add:
  ```
  youtube.com
  *.youtube.com
  *.googlevideo.com
  *.ytimg.com
  twitch.tv
  *.twitch.tv
  *.ttvnw.net
  *.jtvnw.net
  ```
- **Agent check:** `curl -sI https://www.youtube.com` returns 200 or 3xx.
- **Resolved:** checked 2026-12-09: youtube.com, i.ytimg.com and twitch.tv return 200. Testing real links is a new ROADMAP item (metadata only, no copyrighted downloads kept).

### H-008: Pick the website design (M6.5) — resolved 2026-12-03
- **Owner's answer:** **Design 2, "Confetti"** (bright and playful, the 1-2-3 flow). Implement it in the real web app.
- **Done 2026-12-04** (D-039): the real web app now uses it; screenshots in `docs/design/screenshots/web-confetti-*.png`.


### H-005: Which links should the site accept? — resolved 2026-11-21
- **Owner's answer:** direct links **plus YouTube and Twitch** (D-014). Later: connecting YouTube/TikTok accounts to publish clips (M8) and automation for a top paid tier (M9).

