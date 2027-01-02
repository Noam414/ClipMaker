# Lessons from the owner's earlier local project ("Shorts Maker")

Read on 2026-12-28 from a code-only zip the owner sent (Python/FastAPI/Celery + React; not in this
repo). The owner wants ClipMaker to take significant inspiration from it.

## Why YouTube worked there
- `download.py` used plain yt-dlp defaults. Cookies, proxy and PO-token server were optional settings, empty by default.
- It ran on the owner's own computer. Its own plan lists "YouTube blocks downloads from cloud/datacenter IPs" as the biggest risk, and "YouTube from a datacenter IP" as never tested.
- So nothing in its code gets past the block. The likely reason it worked is the home connection.
- On 2026-12-28 all 12 combinations (6 player clients, PO token on/off) hit the bot check on our Oracle server, while the same yt-dlp version worked from the agent VM.

## How it handled streams of hours
1. Audio only; the video stays remote and each clip reads just its seconds (ClipMaker does this too: D-020, D-077, D-079).
2. A per-second "hype" curve **before** transcription: loudness, YouTube live-chat replay speed, reaction words (KEKW, "clip it", חחח) and Twitch viewer clips (official Helix API). Chat is shifted back by the viewers' delay, found per stream by correlating it with loudness.
3. Only the best windows are transcribed: at most 40 min, or 25 % of the video, a quarter of that spread evenly.
4. Transcription on Groq's hosted `whisper-large-v3-turbo` (free daily quota), local Whisper as the fallback.
5. An LLM (Gemini, then Groq; free tiers) reads the whole timestamped transcript with `[CROWD chat ×4.1 · KEKW]` markers, picks the clips and quotes their first and last words; the quotes are matched to the real words to set exact cuts.

Times written in its own notes: 3.2 h Twitch VOD, 2 clips in 4.4 min; a 3.9 h stream, 3 clips in 7.7 min; another run 11 min for 2 clips (Gemini busy). Picking alone took ~3 min with Gemini.

## What to bring over
| # | Item | Why | Needs |
|---|---|---|---|
| 1 | Hype curve: YouTube chat replay + loudness, choosing pre-scan windows and as a ranking signal | ClipMaker ranks long inputs by speech density and loudness only | nothing; the chat comes from YouTube, so it needs H-007 solved |
| 2 | LLM reads the whole transcript and picks clips, with quote matching | today our LLM only re-scores 12 heuristic candidates, and is off | a Gemini or Groq key (H-004) |
| 3 | Twitch viewer clips as a signal | viewers already marked the moments; Twitch isn't blocked | a free Twitch developer app |
| 4 | Groq Whisper as an optional engine | better words, frees the server's CPU | a Groq key; sends audio to a third party (owner decision) |
| 5 | Split layout for gaming: facecam on top, game below | ClipMaker splits only two speakers | nothing |
| 6 | Sound effects, music, bleeping | optional polish | licensed assets |

## Second pass: editing and details (the whole zip, same day)
| # | Item | How the old project does it | ClipMaker today |
|---|---|---|---|
| 7 | Even loudness | `loudnorm=I=-14:TP=-1.5:LRA=11` on every clip | none: a quiet source gives a quiet clip |
| 8 | Camera like an editor | locked frame; moves only after the subject is > 12 % of the crop width off centre for 0.3 s; 0.35-0.6 s eased move; a hard cut instead of a pan above 35 %; 1.5 s hold per speaker | continuous smoothed following |
| 9 | Facecam detection details | small static face off centre; overlay border found as a persistent edge; the layout is remembered for the stream, and earlier clips are framed again once found | none |
| 10 | Post text | description (≤ 150 characters) and 3-5 hashtags per clip in the clip's language, Copy button (LLM) | none |
| 11 | Explained score | Hook, Flow, Value, Trend, Crowd shown apart, plus the reason the clip was picked | one score |
| 12 | Profanity (EN + HE) | masks the caption and mutes or bleeps the word from the same detection | none |
| 13 | Clip length choice | 15-30, 30-70, 60-90, 90-180 s | fixed 15-60 s |
| 14 | Pre-scan windows start early | ~65 % of each 150 s window lies before the peak, since a reaction follows its cause; a quarter of the budget is spread evenly | fixed 120 s windows |
| 15 | Cross-dissolves count as shot changes | compares frames half a second apart | hard cuts only |
| 16 | Blurred background layout | 16:9 picture over a blurred copy, for screens and slides | crop only |
| 17 | LLM falls back between providers | repair retry, then the next provider; daily budgets; long transcripts cut to fit | one provider |

Its strongest speed number: Groq transcribed 22.5 min of audio (9 windows of a 92-min stream) in ~10 s.
This may be the "few seconds" the owner remembers; whole jobs took minutes.

Not worth copying: Demucs voice isolation (slow on CPU, and switched off in its own code), Celery + Redis,
clips rendered one at a time, MediaPipe FaceMesh in place of our voice + mouth speaker detection.
Its word lists for profanity need care: they flag ordinary insults such as "אידיוט".

ClipMaker is already ahead on: exact captions per clip, preview before the MP4, clips in parallel, one
extraction per link, copied sections, one failed clip not failing the job.

## YouTube access: options
1. **Run ClipMaker at home** (`clipmaker serve`): closest to the old project; only while that computer is on.
2. **Site on the server, YouTube traffic through home** (`CLIPMAKER_YTDLP_PROXY` to a private tunnel): no paid service; the home computer must be on, and every visitor's downloads use the owner's connection, so for private use only. Untested.
3. **Cookies of a separate Google account** (H-007 step 2): free; may expire or get flagged.
4. **Paid residential proxy** (H-007 step 3): the realistic choice for a public site.
