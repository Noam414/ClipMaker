# Speed plan: first clip in 15 seconds (owner request 2026-12-20)

> Owner: "make the process a matter of a few seconds, 15 seconds max … OpusClip does it in a
> second … search all you want." This is the top priority of the nightly runs until it is met
> or a written reason says what blocks it. The owner allows extended research time for it
> (still a single context, no subagents).

## The target, made measurable

- **T_first ≤ 15 s** (primary): from the moment a link is submitted, or an upload has finished,
  until the first clip **plays in the browser** with its captions and moving crop.
  Measured on the live server (Oracle A1, **4 OCPU / 24 GB**, no GPU) for a 10-, 30- and
  60-minute talk video, Hebrew and English.
- **T_all** (secondary): until every clip is a finished MP4 (download/post ready). Goal: under
  a minute for a 30-minute video, but never on the path to T_first.
- **Upload time** is reported separately (it depends on the user's connection), and is attacked
  separately (step B below).
- Eval: add `time_to_first_preview_s` and keep `time_to_all_clips_s`; the speed report in
  `metrics.py` gets both, with the stage breakdown.

## Where the time goes today (measured 2026-12-20, 4-core x86 VM; the server is ARM)

`long_talk` (11 min, English, 1080p), stages in seconds: transcribe 13.1 · refine (accurate
captions) 18.5 · scenes 7.3 · render 19.4 (5 clips) → **~58 s to all clips**, and the first
clip only appears after transcription + refine + scenes + its own render (~40 s).
Hebrew uses the Zipformer (RTF 0.033 on 2 cores → about 2 min for an hour, before rendering).
Uploading a 1 GB file takes minutes on a home connection — more than all processing.

So 15 s cannot come from shaving each stage; the work has to move off the critical path.

## Strategies (ranked by expected gain; each needs measuring before it is kept)

A. **Preview first, render later.** Show a clip as soon as its start/end, camera path and
   words are known: the browser plays the *source* video (or a low-res proxy) cropped by the
   camera keyframes (CSS transform per frame) with captions drawn in the page. MP4 rendering
   runs in the background and only blocks download/post. Removes render (and most of reframe)
   from T_first.
B. **Audio first.** For links: fetch audio only (already, D-020), start transcribing while it
   downloads (chunked/streaming), fetch video sections for the chosen clips after. For uploads:
   extract and compress the audio **in the browser** (WebCodecs / Web Audio, or ffmpeg.wasm
   as a fallback) and upload it first (~30 MB per hour at 64 kbit/s), then the video in the
   background (resumable). Processing starts seconds after the user picks a file.
C. **Pipeline everything.** Transcribe VAD chunks as audio arrives; score candidates
   incrementally; emit the first clip as soon as a strong, complete candidate exists in the
   transcribed part (the rest keeps improving the ranking). The Hebrew Zipformer is a
   *streaming* model, so this fits it naturally.
D. **Faster speech recognition.** Use all cores (one recognizer per core, D-021); measure
   English streaming Zipformer/Parakeet-class models in sherpa-onnx against Moonshine; make
   "accurate captions" (refine) run per clip in the background after the preview, not
   before it. Optional: a cloud Whisper API (OpenAI-compatible, e.g. Groq) behind a key for
   sub-10-s transcription of an hour (needs the owner's key and a cost decision → NEEDS_HUMAN).
E. **Cheaper vision.** Face detection at low fps on a downscaled proxy for the preview path;
   scene cuts only inside chosen clips (already); share decoded frames between scene
   detection and reframing.
F. **Faster final renders.** Already ultrafast + bicubic (D-065). Next: 720p option for
   previews/proxies, hardware encoders if the server ever has them, or rendering the final MP4
   in the browser with WebCodecs (no server CPU) where supported.
G. **More hardware** only with a written cost estimate (GPU instance per hour vs. per video)
   for the owner.

## Research questions (search the web; cite sources in DECISIONS.md)

1. What do OpusClip and similar products actually deliver (time to first clip for a 30/60-min
   video), and what do their public docs, job posts or engineering blogs say about how
   (GPU ASR, preview players, progressive results)? Don't copy their UI or assets.
2. Browser-side media: WebCodecs/AudioDecoder support (Chrome, Safari iOS, Firefox) for
   extracting audio from an MP4/MOV without uploading it; ffmpeg.wasm speed and size.
3. Fastest CPU ASR on ARM (Ampere A1) with word times for English and Hebrew in sherpa-onnx;
   RTF with 1 vs 4 threads; streaming vs offline.
4. Smooth crop preview in the browser: requestVideoFrameCallback + CSS transforms vs canvas;
   iPhone Safari behaviour.
5. Cloud ASR options (latency for 1 h of audio, price, Hebrew quality, data handling).

## Milestones (one per night; split further if needed)

1. Measure the live server (owner's first real Hebrew video; stage timings from the job
   record), add `time_to_first_preview_s` to the eval, answer research questions 1–3, and
   write the chosen design in DECISIONS.md.
2. Preview-first page (A): the project page plays clips from the source with crop keyframes
   and live captions before their MP4 exists; MP4 render moves to the background.
3. Pipelined audio-first processing for links (B + C): first preview while the rest of the
   audio is still being transcribed.
4. Browser-side audio extraction for uploads (B).
5. Refine and scene detection off the critical path (D, E); re-measure on the server and
   report T_first for 10/30/60-min Hebrew and English videos in the PR.
