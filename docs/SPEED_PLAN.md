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

## Owner decision 2026-12-23: no paid GPU; speed only from changes that keep quality

A GPU server on Oracle costs about $2 per hour (A10, ~$1,460 per month always on), which the owner
finds far too expensive for now. So the speed work continues **on the CPUs we have**, and only with
changes that **do not lower the quality of anything** (the clips chosen, captions, crop, image,
sound). D-072 brought long_talk (11 min, 4 cores) to: first preview 12.8 s, first MP4 21.6 s, all
5 MP4s 42.8 s. The remaining work is ~170 core-seconds; what is left is to cut that work without
changing the output.

### Rules for every item below

1. **Measure A/B on the same VM**, in the same run: `python3 scripts/bench_speed.py long_talk --runs 2`
   on the old code (a `git worktree` of the previous commit) and on the new one. Report medians.
   VMs differ a lot between nights, so never compare against an older night's numbers.
2. **Prove quality is unchanged** before keeping a change. Each item names its check. On top of that, the full
   eval must keep every quality metric at least as good as before: `boundary_accuracy`, `hook_start_rate`,
   `dead_air_remaining_s`, `face_inside_rate`, scene-cut precision/recall, `valid_output_rate`,
   `clip_caption_wer` (per fixture, not only the average), `split_faces_inside_rate`, `aspect_*`.
3. If a change saves < 3 % of `total_seconds` and of `first_clip_seconds`, don't keep it (complexity
   isn't free). If quality moves at all, revert, and write down what you measured in DECISIONS.md.
4. One or two items per night, top-down. Each item gets its line in ROADMAP.md (M10) and its
   numbers in the nightly log.

### Items, in order (research 2026-12-23; sources at the end)

1. **The MP4 a user asks for goes first.** Keep encoding all clips in the background, but when a user
   clicks Download/Post on a clip whose MP4 isn't ready, it moves to the front of the queue and gets the
   normal-priority "lead" worker (`pipeline.Workers`, D-072). This needs a small cross-process
   signal (the web app and the job worker share the database: e.g. a `wanted_at` on the clip row that the
   running job polls between tasks). The page shows "Making your download… ~5 s". Quality check: the MP4
   is byte-for-byte the same as without the click (same command).
2. **Decode each clip once** for analysis: scene detection (`scenes.detect_scene_cuts_in`, 320 px) and
   the face sampling for the camera path (`reframe.sample_frames`) each decode the same 1080p
   range. Use one ffmpeg run with `split` (one branch `scale=320:-2,scdet` → stderr, one branch
   `fps=…,scale=…` → rawvideo on stdout), over the padded range. Saves ~2.7 core-seconds per clip.
   Quality check: identical scene cuts and identical crop track (`crop_track`) on every fixture.
3. **Cap x264 threads when several clips encode at once.** Reports from ffmpeg users: x264 `ultrafast`
   scales poorly past 2–4 threads per encode, and several encodes with capped threads beat one wide one.
   Today each parallel encode uses x264's default (1.5 × cores) → oversubscription. Benchmark 4 parallel
   encodes with `-threads 1`, `2` and default (total time of the 5 long_talk clips), and the lead
   (best) clip alone at default. Quality check: same CRF and preset, so same quality per frame;
   confirm valid output and file size within ±2 %.
4. **libass startup:** libass may scan every system font. Check how long a render with captions
   takes to start (`-t 0.1` render) with and without a fontconfig that only sees our fonts dir
   (`FONTCONFIG_FILE` pointing to a minimal config). Quality check: identical caption frames (compare
   two PNGs from the same timestamp pixel-for-pixel).
5. **Refine all clips in one batch:** faster-whisper's `BatchedInferencePipeline` (the README reports
   small int8 on CPU 1m42s → 51s with `batch_size=8`) could decode the 5 clips' 30-s windows as one
   batch instead of 2 at a time. Check that word timestamps work in the batched path with
   `clip_timestamps`/concatenated clip audio, and RAM (README: 1.5 → 3.6 GB at batch 8; the server
   has 24 GB, the VM 8). Quality check: refined words identical (or `refined_clip_caption_wer` unchanged
   and word times within 0.05 s) on long_talk and the FLEURS-style English fixtures.
6. **Faster VAD with the same output:** `fast-silero-vad` (PyPI, claims ~3x Silero's throughput with
   the same speech probabilities); TEN VAD (in sherpa-onnx, vendor claims ~1.5x less CPU but its
   accuracy on noise is disputed → only if chunks are identical). VAD is ~3 s of the 8.5 s
   transcription on long_talk. Quality check: identical speech chunks (±30 ms) on every fixture.
   Check the license (MIT/Apache) and that it installs from PyPI/GitHub only.
7. **ARM (the live server is Ampere A1 = Neoverse N1):** in the CI ARM job, print the onnxruntime
   version bundled with sherpa-onnx and benchmark ASR with 1/2/4 recognizer threads. ONNX Runtime ≥ 1.22
   uses Arm's KleidiAI kernels (Arm reports up to ~1.9–2.6x on other Arm cores; N1 is not listed,
   so measure). CTranslate2's ARM wheels have Ruy and OpenBLAS backends: compare
   `CT2_USE_EXPERIMENTAL_PACKED_GEMM`/backend options for the refine model on the ARM runner.
   Quality check: identical transcripts.
8. **(Research only) Moonshine v2 streaming models** (arXiv 2602.12241, Feb 2026: Tiny/Small/Medium
   streaming, published WER 12.0 / 7.84 / 6.65 % on the Open ASR leaderboard): if sherpa-onnx ships
   them as GitHub release assets (Hugging Face is blocked here), measure speed and WER against
   Moonshine base on our fixtures. Only adopt one that is both faster and at least as accurate.
9. **Re-check D-072's Moonshine tiny for picking clips** under the new rule: the eval showed the same
   top-3 clips and a better hook-start rate, but 1 of 5 long_talk clips differs and the in-page
   preview captions use the tiny words until the MP4 is ready. Compare tiny and base on every English
   fixture: if any selection metric is worse, or the chosen clips are worse against the fixtures'
   `hook` ground truth, go back to base (`english_engine`) and write why.

Not allowed under this decision (they lower quality): a smaller refine model (`base.en`), 720p
output, a faster x264 preset than today's with a higher CRF, picking clips from a partial
transcript, sending audio to a cloud ASR. They stay owner decisions.

Sources (2026-12-23): faster-whisper README (batched CPU numbers) https://pypi.org/project/faster-whisper ;
CTranslate2 (ARM backends) https://github.com/OpenNMT/CTranslate2 ; ONNX Runtime + KleidiAI
https://onnxruntime.ai/docs/performance/kleidiai/ and
https://developer.arm.com/community/arm-community-blogs/b/servers-and-cloud-computing-blog/posts/accelerate-llm-inference-with-onnx-runtime-on-arm-neoverse-powered-microsoft-cobalt-100 ;
x264 thread scaling https://ffmpeg.org/pipermail/ffmpeg-user/2015-December/029378.html and
https://lists.ffmpeg.org/pipermail/ffmpeg-user/2011-March/000081.html ; libass font loading
https://forum.videohelp.com/showthread.php?p=2272919 ; fast-silero-vad https://pypi.org/project/fast-silero-vad/ ;
TEN VAD https://github.com/TEN-framework/ten-vad ; Moonshine v2 https://arxiv.org/abs/2602.12241 and
https://moonshine-voice.readthedocs.io/en/latest/models/accuracy/ ; Oracle GPU prices (third-party)
https://gpufinder.dev/providers/oci
