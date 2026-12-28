"""Speech-to-text with word timestamps, on CPU.

Approach (see D-002, D-016): Silero VAD splits the audio into speech chunks, and each
chunk is transcribed by Moonshine base (English) or Whisper (sherpa-onnx, int8, other
languages; the language is identified first when it isn't given), and word times inside a chunk are
spread proportionally to word length. Chunk edges come from the VAD, so word
timing error is bounded by the chunk, and sentence ends that coincide with a
pause (the common case) land close to the real boundary.
"""
from __future__ import annotations

import os
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

SAMPLE_RATE = 16000


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    language: str | None
    model: str
    segments: list[Segment]
    cached: bool = False  # read back from the transcript cache (D-035)
    prescan: dict | None = None  # what the pre-scan kept, when it ran (D-045)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments if s.text)

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def to_dict(self) -> dict:
        d = {"language": self.language, "model": self.model, "text": self.text,
             "segments": [asdict(s) for s in self.segments]}
        if self.cached:
            d["cached"] = True
        if self.prescan:
            d["prescan"] = self.prescan
        return d

    @classmethod
    def from_dict(cls, d: dict, cached: bool = False) -> "Transcript":
        segs = [Segment(s["start"], s["end"], s["text"], [Word(**w) for w in s.get("words", [])])
                for s in d.get("segments", [])]
        return cls(language=d.get("language"), model=d.get("model", ""), segments=segs, cached=cached,
                   prescan=d.get("prescan"))


ASR_VERSION = "2"  # bump when decoding changes, so cached transcripts aren't reused
TRANSDUCER_TAIL_S = 1.5  # silence fed after a chunk so a streaming model emits its last words
# A streaming model emits a word a little after it's spoken: on FLEURS he_il the first word
# came 0.25 s (median; p25 0.17, p75 0.42) after the speech onset, so captions would lag.
TRANSDUCER_LAG_S = 0.25


def decode_transducer(rec, samples, start: float) -> tuple[str, list[Word]]:
    """Decode one VAD chunk with a streaming transducer; words carry the model's own times
    (the time of each word's first token), not times spread by length."""
    import numpy as np

    stream = rec.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    stream.accept_waveform(SAMPLE_RATE, np.zeros(int(TRANSDUCER_TAIL_S * SAMPLE_RATE), dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    res = rec.get_result_all(stream)
    end = start + len(samples) / SAMPLE_RATE
    return res.text.strip(), words_from_tokens(list(res.tokens), list(res.timestamps), start, end)


def words_from_tokens(tokens: list[str], times: list[float], start: float, end: float) -> list[Word]:
    """BPE tokens (a leading "▁" or space starts a word) with their emission times -> words. A word ends where
    the next one starts (capped at 1.2 s past its last token), the last one at the chunk end."""
    groups: list[tuple[str, float, float]] = []
    for tok, t in zip(tokens, times):
        t = start + max(0.0, float(t) - TRANSDUCER_LAG_S)
        if tok[:1] in ("▁", " ") or not groups:
            word = tok.lstrip("▁ ")
            if word:
                groups.append((word, t, t))
            elif not groups:
                continue
            else:
                groups.append(("", t, t))
        else:
            w, a, _ = groups[-1]
            groups[-1] = (w + tok, a, t)
    groups = [g for g in groups if g[0]]
    words = []
    for i, (w, a, last) in enumerate(groups):
        nxt = groups[i + 1][1] if i + 1 < len(groups) else end
        b = min(nxt, max(last + 0.2, a + 0.1) + 1.0, end)
        words.append(Word(round(min(a, end), 3), round(max(b, min(a, end)), 3), w))
    return words


def spread_words(text: str, start: float, end: float) -> list[Word]:
    """Assign each whitespace-separated word a time span proportional to its length."""
    tokens = text.split()
    if not tokens:
        return []
    weights = [len(t) + 1 for t in tokens]  # +1 approximates the inter-word gap
    total = sum(weights)
    span = max(end - start, 0.0)
    words, t = [], start
    for tok, w in zip(tokens, weights):
        dur = span * w / total
        words.append(Word(round(t, 3), round(t + dur, 3), tok))
        t += dur
    words[-1].end = round(end, 3)
    return words


def pcm_args() -> list[str]:
    """ffmpeg output options for the audio every step works on."""
    return ["-vn", "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE)]


def load_audio(path: str | Path):
    """Mono 16 kHz float32 samples (may exceed [-1, 1] slightly: use `clipped()` before a model).

    ffmpeg writes float32 to a temporary file. On Linux/macOS the file is memory-mapped
    read-only and unlinked right away, so the audio lives in the page cache, which the kernel
    can drop and re-read, instead of process memory (D-042; before: 0.47 GB of RAM for 2 h of
    audio, D-041). On Windows, where an open mapped file can't be deleted, it is read into RAM.
    """
    import tempfile

    import numpy as np

    tmp = tempfile.mkdtemp(prefix="clipmaker-audio-")
    raw = Path(tmp) / "audio.f32"
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), *pcm_args(), "-y", str(raw)],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.decode(errors='replace')[:300]}")
        if raw.stat().st_size < 4:
            return np.zeros(0, np.float32)
        if os.name == "nt":
            return np.fromfile(raw, dtype=np.float32)
        return np.memmap(raw, dtype=np.float32, mode="r")  # the mapping outlives the unlink below
    finally:
        raw.unlink(missing_ok=True)
        os.rmdir(tmp)


def load_audio_range(path: str | Path, start: float, end: float):
    """(samples, start) for [start, end) of `path`: mono 16 kHz float32 in [-1, 1], decoded
    from that range only (the refine pass needs a clip's audio, not the whole input's)."""
    import numpy as np

    start = max(0.0, start)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(path),
         "-t", f"{max(end - start, 0.01):.3f}", "-vn", "-f", "f32le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-"], capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.decode(errors='replace')[:300]}")
    samples = np.frombuffer(proc.stdout[:len(proc.stdout) // 4 * 4], dtype=np.float32)
    return clipped(samples[:int(round((end - start) * SAMPLE_RATE))]), start


def clipped(samples):
    """A [-1, 1] float32 copy of `samples` (a slice of the read-only audio map)."""
    import numpy as np

    return np.clip(samples, -1.0, 1.0, dtype=np.float32)


VAD_BUFFER_S = 120  # the detector only buffers the current speech run (<= max_chunk_s) plus padding


GATE_FRAME_S = 0.5     # energy gate resolution
GATE_DBFS = -50.0      # frames quieter than this (RMS) are near-silent
GATE_MIN_GAP_S = 2.0   # only near-silent stretches at least this long are skipped
VAD_BLOCK_S = 300.0    # longer active regions are split into blocks of about this size


def active_regions(audio, frame_s: float = GATE_FRAME_S, dbfs: float = GATE_DBFS,
                   min_gap_s: float = GATE_MIN_GAP_S, block_s: float = VAD_BLOCK_S) -> list[tuple[int, int]]:
    """Sample ranges worth running VAD on (D-044): near-silent stretches of `min_gap_s` or more
    are skipped (keeping one frame of margin on each side), and long regions are split at
    their quietest frame near every `block_s`, so blocks can go through VAD in parallel."""
    import numpy as np

    frame = int(frame_s * SAMPLE_RATE)
    n = len(audio) // frame + (1 if len(audio) % frame else 0)
    if n == 0:
        return []
    rms = np.empty(n, np.float32)
    step = frame * 128
    for b in range(0, len(audio), step):  # in blocks: the audio may be a memory map
        x = np.asarray(audio[b:b + step], dtype=np.float32)
        k = len(x) // frame
        i = b // frame
        if k:
            rms[i:i + k] = np.sqrt(np.mean(np.square(x[:k * frame].reshape(k, frame)), axis=1))
        if len(x) % frame:
            rms[i + k] = np.sqrt(np.mean(np.square(x[k * frame:])))
    loud = rms >= 10 ** (dbfs / 20)
    active = loud.copy()
    active[1:] |= loud[:-1]  # one frame of margin before and after anything loud
    active[:-1] |= loud[1:]
    regions: list[list[int]] = []
    min_gap = int(round(min_gap_s / frame_s))
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if regions and i - regions[-1][1] < min_gap:
            regions[-1][1] = j  # a short quiet gap: keep it inside the region
        else:
            regions.append([i, j])
        i = j
    block = max(1, int(block_s / frame_s))
    out: list[tuple[int, int]] = []
    for a, b in regions:
        while b - a > block + block // 2:  # cut near a + block, at the quietest frame
            lo, hi = a + block - block // 10, a + block + block // 10
            cut = lo + int(np.argmin(rms[lo:hi]))
            out.append((a, cut))
            a = cut
        out.append((a, b))
    return [(a * frame, min(b * frame, len(audio))) for a, b in out]


def vad_chunks(audio, vad_model: Path, max_chunk_s: float = 20.0,
               workers: int | None = None, memo=None) -> list[tuple[float, object]]:
    """Speech runs as (start seconds, samples), in order. The samples are views into `audio`,
    not copies (D-042). Near-silent stretches are skipped and the rest goes through VAD in
    blocks on parallel threads (D-044; sherpa-onnx releases the GIL while it runs)."""
    regions = active_regions(audio)
    workers = max(1, min(workers or _threads(), len(regions) or 1))
    if workers == 1:
        parts = [region_chunks(audio, a, b, memo, vad_model, max_chunk_s) for a, b in regions]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(lambda r: region_chunks(audio, r[0], r[1], memo, vad_model, max_chunk_s), regions))
    return [c for part in parts for c in part]


def region_chunks(audio, lo: int, hi: int, memo=None, vad_model: Path | None = None,
                  max_chunk_s: float = 20.0) -> list[tuple[float, object]]:
    """`_vad_region`, or its result remembered in `memo` (`early.Memo`) for the same samples."""
    from clipmaker import models

    def run() -> list[tuple[float, object]]:
        return _vad_region(audio, lo, hi, vad_model or models.silero_vad(), max_chunk_s)

    if memo is None:
        return run()
    # remembered as positions, so the chunks are always views into the caller's `audio`
    spans = memo.run(("vad", lo, max_chunk_s), audio[lo:hi],
                     lambda: [(round(start * SAMPLE_RATE), len(samples)) for start, samples in run()])
    return [(start / SAMPLE_RATE, audio[start:start + n]) for start, n in spans]


def _vad_region(audio, lo: int, hi: int, vad_model: Path, max_chunk_s: float) -> list[tuple[float, object]]:
    """Silero VAD over audio[lo:hi] with a fresh detector; starts are absolute."""
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(vad_model)
    cfg.silero_vad.min_silence_duration = 0.3
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = max_chunk_s
    cfg.sample_rate = SAMPLE_RATE
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=VAD_BUFFER_S)
    chunks: list[tuple[float, object]] = []

    def drain():
        while not vad.empty():
            start = lo + vad.front.start
            n = len(vad.front.samples)
            chunks.append((start / SAMPLE_RATE, audio[start:start + n]))
            vad.pop()

    window = cfg.silero_vad.window_size or 512
    block = window * 2000  # clip ~64 s at a time, not the whole file
    for b in range(lo, hi, block):
        part = clipped(audio[b:min(b + block, hi)])
        for i in range(0, len(part), window):
            vad.accept_waveform(part[i:i + window])
            drain()
    vad.flush()
    drain()
    return chunks


BLIP_MAX_S = 1.0  # a speech run this short ...
BLIP_GAP_S = 5.0  # ... with this much non-speech on both sides is a blip (D-043)


def drop_blips(chunks, max_s: float = BLIP_MAX_S, gap_s: float = BLIP_GAP_S):
    """Drop isolated speech blips: runs under `max_s` with no other speech within `gap_s` on
    either side (a single shout over game sounds, a word from a TV in the background). They
    can't make a clip and only add a stray caption line. Kept if nothing else would remain."""
    spans = [(start, start + len(samples) / SAMPLE_RATE) for start, samples in chunks]
    keep = []
    for i, (start, end) in enumerate(spans):
        before = start - spans[i - 1][1] if i > 0 else float("inf")
        after = spans[i + 1][0] - end if i + 1 < len(spans) else float("inf")
        keep.append(not (end - start < max_s and before >= gap_s and after >= gap_s))
    if not any(keep):
        return list(chunks)
    return [c for c, k in zip(chunks, keep) if k]


PRESCAN_MIN_S = 3600.0   # inputs longer than this are pre-scanned unless "thorough" (D-045)
PRESCAN_WINDOW_S = 120.0  # the timeline is ranked in windows of this size
PRESCAN_KEEP = 0.4        # share of the speech that is fully transcribed


def prescan_wanted(duration_s: float, prescan: bool | None = None) -> bool:
    """`prescan` forces it on or off; otherwise it runs for inputs over an hour unless
    `CLIPMAKER_THOROUGH=1` (owner 2026-12-03: fast by default, "thorough" as an option)."""
    if prescan is not None:
        return prescan
    if os.environ.get("CLIPMAKER_THOROUGH", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    return duration_s > PRESCAN_MIN_S


def _rank(values: list[float]) -> list[float]:
    """Percentile rank 0..1 of each value (ties share the lower rank)."""
    if len(values) < 2:
        return [1.0] * len(values)
    order = sorted(values)
    return [order.index(v) / (len(values) - 1) for v in values]


def prescan(chunks, keep: float = PRESCAN_KEEP, window_s: float = PRESCAN_WINDOW_S):
    """Pick the speech worth transcribing in a long input (D-045). The timeline is cut into
    windows ranked by speech density and loudness (louder than the rest of the file = more
    excited), each smoothed with its neighbours so hot stretches stay together; the best
    windows are kept until they hold `keep` of all speech. Returns (kept chunks, info)."""
    import numpy as np

    if not chunks or keep >= 1.0:
        return list(chunks), None
    spans = []
    for start, samples in chunks:
        dur = len(samples) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if len(samples) else 0.0
        spans.append((start, dur, 20 * np.log10(max(rms, 1e-9))))
    n = int((spans[-1][0] + spans[-1][1]) // window_s) + 1
    speech = [0.0] * n
    loud = [[] for _ in range(n)]
    owner = []
    for start, dur, db in spans:
        w = min(int((start + dur / 2) // window_s), n - 1)  # a chunk belongs to its midpoint's window
        owner.append(w)
        speech[w] += dur
        loud[w].append((db, dur))
    mean_db = [sum(d * t for d, t in lw) / sum(t for _, t in lw) if lw else -200.0 for lw in loud]
    raw = [0.6 * d + 0.4 * l for d, l in zip(_rank(speech), _rank(mean_db))]
    score = [raw[i] + 0.25 * ((raw[i - 1] if i else 0.0) + (raw[i + 1] if i + 1 < n else 0.0))
             for i in range(n)]
    total = sum(speech)
    chosen: set[int] = set()
    kept_s = 0.0
    for i in sorted(range(n), key=lambda i: -score[i]):
        if kept_s >= keep * total:
            break
        if speech[i] > 0:
            chosen.add(i)
            kept_s += speech[i]
    kept = [c for c, w in zip(chunks, owner) if w in chosen]
    windows = [[round(i * window_s, 1), round((i + 1) * window_s, 1)] for i in sorted(chosen)]
    info = {"window_s": window_s, "kept_speech_s": round(kept_s, 1), "total_speech_s": round(total, 1),
            "windows": _merge_windows(windows)}
    return kept, info


def _merge_windows(windows: list[list[float]]) -> list[list[float]]:
    merged: list[list[float]] = []
    for a, b in windows:
        if merged and merged[-1][1] >= a:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


ENGLISH_ENGINES =("moonshine-base", "moonshine-tiny", "whisper")
LID_SECONDS = 30.0  # speech used to detect the language when none is given


def english_engine(selection_only: bool = False) -> str:
    """ASR engine for English: Moonshine base by default (D-016), Whisper as the fallback.
    `selection_only`: the words only pick the clips, because the refine pass re-transcribes
    the chosen clips for their captions; then Moonshine tiny is enough (D-072: the same top
    clips on long_talk, 8.5 s instead of 13.9 s on 4 cores). `CLIPMAKER_EN_ENGINE` wins."""
    default = "moonshine-tiny" if selection_only else "moonshine-base"
    engine = (os.environ.get("CLIPMAKER_EN_ENGINE", "").strip() or default).lower()
    if engine not in ENGLISH_ENGINES:
        raise ValueError(f"CLIPMAKER_EN_ENGINE={engine!r}; choose from {ENGLISH_ENGINES}")
    return engine


HEBREW_ENGINES = ("zipformer-he", "whisper")


def hebrew_engine() -> str:
    """ASR engine for Hebrew: ivrit.ai's Zipformer by default (D-063): on real Hebrew speech
    (FLEURS he_il) WER 0.20 at 0.03x real time, against Whisper base's 1.04 at 0.31x."""
    engine = os.environ.get("CLIPMAKER_HE_ENGINE", "zipformer-he").strip().lower()
    if engine not in HEBREW_ENGINES:
        raise ValueError(f"CLIPMAKER_HE_ENGINE={engine!r}; choose from {HEBREW_ENGINES}")
    return engine


def _threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def asr_workers(n_chunks: int) -> int:
    """Parallel recognizers: `CLIPMAKER_ASR_WORKERS`, else one per core (max 4). Measured on
    2 cores: 2 recognizers x 1 thread decode ~1.9x faster than 1 x 2 threads (D-021)."""
    env = os.environ.get("CLIPMAKER_ASR_WORKERS", "").strip()
    wanted = int(env) if env.isdigit() and int(env) > 0 else _threads()
    return max(1, min(wanted, n_chunks))


def _recognizer_threads(workers: int) -> int:
    return max(1, _threads() // workers)


def speech_sample(chunks, seconds: float = LID_SECONDS):
    """The first `seconds` of speech (VAD chunks joined), for language identification."""
    import numpy as np

    parts, total = [], 0
    for _, samples in chunks:
        parts.append(samples)
        total += len(samples)
        if total >= seconds * SAMPLE_RATE:
            break
    return clipped(np.concatenate(parts)[: int(seconds * SAMPLE_RATE)]) if parts else np.zeros(0, np.float32)


def detect_language(samples, whisper_model: str = "base") -> str:
    """Spoken-language ID with the Whisper encoder (one pass over <= 30 s of speech)."""
    import sherpa_onnx

    from clipmaker import models

    files = models.whisper(whisper_model)
    lid = sherpa_onnx.SpokenLanguageIdentification(sherpa_onnx.SpokenLanguageIdentificationConfig(
        whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
            encoder=str(files["encoder"]), decoder=str(files["decoder"])),
        num_threads=_threads()))
    stream = lid.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    return lid.compute(stream) or ""


def default_whisper() -> str:
    return os.environ.get("CLIPMAKER_WHISPER_MODEL", "base")


def remembered_language(chunks, whisper_model: str, memo=None) -> str:
    """`detect_language` on the first speech, or its result remembered in `memo`."""
    sample = speech_sample(chunks)
    if memo is None:
        return detect_language(sample, whisper_model)
    return memo.run(("language", whisper_model), sample, lambda: detect_language(sample, whisper_model))


def decode_chunk(rec, chunk, engine: str, language: str | None, memo=None) -> tuple[str, list[Word] | None]:
    """(text, words) of one VAD chunk; words only from engines with real token times."""
    start, samples = chunk

    def run() -> tuple[str, list[Word] | None]:
        if hasattr(rec, "is_ready"):  # streaming transducer (zipformer-he): real token times
            return decode_transducer(rec, clipped(samples), start)
        stream = rec.create_stream()
        raise_token_limits(stream)
        stream.accept_waveform(SAMPLE_RATE, clipped(samples))
        rec.decode_stream(stream)
        return stream.result.text.strip(), None

    if memo is None:
        return run()
    return memo.run(("decode", engine, language, start), samples, run)


def _recognizer(engine: str, language: str | None, threads: int | None = None):
    """(sherpa-onnx recognizer, model label) for `engine` ("whisper-<size>", "moonshine-<size>"
    or "zipformer-he")."""
    if engine == "zipformer-he":
        import sherpa_onnx

        from clipmaker import models
        f = models.zipformer_he()
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(f["tokens"]), encoder=str(f["encoder"]), decoder=str(f["decoder"]),
            joiner=str(f["joiner"]), model_type="zipformer2", num_threads=threads or _threads())
        return rec, "zipformer2-66m-he-int8"
    import sherpa_onnx

    from clipmaker import models

    kind, _, size = engine.partition("-")
    if kind == "moonshine":
        f = models.moonshine(size or "base")
        rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(f["preprocessor"]), encoder=str(f["encoder"]),
            uncached_decoder=str(f["uncached_decoder"]), cached_decoder=str(f["cached_decoder"]),
            tokens=str(f["tokens"]), num_threads=threads or _threads())
        return rec, f"moonshine-{size or 'base'}-int8"
    f = models.whisper(size)
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(f["encoder"]), decoder=str(f["decoder"]), tokens=str(f["tokens"]),
        language=language or "", task="transcribe", num_threads=threads or _threads())
    return rec, f"whisper-{size}-int8"


# sherpa-onnx stops Whisper at 6 tokens per second of audio by default. That's enough for
# English, but Hebrew (and most non-Latin scripts) needs 2-4 tokens per word, so real Hebrew
# speech was cut mid-sentence ("the decode stopped at the token limit"). Whisper's decoder
# allows 448 tokens; a VAD chunk is at most ~30 s.
WHISPER_TOKENS_PER_SECOND = 24
WHISPER_CONTEXT_TOKENS = 440


def raise_token_limits(stream) -> None:
    """Lift sherpa-onnx's per-stream Whisper token caps where the stream has them."""
    for key, value in (("max_tokens_per_second", WHISPER_TOKENS_PER_SECOND),
                       ("max_context_tokens", WHISPER_CONTEXT_TOKENS)):
        try:  # (has_option only reports options that were already set)
            stream.set_option(key, str(value))
        except (AttributeError, RuntimeError):  # older sherpa-onnx without per-stream options
            pass


def choose_engine(language: str | None, whisper_model: str, selection_only: bool = False) -> str:
    """English and Hebrew get their own fast engines; other languages stay on Whisper."""
    if language == "en":
        engine = english_engine(selection_only)
        return f"whisper-{whisper_model}" if engine == "whisper" else engine
    if language == "he":
        engine = hebrew_engine()
        return f"whisper-{whisper_model}" if engine == "whisper" else engine
    return f"whisper-{whisper_model}"


def transcribe(path: str | Path, language: str | None = None, model: str | None = None,
               prescan: bool | None = None, selection_only: bool = False, memo=None) -> Transcript:
    """`model` forces a Whisper size for every language (as before D-016); otherwise English
    uses `CLIPMAKER_EN_ENGINE` and other languages Whisper `CLIPMAKER_WHISPER_MODEL`.
    Without `language`, the language is identified from the first 30 s of speech.
    `prescan` (None = automatic, see `prescan_wanted`) transcribes only the best ~40 % of a
    long input's speech (D-045). `selection_only`: see `english_engine`. `memo`: results from
    `early.EarlyTranscriber`; they save work and never change the transcript (D-081)."""
    from clipmaker import transcript_cache

    whisper_model = model or default_whisper()
    audio = load_audio(path)
    scan = prescan_wanted(len(audio) / SAMPLE_RATE, prescan)
    key = transcript_cache.cache_key(audio, {"language": language, "model": model,
                                             "whisper": whisper_model,
                                             "en_engine": os.environ.get("CLIPMAKER_EN_ENGINE", "")
                                             or ("moonshine-tiny" if selection_only else ""),
                                             "he_engine": hebrew_engine() + ":" + ASR_VERSION,
                                             **({"prescan": True} if scan else {})})
    hit = transcript_cache.load(key)
    if hit is not None:
        return Transcript.from_dict(hit, cached=True)
    result = _transcribe_audio(audio, language, model, whisper_model, scan, selection_only,
                               **({"memo": memo} if memo else {}))
    transcript_cache.save(key, {k: v for k, v in result.to_dict().items() if k != "text"})
    return result


def _transcribe_audio(audio, language: str | None, model: str | None, whisper_model: str,
                      scan: bool = False, selection_only: bool = False, memo=None) -> Transcript:
    from clipmaker import models

    chunks = drop_blips(vad_chunks(audio, models.silero_vad(), memo=memo))
    if language is None and chunks:
        language = remembered_language(chunks, whisper_model, memo) or None
    scan_info = None
    if scan:
        chunks, scan_info = prescan(chunks)
    engine = f"whisper-{whisper_model}" if model else choose_engine(language, whisper_model, selection_only)
    # Chunks are decoded by several single-threaded recognizers in parallel (D-021): the
    # models' graphs don't scale well across threads, separate recognizers do.
    workers = asr_workers(len(chunks))
    threads = _recognizer_threads(workers)
    recognizers = queue.SimpleQueue()
    label = ""
    for _ in range(workers):
        spec = (engine, language, threads)
        rec, label = memo.recognizer(*spec, load=lambda: _recognizer(*spec)) if memo else _recognizer(*spec)
        recognizers.put(rec)
    if memo:
        memo.drop_recognizers()  # any it loaded beyond these

    def decode(chunk) -> tuple[str, list[Word] | None]:
        rec = recognizers.get()
        try:
            return decode_chunk(rec, chunk, engine, language, memo)
        finally:
            recognizers.put(rec)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        decoded = list(pool.map(decode, chunks))  # in chunk order
    segments: list[Segment] = []
    for (start, samples), (text, words) in zip(chunks, decoded):
        if not text:
            continue
        end = start + len(samples) / SAMPLE_RATE
        segments.append(Segment(round(start, 3), round(end, 3), text, words or spread_words(text, start, end)))
    return Transcript(language=language, model=label, segments=segments, prescan=scan_info)
