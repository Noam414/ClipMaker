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
        return d

    @classmethod
    def from_dict(cls, d: dict, cached: bool = False) -> "Transcript":
        segs = [Segment(s["start"], s["end"], s["text"], [Word(**w) for w in s.get("words", [])])
                for s in d.get("segments", [])]
        return cls(language=d.get("language"), model=d.get("model", ""), segments=segs, cached=cached)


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
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-y", str(raw)],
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
               workers: int | None = None) -> list[tuple[float, object]]:
    """Speech runs as (start seconds, samples), in order. The samples are views into `audio`,
    not copies (D-042). Near-silent stretches are skipped and the rest goes through VAD in
    blocks on parallel threads (D-044; sherpa-onnx releases the GIL while it runs)."""
    regions = active_regions(audio)
    workers = max(1, min(workers or _threads(), len(regions) or 1))
    if workers == 1:
        parts = [_vad_region(audio, a, b, vad_model, max_chunk_s) for a, b in regions]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(lambda r: _vad_region(audio, r[0], r[1], vad_model, max_chunk_s), regions))
    return [c for part in parts for c in part]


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


ENGLISH_ENGINES =("moonshine-base", "moonshine-tiny", "whisper")
LID_SECONDS = 30.0  # speech used to detect the language when none is given


def english_engine() -> str:
    """ASR engine for English: Moonshine base by default (D-016), Whisper as the fallback."""
    engine = os.environ.get("CLIPMAKER_EN_ENGINE", "moonshine-base").strip().lower()
    if engine not in ENGLISH_ENGINES:
        raise ValueError(f"CLIPMAKER_EN_ENGINE={engine!r}; choose from {ENGLISH_ENGINES}")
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


def _recognizer(engine: str, language: str | None, threads: int | None = None):
    """(sherpa-onnx recognizer, model label) for `engine` ("whisper-<size>" or "moonshine-<size>")."""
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


def choose_engine(language: str | None, whisper_model: str) -> str:
    """English goes to the faster English engine; everything else (Hebrew) stays on Whisper."""
    if language == "en":
        engine = english_engine()
        return f"whisper-{whisper_model}" if engine == "whisper" else engine
    return f"whisper-{whisper_model}"


def transcribe(path: str | Path, language: str | None = None, model: str | None = None) -> Transcript:
    """`model` forces a Whisper size for every language (as before D-016); otherwise English
    uses `CLIPMAKER_EN_ENGINE` and other languages Whisper `CLIPMAKER_WHISPER_MODEL`.
    Without `language`, the language is identified from the first 30 s of speech."""
    from clipmaker import transcript_cache

    whisper_model = model or os.environ.get("CLIPMAKER_WHISPER_MODEL", "base")
    audio = load_audio(path)
    key = transcript_cache.cache_key(audio, {"language": language, "model": model,
                                             "whisper": whisper_model,
                                             "en_engine": os.environ.get("CLIPMAKER_EN_ENGINE", "")})
    hit = transcript_cache.load(key)
    if hit is not None:
        return Transcript.from_dict(hit, cached=True)
    result = _transcribe_audio(audio, language, model, whisper_model)
    transcript_cache.save(key, {k: v for k, v in result.to_dict().items() if k != "text"})
    return result


def _transcribe_audio(audio, language: str | None, model: str | None, whisper_model: str) -> Transcript:
    from clipmaker import models

    chunks = drop_blips(vad_chunks(audio, models.silero_vad()))
    if language is None and chunks:
        language = detect_language(speech_sample(chunks), whisper_model) or None
    engine = f"whisper-{whisper_model}" if model else choose_engine(language, whisper_model)
    # Chunks are decoded by several single-threaded recognizers in parallel (D-021): the
    # models' graphs don't scale well across threads, separate recognizers do.
    workers = asr_workers(len(chunks))
    threads = _recognizer_threads(workers)
    recognizers = queue.SimpleQueue()
    label = ""
    for _ in range(workers):
        rec, label = _recognizer(engine, language, threads)
        recognizers.put(rec)

    def decode(chunk) -> str:
        rec = recognizers.get()
        try:
            stream = rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, clipped(chunk[1]))
            rec.decode_stream(stream)
            return stream.result.text.strip()
        finally:
            recognizers.put(rec)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        texts = list(pool.map(decode, chunks))  # in chunk order
    segments: list[Segment] = []
    for (start, samples), text in zip(chunks, texts):
        if not text:
            continue
        end = start + len(samples) / SAMPLE_RATE
        segments.append(Segment(round(start, 3), round(end, 3), text, spread_words(text, start, end)))
    return Transcript(language=language, model=label, segments=segments)
