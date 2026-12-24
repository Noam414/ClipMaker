"""Who is talking, from the voice (M3, D-037).

The reframer follows the active speaker by lower-face motion (D-007). That fails when
faces barely move (a still camera on calm talkers, a small or compressed face). This
module adds the audio side:

1. Decode the clip's audio (16 kHz mono) and keep 1.5 s windows (0.5 s hop) that hold speech
   (an energy gate relative to the clip's own loudness).
2. Embed each window with a speaker-embedding model (CAM++, sherpa-onnx) and group the
   windows by voice (average-linkage clustering on cosine similarity).
3. Turn the labels into turns (who talks when) with a small median filter.
4. Link each voice to a face by the motion evidence of the *whole clip*: the face whose
   lower face moves more while that voice talks than while the others do. A weak signal
   summed over many seconds is enough even when single seconds are ambiguous.

Everything degrades to the visual-only path: no model, one voice, or no face that clearly
belongs to a voice -> `None`.
"""
from __future__ import annotations

import itertools
import logging
import os
import subprocess
from pathlib import Path

import numpy as np

from clipmaker.media import require_tool

log = logging.getLogger(__name__)

SR = 16000
WIN_S = 1.5
HOP_S = 0.5
SAME_VOICE = 0.5      # merge clusters while their mean cosine similarity is above this
MIN_VOICE_S = 1.0     # a voice must cover this much of the clip to count
SPEECH_SHARE = 0.6    # share of a window's 20 ms frames that must be speech
LEAD_S = 0.25          # how much earlier than its first window centre a new voice starts


def enabled() -> bool:
    return os.environ.get("CLIPMAKER_AUDIO_SPEAKERS", "1").strip().lower() not in ("0", "false", "no", "off")


def load_audio(src: Path, start: float, end: float) -> np.ndarray:
    ffmpeg = require_tool("ffmpeg")
    cmd = [ffmpeg, "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        return np.zeros(0, np.float32)
    return np.frombuffer(proc.stdout, np.float32)


def speech_windows(audio: np.ndarray, sr: int = SR) -> list[tuple[float, float]]:
    """(start, end) seconds of the windows that are mostly speech."""
    frame = int(0.02 * sr)
    n = len(audio) // frame
    if n == 0:
        return []
    rms = np.sqrt((audio[: n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(axis=1))
    loud = np.percentile(rms, 95)
    if loud < 1e-3:
        return []
    speech = rms > max(1e-3, 0.1 * loud)
    out, win, hop = [], int(WIN_S / 0.02), int(HOP_S / 0.02)
    for i in range(0, max(1, n - win + 1), hop):
        if speech[i: i + win].mean() >= SPEECH_SHARE:
            out.append((i * 0.02, min(n, i + win) * 0.02))
    return out


def cluster(emb: np.ndarray, threshold: float = SAME_VOICE) -> list[int]:
    """Average-linkage agglomerative clustering of unit vectors; labels 0..k-1 by first use."""
    n = len(emb)
    if n == 0:
        return []
    total = (emb @ emb.T).astype(np.float64)  # sum of similarities between groups
    size = np.ones(n)
    groups = [[i] for i in range(n)]
    while len(groups) > 1:
        mean = total / np.outer(size, size)
        np.fill_diagonal(mean, -np.inf)
        a, b = np.unravel_index(int(np.argmax(mean)), mean.shape)
        if mean[a, b] < threshold:
            break
        a, b = min(a, b), max(a, b)
        total[a, :] += total[b, :]
        total[:, a] += total[:, b]
        total = np.delete(np.delete(total, b, 0), b, 1)
        size[a] += size[b]
        size = np.delete(size, b)
        groups[a] += groups.pop(b)
    label = np.empty(n, int)
    for k, g in enumerate(sorted(groups, key=min)):
        label[g] = k
    return label.tolist()


class Embedder:
    def __init__(self, model: Path | None = None) -> None:
        import sherpa_onnx

        from clipmaker.models import speaker_embedding

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model or speaker_embedding()), num_threads=1)
        self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        s = self._ex.create_stream()
        s.accept_waveform(SR, audio)
        s.input_finished()
        e = np.asarray(self._ex.compute(s), dtype=np.float64)
        return e / (np.linalg.norm(e) or 1.0)


def turns_from_labels(windows: list[tuple[float, float]], labels: list[int],
                      offset: float = 0.0) -> list[tuple[float, float, int]]:
    """Each window speaks for the hop around its centre; median-filter isolated labels,
    drop voices shorter than MIN_VOICE_S, merge neighbours. Times are shifted by `offset`."""
    if not windows:
        return []
    lab = list(labels)
    for i in range(1, len(lab) - 1):  # a lone window between two equal neighbours
        if lab[i - 1] == lab[i + 1] != lab[i] and windows[i + 1][0] - windows[i - 1][0] <= 2 * HOP_S + 1e-6:
            lab[i] = lab[i - 1]
    total = {k: lab.count(k) * HOP_S for k in set(lab)}
    out: list[list] = []
    for (w0, w1), k in zip(windows, lab):
        if total[k] < MIN_VOICE_S:
            continue
        c = (w0 + w1) / 2
        t0, t1 = c - HOP_S / 2 + offset, c + HOP_S / 2 + offset
        if out and out[-1][2] == k and t0 - out[-1][1] < 1e-6 + HOP_S:
            out[-1][1] = t1
        else:
            out.append([t0, t1, k])
    # a window's centre lags the speech onset: start a new voice's turn up to LEAD_S earlier,
    # never before the previous turn ends
    for i in range(1, len(out)):
        if out[i][2] != out[i - 1][2]:
            out[i][0] = max(out[i - 1][1], out[i][0] - LEAD_S)
    return [tuple(x) for x in out]


def diarize(src: Path, start: float, end: float, embedder: Embedder | None = None) -> list[tuple[float, float, int]]:
    """Speaker turns (source times) inside [start, end); [] when unavailable."""
    audio = load_audio(src, start, end)
    windows = speech_windows(audio)
    if len(windows) < 2:
        return []
    embedder = embedder or Embedder()
    emb = np.array([embedder(audio[int(a * SR): int(b * SR)]) for a, b in windows])
    return turns_from_labels(windows, cluster(emb), offset=start)


def voice_at(turns: list[tuple[float, float, int]], times: list[float]) -> list[int | None]:
    out: list[int | None] = []
    for t in times:
        out.append(next((k for a, b, k in turns if a <= t < b), None))
    return out


def link_voices(voice: list[int | None], activity: list[np.ndarray], min_gain: float = 0.05) -> dict[int, int]:
    """Map voice label -> face track by whole-clip motion evidence: for voice v and track k,
    the gain is k's mean motion while v talks minus while the other voices talk (relative to
    k's mean). The best one-to-one assignment is found; pairs without a clear positive gain
    are left out, and at least two voices must be linked to two faces, else {}."""
    labels = sorted({v for v in voice if v is not None})
    if len(labels) < 2 or len(activity) < 2:
        return {}
    v = np.array([-1 if x is None else x for x in voice])
    gain = np.full((len(labels), len(activity)), -np.inf)
    for i, lab in enumerate(labels):
        on, off = v == lab, (v >= 0) & (v != lab)
        for k, act in enumerate(activity):
            scale = float(act[v >= 0].mean()) or 1e-9
            gain[i, k] = (act[on].mean() - act[off].mean()) / scale
    n = min(len(labels), len(activity))
    best, mapping = -np.inf, {}
    for rows in itertools.combinations(range(len(labels)), n):
        for perm in itertools.permutations(range(len(activity)), n):
            s = sum(max(gain[i, k], 0.0) for i, k in zip(rows, perm))
            if s > best:
                best, mapping = s, {labels[i]: k for i, k in zip(rows, perm) if gain[i, k] >= min_gain}
    return mapping if len(mapping) >= 2 else {}


def speaker_per_sample(voice: list[int | None], mapping: dict[int, int], visual: list[int],
                       hold: int = 3) -> list[int] | None:
    """Track index per sample from the voices; pauses keep the last speaker, unmapped voices
    and the time before the first voice use the visual pick. Runs shorter than `hold`
    samples are absorbed (no flicker). None when the audio adds nothing."""
    if not mapping:
        return None
    out, cur = [], None
    for i, x in enumerate(voice):
        if x is not None and x in mapping:
            cur = mapping[x]
        out.append(cur if cur is not None else visual[i])
    # absorb short runs
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        if j - i < hold and i > 0 and j < len(out) and out[i - 1] == out[j]:
            out[i:j] = [out[i - 1]] * (j - i)
        i = j
    return out
