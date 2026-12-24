"""YouTube-like auto captions built from a fixture's ground truth: lower case, no punctuation,
~7-word overlapping events with word starts only, small timing errors and a few wrong words."""
import random
import re
import subprocess
from pathlib import Path


def json3(gt: dict, word_errors: float = 0.06, seed: int = 7) -> dict:
    from clipmaker.transcribe import spread_words

    rng = random.Random(seed)
    events = [{"tStartMs": 0, "dDurationMs": int(gt["duration"] * 1000), "id": 1}]  # window event, no text
    for seg in gt["speech_segments"]:
        words = spread_words(seg["text"], seg["start"], seg["end"])
        for i in range(0, len(words), 7):
            line = words[i:i + 7]
            t0 = int(max(0.0, line[0].start + rng.uniform(-0.1, 0.1)) * 1000)
            segs = []
            for k, w in enumerate(line):
                text = re.sub(r"[^\w\s']", "", w.word).lower()
                if rng.random() < word_errors:
                    text = rng.choice(["the", "uh", "and", "thing", "maybe"])
                segs.append({"utf8": (" " if k else "") + text, "acAsrConf": 255,
                             **({"tOffsetMs": max(1, int(w.start * 1000) - t0)} if k else {})})
            events.append({"tStartMs": t0, "dDurationMs": 4000, "wWinId": 1, "segs": segs})
            events.append({"tStartMs": t0 + 2000, "dDurationMs": 2000, "aAppend": 1, "segs": [{"utf8": "\n"}]})
    return {"wireMagic": "pb3", "events": events}


def local_sections(video: Path, dest: Path, duration: float, pad: float):
    """A `video_source` that cuts a local file, as a stream copy, like platforms.copy_section."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    def source(clip):
        a, b = max(0.0, clip["start"] - pad), min(duration, clip["end"] + pad)
        out = dest / f"{clip['id']}_source.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}",
                        "-c", "copy", str(out)], check=True)
        return out, a
    return source
