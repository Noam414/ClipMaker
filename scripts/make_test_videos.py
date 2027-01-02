#!/usr/bin/env python3
"""Generate synthetic test videos plus exact ground truth for ClipMaker evals.

Everything is generated locally (no downloads), so it works inside a cloud VM
with restricted network access. Stdlib only.

Requirements on PATH: ffmpeg, ffprobe, espeak-ng
    apt-get install -y ffmpeg espeak-ng

Usage:
    python3 scripts/make_test_videos.py                # writes tests/fixtures/videos/
    python3 scripts/make_test_videos.py --out DIR --force

Output:
    <out>/<name>.mp4         one file per fixture
    <out>/manifest.json      ground truth for every fixture:
                             speech segments with exact start/end + text,
                             dead-air ranges, hard scene cuts, and the
                             "face" position over time (for reframing evals).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "tests" / "fixtures" / "videos"

# --------------------------------------------------------------------------- #
# Fixture scripts. Each item is (text, pause_after_seconds).
# A pause >= 2.0 s is recorded as dead air the pipeline should be able to trim.
# Sentences flagged "hook" are the ones a good highlight detector should rank
# highest; "filler" ones are the ones it should avoid starting a clip on.
# --------------------------------------------------------------------------- #
PODCAST_EN = [
    ("Welcome back to the show. Today we are talking about building habits.", 0.5, "filler"),
    ("Um, so, before we start, let me check the microphone levels.", 0.6, "filler"),
    ("Okay. Here is the thing nobody tells you about motivation.", 0.4, "hook"),
    ("Motivation is not the cause of action. It is the result of action.", 0.4, "hook"),
    ("You do not wait to feel ready. You start, and the feeling follows.", 0.8, "hook"),
    ("I learned this the hard way after quitting the gym four times in one year.", 0.5, "story"),
    ("Every time, I waited for the perfect Monday. It never came.", 3.0, "story"),
    ("Sorry, I lost my notes for a second there.", 0.6, "filler"),
    ("So here is the simple rule I use now. Two minutes.", 0.4, "hook"),
    ("If a habit takes less than two minutes to start, you have no excuse to skip it.", 0.4, "hook"),
    ("Put on your running shoes. That is the whole habit on day one.", 0.5, "hook"),
    ("The results surprised me. Six months later I had not missed a single week.", 0.6, "story"),
    ("Anyway, that is it for today. Thanks for listening, and see you next time.", 0.5, "filler"),
]

PORTRAIT_EN = [
    ("Stop scrolling. This one trick will save you an hour every day.", 0.4, "hook"),
    ("Batch your messages. Answer them twice a day, not every five minutes.", 0.4, "hook"),
    ("Your focus will thank you. Try it tomorrow morning.", 0.5, "story"),
]

HEBREW = [
    ("שלום לכולם, היום נדבר על איך ללמוד מהר יותר.", 0.5, "filler"),
    ("הסוד הוא לא ללמוד יותר שעות, אלא ללמוד בהפסקות קצרות.", 0.4, "hook"),
    ("עשרים וחמש דקות של ריכוז, ואחר כך חמש דקות מנוחה.", 0.5, "hook"),
    ("נסו את זה מחר ותראו את ההבדל.", 0.5, "story"),
]

# (text, pause after, kind, espeak voice, speaker); A sits left, B right
TWO_SPEAKERS = [
    ("Here is the one question I ask every guest on this show.", 0.4, "hook", "en-us", "A"),
    ("Go ahead, I am ready for it.", 0.4, "story", "en-gb", "B"),
    ("What is the worst advice you ever followed, and why did you follow it?", 0.5, "hook", "en-us", "A"),
    ("Easy. Someone told me to never ship anything until it was perfect.", 0.4, "story", "en-gb", "B"),
    ("I waited two years, and by then the market had moved on.", 0.4, "story", "en-gb", "B"),
    ("So what do you tell people now?", 0.4, "hook", "en-us", "A"),
    ("Ship it small, ship it early, and listen to the people who use it.", 0.6, "hook", "en-gb", "B"),
    ("That is the best answer we have had all year.", 0.5, "story", "en-us", "A"),
]

# Same conversation, two clearly different voices, and faces that barely move (M3, D-037):
# the mouth "moves" only a few grey levels, so the voices have to say who is talking.
QUIET_SPEAKERS = [(t, p, k, "en-us" if spk == "A" else "en-us+f2", spk) for t, p, k, _, spk in TWO_SPEAKERS]
QUIET_MOUTH = "0xE2B592"  # skin is 0xE6B996

FPS = 30
LONG_SECONDS = 600.0


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(" ".join(cmd) + "\n" + proc.stderr[-3000:] + "\n")
        raise SystemExit(f"command failed: {cmd[0]}")


def require_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe", "espeak-ng") if shutil.which(t) is None]
    if missing:
        raise SystemExit(
            f"missing tools: {', '.join(missing)}\n"
            "install with: apt-get update && apt-get install -y ffmpeg espeak-ng"
        )


def has_drawtext() -> bool:
    """drawtext needs libfreetype + a font; skip the overlay if unavailable."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
         "-i", "color=s=64x64:d=0.1", "-vf", "drawtext=text=x", "-f", "null", "-"],
        capture_output=True,
    )
    return proc.returncode == 0


def synth_speech(lines, voice: str, tmp: Path, speed: int = 165):
    """Render each sentence with espeak-ng, join with exact silences.

    Returns (wav_path, duration_s, segments, dead_air).
    """
    frames = bytearray()
    params = None
    t = 0.0
    segments, dead_air = [], []
    for i, (text, pause, kind, *rest) in enumerate(lines):
        line_voice = rest[0] if rest else voice
        part = tmp / f"{voice}_{i}.wav"
        run(["espeak-ng", "-v", line_voice, "-s", str(speed), "-w", str(part), text])
        with wave.open(str(part)) as w:
            if params is None:
                params = w.getparams()
            data = w.readframes(w.getnframes())
            dur = w.getnframes() / w.getframerate()
        frames += data
        segments.append({"start": round(t, 3), "end": round(t + dur, 3), "text": text, "kind": kind})
        if len(rest) > 1:
            segments[-1]["speaker"] = rest[1]
        t += dur
        n_sil = int(round(pause * params.framerate))
        frames += b"\x00" * (n_sil * params.sampwidth * params.nchannels)
        if pause >= 2.0:
            dead_air.append({"start": round(t, 3), "end": round(t + pause, 3)})
        t += n_sil / params.framerate
    out = tmp / f"{voice}_full.wav"
    with wave.open(str(out), "wb") as w:
        w.setparams(params)
        w.writeframes(bytes(frames))
    return out, round(t, 3), segments, dead_air


def repeat_speech(wav: Path, duration: float, segments, dead_air, min_total: float, tmp: Path):
    """Loop a synthesized WAV until it is at least `min_total` seconds, shifting the ground truth."""
    with wave.open(str(wav)) as w:
        params = w.getparams()
        data = w.readframes(w.getnframes())
        one = w.getnframes() / w.getframerate()
    n = max(1, math.ceil(min_total / one))
    segs, dead = [], []
    for k in range(n):
        off = k * one
        segs += [{**s, "start": round(s["start"] + off, 3), "end": round(s["end"] + off, 3)} for s in segments]
        dead += [{"start": round(d["start"] + off, 3), "end": round(d["end"] + off, 3)} for d in dead_air]
    out = tmp / "long_full.wav"
    with wave.open(str(out), "wb") as w:
        w.setparams(params)
        w.writeframes(data * n)
    return out, round(one * n, 3), segs, dead


def face_track(duration: float, cx_expr, cy_expr, step: float = 0.5):
    pts = []
    t = 0.0
    while t <= duration + 1e-9:
        pts.append([round(t, 2), round(cx_expr(t), 1), round(cy_expr(t), 1)])
        t += step
    return pts


def draw_face(path: Path, w: int, h: int) -> bool:
    """Draw a simple cartoon face (hair, skin, eyes, brows, nose, mouth) that a real face
    detector (YuNet) recognises. Returns False if OpenCV isn't installed."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (56, 42, 30)  # same as the background colour 0x1E2A38 (BGR)
    cx, cy = w // 2, h // 2
    cv2.ellipse(img, (cx, cy + h // 20), (int(w * 0.40), int(h * 0.44)), 0, 0, 360, (40, 50, 70), -1)
    cv2.ellipse(img, (cx, cy + h // 12), (int(w * 0.36), int(h * 0.40)), 0, 0, 360, (150, 185, 230), -1)
    for s in (-1, 1):
        ex, ey = cx + s * int(w * 0.15), cy - int(h * 0.02)
        cv2.ellipse(img, (ex, ey), (int(w * 0.075), int(h * 0.035)), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(img, (ex, ey), int(w * 0.035), (60, 40, 30), -1)
        cv2.circle(img, (ex, ey), int(w * 0.015), (10, 10, 10), -1)
        cv2.line(img, (ex - int(w * 0.08), ey - int(h * 0.07)), (ex + int(w * 0.08), ey - int(h * 0.08)),
                 (40, 50, 70), max(2, w // 40))
    nose = np.array([[cx, cy + int(h * 0.02)], [cx - int(w * 0.05), cy + int(h * 0.17)],
                     [cx + int(w * 0.05), cy + int(h * 0.17)]])
    cv2.polylines(img, [nose], False, (110, 140, 190), max(2, w // 60))
    cv2.ellipse(img, (cx, cy + int(h * 0.27)), (int(w * 0.12), int(h * 0.04)), 0, 0, 180, (90, 90, 180),
                max(3, w // 30))
    return bool(cv2.imwrite(str(path), img))


def talking_head(name, out_dir, wav, duration, w, h, face_w, face_h, cx_ffmpeg, cy_ffmpeg, text_ok):
    """A flat background with a cartoon 'face' (a skin-coloured box if OpenCV is missing)
    and a 'body' box that move.

    Uses overlay (evaluated per frame) rather than drawbox, whose position
    expressions are only evaluated once.
    """
    body_w, body_h = face_w * 2, h // 3
    face_png = Path(tempfile.gettempdir()) / f"clipmaker_face_{face_w}x{face_h}.png"
    if draw_face(face_png, face_w, face_h):
        face_input = ["-loop", "1", "-framerate", str(FPS), "-t", str(duration), "-i", str(face_png)]
    else:
        face_input = ["-f", "lavfi", "-i", f"color=c=0xF2C9A0:s={face_w}x{face_h}:r={FPS}:d={duration}"]
    graph = (
        f"[0:v][2:v]overlay=x='({cx_ffmpeg})-{body_w}/2':y='({cy_ffmpeg})+{face_h}/2+20':shortest=1[b];"
        f"[b][1:v]overlay=x='({cx_ffmpeg})-{face_w}/2':y='({cy_ffmpeg})-{face_h}/2':shortest=1"
    )
    if text_ok:
        graph += f",drawtext=text='{name} %{{pts\\:hms}}':x=20:y=20:fontsize={h // 30}:fontcolor=white"
    graph += "[v]"
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x1E2A38:s={w}x{h}:r={FPS}:d={duration}",
        *face_input,
        "-f", "lavfi", "-i", f"color=c=0x3B6EA5:s={body_w}x{body_h}:r={FPS}:d={duration}",
        "-i", str(wav),
        "-filter_complex", graph, "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest",
        str(out_dir / f"{name}.mp4"),
    ])


def two_speakers(name, out_dir, wav, duration, segments, text_ok, w=1920, h=1080,
                 face_w=220, face_h=280, xs=(480, 1440), cy=420, mouth="0x3A1A1A"):
    """Two static cartoon faces; the speaking one 'moves its mouth' (an irregularly flickering
    dark box over the mouth) while its lines play. Too far apart for one 9:16 crop."""
    face_png = Path(tempfile.gettempdir()) / f"clipmaker_face_{face_w}x{face_h}.png"
    if not draw_face(face_png, face_w, face_h):
        raise SystemExit("two_speakers fixture needs OpenCV (pip install opencv-python-headless)")
    body_w, body_h = face_w * 2, h // 3
    talk = "gt(sin(2*PI*t*3.3)+sin(2*PI*t*5.1+1)\\,0)"
    graph = "[0:v][2:v]overlay=x={bx0}:y={by}[b0];[b0][2:v]overlay=x={bx1}:y={by}[b1];" \
            "[b1][1:v]overlay=x={fx0}:y={fy}[f0];[f0][1:v]overlay=x={fx1}:y={fy}".format(
                bx0=xs[0] - body_w // 2, bx1=xs[1] - body_w // 2, by=cy + face_h // 2 + 20,
                fx0=xs[0] - face_w // 2, fx1=xs[1] - face_w // 2, fy=cy - face_h // 2)
    mouth_w, mouth_h = int(face_w * 0.3), int(face_h * 0.09)
    for spk, x in zip("AB", xs):
        spans = "+".join(f"between(t\\,{sg['start']}\\,{sg['end']})" for sg in segments if sg.get("speaker") == spk)
        graph += (f",drawbox=x={x - mouth_w // 2}:y={cy + int(face_h * 0.24)}:w={mouth_w}:h={mouth_h}"
                  f":color={mouth}:t=fill:enable='({spans})*{talk}'")
    if text_ok:
        graph += f",drawtext=text='{name} %{{pts\\:hms}}':x=20:y=20:fontsize={h // 30}:fontcolor=white"
    graph += "[v]"
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x1E2A38:s={w}x{h}:r={FPS}:d={duration}",
        "-loop", "1", "-framerate", str(FPS), "-t", str(duration), "-i", str(face_png),
        "-f", "lavfi", "-i", f"color=c=0x3B6EA5:s={body_w}x{body_h}:r={FPS}:d={duration}",
        "-i", str(wav),
        "-filter_complex", graph, "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest",
        str(out_dir / f"{name}.mp4"),
    ])
    # ground truth: the active speaker's face, held through pauses
    x_of = dict(zip("AB", xs))
    track, cur, t = [], segments[0].get("speaker", "A"), 0.0
    while t <= duration + 1e-9:
        for sg in segments:
            if sg["start"] <= t and sg.get("speaker"):
                cur = sg["speaker"]
        track.append([round(t, 3), x_of[cur], cy])
        t += 0.5
    return track


GAMING_CAM = (36, 780, 448, 252)  # x, y, w, h of the facecam's picture, inside a 4 px border
GAMING_FACE = (96, 124)


def gaming_stream(name, out_dir, wav, duration, tmp, w=1920, h=1080, leaves_at=None):
    """A game (a textured world that keeps moving, a health bar, a character with a face that
    walks around) with a small bordered facecam in the bottom-left corner. Returns the track of
    the streamer's face. From `leaves_at` (seconds) on, the facecam shows the empty room."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(7)
    small = rng.integers(20, 200, (90, 160, 3), np.uint8)
    world = cv2.resize(small, (w + 480, h + 270), interpolation=cv2.INTER_CUBIC)
    world = cv2.addWeighted(world, 0.6, np.full_like(world, (60, 110, 50)), 0.4, 0)
    cv2.imwrite(str(tmp / "world.png"), world)
    cx, cy, cw, ch = GAMING_CAM
    room = np.zeros((ch, cw, 3), np.uint8)
    room[:] = (56, 42, 30)  # the colour behind draw_face
    cv2.rectangle(room, (330, 30), (cw - 20, 38), (90, 120, 160), -1)  # a shelf: a steady line
    cv2.rectangle(room, (30, 20), (100, 110), (120, 80, 60), -1)       # and a poster
    cv2.imwrite(str(tmp / "room.png"), room)
    fw, fh = GAMING_FACE
    if not draw_face(tmp / "streamer.png", fw, fh) or not draw_face(tmp / "npc.png", 110, 140):
        raise SystemExit("gaming_stream fixture needs OpenCV (pip install opencv-python-headless)")
    x0, y0 = cx + cw / 2, cy + 120
    graph = (
        "[0:v]crop=%d:%d:x='240+230*sin(2*PI*t/7)':y='135+130*sin(2*PI*t/5)'[g];" % (w, h)
        + "[g][3:v]overlay=x='905+420*sin(2*PI*t/9)':y='400+60*sin(2*PI*t/4)'[g1];"
        + "[g1]drawbox=x=760:y=1010:w=400:h=30:color=0x30C050:t=fill,"
        + f"drawbox=x={cx - 4}:y={cy - 4}:w={cw + 8}:h={ch + 8}:color=0xF0F0F0:t=fill[g2];"
        + f"[g2][1:v]overlay=x={cx}:y={cy}[g3];"
        + f"[g3][2:v]overlay=x='{x0 - fw / 2}+12*sin(2*PI*t/6)':y='{y0 - fh / 2}+4*sin(2*PI*t/3)'"
        + (f":enable='lt(t,{leaves_at})'" if leaves_at else "") + "[v]"
    )
    images = [a for p in ("world", "room", "streamer", "npc")
              for a in ("-loop", "1", "-framerate", str(FPS), "-t", str(duration), "-i", str(tmp / f"{p}.png"))]
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *images, "-i", str(wav),
         "-filter_complex", graph, "-map", "[v]", "-map", "4:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "96k", "-shortest", str(out_dir / f"{name}.mp4")])
    return face_track(duration, lambda t: x0 + 12 * math.sin(2 * math.pi * t / 6),
                      lambda t: y0 + 4 * math.sin(2 * math.pi * t / 3))


def gaming_away(out, tmp):
    """The gaming stream with a streamer who is gone for the second part (D-095). Not among the
    main fixtures: only the "gaming" layout is measured on it."""
    wav, dur, segs, dead = synth_speech(PODCAST_EN, "en-us", tmp)
    leaves_at = round(dur * 0.45, 2)
    gaming_stream("gaming_away", out, wav, dur, tmp, leaves_at=leaves_at)
    return {"file": "gaming_away.mp4", "language": "en", "duration": dur, "width": 1920, "height": 1080,
            "speech_segments": segs, "dead_air": dead, "leaves_at": leaves_at, "facecam_box": list(GAMING_CAM),
            "notes": "Every clip in layout 'gaming' should show the facecam, also after the streamer left."}


def scene_cuts(out_dir, text_ok):
    """Five 6-second scenes with hard cuts, each with its own tone."""
    srcs = [
        "testsrc2=s=1280x720:r=30",
        "mandelbrot=s=1280x720:r=30",
        "smptebars=s=1280x720:r=30",
        "life=s=1280x720:r=30:mold=10:ratio=0.1:death_color=#202020:life_color=#40C040",
        "color=c=0x8B1E3F:s=1280x720:r=30",
    ]
    seg = 6
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for s in srcs:
        cmd += ["-f", "lavfi", "-t", str(seg), "-i", s]
    for i in range(len(srcs)):
        cmd += ["-f", "lavfi", "-t", str(seg), "-i", f"sine=frequency={220 * (i + 1)}:sample_rate=44100"]
    n = len(srcs)
    chains = "".join(f"[{i}:v]format=yuv420p,setsar=1[v{i}];" for i in range(n))
    concat = "".join(f"[v{i}][{n + i}:a]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
    cmd += ["-filter_complex", chains + concat, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", str(out_dir / "scene_cuts.mp4")]
    run(cmd)
    return {"duration": seg * n, "width": 1280, "height": 720,
            "scene_cuts": [seg * i for i in range(1, n)], "speech_segments": [], "dead_air": []}


# A recorded game stream: talk broken up by long non-speech stretches (owner request
# 2026-12-03, filter audio before transcription). Audio only; see live_stream().
LIVE_TALK = [
    [("Hey everyone, welcome back to the stream. Tonight we finish the castle level.", 0.6, "filler"),
     ("Here is the trick most players miss. Do not fight the guards at the gate.", 0.5, "hook"),
     ("Go around through the river and you skip half of the level.", 0.8, "hook")],
    [("Okay, I am back. Sorry about the quiet, I had to grab some water.", 0.6, "filler"),
     ("Now watch the timer in the corner while we climb the tower.", 0.8, "story")],
    [("That song always gets me in the mood for the final boss.", 0.6, "story"),
     ("The secret is simple. The boss only attacks when you stand still.", 0.8, "hook")],
    [("And that is how you beat the castle in under ten minutes.", 0.6, "hook"),
     ("Thanks for watching, and see you all tomorrow night.", 1.0, "filler")],
]
LIVE_BLIPS = ["Wow!", "No!"]  # single shouts inside the game stretch: not worth a transcript line


def live_stream(out_dir: Path, tmp: Path) -> dict:
    """~2.5 min of audio: four talk blocks separated by 30 s of quiet room noise, 30 s of
    music and 40 s of game sounds (beeps, bursts and two isolated one-word shouts).
    Written as `live_stream.m4a`; returns its manifest entry (speech_segments, blips, nonspeech)."""
    import numpy as np

    sr = 22050
    rng = np.random.default_rng(7)

    def speech(lines):  # synth_speech reuses its temp names, so read the WAV right away
        wav, _, segs, _ = synth_speech(lines, "en-us", tmp)
        with wave.open(str(wav)) as w:
            assert w.getframerate() == sr, w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x, segs

    def room(sec):  # quiet room tone, ~-55 dBFS
        return (rng.standard_normal(int(sec * sr)) * 0.0018).astype(np.float32)

    def music(sec):  # chords with harmonics plus a soft kick on every beat
        t = np.arange(int(sec * sr)) / sr
        y = np.zeros_like(t)
        chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (196.0, 246.9, 329.6)]
        for k, chord in enumerate(chords * int(sec // 8 + 1)):
            a, b = int(k * 2 * sr), int((k + 1) * 2 * sr)
            if a >= len(t):
                break
            seg = t[a:b] - t[a]
            for f in chord:
                y[a:b] += np.sin(2 * np.pi * f * seg) + 0.3 * np.sin(4 * np.pi * f * seg)
        beat = (t % 0.5) < 0.08
        y += beat * np.sin(2 * np.pi * 60 * t) * np.exp(-(t % 0.5) * 30) * 3
        return (y / np.abs(y).max() * 0.3).astype(np.float32)

    def game(sec, shouts):  # hum + beeps + noise bursts + isolated one-word shouts
        n = int(sec * sr)
        t = np.arange(n) / sr
        y = rng.standard_normal(n) * 0.006 + 0.02 * np.sin(2 * np.pi * 100 * t)
        for start in np.arange(1.0, sec - 1, 2.5):  # 0.15 s beeps
            a = int(start * sr)
            m = int(0.15 * sr)
            y[a:a + m] += 0.25 * np.sin(2 * np.pi * 880 * t[:m])
        for start in np.arange(3.2, sec - 1, 7.0):  # 0.4 s "explosions": decaying low noise
            a = int(start * sr)
            m = int(0.4 * sr)
            burst = np.convolve(rng.standard_normal(m), np.ones(30) / 30, mode="same") * 4
            y[a:a + m] += burst * np.exp(-np.arange(m) / sr * 8)
        placed = []
        for k, (x, _) in enumerate(shouts):
            a = int((sec * (k + 1) / (len(shouts) + 1)) * sr)
            y[a:a + len(x)] += x
            placed.append((a / sr, (a + len(x)) / sr))
        return np.clip(y, -1, 1).astype(np.float32), placed

    shouts = [speech([(w, 0.0, "blip")]) for w in LIVE_BLIPS]
    pieces, segs, blips, nonspeech = [], [], [], []
    t = 0.0
    fillers = [("silence", lambda: (room(30), [])), ("music", lambda: (music(30), [])),
               ("game", lambda: game(40, shouts))]
    for i, lines in enumerate(LIVE_TALK):
        x, ss = speech(lines)
        pieces.append(x)
        segs += [{**s, "start": round(s["start"] + t, 3), "end": round(s["end"] + t, 3)} for s in ss]
        t += len(x) / sr
        if i < len(fillers):
            kind, make = fillers[i]
            y, placed = make()
            pieces.append(y)
            nonspeech.append({"start": round(t, 3), "end": round(t + len(y) / sr, 3), "kind": kind})
            blips += [{"start": round(t + a, 3), "end": round(t + b, 3), "text": w}
                      for (a, b), w in zip(placed, LIVE_BLIPS)]
            t += len(y) / sr
    audio = np.concatenate(pieces + [room(2)])
    wav_path = tmp / "live_stream.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    run(["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), "-c:a", "aac", "-b:a", "64k",
         str(out_dir / "live_stream.m4a")])
    return {"file": "live_stream.m4a", "language": "en", "duration": round(len(audio) / sr, 3),
            "speech_segments": segs, "blips": blips, "nonspeech": nonspeech,
            "notes": "Audio-only transcription fixture: speech should be found in the talk blocks only. "
                     "Nothing should be transcribed in the silence/music/game stretches, including the "
                     "isolated one-word shouts listed in 'blips'."}


# Pre-scan eval (D-045 part 4b): ~20 min of audio in 2-min stretches. "hot" stretches are
# dense, loud, fast and high-pitched (an excited streamer); "lecture" stretches are just as
# dense but quiet and flat (a trap for a density-only ranking); "chat" stretches are sparse
# and soft. Hot speech is ~40 % of all speech, so a perfect pre-scan keeps all of it.
HOT_COLD_PLAN = ["chat", "chat", "hot", "hot", "lecture", "lecture", "chat", "hot", "chat", "chat"]
HOT_COLD_LINES = [
    "No way, did you see that jump? That was insane!",
    "Here is the secret nobody tells you about this boss.",
    "We are going to win this, I can feel it right now!",
    "Three hits left, come on, come on, stay alive!",
    "Okay chat, this is the moment, watch the left side.",
    "Today we look at how the map changed in the last patch.",
    "The first thing to know is where the supplies spawn.",
    "Let me grab a drink, I will be right back in a second.",
    "Thanks for the follow, welcome to the stream everyone.",
    "Hmm, I am not sure which way to go from here.",
]
HOT_COLD_STYLE = {  # espeak speed, pitch, gain, pause after each line (s)
    "hot": (195, 75, 1.0, 0.35),
    "lecture": (165, 35, 0.3, 0.35),
    "chat": (150, 50, 0.3, 9.0),
}
HOT_COLD_STRETCH_S = 120.0


def hot_cold(out_dir: Path, tmp: Path) -> dict:
    """~20 min of audio in 2-min stretches of excited, lecture-like and sparse talk.
    Written as `hot_cold.m4a`; returns its manifest entry (stretches with their kind and speech)."""
    import numpy as np

    sr = 22050
    rng = np.random.default_rng(11)
    voices: dict[tuple[str, int], np.ndarray] = {}
    for kind, (speed, pitch, gain, _) in HOT_COLD_STYLE.items():
        for i, text in enumerate(HOT_COLD_LINES):
            part = tmp / f"hotcold_{kind}_{i}.wav"
            run(["espeak-ng", "-v", "en-us", "-s", str(speed), "-p", str(pitch), "-w", str(part), text])
            with wave.open(str(part)) as w:
                assert w.getframerate() == sr, w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            voices[(kind, i)] = x * gain
    n = int(HOT_COLD_STRETCH_S * sr)
    pieces, stretches = [], []
    for k, kind in enumerate(HOT_COLD_PLAN):
        y = (rng.standard_normal(n) * 0.0015).astype(np.float32)  # room tone, ~-57 dBFS
        pause = HOT_COLD_STYLE[kind][3]
        a, speech_s, order = int(1.0 * sr), 0.0, rng.permutation(len(HOT_COLD_LINES)).tolist()
        while True:
            x = voices[(kind, order[0])]
            order = order[1:] + order[:1]
            if a + len(x) > n - sr:
                break
            y[a:a + len(x)] += x
            speech_s += len(x) / sr
            a += len(x) + int(pause * sr)
        pieces.append(y)
        stretches.append({"start": k * HOT_COLD_STRETCH_S, "end": (k + 1) * HOT_COLD_STRETCH_S,
                          "kind": kind, "speech_s": round(speech_s, 1)})
    audio = np.concatenate(pieces)
    wav_path = tmp / "hot_cold.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    run(["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), "-c:a", "aac", "-b:a", "48k",
         str(out_dir / "hot_cold.m4a")])
    return {"file": "hot_cold.m4a", "language": "en", "duration": round(len(audio) / sr, 3),
            "stretches": stretches, "prescan_only": True,
            "notes": "Pre-scan ranking eval (no transcription): with the pre-scan forced on, the kept "
                     "speech should come from the 'hot' stretches, not the equally dense but quiet "
                     "'lecture' ones or the sparse 'chat' ones."}


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return round(float(out), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="regenerate even if manifest exists")
    ap.add_argument("--no-long", action="store_true",
                    help="skip the 10-minute speed fixture (long_talk), e.g. in CI")
    args = ap.parse_args()

    require_tools()
    out = args.out
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not args.force:
        print(f"fixtures already exist at {out} (use --force to regenerate)")
        return
    out.mkdir(parents=True, exist_ok=True)
    text_ok = has_drawtext()
    manifest: dict = {"version": 1, "fps": FPS, "fixtures": {}}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Landscape podcast: moving face, dead air, hooks vs filler.
        wav, dur, segs, dead = synth_speech(PODCAST_EN, "en-us", tmp)
        talking_head("podcast_landscape", out, wav, dur, 1920, 1080, 220, 280,
                     "960+400*sin(2*PI*t/20)", "420", text_ok)
        manifest["fixtures"]["podcast_landscape"] = {
            "file": "podcast_landscape.mp4", "language": "en", "duration": dur,
            "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [220, 280],
            "face_track": face_track(dur, lambda t: 960 + 400 * math.sin(2 * math.pi * t / 20), lambda t: 420),
            "notes": "Best clips should start on a 'hook' segment and end on a sentence boundary. "
                     "9:16 reframing should keep face_track inside the crop.",
        }

        # 2. Portrait input: already 9:16, must not be cropped again.
        wav, dur, segs, dead = synth_speech(PORTRAIT_EN, "en-us", tmp, speed=175)
        talking_head("portrait_short", out, wav, dur, 1080, 1920, 300, 380,
                     "540", "700+60*sin(2*PI*t/8)", text_ok)
        manifest["fixtures"]["portrait_short"] = {
            "file": "portrait_short.mp4", "language": "en", "duration": dur,
            "width": 1080, "height": 1920, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [300, 380],
            "face_track": face_track(dur, lambda t: 540, lambda t: 700 + 60 * math.sin(2 * math.pi * t / 8)),
            "notes": "Input is already vertical; output should keep full frame.",
        }

        # 2b. Wide 1440p shot with a small face walking across (D-066): at 480 px analysis the
        # face was too small to detect, so the crop stayed centred and lost it.
        wav, dur, segs, dead = synth_speech(PORTRAIT_EN, "en-us", tmp, speed=175)
        talking_head("wide_shot", out, wav, dur, 2560, 1440, 86, 110,
                     f"500+1500*t/{dur:.3f}", "560", text_ok)
        manifest["fixtures"]["wide_shot"] = {
            "file": "wide_shot.mp4", "language": "en", "duration": dur,
            "width": 2560, "height": 1440, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [86, 110],
            "face_track": face_track(dur, lambda t, d=dur: 500 + 1500 * t / d, lambda t: 560),
            "notes": "Wide shot, small face (110 px of 1440) walking left to right: the crop must follow it.",
        }

        # 3. Hebrew speech: right-to-left captions must render correctly.
        wav, dur, segs, dead = synth_speech(HEBREW, "he", tmp, speed=150)
        talking_head("hebrew_talk", out, wav, dur, 1920, 1080, 220, 280,
                     "960-250*sin(2*PI*t/12)", "430", text_ok)
        manifest["fixtures"]["hebrew_talk"] = {
            "file": "hebrew_talk.mp4", "language": "he", "duration": dur,
            "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [220, 280],
            "face_track": face_track(dur, lambda t: 960 - 250 * math.sin(2 * math.pi * t / 12), lambda t: 430),
            "notes": "Captions are RTL Hebrew; check word order and punctuation placement visually.",
        }

        # 4. Two speakers far apart: the crop should follow whoever is talking.
        wav, dur, segs, dead = synth_speech(TWO_SPEAKERS, "en-us", tmp)
        track = two_speakers("two_speakers", out, wav, dur, segs, text_ok)
        manifest["fixtures"]["two_speakers"] = {
            "file": "two_speakers.mp4", "language": "en", "duration": dur,
            "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [220, 280],
            "face_track": track,
            "speaker_faces": [[480, 420], [1440, 420]],
            "notes": "Two faces 960 px apart; face_track is the active speaker (segments carry 'speaker'). "
                     "The 9:16 crop should switch to whoever is talking.",
        }

        # 4b. The same with faces that barely move and two clearly different voices.
        wav, dur, segs, dead = synth_speech(QUIET_SPEAKERS, "en-us", tmp)
        track = two_speakers("quiet_speakers", out, wav, dur, segs, text_ok, mouth=QUIET_MOUTH)
        manifest["fixtures"]["quiet_speakers"] = {
            "file": "quiet_speakers.mp4", "language": "en", "duration": dur,
            "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": [220, 280],
            "face_track": track,
            "notes": "Like two_speakers, but the mouths barely move (a few grey levels) and the "
                     "voices differ (male/female): the active speaker must come from the audio (D-037).",
        }

        # 4c. A game with the streamer's facecam in a corner (D-094).
        wav, dur, segs, dead = synth_speech(PORTRAIT_EN, "en-us", tmp, speed=175)
        track = gaming_stream("gaming_stream", out, wav, dur, tmp)
        manifest["fixtures"]["gaming_stream"] = {
            "file": "gaming_stream.mp4", "language": "en", "duration": dur,
            "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
            "scene_cuts": [],
            "face_box_size": list(GAMING_FACE),
            # not "face_track": the default layout may follow either face in the picture
            "facecam_track": track,
            "facecam_box": list(GAMING_CAM),
            "notes": "Layout 'gaming' should show the facecam (and none of the game around it) on top "
                     "and the game below. The face of the character in the game is a decoy.",
        }

        manifest["layout_fixtures"] = {"gaming_away": gaming_away(out, tmp)}

        # 5. Hard scene cuts, no speech.
        manifest["fixtures"]["scene_cuts"] = {"file": "scene_cuts.mp4", "language": None,
                                              **scene_cuts(out, text_ok),
                                              "notes": "Scene detection should find cuts at 6/12/18/24 s."}

        # 6. Ten-minute talk for the speed eval (M5.5): the English scripts looped to >= 600 s.
        if not args.no_long:
            lines = PODCAST_EN + PORTRAIT_EN + [(t, p, k) for t, p, k, *_ in TWO_SPEAKERS]
            wav, dur, segs, dead = synth_speech(lines, "en-us", tmp)
            wav, dur, segs, dead = repeat_speech(wav, dur, segs, dead, LONG_SECONDS, tmp)
            talking_head("long_talk", out, wav, dur, 1920, 1080, 220, 280,
                         "960+400*sin(2*PI*t/20)", "420", text_ok)
            manifest["fixtures"]["long_talk"] = {
                "file": "long_talk.mp4", "language": "en", "duration": dur,
                "width": 1920, "height": 1080, "speech_segments": segs, "dead_air": dead,
                "scene_cuts": [],
                "face_box_size": [220, 280],
                "face_track": face_track(dur, lambda t: 960 + 400 * math.sin(2 * math.pi * t / 20),
                                         lambda t: 420),
                "speed_fixture": True,
                "notes": "Speed eval: time_to_all_clips_s and its extrapolation to a 60-min input "
                         "(target <= 300 s, D-013). Content repeats, so clip choice isn't meaningful here.",
            }

        # 7. Audio only: a recorded game stream with long non-speech stretches (transcription eval).
        manifest["audio_fixtures"] = {"live_stream": live_stream(out, tmp)}
        # 8. Audio only: ~20 min of hot / lecture / chat stretches (pre-scan ranking eval, D-045).
        manifest["audio_fixtures"]["hot_cold"] = hot_cold(out, tmp)

    for name, fx in manifest["fixtures"].items():
        fx["probed_duration"] = probe_duration(out / fx["file"])

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = sum((out / f["file"]).stat().st_size for f in manifest["fixtures"].values())
    print(f"wrote {len(manifest['fixtures'])} fixtures ({total / 1e6:.1f} MB) + manifest.json to {out}")


if __name__ == "__main__":
    main()
