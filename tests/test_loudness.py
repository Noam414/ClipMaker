"""Every clip comes out equally loud (D-083)."""
import subprocess

import pytest

from clipmaker import loudness
from clipmaker.media import probe
from clipmaker.render import center_crop, render_clip


def _video(path, volume_db, seconds=8, audio=True):
    """Speech-like bursts at a chosen level over a test picture."""
    sound = f"aevalsrc='0.5*sin(2*PI*220*t)*(0.55+0.45*sin(2*PI*3*t))':s=48000:d={seconds},volume={volume_db}dB"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=25:duration={seconds}",
                    *(["-f", "lavfi", "-i", sound, "-c:a", "aac"] if audio else []),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _peak_db(path):
    err = subprocess.run(["ffmpeg", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return float(err.split("max_volume:")[1].split()[0])


@pytest.mark.parametrize("level", [-16, -4, 5])
@pytest.mark.parametrize("ranges", [None, [[1.0, 3.0], [4.0, 7.0]]])
def test_clips_come_out_equally_loud(tmp_path, level, ranges):
    src = _video(tmp_path / "in.mp4", level)
    out = render_clip(src, tmp_path / "out.mp4", 1.0, 7.0, center_crop(640, 360), ranges=ranges)
    length = probe(out).duration
    assert abs(length - (5.0 if ranges else 6.0)) < 0.2
    assert abs(loudness.measure(out, 0.0, [[0.0, length]]) - loudness.TARGET_LUFS) < 1.0
    assert _peak_db(out) <= -0.5


def test_only_the_kept_ranges_count(tmp_path):
    src = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=6",
                    "-af", "volume='if(lt(t,3),0.02,1)':eval=frame", str(src)], check=True)
    quiet, loud = loudness.measure(src, 0, [[0, 2.8]]), loudness.measure(src, 0, [[3.2, 6]])
    assert loud - quiet > 25


def test_silence_no_audio_and_off(tmp_path, monkeypatch):
    mute = _video(tmp_path / "mute.mp4", 0, 3, audio=False)
    assert loudness.gain_filter(mute, 0, [[0, 3]]) is None
    assert probe(render_clip(mute, tmp_path / "o.mp4", 0, 3, center_crop(640, 360))).has_video
    silent = _video(tmp_path / "silent.mp4", -90, 3)
    assert loudness.gain_filter(silent, 0, [[0, 3]]) is None
    loud = _video(tmp_path / "loud.mp4", -8, 3)
    assert loudness.gain_filter(loud, 0, [[0, 3]])
    monkeypatch.setenv("CLIPMAKER_LOUDNESS", "off")
    assert loudness.gain_filter(loud, 0, [[0, 3]]) is None


def test_gain_is_capped(tmp_path):
    faint = _video(tmp_path / "f.mp4", -40, 3)
    assert loudness.gain_filter(faint, 0, [[0, 3]]).startswith(f"volume={loudness.MAX_GAIN_DB:.2f}dB")
