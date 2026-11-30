"""Full-colour emoji as Twemoji PNG overlays (M4, D-033)."""
import shutil
import subprocess
from pathlib import Path

import pytest

from clipmaker import models
from clipmaker.captions import Caption, write_ass
from clipmaker.keywords import SYMBOLS, TWEMOJI
from clipmaker.render import Crop, Overlay, overlay_graph, render_clip


def _caption():
    return Caption(start=0.0, end=2.0, text="I never quit", words=[(0.0, 0.5, "I"), (0.5, 1.0, "never"), (1.0, 2.0, "quit")])


def test_every_symbol_has_a_pinned_image():
    for _, sym, _ in SYMBOLS:
        assert TWEMOJI[sym] in models.TWEMOJI_SHA256


def test_write_ass_hands_emoji_to_overlays(tmp_path):
    events = []
    ass = write_ass([_caption()], tmp_path / "a.ass", style="bold", emoji=True, emoji_events=events)
    assert events == [{"symbol": "✗", "start": 0.5, "end": 2.0, "x": 540,
                       "bottom": events[0]["bottom"], "size": 126}]
    assert "✗" not in ass.read_text(encoding="utf-8")  # no glyph when drawn as an image
    glyph = write_ass([_caption()], tmp_path / "b.ass", style="bold", emoji=True)
    assert "✗" in glyph.read_text(encoding="utf-8")


def test_overlay_graph_chains_and_times():
    g = overlay_graph("base", [Overlay(Path("a.png"), 10, 20, 100, 0.5, 2.0, pop=False),
                               Overlay(Path("b.png"), 30, 40, 50, 3.0, 4.0, pop=False)])
    assert "[1:v]scale=100:100" in g and "[2:v]scale=50:50" in g
    assert "[base][em0]overlay=x=10:y=20" in g and "between(t,0.500,2.000)" in g
    assert "[ov0][em1]overlay" in g and g.endswith("[ov1]format=yuv420p[vout]")


def test_overlay_pop_graph_and_inputs():
    from clipmaker.render import overlay_inputs

    o = Overlay(Path("a.png"), 10, 20, 100, 0.5, 2.0)
    g = overlay_graph("base", [o])
    assert ":eval=frame" in g and "setpts=PTS+0.500/TB" in g
    assert "overlay=x='60-overlay_w/2':y='120-overlay_h'" in g  # grows about the bottom centre
    assert overlay_inputs([o], 25) == ["-loop", "1", "-framerate", "25", "-t", "1.500", "-i", "a.png"]
    assert overlay_inputs([Overlay(Path("b.png"), 0, 0, 9, 0, 1, pop=False)]) == ["-i", "b.png"]


def test_twemoji_checksum_mismatch_and_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    assert models.twemoji("nope") is None

    def fake_download(url, dest):
        dest.write_bytes(b"not the real png")

    monkeypatch.setattr(models, "_download", fake_download)
    assert models.twemoji("2764") is None  # mismatch: logged, file removed, glyph fallback
    assert not (tmp_path / "twemoji" / "2764.png").exists()


def _png(path: Path, colour: str) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s=72x72",
                    "-frames:v", "1", str(path)], check=True)
    return path


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("ranges", [None, [[0.0, 1.0], [1.5, 3.0]]])
def test_render_draws_overlay_only_in_its_window(tiny_video, tmp_path, ranges):
    import cv2

    red = _png(tmp_path / "red.png", "red")
    out = render_clip(tiny_video, tmp_path / "o.mp4", 0.0, 3.0, Crop(0, 0, 202, 360), ranges=ranges,
                      overlays=[Overlay(red, 440, 800, 200, 1.0, 2.0)])
    def red_at(t, y):
        png = tmp_path / f"f{t}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(out), "-frames:v", "1",
                        str(png)], check=True)
        b, g, r = cv2.imread(str(png))[y, 540].tolist()
        return r > 200 and g < 60 and b < 60

    for t, want in ((0.5, False), (1.5, True), (2.4, False)):
        assert red_at(t, 900) == want, t
    # pop-in: just after it appears the image is still small (its top is below y=820)
    assert red_at(1.5, 820) and not red_at(1.05, 820) and red_at(1.05, 990)
    has_audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                "stream=codec_type", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True).stdout.strip()
    assert has_audio == "audio"


def test_pipeline_falls_back_to_glyphs_when_images_missing(manifest, tmp_path, monkeypatch):
    from clipmaker import pipeline
    from clipmaker.pipeline import run_pipeline

    monkeypatch.setattr(models, "twemoji", lambda code: None)
    gt = manifest["fixtures"]["podcast_landscape"]
    result = run_pipeline(Path(__file__).parent / "fixtures" / "videos" / gt["file"], tmp_path,
                          language="en", max_clips=1, emoji=True, reframe=False)
    clip = result["clips"][0]
    assert clip["emoji_style"] == "symbols"
    assert pipeline.emoji_overlays([]) == []
