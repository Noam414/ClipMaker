"""M10 / D-068: a clip's preview data (camera path, kept ranges, caption words) is emitted
before its MP4 is encoded, so a page can play it from the source."""
import json
from pathlib import Path

import pytest

from clipmaker.pipeline import preview_entry

FIXTURES = Path(__file__).parent / "fixtures" / "videos"
MANIFEST = FIXTURES / "manifest.json"


def test_preview_entry_shifts_track_and_keeps_output_words():
    track = [[1.0, 100, 0, 608, 1080], [3.5, 140, 0, 608, 1080]]
    words = [{"word": "Hello", "start": 0.0, "end": 0.4, "prob": 0.9},
             {"word": "world.", "start": 0.5, "end": 0.9}]
    p = preview_entry(track, 10.0, [[11.0, 13.0], [14.0, 15.5]], words, (1080, 1920), (1920, 1080))
    assert p["crop_track"] == [[11.0, 100, 0, 608, 1080], [13.5, 140, 0, 608, 1080]]
    assert p["kept_ranges"] == [[11.0, 13.0], [14.0, 15.5]]
    assert p["words"] == [["Hello", 0.0, 0.4], ["world.", 0.5, 0.9]]
    assert p["size"] == [1080, 1920] and p["source_size"] == [1920, 1080]
    json.dumps(p)  # stored as-is in clips.json / the clip row


@pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/make_test_videos.py")
def test_preview_is_emitted_before_the_mp4_exists(tmp_path):
    from clipmaker.metrics import first_preview_report
    from clipmaker.pipeline import run_pipeline

    gt = json.loads(MANIFEST.read_text())["fixtures"]["podcast_landscape"]
    seen = []

    def on_preview(clip):
        # the encode hasn't started: no MP4 on disk, no `file` in the entry yet
        seen.append((clip["id"], (tmp_path / f"{clip['id']}.mp4").exists(), "file" in clip,
                     dict(clip["preview"])))

    result = run_pipeline(FIXTURES / gt["file"], tmp_path, language="en", max_clips=1,
                          on_preview=on_preview)
    clip = result["clips"][0]
    assert [s[:3] for s in seen] == [(clip["id"], False, False)]
    preview = seen[0][3]
    assert preview["crop_track"] == clip["crop_track"]
    assert preview["kept_ranges"] == clip["kept_ranges"]
    assert preview["words"] and all(0.0 <= s <= e <= clip["output_duration"] + 0.5
                                    for _, s, e in preview["words"])
    t = result["timings"]
    assert t["clips_chosen_seconds"] <= t["preview_ready_seconds"] <= t["first_clip_seconds"] <= t["total_seconds"]
    rep = first_preview_report(result)
    assert rep["preview_ready_s"] <= rep["time_to_first_preview_s"]
