"""Sections mode (M5.5): audio first, then only the selected clips' video, via yt-dlp
`--download-sections` against a local HTTP server (platform sites are blocked in the VM)."""
import subprocess

import pytest

from clipmaker.media import probe
from clipmaker.platforms import YtdlpConfig, fetch_section, section_source

from conftest import FIXTURES
from rangeserver import serve

pytest.importorskip("yt_dlp")
VIDEO = FIXTURES / "podcast_landscape.mp4"


@pytest.fixture(scope="module")
def site():
    if not VIDEO.is_file():
        pytest.skip("fixtures missing; run python3 scripts/make_test_videos.py")
    # answers Range requests like real video hosts (a plain SimpleHTTPRequestHandler doesn't)
    with serve(FIXTURES) as (url, _stats):
        yield url


# production allows only youtube,twitch; --verbose puts yt-dlp's ffmpeg command and output
# into the captured log if a download fails (CI: ffmpeg exit 183 on 2026-11-24, not seen locally)
LOCAL = YtdlpConfig(extractors=("generic",), extra_args=["--verbose"])


def _psnr(a, b) -> float:
    out = subprocess.run(["ffmpeg", "-i", str(a), "-i", str(b), "-frames:v", "10",
                          "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    value = out.rsplit("average:", 1)[1].split()[0]
    return 99.0 if value == "inf" else float(value)


def test_fetch_section_is_frame_accurate(site, tmp_path):
    out = fetch_section(f"{site}/{VIDEO.name}", 12.3, 18.1, tmp_path / "s.mp4", LOCAL)
    info = probe(out)
    assert info.has_video and info.has_audio
    assert abs(info.duration - 5.8) < 0.1
    ref = tmp_path / "ref.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "12.3", "-i", str(VIDEO), "-t", "1",
                    "-c:v", "libx264", "-preset", "ultrafast", str(ref)], check=True)
    assert _psnr(out, ref) > 40  # same frames, so t=0 of the section is 12.3 s in the source


def test_pipeline_sections_mode_matches_full_video(site, tmp_path):
    from clipmaker.pipeline import run_pipeline

    audio = tmp_path / "audio.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-vn", "-c:a", "copy", str(audio)],
                   check=True)
    duration = probe(audio).duration
    source = section_source(f"{site}/{VIDEO.name}", tmp_path / "sections", duration, LOCAL)
    opts = dict(language="en", max_clips=1)
    sec = run_pipeline(audio, tmp_path / "sec", video_source=source, **opts)
    full = run_pipeline(VIDEO, tmp_path / "full", **opts)

    assert sec["scene_cuts_scope"] == "sections" and sec["video_source"] == "sections"
    (c,), (f,) = sec["clips"], full["clips"]
    assert (c["start"], c["end"]) == (f["start"], f["end"])
    assert c["source_offset"] == round(max(0.0, c["start"] - 2.0), 3)
    assert "fetch_seconds" in c["timings"]
    out = probe(tmp_path / "sec" / c["file"])
    assert (out.width, out.height) == (1080, 1920) and out.has_audio
    assert abs(out.duration - c["output_duration"]) < 0.25
    # the camera path is in source time, like the full-video run
    assert c["start"] - 0.05 <= c["crop_track"][0][0] <= c["end"]
    mean = lambda t: sum(r[1] for r in t) / len(t)
    assert abs(mean(c["crop_track"]) - mean(f["crop_track"])) < 40


def test_copied_section_is_exact_and_checked(site, tmp_path):
    """L1 + L2: one extraction, then the section is a stream copy that starts at the asked time."""
    from clipmaker.platforms import LinkInfo, audio_offset, copy_section, extract, fetch_audio, section_problem

    url = f"{site}/{VIDEO.name}"
    info = extract(url, tmp_path / "dl", LOCAL)
    assert isinstance(info, LinkInfo) and info.path.stat().st_mode & 0o077 == 0
    out, start = copy_section(info, 12.3, 18.1, tmp_path / "s.mp4", LOCAL, audio=VIDEO)
    assert start == 12.3
    ref = tmp_path / "ref.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "12.3", "-i", str(VIDEO), "-t", "1",
                    "-c:v", "libx264", "-preset", "ultrafast", str(ref)], check=True)
    assert _psnr(out, ref) > 35
    assert abs(audio_offset(out, VIDEO, 12.3, 18.1)) < 0.03
    assert abs(audio_offset(out, VIDEO, 12.0, 17.8) - -0.3) < 0.03  # a wrong place is noticed
    assert "off by" in section_problem(out, 12.0, 17.8, VIDEO)
    assert "too short" in section_problem(out, 12.3, 25.0)
    # the saved extraction also serves the audio download and the slow path
    assert fetch_audio(url, tmp_path / "dl", LOCAL, info=info).is_file()
    assert probe(fetch_section(url, 12.3, 14.3, tmp_path / "f.mp4", LOCAL, info=info)).has_video


def test_section_falls_back_when_the_copy_fails(site, tmp_path, caplog):
    from clipmaker import platforms

    info = platforms.LinkInfo(tmp_path / "x.json", {"url": f"{site}/gone.mp4?sig=SECRET", "protocol": "http"})
    assert platforms.copy_section(info, 1.0, 5.0, tmp_path / "s.mp4", LOCAL) is None
    assert "copying a clip's section failed" in caplog.text and "SECRET" not in caplog.text
    info.data["protocol"] = "http_dash_segments"
    assert platforms.copy_section(info, 1.0, 5.0, tmp_path / "s.mp4", LOCAL) is None


def test_a_late_seek_is_retried_a_little_earlier(monkeypatch, tmp_path):
    from clipmaker import platforms

    tried = []
    monkeypatch.setattr(platforms, "_copy_range", lambda f, a, b, *k: tried.append(a))
    monkeypatch.setattr(platforms, "section_problem",
                        lambda p, a, b, audio: platforms.LATE_VIDEO if a > 48 else None)
    info = platforms.LinkInfo(tmp_path / "x.json", {"url": "https://x/a.m3u8", "protocol": "m3u8_native"})
    assert platforms.copy_section(info, 50.0, 80.0, tmp_path / "s.mp4", LOCAL) == (tmp_path / "s.mp4", 47.0)
    assert tried == [50.0, 47.0]


def test_https_video_is_copied_from_its_hls_twin(tmp_path):
    from clipmaker.platforms import LinkInfo, _copy_formats

    v = {"format_id": "137", "protocol": "https", "url": "u", "vcodec": "avc1.640028", "width": 1920,
         "height": 1080, "fps": 30}
    audio = {"format_id": "140", "protocol": "https", "url": "a", "vcodec": "none"}
    twin = {**v, "format_id": "270", "protocol": "m3u8_native", "fps": 30.0}
    other = {**twin, "format_id": "614", "vcodec": "vp09.00.40.08"}
    ids = lambda formats: [f["format_id"] for f in _copy_formats(
        LinkInfo(tmp_path, {"requested_formats": [v, audio], "formats": formats}))]
    assert ids([v, audio, other, twin]) == ["270", "140"]
    assert ids([v, audio, other]) == ["137", "140"]  # never another codec


def test_twitch_vod_with_shifted_timestamps(tmp_path, monkeypatch):
    """D-079: fMP4 segments whose timestamps start 62 s late, as on a real Twitch VOD. The
    section comes from the playlist's durations and is checked against the audio."""
    from clipmaker import hls, platforms

    if not VIDEO.is_file():
        pytest.skip("fixtures missing; run python3 scripts/make_test_videos.py")
    monkeypatch.setenv("CLIPMAKER_ALLOW_PRIVATE_URLS", "1")
    vod = tmp_path / "vod"
    vod.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-c:v", "libx264", "-preset", "ultrafast", "-g", "60",
                    "-c:a", "aac", "-output_ts_offset", "62", "-f", "hls", "-hls_time", "4", "-hls_playlist_type", "vod",
                    "-hls_segment_type", "fmp4", str(vod / "v.m3u8")], check=True)
    with serve(vod) as (url, stats):
        info = platforms.LinkInfo(tmp_path / "x.json", {
            "extractor": "twitch:vod", "protocol": "m3u8_native", "url": f"{url}/v.m3u8"})
        out, start = platforms.copy_section(info, 21.3, 29.0, tmp_path / "s.mp4", audio=VIDEO)
        assert start == 21.3 and abs(platforms.audio_offset(out, VIDEO, 21.3, 29.0)) <= platforms.MAX_OFFSET_S
        assert stats["requests"] <= 6  # the playlist, the init section and only the needed segments
        # a copy in the wrong place is refused, and the re-encoding HLS reader takes over
        monkeypatch.setattr(hls, "copy_section", lambda *a: (_ for _ in ()).throw(platforms.FetchError("no")))
        source = platforms.section_source("https://www.twitch.tv/videos/1", tmp_path / "sec", 60.0, info=info, audio=VIDEO)
        path, off = source({"id": "c", "start": 23.0, "end": 30.0})
        assert off == 21.0 and abs(platforms.audio_offset(path, VIDEO, 21.0, 32.0)) <= platforms.MAX_OFFSET_S
