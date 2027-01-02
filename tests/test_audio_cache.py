"""The audio of a link pasted twice is downloaded once (L7, D-086)."""
import os
import time
from pathlib import Path

import pytest

from clipmaker import audio_cache, cleanup, links, platforms

URL = "https://www.twitch.tv/videos/123"
INFO = {"extractor": "twitch:vod", "id": "v123", "duration": 3.0}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CLIPMAKER_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("CLIPMAKER_LINK_CACHE_GB", "CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "CLIPMAKER_RETENTION_HOURS"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / "cache" / "link_audio"


def audio(tmp_path: Path, content: bytes = b"sound", name: str = "src.m4a") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_second_request_for_a_video_skips_the_download(tmp_path, monkeypatch, tiny_video):
    downloads = []

    def fetch_audio(url, dest, info=None):
        downloads.append(url)
        out = Path(dest) / "audio.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tiny_video.read_bytes())
        return out

    monkeypatch.setenv("CLIPMAKER_EARLY_ASR", "0")
    monkeypatch.setattr(platforms, "fetch_audio", fetch_audio)
    info = platforms.LinkInfo(tmp_path / "i.json", dict(INFO))
    monkeypatch.setattr(platforms, "extract", lambda url, dest: info)
    got = [links.Link(URL, tmp_path / n, tmp_path / n / "s").audio()["input_path"] for n in ("a", "b")]
    assert len(downloads) == 1
    assert got[1] == tmp_path / "b" / "audio.mp4" and got[1].read_bytes() == tiny_video.read_bytes()
    info.data["duration"] = 2.0  # the VOD was cut since: another recording
    links.Link(URL, tmp_path / "c", tmp_path / "c" / "s").audio()
    assert len(downloads) == 2


def test_an_entry_outlives_the_project_it_came_from(tmp_path):
    src = audio(tmp_path)
    audio_cache.save(INFO, src)
    src.unlink()
    first = audio_cache.load(INFO, tmp_path / "p1")
    first.unlink()
    assert audio_cache.load(INFO, tmp_path / "p2").read_bytes() == b"sound"


def test_copies_where_hard_links_are_not_possible(tmp_path, monkeypatch, cache):
    def no_link(*a, **k):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", no_link)
    audio_cache.save(INFO, audio(tmp_path))
    assert audio_cache.load(INFO, tmp_path / "p").read_bytes() == b"sound"
    assert len(list(cache.iterdir())) == 1  # no temporary files left


def test_expiry_and_off_switches(tmp_path, monkeypatch, cache):
    audio_cache.save(INFO, audio(tmp_path))
    monkeypatch.setenv("CLIPMAKER_LINK_CACHE_GB", "0")
    assert audio_cache.load(INFO, tmp_path / "p") is None
    monkeypatch.delenv("CLIPMAKER_LINK_CACHE_GB")
    monkeypatch.setenv("CLIPMAKER_RETENTION_HOURS", "24")
    assert audio_cache.load(INFO, tmp_path / "p") is not None
    old = time.time() - 25 * 3600
    os.utime(next(cache.iterdir()), (old, old))
    assert audio_cache.load(INFO, tmp_path / "p") is None
    assert not list(cache.iterdir())


def test_oldest_entries_go_when_the_cache_is_full(tmp_path, monkeypatch, cache):
    monkeypatch.setenv("CLIPMAKER_LINK_CACHE_GB", str(250 / 1024 ** 3))
    for i in range(3):
        audio_cache.save({**INFO, "id": f"v{i}"}, audio(tmp_path, bytes(100), f"{i}.m4a"))
        path = next(cache.glob(f"{audio_cache.key_of({**INFO, 'id': f'v{i}'})}.*"), None)
        if path:
            os.utime(path, (time.time() - 100 + i,) * 2)
    have = [audio_cache.load({**INFO, "id": f"v{i}"}, tmp_path / str(i)) is not None for i in range(3)]
    assert have == [False, True, True]


def test_a_link_without_an_id_or_length_is_not_cached(tmp_path, cache):
    for missing in ("id", "extractor", "duration"):
        audio_cache.save({**INFO, missing: None}, audio(tmp_path))
    assert not cache.exists()


def test_a_full_disk_drops_the_cache_before_any_project(tmp_path):
    audio_cache.save(INFO, audio(tmp_path))
    free = iter([5, 50])
    # with the cache gone there is room, so the projects (the database) aren't even looked at
    assert cleanup.make_room(None, tmp_path, 10, lambda p: next(free)) == []
    assert audio_cache.load(INFO, tmp_path / "p") is None
