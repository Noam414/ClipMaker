"""Transcript cache (M6, D-035)."""
import os
import time

import numpy as np
import pytest

from clipmaker import transcribe as tr
from clipmaker import transcript_cache as tc


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", raising=False)
    monkeypatch.delenv("CLIPMAKER_RETENTION_HOURS", raising=False)
    monkeypatch.setattr(tc, "cache_dir", lambda: tmp_path / "cache" / "transcripts")
    return tmp_path / "cache" / "transcripts"


def test_ttl_follows_settings(monkeypatch, cache):
    assert tc.ttl_hours() == tc.DEFAULT_HOURS
    monkeypatch.setenv("CLIPMAKER_RETENTION_HOURS", "24")
    assert tc.ttl_hours() == 24  # a public server forgets transcripts with the projects
    monkeypatch.setenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "0")
    assert tc.ttl_hours() == 0


def test_key_depends_on_audio_and_settings():
    a = np.zeros(1600, dtype=np.float32)
    b = a.copy()
    b[5] = 0.1
    assert tc.cache_key(a, {"language": "en"}) == tc.cache_key(a.copy(), {"language": "en"})
    assert tc.cache_key(a, {"language": "en"}) != tc.cache_key(b, {"language": "en"})
    assert tc.cache_key(a, {"language": "en"}) != tc.cache_key(a, {"language": "he"})


def test_transcribe_hits_cache_and_expires(monkeypatch, cache):
    audio = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
    calls = []
    monkeypatch.setattr(tr, "load_audio", lambda p: audio)

    def fake(audio, language, model, whisper_model, scan=False, selection_only=False):
        calls.append(language)
        words = [tr.Word(0.1, 0.4, "hello"), tr.Word(0.4, 0.9, "world")]
        return tr.Transcript(language="en", model="fake", segments=[tr.Segment(0.1, 0.9, "hello world", words)])

    monkeypatch.setattr(tr, "_transcribe_audio", fake)
    first = tr.transcribe("x.wav", language="en")
    second = tr.transcribe("x.wav", language="en")
    assert len(calls) == 1 and not first.cached and second.cached
    assert second.to_dict()["segments"] == first.to_dict()["segments"]
    assert second.to_dict()["cached"] is True and "cached" not in first.to_dict()
    tr.transcribe("x.wav", language="he")  # other settings: a miss
    assert len(calls) == 2
    old = time.time() - (tc.DEFAULT_HOURS + 1) * 3600
    for p in cache.glob("*.json"):
        os.utime(p, (old, old))
    tr.transcribe("x.wav", language="en")  # expired: decoded again
    assert len(calls) == 3
    assert len(list(cache.glob("*.json"))) == 1  # "en" rewritten fresh, the expired "he" pruned
    monkeypatch.setenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "0")
    tr.transcribe("x.wav", language="en")
    assert len(calls) == 4  # off


def test_broken_entry_is_a_miss(cache):
    cache.mkdir(parents=True)
    (cache / "abc.json").write_text("{not json", encoding="utf-8")
    assert tc.load("abc") is None


def test_prune_removes_expired(cache):
    cache.mkdir(parents=True)
    fresh, stale = cache / "a.json", cache / "b.json"
    fresh.write_text("{}"), stale.write_text("{}")
    old = time.time() - 10 * 3600
    os.utime(stale, (old, old))
    assert tc.prune(5) == 1 and fresh.exists() and not stale.exists()
