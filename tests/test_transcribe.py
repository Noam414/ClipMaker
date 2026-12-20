import os

import pytest

from clipmaker.metrics import wer
from clipmaker.transcribe import spread_words


def test_spread_words_covers_span_in_order():
    words = spread_words("Here is the thing", 10.0, 12.0)
    assert [w.word for w in words] == ["Here", "is", "the", "thing"]
    assert words[0].start == 10.0 and words[-1].end == 12.0
    assert all(a.end <= b.start + 1e-6 for a, b in zip(words, words[1:]))
    # longer words get longer spans
    assert (words[3].end - words[3].start) > (words[1].end - words[1].start)


def test_spread_words_empty():
    assert spread_words("   ", 0, 1) == []


def _models_available() -> bool:
    from clipmaker.config import get_settings

    folder = get_settings().cache_dir / "models" / "sherpa-onnx-whisper-base"
    return os.environ.get("CLIPMAKER_TEST_MODELS") == "1" or (folder / "base-encoder.int8.onnx").is_file()


@pytest.mark.skipif(not _models_available(), reason="whisper model not cached; set CLIPMAKER_TEST_MODELS=1 to download")
def test_transcribe_portrait_fixture(manifest):
    from clipmaker.transcribe import transcribe

    from conftest import FIXTURES

    gt = manifest["fixtures"]["portrait_short"]
    tr = transcribe(FIXTURES / gt["file"], language="en")
    ref = " ".join(s["text"] for s in gt["speech_segments"])
    assert wer(ref, tr.text) < 0.3
    words = tr.words
    assert words and all(0 <= w.start <= w.end <= gt["duration"] + 0.5 for w in words)


@pytest.mark.skipif(not _models_available(), reason="whisper model not cached; set CLIPMAKER_TEST_MODELS=1 to download")
def test_cli_end_to_end_portrait(manifest, tmp_path):
    import json

    from clipmaker.cli import main
    from clipmaker.media import probe

    from conftest import FIXTURES

    out = tmp_path / "out"
    assert main([str(FIXTURES / "portrait_short.mp4"), "--out", str(out), "--language", "en"]) == 0
    data = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert len(data["clips"]) == 1
    clip = data["clips"][0]
    assert {"start", "end", "text", "score", "file"} <= clip.keys()
    info = probe(out / clip["file"])
    assert (info.width, info.height) == (1080, 1920) and info.has_audio


def test_english_goes_to_moonshine_and_other_languages_to_whisper(monkeypatch):
    from clipmaker.transcribe import choose_engine

    monkeypatch.delenv("CLIPMAKER_EN_ENGINE", raising=False)
    assert choose_engine("en", "base") == "moonshine-base"
    assert choose_engine("ru", "base") == "whisper-base"  # Hebrew: Zipformer since D-063
    assert choose_engine(None, "small") == "whisper-small"
    monkeypatch.setenv("CLIPMAKER_EN_ENGINE", "whisper")
    assert choose_engine("en", "tiny") == "whisper-tiny"
    monkeypatch.setenv("CLIPMAKER_EN_ENGINE", "nope")
    with pytest.raises(ValueError):
        choose_engine("en", "base")


def test_speech_sample_joins_chunks_up_to_the_limit():
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE, speech_sample

    chunks = [(0.0, np.ones(SAMPLE_RATE * 20, np.float32)), (25.0, np.ones(SAMPLE_RATE * 20, np.float32))]
    assert len(speech_sample(chunks, 30.0)) == SAMPLE_RATE * 30
    assert len(speech_sample([], 30.0)) == 0


@pytest.mark.skipif(not _models_available(), reason="whisper model not cached; set CLIPMAKER_TEST_MODELS=1 to download")
def test_language_is_detected_and_english_uses_moonshine(manifest, monkeypatch):
    from clipmaker.transcribe import transcribe

    from conftest import FIXTURES

    monkeypatch.delenv("CLIPMAKER_EN_ENGINE", raising=False)
    gt = manifest["fixtures"]["portrait_short"]
    tr = transcribe(FIXTURES / gt["file"])  # no language given
    assert tr.language == "en" and tr.model == "moonshine-base-int8"
    assert wer(" ".join(s["text"] for s in gt["speech_segments"]), tr.text) < 0.3


def test_asr_workers_setting(monkeypatch):
    from clipmaker.transcribe import _recognizer_threads, asr_workers

    monkeypatch.setenv("CLIPMAKER_ASR_WORKERS", "3")
    assert asr_workers(10) == 3 and asr_workers(2) == 2 and asr_workers(0) == 1
    monkeypatch.setenv("CLIPMAKER_ASR_WORKERS", "junk")
    assert 1 <= asr_workers(10) <= 4
    assert _recognizer_threads(8) == 1


@pytest.mark.skipif(not _models_available(), reason="whisper model not cached; set CLIPMAKER_TEST_MODELS=1 to download")
def test_parallel_decoding_matches_one_worker(manifest, monkeypatch):
    """Several recognizers in parallel give the same transcript, in the same order (D-021)."""
    from clipmaker.transcribe import transcribe

    from conftest import FIXTURES

    path = FIXTURES / manifest["fixtures"]["two_speakers"]["file"]
    monkeypatch.setenv("CLIPMAKER_ASR_WORKERS", "1")
    one = transcribe(path, language="en").to_dict()
    monkeypatch.setenv("CLIPMAKER_ASR_WORKERS", "2")
    two = transcribe(path, language="en").to_dict()
    one.pop("cached", None), two.pop("cached", None)  # the 2nd call may come from the cache
    assert one == two and len(one["segments"]) > 3


def _tone_with_gaps(path):
    """3 s silence, 2 s of loud (clipping) noise, 3 s silence as a float WAV (values beyond 1)."""
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "anoisesrc=d=8:a=1.0:c=white,volume=4:enable='between(t,3,5)',"
                    "volume=0:enable='lt(t,3)+gt(t,5)'", "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_f32le", str(path)], check=True)


def test_load_audio_is_a_readonly_map_of_a_deleted_file(tmp_path):
    """D-042: the decoded audio is memory-mapped, not held in process memory, and no temp file is left."""
    import glob
    import tempfile

    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE, clipped, load_audio

    src = tmp_path / "noise.wav"
    _tone_with_gaps(src)
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "clipmaker-audio-*")))
    audio = load_audio(src)
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "clipmaker-audio-*"))) == before
    assert abs(len(audio) - 8 * SAMPLE_RATE) < SAMPLE_RATE // 10
    if os.name != "nt":
        assert isinstance(audio, np.memmap) and not audio.flags.writeable
    assert np.abs(audio).max() > 1.0  # the loud part is not clipped in the map ...
    part = clipped(audio[3 * SAMPLE_RATE:5 * SAMPLE_RATE])
    assert part.dtype == np.float32 and np.abs(part).max() <= 1.0  # ... only in model input
    assert float(np.abs(audio[: 2 * SAMPLE_RATE]).max()) == 0.0


def test_load_audio_of_a_file_without_audio(tmp_path):
    import subprocess

    from clipmaker.transcribe import load_audio

    src = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
                    "-an", str(src)], check=True)
    try:
        audio = load_audio(src)
    except RuntimeError:
        return  # ffmpeg refuses "no audio stream": fine, the pipeline reports it
    assert len(audio) == 0


def test_vad_chunks_are_views_into_the_audio(manifest):
    """D-042: the speech runs are slices of the audio map (no second copy of the speech)."""
    import numpy as np

    from clipmaker import models
    from clipmaker.transcribe import SAMPLE_RATE, load_audio, vad_chunks

    from conftest import FIXTURES

    audio = load_audio(FIXTURES / "podcast_landscape.mp4")
    chunks = vad_chunks(audio, models.silero_vad())
    assert chunks
    for start, samples in chunks:
        assert np.shares_memory(samples, audio)
        i = round(start * SAMPLE_RATE)
        assert np.array_equal(samples, audio[i:i + len(samples)])
        assert len(samples) <= 20.5 * SAMPLE_RATE
    starts = [s for s, _ in chunks]
    assert starts == sorted(starts)


def _chunks(spans):
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE

    return [(a, np.zeros(int(round((b - a) * SAMPLE_RATE)), np.float32)) for a, b in spans]


def test_drop_blips_drops_only_short_isolated_runs():
    from clipmaker.transcribe import drop_blips

    spans = [(0.0, 3.0), (3.5, 4.0),      # short but right after speech: kept
             (20.0, 20.6),                # short, 16 s / 9.4 s from other speech: dropped
             (30.0, 34.0), (40.0, 41.5),  # long enough: kept
             (60.0, 60.5)]                # short, last, 18.5 s after speech: dropped
    kept = [round(s, 1) for s, _ in drop_blips(_chunks(spans))]
    assert kept == [0.0, 3.5, 30.0, 40.0]


def test_drop_blips_keeps_everything_when_only_blips_remain():
    from clipmaker.transcribe import drop_blips

    chunks = _chunks([(1.0, 1.5), (10.0, 10.4)])
    assert drop_blips(chunks) == chunks
    assert drop_blips([]) == []


def test_stray_speech_counts_lines_outside_the_real_speech():
    from clipmaker.metrics import stray_speech

    gt = [{"start": 0.0, "end": 5.0}, {"start": 50.0, "end": 55.0}]
    segs = [{"start": 0.2, "end": 4.8}, {"start": 5.3, "end": 6.0},  # inside / within 0.5 s
            {"start": 20.0, "end": 20.7}, {"start": 50.1, "end": 54.0}]
    assert stray_speech(segs, gt) == {"stray_speech_s": 0.7, "stray_lines": 1}


def test_live_stream_has_no_stray_lines(manifest, monkeypatch):
    """D-043: nothing is transcribed in the silence/music/game stretches, shouts included."""
    from clipmaker.metrics import stray_speech
    from clipmaker.transcribe import transcribe

    from conftest import FIXTURES

    gt = manifest.get("audio_fixtures", {}).get("live_stream")
    if gt is None:
        pytest.skip("live_stream fixture missing: rerun scripts/make_test_videos.py --force")
    monkeypatch.setenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "0")
    tr = transcribe(FIXTURES / gt["file"], "en")
    assert stray_speech(tr.to_dict()["segments"], gt["speech_segments"])["stray_lines"] == 0
    assert len(tr.segments) >= 8


def test_active_regions_skip_long_silence_only():
    """D-044: near-silent stretches >= 2 s are skipped with a 0.5 s margin; short pauses stay."""
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE, active_regions

    sr = SAMPLE_RATE
    rng = np.random.default_rng(1)
    loud = lambda s: (rng.standard_normal(int(s * sr)) * 0.1).astype(np.float32)  # noqa: E731
    quiet = lambda s: (rng.standard_normal(int(s * sr)) * 0.001).astype(np.float32)  # noqa: E731 (-60 dBFS)
    audio = np.concatenate([loud(5), quiet(1), loud(5), quiet(10), loud(3)])
    regions = [(a / sr, b / sr) for a, b in active_regions(audio)]
    assert regions == [(0.0, 11.5), (20.5, 24.0)]  # the 1 s pause stays inside; 10 s skipped
    assert active_regions(np.zeros(0, np.float32)) == []
    assert active_regions(np.zeros(5 * sr, np.float32)) == []


def test_active_regions_split_long_speech_at_a_quiet_point():
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE, active_regions

    sr = SAMPLE_RATE
    audio = np.full(100 * sr, 0.1, np.float32)
    audio[51 * sr:51 * sr + sr // 2] = 0.01  # the quietest frame near the 50 s mark
    regions = active_regions(audio, block_s=50.0)
    assert regions == [(0, 51 * sr), (51 * sr, 100 * sr)]


def test_vad_blocks_in_parallel_match_one_thread(manifest):
    from clipmaker import models
    from clipmaker.transcribe import load_audio, vad_chunks

    from conftest import FIXTURES

    audio = load_audio(FIXTURES / manifest["fixtures"]["podcast_landscape"]["file"])
    one = vad_chunks(audio, models.silero_vad(), workers=1)
    two = vad_chunks(audio, models.silero_vad(), workers=2)
    assert [(round(s, 3), len(x)) for s, x in one] == [(round(s, 3), len(x)) for s, x in two]


def _loud_chunks(spans):
    """(start, end, amplitude) -> chunks of constant-amplitude 'speech'."""
    import numpy as np

    from clipmaker.transcribe import SAMPLE_RATE

    return [(a, np.full(int(round((b - a) * SAMPLE_RATE)), amp, np.float32)) for a, b, amp in spans]


def test_prescan_wanted_by_length_flag_and_env(monkeypatch):
    from clipmaker.transcribe import prescan_wanted

    monkeypatch.delenv("CLIPMAKER_THOROUGH", raising=False)
    assert not prescan_wanted(59 * 60)
    assert prescan_wanted(61 * 60)
    assert not prescan_wanted(61 * 60, prescan=False)
    assert prescan_wanted(60, prescan=True)
    monkeypatch.setenv("CLIPMAKER_THOROUGH", "1")
    assert not prescan_wanted(4 * 3600)


def test_prescan_keeps_dense_loud_windows_and_about_the_target_share():
    from clipmaker.transcribe import prescan

    spans = []
    for w in range(10):  # ten 120 s windows; windows 6-7 are dense and loud, the rest sparse/quiet
        hot = w in (6, 7)
        for k in range(6 if hot else 2):
            a = w * 120 + k * 18
            spans.append((a, a + 15, 0.5 if hot else 0.05))
    chunks = _loud_chunks(spans)
    kept, info = prescan(chunks, keep=0.4)
    total = sum(len(s) for _, s in chunks)
    share = sum(len(s) for _, s in kept) / total
    assert 0.4 <= share <= 0.6
    starts = {round(a) for a, _ in kept}
    assert all(w * 120 + k * 18 in starts for w in (6, 7) for k in range(6))
    assert kept == sorted(kept, key=lambda c: c[0])  # still in time order
    assert info["windows"][0] == [720.0, 960.0]  # the two hot windows merged
    assert info["total_speech_s"] == 15 * (2 * 6 + 8 * 2)


def test_prescan_keep_everything_is_a_no_op():
    from clipmaker.transcribe import prescan

    chunks = _loud_chunks([(0, 10, 0.1), (200, 210, 0.2)])
    kept, info = prescan(chunks, keep=1.0)
    assert kept == chunks and info is None
    assert prescan([], keep=0.4) == ([], None)


def test_transcript_round_trips_prescan_info():
    from clipmaker.transcribe import Transcript

    t = Transcript("en", "m", [], prescan={"windows": [[0.0, 120.0]]})
    d = t.to_dict()
    assert d["prescan"] == {"windows": [[0.0, 120.0]]}
    assert Transcript.from_dict(d).prescan == t.prescan
    assert "prescan" not in Transcript("en", "m", []).to_dict()


def test_prescan_forced_on_a_short_fixture_transcribes_less(manifest, monkeypatch):
    """D-045: with the pre-scan forced on, only part of the speech is decoded."""
    from clipmaker.transcribe import transcribe

    from conftest import FIXTURES

    gt = manifest["fixtures"].get("long_talk")
    if gt is None:
        pytest.skip("long_talk fixture missing")
    monkeypatch.setenv("CLIPMAKER_TRANSCRIPT_CACHE_HOURS", "0")
    tr = transcribe(FIXTURES / gt["file"], "en", prescan=True)
    info = tr.prescan
    assert info and 0.35 <= info["kept_speech_s"] / info["total_speech_s"] <= 0.6
    spans = info["windows"]
    assert tr.segments and all(any(a <= s.start and s.end <= b + 20 for a, b in spans) for s in tr.segments)


def test_words_from_transducer_tokens():
    """D-063: the Hebrew Zipformer's BPE tokens (a leading space or '▁' starts a word) and
    emission times become words with real times, shifted back by the model's lag."""
    from clipmaker.transcribe import TRANSDUCER_LAG_S as lag, words_from_tokens

    toks = [" ע", "וצ", "מת", "ה", " חו", "דר", "ת", "▁על", " כולם"]
    times = [0.72, 0.80, 0.92, 1.08, 1.20, 1.32, 1.40, 1.72, 1.84]
    words = words_from_tokens(toks, times, start=10.0, end=13.0)
    assert [w.word for w in words] == ["עוצמתה", "חודרת", "על", "כולם"]
    assert words[0].start == pytest.approx(10.72 - lag) and words[0].end == pytest.approx(words[1].start)
    assert words[-1].end <= 13.0 and all(w.start <= w.end for w in words)
    assert words_from_tokens([], [], 0, 1) == []
    long_gap = words_from_tokens([" a", " b"], [0.5, 9.0], start=0.0, end=10.0)
    assert long_gap[0].end <= 0.5 - lag + 1.3  # a pause doesn't stretch the word across it


def test_hebrew_goes_to_zipformer_unless_configured(monkeypatch):
    from clipmaker.transcribe import choose_engine

    monkeypatch.delenv("CLIPMAKER_HE_ENGINE", raising=False)
    assert choose_engine("he", "base") == "zipformer-he"
    monkeypatch.setenv("CLIPMAKER_HE_ENGINE", "whisper")
    assert choose_engine("he", "base") == "whisper-base"
    assert choose_engine("ar", "base") == "whisper-base"
