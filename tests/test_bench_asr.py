"""The ASR benchmark script (D-047) stays runnable; its timing helper accepts both word types."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_help_runs():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "bench_asr.py"), "--help"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "--engines" in out.stdout


def test_word_starts_accepts_sherpa_and_faster_whisper_words():
    import bench_asr
    from clipmaker.transcribe import spread_words

    words = spread_words("hello there", 1.0, 2.0)
    assert bench_asr.word_starts(words)[0] == 1.0
    assert bench_asr.word_starts([(3.5, "um"), (3.9, "so")]) == [3.5, 3.9]
