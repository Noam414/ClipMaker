"""Runtime model download + cache. Models come from GitHub release assets
(huggingface.co may be blocked), and are never committed to git."""
from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from clipmaker.config import get_settings

SHERPA_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

WHISPER_MODELS = ("tiny", "base", "small")


def models_dir() -> Path:
    path = get_settings().cache_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, dest: Path) -> None:
    # A unique temp name per call: parallel render workers may fetch the same model on a
    # cold cache, and a shared ".part" made the loser's rename fail (face detector off).
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    tmp = Path(name)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, os.fdopen(fd, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


# Hebrew ASR (D-063): ivrit.ai's mirror of Yakov Kolani's streaming Zipformer2 transducer,
# 66 M parameters, CC-BY-4.0, int8 sherpa-onnx export (~72 MB). Pinned to a revision so a
# changed upload can't change our captions silently.
ZIPFORMER_HE_REPO = "https://huggingface.co/ivrit-ai/zipformer2-66m-streaming-he/resolve/{rev}/sherpa-onnx/{name}"
ZIPFORMER_HE_REV = "main"
ZIPFORMER_HE_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")


def zipformer_he() -> dict[str, Path]:
    """Paths to the Hebrew Zipformer transducer (encoder/decoder/joiner/tokens), downloaded once."""
    folder = models_dir() / "zipformer2-66m-streaming-he"
    files = {n.split(".")[0]: folder / n for n in ZIPFORMER_HE_FILES}
    for name, path in zip(ZIPFORMER_HE_FILES, files.values()):
        if not path.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            _download(ZIPFORMER_HE_REPO.format(rev=ZIPFORMER_HE_REV, name=name), path)
    return files


def silero_vad() -> Path:
    path = models_dir() / "silero_vad.onnx"
    if not path.is_file():
        _download(f"{SHERPA_RELEASE}/silero_vad.onnx", path)
    return path


def _fetch_release_archive(archive: str, folder: Path, files: dict[str, Path]) -> dict[str, Path]:
    """Download `archive` (.tar.bz2) from the sherpa-onnx release and keep only `files`."""
    if all(p.is_file() for p in files.values()):
        return files
    wanted = {p.name for p in files.values()}
    with tempfile.TemporaryDirectory(dir=models_dir()) as tmp:
        path = Path(tmp) / "model.tar.bz2"
        _download(f"{SHERPA_RELEASE}/{archive}", path)
        staging = Path(tmp) / "out"
        staging.mkdir()
        with tarfile.open(path, "r:bz2") as tar:
            for member in tar.getmembers():
                base = Path(member.name).name
                if member.isfile() and base in wanted:
                    src = tar.extractfile(member)
                    with open(staging / base, "wb") as fh:
                        shutil.copyfileobj(src, fh, length=1 << 20)
        missing = wanted - {p.name for p in staging.iterdir()}
        if missing:
            raise RuntimeError(f"model archive missing files: {sorted(missing)}")
        folder.mkdir(parents=True, exist_ok=True)
        for p in staging.iterdir():
            os.replace(p, folder / p.name)
    return files


def whisper(name: str = "base") -> dict[str, Path]:
    """Return paths to int8 encoder/decoder + tokens for a sherpa-onnx Whisper model."""
    if name not in WHISPER_MODELS:
        raise ValueError(f"unknown whisper model {name!r}; choose from {WHISPER_MODELS}")
    folder = models_dir() / f"sherpa-onnx-whisper-{name}"
    files = {
        "encoder": folder / f"{name}-encoder.int8.onnx",
        "decoder": folder / f"{name}-decoder.int8.onnx",
        "tokens": folder / f"{name}-tokens.txt",
    }
    return _fetch_release_archive(f"sherpa-onnx-whisper-{name}.tar.bz2", folder, files)


# Moonshine (Useful Sensors, MIT licence for the English models): English-only ASR that
# scales its compute with the audio length instead of padding to 30 s like Whisper (D-016).
MOONSHINE_MODELS = ("tiny", "base")


def moonshine(name: str = "base") -> dict[str, Path]:
    """Return paths to the int8 sherpa-onnx Moonshine model files (English only)."""
    if name not in MOONSHINE_MODELS:
        raise ValueError(f"unknown moonshine model {name!r}; choose from {MOONSHINE_MODELS}")
    folder = models_dir() / f"sherpa-onnx-moonshine-{name}-en-int8"
    files = {
        "preprocessor": folder / "preprocess.onnx",
        "encoder": folder / "encode.int8.onnx",
        "uncached_decoder": folder / "uncached_decode.int8.onnx",
        "cached_decoder": folder / "cached_decode.int8.onnx",
        "tokens": folder / "tokens.txt",
    }
    return _fetch_release_archive(f"sherpa-onnx-moonshine-{name}-en-int8.tar.bz2", folder, files)


# YuNet face detector (MIT), from opencv_zoo. The repo stores it with git LFS, so the
# file is served by media.githubusercontent.com; pinned to a commit-independent sha256.
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def yunet() -> Path:
    import hashlib

    path = models_dir() / "face_detection_yunet_2023mar.onnx"
    if not path.is_file():
        _download(YUNET_URL, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != YUNET_SHA256:
            path.unlink()
            raise RuntimeError(f"YuNet checksum mismatch: {digest}")
    return path


# Full-colour emoji (M4, D-033): Twemoji 72x72 PNGs, graphics CC-BY 4.0 (attribution in the
# README and the web footer), from the maintained jdecked/twemoji fork at a pinned tag.
TWEMOJI_BASE = "https://raw.githubusercontent.com/jdecked/twemoji/v16.0.1/assets/72x72/"
TWEMOJI_SHA256 = {
    "2764": "68da7c6dc7d9c0456174f2575abe8f8abd52cde7a4017700579519173a8a4a34",   # red heart
    "274c": "3dc3ebd43d1d85af678ac5a72b0305df7bcd20b621f95291d76b827f5e47d89f",   # cross mark
    "26a0": "7a03a74a92cb2f04b7f3e0338f51a3c4dfc1491a8f046b722f8a951502a7740e",   # warning
    "2b50": "427b7f8fbe46ce254c9950b28e5a370353c27d1f67d400c88c333a8f0ac3e599",   # star
    "2705": "e3cc2f7251c41ff1f4b2e07a3ccd074d21288160fbd9893f0f0e4fc62d2c63c5",   # check mark button
    "26a1": "954e52c6f49987daf74ad9341c55874ada731def069dd938842f170022aa2fc8",   # high voltage
    "1f60a": "5dc76062acc5a80d95fdd823db908640d52dac05ad1a4899ab9e723bfa0bbbfb",  # smiling face
}


def twemoji(code: str) -> Path | None:
    """Cached Twemoji PNG for a codepoint name such as "2764", or None if it can't be had
    (unknown code, offline, checksum mismatch): callers then fall back to symbol glyphs."""
    import hashlib
    import logging

    want = TWEMOJI_SHA256.get(code)
    if want is None:
        return None
    path = models_dir() / "twemoji" / f"{code}.png"
    try:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            _download(TWEMOJI_BASE + f"{code}.png", path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != want:
                path.unlink()
                raise RuntimeError(f"checksum mismatch: {digest}")
        return path
    except Exception as exc:  # emoji are decoration: never fail a clip over them
        logging.getLogger(__name__).warning("Twemoji %s unavailable (%s); using symbol glyphs", code, exc)
        return None


# Speaker embeddings for "who is talking" from the voice (M3, D-037): 3D-Speaker CAM++
# trained on VoxCeleb (Apache-2.0), published by sherpa-onnx as a GitHub release asset.
SPEAKER_EMBEDDING_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
                         "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
SPEAKER_EMBEDDING_SHA256 = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"


def speaker_embedding() -> Path:
    import hashlib

    path = models_dir() / "3dspeaker_campplus_en_voxceleb_16k.onnx"
    if not path.is_file():
        tmp = path.with_name(path.name + ".dl")
        _download(SPEAKER_EMBEDDING_URL, tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != SPEAKER_EMBEDDING_SHA256:
            tmp.unlink()
            raise RuntimeError(f"speaker embedding checksum mismatch: {digest}")
        os.replace(tmp, path)
    return path
