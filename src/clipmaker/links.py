"""From a YouTube/Twitch link to the pipeline's inputs (D-075, D-076).

One yt-dlp extraction per job; then either YouTube's captions choose the moments (no audio
download, no full transcription), or the audio is downloaded and transcribed as before.
Either way only the chosen clips' video is fetched."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from clipmaker import platforms, ytcaptions


class Link:
    """A platform link being imported; `extract` runs yt-dlp's (~4 s) extraction once."""

    def __init__(self, url: str, download_dir: Path, sections_dir: Path, language: str | None = None,
                 thorough: bool = False, refine: str | bool | None = None):
        self.thorough, self.refine = thorough, refine
        self.url, self.language = url, language
        self.download_dir, self.sections_dir = Path(download_dir), Path(sections_dir)
        self.info = platforms.extract(url, self.download_dir)

    def captions(self) -> dict | None:
        """run_pipeline arguments for choosing clips from YouTube's captions, or None."""
        if platforms.platform_of(self.url) != "youtube":
            return None
        selection = ytcaptions.fetch_selection(self.info, self.download_dir, self.language)
        if selection is None:
            return None
        return {"input_path": None, "selection": selection,
                "video_source": platforms.section_source(self.url, self.sections_dir, selection["duration"],
                                                         pad=ytcaptions.SECTION_PAD_S, info=self.info)}

    def audio(self) -> dict:
        """run_pipeline arguments after downloading the audio (every other case). The same
        video asked for again takes it from the cache (L7, D-086)."""
        from clipmaker import audio_cache
        from clipmaker.media import probe

        early = None
        source = audio_cache.load(self.info.data, self.download_dir)
        if source is None:
            early = self._early()
            try:
                source = platforms.fetch_audio(self.url, self.download_dir, info=self.info)
            finally:
                if early:
                    early.stop()
            audio_cache.save(self.info.data, source)
        return {"input_path": source, **({"asr_memo": early.memo} if early else {}),
                "video_source": platforms.section_source(self.url, self.sections_dir, probe(source).duration,
                                                         info=self.info, audio=source)}

    def _early(self):
        """Transcription alongside the download (D-081), set up like `run_pipeline` will run it."""
        from clipmaker import early
        from clipmaker.refine import available, refine_model
        from clipmaker.transcribe import prescan_wanted

        if not early.enabled():
            return None
        worker = early.EarlyTranscriber(
            self.language, selection_only=bool(refine_model(self.refine) and available()),
            prescan=prescan_wanted(self.info.data.get("duration") or 0, False if self.thorough else None))
        worker.start(self.download_dir)
        return worker

    def close(self) -> None:
        """Drop the saved extraction: it holds signed media URLs (and any cookies)."""
        if self.info is not None:
            Path(self.info.path).unlink(missing_ok=True)


def run_link(link: Link, run: Callable[[dict], dict], stage: Callable[[str], None] = lambda s: None,
             can_retry: Callable[[], bool] = lambda: True) -> dict:
    """`run(arguments)` with the captions path first. If that fails before any clip was
    finished (`can_retry`), the whole link goes through the audio path once."""
    import logging

    try:
        stage("read captions")
        fast = link.captions()
        if fast is not None:
            try:
                return run(fast)
            except Exception:
                if not can_retry():
                    raise
                logging.getLogger(__name__).warning("the captions path failed; using the audio", exc_info=True)
        stage("download audio")
        return run(link.audio())
    finally:
        link.close()
