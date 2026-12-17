"""Lazy-loaded local faster-whisper STT transcriber with idle auto-unload for 8GB VPS."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import tempfile
import time
from pathlib import Path

from app.config import Settings, get_settings


class LazyWhisperTranscriber:
    """Loads faster-whisper (`tiny` int8, ~180 MB RAM) on demand and unloads when idle."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._last_used: float = 0.0
        self._lock = asyncio.Lock()

    def _load_sync(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # Lazy import so base RAM stays minimal

            self._model = WhisperModel(
                self.settings.whisper_model_size,
                device="cpu",
                compute_type="int8",
            )
        self._last_used = time.monotonic()
        return self._model

    def _to_wav_16k(self, src: Path) -> Path:
        """Convert browser WebM/Opus, M4A, or OGG into clean 16 kHz mono WAV via ffmpeg."""
        if src.suffix.lower() == ".wav":
            return src
        wav_path = src.with_suffix(".16k.wav")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path)],
            capture_output=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
            return wav_path
        return src

    def _transcribe_sync(self, audio_path: Path) -> str:
        model = self._load_sync()
        wav_path = self._to_wav_16k(audio_path)
        try:
            segments, _ = model.transcribe(str(wav_path), beam_size=1, vad_filter=False)
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        finally:
            if wav_path != audio_path:
                wav_path.unlink(missing_ok=True)

    async def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".ogg") -> str:
        async with self._lock:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)
            try:
                return await asyncio.to_thread(self._transcribe_sync, tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)

    async def unload_if_idle(self) -> bool:
        async with self._lock:
            if self._model is None:
                return False
            if (time.monotonic() - self._last_used) >= self.settings.whisper_idle_unload_seconds:
                self._model = None
                gc.collect()
                return True
            return False
