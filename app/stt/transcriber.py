"""Lazy-loaded local faster-whisper STT transcriber with idle auto-unload for 8GB VPS."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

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
        """Convert browser WebM/Opus, M4A, or OGG into clean 16 kHz mono 16-bit PCM WAV via ffmpeg."""
        wav_path = src.with_suffix(".16k.wav")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", str(wav_path)],
            capture_output=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
            return wav_path
        return src

    def _read_wav_float32(self, wav_path: Path) -> Any:
        """Read 16-bit PCM WAV directly into float32 numpy array (bypasses PyAV `metadata_errors` incompatibility)."""
        import numpy as np

        with wave.open(str(wav_path), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    def _transcribe_sync(self, audio_path: Path) -> str:
        model = self._load_sync()
        wav_path = self._to_wav_16k(audio_path)
        prompt = (
            f"Tiara, {self.settings.owner_name}, Minna, Abuja, Lagos, FUTMinna, Nigeria, "
            "PyTorch, ESP32, Diadem, WhatsApp, email, Google Calendar, PTDF, ETH Zurich."
        )
        try:
            audio_input: Any = self._read_wav_float32(wav_path) if wav_path.suffix == ".wav" else str(wav_path)
            segments, _ = model.transcribe(
                audio_input,
                language="en",
                beam_size=3,
                vad_filter=False,
                initial_prompt=prompt,
                condition_on_previous_text=False,
            )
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
