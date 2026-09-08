"""Local speech-to-text client for a whisper.cpp `whisper-server` HTTP endpoint."""

import io
import wave
import logging

import httpx
import numpy as np


logger = logging.getLogger(__name__)


class WhisperClient:
    """Thin async client for whisper.cpp's whisper-server `/inference` endpoint."""

    def __init__(self, base_url: str, sample_rate: int = 16000, timeout: float = 30.0) -> None:
        """Configure the client (does not connect until transcribe() is called)."""
        self._url = base_url.rstrip("/") + "/inference"
        self._sample_rate = sample_rate
        self._timeout = timeout

    async def transcribe(self, pcm_int16: np.ndarray) -> str:
        """Transcribe mono int16 PCM audio at self._sample_rate and return the text."""
        wav_bytes = _encode_wav(pcm_int16, self._sample_rate)

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            data = {"response_format": "json"}
            r = await client.post(self._url, files=files, data=data)
            r.raise_for_status()
            result = r.json()

        return (result.get("text") or "").strip()


def _encode_wav(pcm_int16: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono int16 PCM samples as an in-memory WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_int16.astype(np.int16).tobytes())
    return buf.getvalue()
