"""Local text-to-speech via the `piper-tts` Python package (loaded once, in-process)."""

import logging
from typing import Iterator, Optional

import numpy as np
from piper import PiperVoice


logger = logging.getLogger(__name__)


class PiperSynthesizer:
    """Loads a Piper voice once and synthesizes streamed int16 PCM chunks."""

    def __init__(self, model_path: str, config_path: Optional[str] = None) -> None:
        """Load the ONNX voice model (blocking; call once at startup)."""
        self._voice = PiperVoice.load(model_path, config_path=config_path)
        self.sample_rate: int = self._voice.config.sample_rate

    def synthesize_stream(self, text: str) -> Iterator[np.ndarray]:
        """Yield one int16 mono PCM chunk per sentence. Blocking - run off the event loop."""
        for chunk in self._voice.synthesize(text):
            audio = chunk.audio_int16_array
            if audio.size:
                yield audio
