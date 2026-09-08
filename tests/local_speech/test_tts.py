"""Integration test for the local-speech Piper TTS wrapper.

Real (not mocked) synthesis - piper-tts is pure software, so this genuinely runs
once the extra is installed and a voice model is available. Skipped otherwise.
"""

import os
from pathlib import Path

import pytest


pytest.importorskip("piper", reason="piper-tts not installed (pip install '.[local_speech]')")


def _voice_model_path() -> Path | None:
    """Return the configured Piper voice model path if it exists on disk."""
    raw = os.getenv("REACHY_MINI_PIPER_MODEL_PATH")
    if raw and Path(raw).exists():
        return Path(raw)
    return None


@pytest.mark.skipif(_voice_model_path() is None, reason="REACHY_MINI_PIPER_MODEL_PATH not set or missing")
def test_synthesize_stream_produces_audio() -> None:
    """synthesize_stream() should yield non-empty int16 audio for a short sentence."""
    from reachy_mini_conversation_app.local_speech.tts import PiperSynthesizer

    voice_path = _voice_model_path()
    assert voice_path is not None
    synth = PiperSynthesizer(str(voice_path))

    chunks = list(synth.synthesize_stream("Hello, this is a test."))

    assert len(chunks) > 0
    total_samples = sum(len(c) for c in chunks)
    assert total_samples > 0
    # A short sentence at typical speech rate should be at least ~0.3s of audio.
    assert total_samples / synth.sample_rate > 0.3
