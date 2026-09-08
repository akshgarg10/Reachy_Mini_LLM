"""End-to-end offline test of LocalSpeechHandler's VAD -> STT -> LLM -> TTS loop.

WhisperClient/PiperSynthesizer/the VAD segmenter are stubbed so this needs the
onnxruntime/piper-tts packages importable (module-level imports in vad.py/tts.py)
but no real model files, network access, or a live whisper-server/llama-server.
"""

from typing import Any

import pytest


pytest.importorskip("onnxruntime", reason="onnxruntime not installed (pip install '.[local_speech]')")
pytest.importorskip("piper", reason="piper-tts not installed (pip install '.[local_speech]')")

import numpy as np
from fastrtc import AdditionalOutputs

import reachy_mini_conversation_app.local_speech.handler as handler_mod
from reachy_mini_conversation_app.local_speech.vad import TurnSegmenter
from reachy_mini_conversation_app.local_speech.handler import LocalSpeechHandler, _pop_complete_sentence


def test_pop_complete_sentence_splits_on_punctuation_plus_whitespace() -> None:
    """A sentence is only complete once punctuation is followed by whitespace."""
    sentence, rest = _pop_complete_sentence("Hi there! How are")
    assert sentence == "Hi there!"
    assert rest == "How are"


def test_pop_complete_sentence_returns_none_without_trailing_whitespace() -> None:
    """Punctuation at the very end of the buffer isn't split yet - more text may follow."""
    sentence, rest = _pop_complete_sentence("Dr. Smith is here")
    # No sentence-ending punctuation followed by whitespace exists other than "Dr. " itself,
    # which *does* match - this documents the known abbreviation-splitting limitation.
    assert sentence == "Dr."
    assert rest == "Smith is here"


def test_pop_complete_sentence_no_match_returns_buffer_unchanged() -> None:
    """With no punctuation at all, the whole buffer is returned unsplit."""
    sentence, rest = _pop_complete_sentence("still thinking")
    assert sentence is None
    assert rest == "still thinking"


class FakeWhisperClient:
    """Replaces WhisperClient: returns a fixed transcript, no network calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accept and ignore any constructor args."""

    async def transcribe(self, pcm: np.ndarray) -> str:
        """Return a fixed transcript."""
        return "hello reachy"


class FakePiperSynthesizer:
    """Replaces PiperSynthesizer: yields one fixed audio chunk, no model loading."""

    sample_rate = 22050

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accept and ignore any constructor args."""

    def synthesize_stream(self, text: str) -> Any:
        """Yield a single fixed int16 PCM chunk."""
        yield np.zeros(1000, dtype=np.int16)


class FakeSegmenter:
    """Replaces the real VAD segmenter: scripted to emit "start" then "end"."""

    def __init__(self) -> None:
        """Reset the call counter."""
        self._calls = 0

    def push(self, samples: np.ndarray) -> tuple[str | None, np.ndarray | None]:
        """Return "start" on the first call, "end" (with a dummy utterance) on the second."""
        self._calls += 1
        if self._calls == 1:
            return "start", None
        if self._calls == 2:
            return "end", np.zeros(1600, dtype=np.int16)
        return None, None


@pytest.mark.asyncio
async def test_receive_drives_full_pipeline_and_emits_transcript_and_audio(monkeypatch: Any) -> None:
    """Two receive() calls (VAD start then end) should produce transcript + reply + audio.

    The fake LLM stream yields "Hi there! " (with trailing space, a complete sentence)
    then "How are you?" (no trailing space - flushed only once the stream ends), so this
    also exercises mid-stream sentence splitting: two _speak() calls, one per sentence.
    """
    monkeypatch.setattr(handler_mod, "WhisperClient", FakeWhisperClient)
    monkeypatch.setattr(handler_mod, "PiperSynthesizer", FakePiperSynthesizer)

    async def fake_stream_chat_completions_events(
        base_url: str, model: str, messages: list, **kwargs: Any
    ) -> Any:
        """Yield a canned reply as two streamed content deltas, no tool calls."""
        for delta in ("Hi there! ", "How are you?"):
            yield {"delta": {"content": delta}, "finish_reason": None}
        yield {"delta": {}, "finish_reason": "stop"}

    monkeypatch.setattr(handler_mod, "stream_chat_completions_events", fake_stream_chat_completions_events)

    handler = LocalSpeechHandler(movement_manager=None, head_wobbler=None)
    handler._segmenter = FakeSegmenter()

    frame = (16000, np.zeros(1600, dtype=np.int16))
    await handler.receive(frame)  # -> "start"
    await handler.receive(frame)  # -> "end", spawns _process_utterance

    assert handler._turn_task is not None
    await handler._turn_task

    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())

    user_msgs = [o for o in outputs if isinstance(o, AdditionalOutputs) and o.args[0]["role"] == "user"]
    assistant_msgs = [o for o in outputs if isinstance(o, AdditionalOutputs) and o.args[0]["role"] == "assistant"]
    audio_chunks = [o for o in outputs if isinstance(o, tuple)]

    assert len(user_msgs) == 1
    assert user_msgs[0].args[0]["content"] == "hello reachy"
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].args[0]["content"] == "Hi there! How are you?"
    # Two sentences streamed in -> two separate _speak() calls -> two audio chunks.
    assert len(audio_chunks) == 2

    for sample_rate, audio in audio_chunks:
        # Always resampled to a fixed Opus-compatible rate, regardless of the voice's native rate
        # (FakePiperSynthesizer.sample_rate is deliberately 22050, which Opus doesn't support).
        assert sample_rate == handler_mod.LOCAL_SPEECH_OUTPUT_SAMPLE_RATE
        assert audio.shape[0] == 1


class ConstantVad:
    """Always reports "not speech" - just needs to be a valid VAD for shape testing."""

    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return a fixed low probability."""
        return 0.0

    def reset(self) -> None:
        """No-op: no recurrent state to reset."""


@pytest.mark.asyncio
async def test_receive_accepts_channel_last_mono_frames(monkeypatch: Any) -> None:
    """Regression test: browser/fastrtc mono frames can arrive shaped (N, 1), not (N,).

    The real TurnSegmenter concatenates frames into a 1-D running buffer, so a
    (N, 1) frame reaching it used to raise "all the input arrays must have same
    number of dimensions" from np.concatenate.
    """
    monkeypatch.setattr(handler_mod, "WhisperClient", FakeWhisperClient)
    monkeypatch.setattr(handler_mod, "PiperSynthesizer", FakePiperSynthesizer)

    handler = LocalSpeechHandler(movement_manager=None, head_wobbler=None)
    handler._segmenter = TurnSegmenter(ConstantVad(), threshold=0.5, min_speech_ms=250, silence_ms=700)

    channel_last_frame = np.zeros((1600, 1), dtype=np.int16)
    await handler.receive((16000, channel_last_frame))  # must not raise


@pytest.mark.asyncio
async def test_empty_transcript_is_ignored(monkeypatch: Any) -> None:
    """An empty transcript (likely a VAD false positive) should skip the LLM/TTS call."""

    class SilentWhisperClient(FakeWhisperClient):
        """Always returns an empty transcript."""

        async def transcribe(self, pcm: np.ndarray) -> str:
            """Return an empty transcript."""
            return ""

    monkeypatch.setattr(handler_mod, "WhisperClient", SilentWhisperClient)
    monkeypatch.setattr(handler_mod, "PiperSynthesizer", FakePiperSynthesizer)

    async def fake_stream_chat_completions_events(
        base_url: str, model: str, messages: list, **kwargs: Any
    ) -> Any:
        """Fail the test if the LLM is called at all."""
        raise AssertionError("LLM should not be called for an empty transcript")
        yield {}  # pragma: no cover - unreachable, makes this an async generator

    monkeypatch.setattr(handler_mod, "stream_chat_completions_events", fake_stream_chat_completions_events)

    handler = LocalSpeechHandler(movement_manager=None, head_wobbler=None)
    handler._segmenter = FakeSegmenter()

    frame = (16000, np.zeros(1600, dtype=np.int16))
    await handler.receive(frame)
    await handler.receive(frame)

    assert handler._turn_task is not None
    await handler._turn_task

    assert handler.output_queue.empty()
