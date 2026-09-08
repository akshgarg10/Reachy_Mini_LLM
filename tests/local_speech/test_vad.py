"""Tests for the local-speech VAD turn-segmentation state machine.

Uses a fake VAD (scripted probabilities) so this exercises TurnSegmenter's state
machine without needing the real Silero ONNX model downloaded.
"""

import pytest


pytest.importorskip("onnxruntime", reason="onnxruntime not installed (pip install '.[local_speech]')")

import numpy as np

from reachy_mini_conversation_app.local_speech.vad import SILERO_WINDOW_SAMPLES, TurnSegmenter


class FakeVad:
    """Feeds a canned sequence of per-hop speech probabilities."""

    def __init__(self, probs: list[float]) -> None:
        """Store the scripted probability sequence."""
        self._probs = probs
        self._i = 0

    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return the next canned probability."""
        prob = self._probs[self._i] if self._i < len(self._probs) else 0.0
        self._i += 1
        return prob

    def reset(self) -> None:
        """No-op: FakeVad has no recurrent state to reset."""


def _hops(n: int) -> np.ndarray:
    """N hops worth of int16 samples; content is irrelevant since FakeVad ignores it."""
    return np.zeros(n * SILERO_WINDOW_SAMPLES, dtype=np.int16)


def _hop_with_value(value: int) -> np.ndarray:
    """One hop (512 samples) filled with a distinctive constant value, for content checks."""
    return np.full(SILERO_WINDOW_SAMPLES, value, dtype=np.int16)


def test_no_event_below_min_speech_duration() -> None:
    """A couple of speech hops shouldn't be enough to confirm a turn start."""
    vad = FakeVad([0.9, 0.9])
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    event, utterance = segmenter.push(_hops(2))

    assert event is None
    assert utterance is None


def test_start_event_fires_after_min_speech_duration() -> None:
    """Enough consecutive speech hops should confirm a turn start."""
    vad = FakeVad([0.9] * 20)
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    event, utterance = segmenter.push(_hops(20))

    assert event == "start"
    assert utterance is None


def test_end_event_fires_after_silence_duration_and_returns_utterance() -> None:
    """Enough consecutive silence hops after a turn start should confirm turn end."""
    probs = [0.9] * 10 + [0.1] * 25
    vad = FakeVad(probs)
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    event1, _ = segmenter.push(_hops(10))
    assert event1 == "start"

    event2, utterance = segmenter.push(_hops(25))

    assert event2 == "end"
    assert utterance is not None
    assert len(utterance) > 0


def test_transient_silence_within_speech_does_not_end_turn() -> None:
    """A brief pause shorter than the silence threshold should not end the turn."""
    probs = [0.9] * 10 + [0.1] * 3 + [0.9] * 10
    vad = FakeVad(probs)
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    event1, _ = segmenter.push(_hops(10))
    assert event1 == "start"

    event2, utterance2 = segmenter.push(_hops(13))
    assert event2 is None
    assert utterance2 is None


def test_quiet_onset_hop_is_not_lost_from_the_returned_utterance() -> None:
    """A quiet leading hop that dips below threshold must still appear in the utterance.

    Regression test for a real bug observed live: "Where is the closest ATM?" was
    transcribed as "is the closest ATM." - the quiet "Wh-" onset was classified as
    non-speech for one hop before the VAD locked on, and that hop's audio was silently
    dropped (never accumulated into self._utterance at all, never mind reset).
    """
    # hop 0 = the quiet true onset (misclassified as non-speech, value=1),
    # hops 1-8 = confident speech (values 2-9), then enough silence to end the turn.
    probs = [0.3] + [0.9] * 8 + [0.1] * 25
    vad = FakeVad(probs)
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    speech_hops = np.concatenate([_hop_with_value(i + 1) for i in range(9)])
    silence_hops = np.concatenate([_hop_with_value(99) for _ in range(25)])

    event1, _ = segmenter.push(speech_hops)
    assert event1 == "start"

    event2, utterance = segmenter.push(silence_hops)
    assert event2 == "end"
    assert utterance is not None

    # The first hop of the returned utterance should be hop 0 (value=1), the quiet onset -
    # not hop 1 (value=2), which is what the old (buggy) code would have started with.
    first_hop = utterance[:SILERO_WINDOW_SAMPLES]
    assert np.all(first_hop == 1), "quiet onset hop (value=1) was dropped from the utterance"


def test_barge_in_reset_returns_to_idle() -> None:
    """barge_in_reset() should let a fresh speech run trigger a new start."""
    vad = FakeVad([0.9] * 20)
    segmenter = TurnSegmenter(vad, threshold=0.5, min_speech_ms=250, silence_ms=700)

    event, _ = segmenter.push(_hops(20))
    assert event == "start"

    segmenter.barge_in_reset()

    # After a reset, a fresh run of speech hops should trigger a new "start".
    vad2 = FakeVad([0.9] * 20)
    segmenter._vad = vad2
    event2, _ = segmenter.push(_hops(20))
    assert event2 == "start"
