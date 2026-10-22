"""Silero VAD wrapper and turn-segmentation state machine for local speech mode.

Uses onnxruntime directly (not torch) to run Silero's streaming VAD model,
following the input/output contract of the reference implementation at
https://github.com/snakers4/silero-vad (state + context streaming protocol).
"""

import logging
from pathlib import Path
from collections import deque
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort


logger = logging.getLogger(__name__)

SILERO_VAD_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512  # 32ms hops at 16kHz, required by the Silero ONNX model
SILERO_CONTEXT_SAMPLES = 64


def _default_model_path() -> Path:
    cache_dir = Path.home() / ".cache" / "reachy_mini_conversation_app"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "silero_vad.onnx"


class SileroVad:
    """Minimal onnxruntime-only wrapper around Silero VAD's streaming ONNX model."""

    def __init__(self, model_path: Path | None = None) -> None:
        """Load the Silero VAD model, downloading it to a cache dir on first use."""
        path = model_path or _default_model_path()
        if not path.exists():
            logger.info("Downloading Silero VAD model to %s", path)
            urlretrieve(SILERO_VAD_URL, path)

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        """Reset the recurrent state (call between connections/utterances)."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)

    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return the speech probability for one 512-sample (32ms @16kHz) int16 chunk."""
        if chunk.shape[0] != SILERO_WINDOW_SAMPLES:
            raise ValueError(f"Expected {SILERO_WINDOW_SAMPLES} samples, got {chunk.shape[0]}")

        x = (chunk.astype(np.float32) / 32768.0).reshape(1, -1)
        x = np.concatenate([self._context, x], axis=1)

        out, state = self._session.run(
            None,
            {
                "input": x,
                "state": self._state,
                "sr": np.array(SILERO_SAMPLE_RATE, dtype=np.int64),
            },
        )
        self._state = state
        self._context = x[:, -SILERO_CONTEXT_SAMPLES:]
        return float(out[0][0])


# Hops of raw audio to always keep around, regardless of VAD state. Quiet onset sounds
# (e.g. the "Wh-" in "Where") often dip below threshold for a hop or two before the VAD
# locks onto full-volume speech; without this, a single low-confidence hop mid-onset
# resets the accumulated utterance and the leading word/sound gets silently dropped.
# Must exceed the largest min_speech_hops we expect, so it always covers a full
# accumulation run plus a few hops of true pre-speech lead-in.
# 40 hops x 32ms = ~1.28s of audio kept before the VAD locks on. 15 hops (480ms) was not
# enough: the first question of a run lost its opening words ("What are the must-see
# attractions" transcribed as "sea attractions", WER 0.45), because a speaker-played
# utterance ramps up over a syllable or two before crossing the threshold.
PREROLL_HOPS = 40


class TurnSegmenter:
    """Buffers mono int16 16kHz audio and detects utterance start/end via Silero VAD."""

    def __init__(
        self,
        vad: SileroVad,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        silence_ms: int = 700,
    ) -> None:
        """Configure debounce timing, mirroring OpenAI Realtime's server_vad shape."""
        self._vad = vad
        self._threshold = threshold
        hop_ms = 1000 * SILERO_WINDOW_SAMPLES / SILERO_SAMPLE_RATE
        self._min_speech_hops = max(1, round(min_speech_ms / hop_ms))
        self._silence_hops = max(1, round(silence_ms / hop_ms))

        self._pending = np.zeros(0, dtype=np.int16)
        self._speaking = False
        self._speech_hops = 0
        self._silence_hops_seen = 0
        self._utterance = np.zeros(0, dtype=np.int16)
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_HOPS)

    def push(self, samples: np.ndarray) -> tuple[str | None, np.ndarray | None]:
        """Feed new int16 samples at 16kHz.

        Returns ("start"|"end"|None, utterance) - at most one event per call;
        any remaining buffered audio is processed on the next call.
        """
        self._pending = np.concatenate([self._pending, samples.astype(np.int16)])

        while len(self._pending) >= SILERO_WINDOW_SAMPLES:
            hop = self._pending[:SILERO_WINDOW_SAMPLES]
            self._pending = self._pending[SILERO_WINDOW_SAMPLES:]
            self._preroll.append(hop)
            is_speech = self._vad.process_chunk(hop) >= self._threshold

            if not self._speaking:
                if is_speech:
                    self._speech_hops += 1
                    self._utterance = np.concatenate([self._utterance, hop])
                    if self._speech_hops >= self._min_speech_hops:
                        self._speaking = True
                        self._silence_hops_seen = 0
                        # Prepend pre-roll audio not already in self._utterance: covers
                        # quiet onset sounds that dipped below threshold before the VAD
                        # locked on, which would otherwise be silently dropped.
                        preroll = np.concatenate(self._preroll) if self._preroll else np.zeros(0, dtype=np.int16)
                        lead_in = len(preroll) - len(self._utterance)
                        if lead_in > 0:
                            self._utterance = np.concatenate([preroll[:lead_in], self._utterance])
                        return "start", None
                else:
                    self._speech_hops = 0
                    self._utterance = np.zeros(0, dtype=np.int16)
            else:
                self._utterance = np.concatenate([self._utterance, hop])
                if is_speech:
                    self._silence_hops_seen = 0
                else:
                    self._silence_hops_seen += 1
                    if self._silence_hops_seen >= self._silence_hops:
                        utterance = self._utterance
                        self._reset_turn()
                        return "end", utterance

        return None, None

    def _reset_turn(self) -> None:
        self._speaking = False
        self._speech_hops = 0
        self._silence_hops_seen = 0
        self._utterance = np.zeros(0, dtype=np.int16)

    def barge_in_reset(self) -> None:
        """Force back to idle state (used when the caller cancels an in-flight turn)."""
        self._reset_turn()
        self._pending = np.zeros(0, dtype=np.int16)
        self._vad.reset()
