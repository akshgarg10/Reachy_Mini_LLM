"""Synthesize the thesis-eval question bank to WAV files.

Uses a Piper voice distinct from the one Reachy itself speaks with (en_US-amy-medium
vs en_US-lessac-medium), so the "question asker" and the "system under test" don't
share a voice - avoids conflating TTS-specific acoustic artifacts with real accuracy.

Output is 16kHz mono int16 PCM, matching what whisper-server expects directly, so the
harness can feed these files straight into the STT step without an extra resample.

Usage:
    python thesis_eval/generate_question_audio.py
    python thesis_eval/generate_question_audio.py \
        --questions thesis_eval/questions_brisbane_tourism.csv
"""

import csv
import sys
import wave
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.signal import resample

QUESTION_VOICE_MODEL = Path.home() / "models" / "piper" / "en_US-amy-medium.onnx"
TARGET_SAMPLE_RATE = 16000

THESIS_EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = THESIS_EVAL_DIR / "questions_brisbane_verifiable.csv"
AUDIO_DIR = THESIS_EVAL_DIR / "audio"


def _resample_int16(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.int16)
    resampled = resample(audio, int(len(audio) * target_sr / orig_sr))
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16)


def _write_wav(path: Path, pcm_int16: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_int16.astype(np.int16).tobytes())


def main() -> None:
    from reachy_mini_conversation_app.local_speech.tts import PiperSynthesizer

    parser = argparse.ArgumentParser(description="Synthesize a question bank to WAV files.")
    parser.add_argument(
        "--questions", default=str(QUESTIONS_CSV), help=f"Questions CSV to synthesize. Default: {QUESTIONS_CSV.name}"
    )
    args = parser.parse_args()
    questions_csv = Path(args.questions)

    if not QUESTION_VOICE_MODEL.exists():
        raise SystemExit(f"Question voice model not found: {QUESTION_VOICE_MODEL}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    voice = PiperSynthesizer(str(QUESTION_VOICE_MODEL))
    print(f"Loaded question voice: {QUESTION_VOICE_MODEL.name} ({voice.sample_rate}Hz native)")

    with open(questions_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        qid = row["id"]
        text = row["question"]
        chunks = list(voice.synthesize_stream(text))
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        pcm_16k = _resample_int16(pcm, voice.sample_rate, TARGET_SAMPLE_RATE)

        out_path = AUDIO_DIR / f"{qid}.wav"
        _write_wav(out_path, pcm_16k, TARGET_SAMPLE_RATE)
        duration = len(pcm_16k) / TARGET_SAMPLE_RATE
        print(f"  {qid}: {duration:.2f}s -> {out_path.name}  ({text!r})")

    print(f"\nWrote {len(rows)} question WAV files to {AUDIO_DIR}/")


if __name__ == "__main__":
    main()
