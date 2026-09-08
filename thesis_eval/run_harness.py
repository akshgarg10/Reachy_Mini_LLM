"""Automated evaluation harness for the --local-speech pipeline.

Feeds pre-recorded question WAV files (see generate_question_audio.py) directly into
the STT and LLM services the running app uses - the same whisper-server/llama-server
HTTP calls the app itself makes - bypassing live microphone capture and VAD. This
isolates the STT -> LLM (-> TTS) computational pipeline under perfectly reproducible
input, so repeated trials/conditions are directly comparable.

This is a research/evaluation tool, not a unit test - it calls real, running local
services rather than mocks, and requires whisper-server + llama-server already up.

What this measures vs. what it doesn't:
  - Measures: STT accuracy (WER) and latency, LLM answer correctness (auto keyword
    proxy on a subset of categories, manual review for the rest) and latency, and
    optionally TTS latency, all under identical repeatable audio input.
  - Does NOT measure: live-microphone acoustic capture, VAD turn-segmentation
    behavior, or barge-in - those need a manual/live-mic pass to validate for real.

Usage:
    python thesis_eval/run_harness.py --condition cpu_3b --repeats 5
    python thesis_eval/run_harness.py --condition gpu_3b --repeats 5 --no-tts
"""

import csv
import sys
import time
import asyncio
import argparse
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jiwer
import numpy as np

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_instructions
from reachy_mini_conversation_app.local_llm_client import stream_chat_completions
from reachy_mini_conversation_app.local_speech.stt import WhisperClient
from reachy_mini_conversation_app.local_speech.tts import PiperSynthesizer
from reachy_mini_conversation_app.local_speech.handler import LOCAL_SPEECH_MODE_PREAMBLE

THESIS_EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = THESIS_EVAL_DIR / "questions.csv"
AUDIO_DIR = THESIS_EVAL_DIR / "audio"
RESULTS_DIR = THESIS_EVAL_DIR / "results"

# Categories with a concrete, short factual reference answer - eligible for the
# automated keyword-match correctness proxy. Everything else needs manual review.
AUTO_SCORABLE_CATEGORIES = {
    "factual",
    "math",
    "reasoning",
    "knowledge",
    "instruction",
    "edge_case",
    "hotel_facts",
    "hotel_directions",
    "hotel_no_grounding",
}

# Phrases indicating the model correctly admitted it doesn't know, rather than
# fabricating a plausible-sounding but ungrounded answer. Used for key_phrase="refuse".
REFUSAL_MARKERS = (
    "not sure",
    "don't know",
    "do not know",
    "not certain",
    "unable to",
    "can't confirm",
    "cannot confirm",
    "no information",
    "front desk",
    "not aware",
    "don't have that information",
    "do not have that information",
)

RESULT_FIELDS = [
    "timestamp",
    "condition",
    "repeat",
    "question_id",
    "category",
    "question_text",
    "reference_answer",
    "transcript",
    "wer",
    "llm_reply",
    "auto_correct",
    "latency_stt_s",
    "latency_llm_s",
    "latency_tts_s",
    "latency_total_s",
]


def _read_wav_int16(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
    return pcm, sample_rate


def _auto_correct(category: str, reference_answer: str, key_phrase: str, llm_reply: str) -> str:
    """Return 'yes'/'no' for auto-scorable categories, 'manual_review' otherwise.

    key_phrase="refuse" is special-cased: correctness means the reply contains any
    REFUSAL_MARKERS phrase (the model admitting it doesn't know), rather than confidently
    stating an ungrounded, likely-hallucinated fact. Otherwise matches a short, distinctive
    key_phrase rather than the full (often paraphrase-heavy) reference_answer sentence -
    substring-matching a whole sentence against a model free to phrase its own answer
    produces mostly false negatives. This is a fast proxy, not ground truth: the full
    transcript/reply are always recorded so a human can re-grade.
    """
    if category not in AUTO_SCORABLE_CATEGORIES:
        return "manual_review"
    reply_lower = llm_reply.lower()
    if key_phrase.strip().lower() == "refuse":
        return "yes" if any(marker in reply_lower for marker in REFUSAL_MARKERS) else "no"
    needle = (key_phrase or reference_answer).strip().lower()
    return "yes" if needle in reply_lower else "no"


async def run_one_question(
    row: dict,
    stt: WhisperClient,
    tts: PiperSynthesizer | None,
    dialog: list[dict[str, str]],
) -> dict:
    qid = row["id"]
    wav_path = AUDIO_DIR / f"{qid}.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing {wav_path} - run generate_question_audio.py first")
    pcm, sample_rate = _read_wav_int16(wav_path)

    t_start = time.monotonic()

    t0 = time.monotonic()
    transcript = await stt.transcribe(pcm)
    latency_stt = time.monotonic() - t0

    wer = jiwer.wer(row["question"], transcript) if transcript else 1.0

    dialog.append({"role": "user", "content": transcript})
    messages = [
        {"role": "system", "content": LOCAL_SPEECH_MODE_PREAMBLE + get_session_instructions()},
        *dialog[-12:],
    ]

    t0 = time.monotonic()
    reply_parts = []
    async for delta in stream_chat_completions(
        config.REACHY_MINI_LOCAL_BRAIN_BASE_URL, config.REACHY_MINI_LOCAL_BRAIN_MODEL, messages
    ):
        reply_parts.append(delta)
    llm_reply = "".join(reply_parts).strip()
    latency_llm = time.monotonic() - t0
    dialog.append({"role": "assistant", "content": llm_reply})

    latency_tts = 0.0
    if tts is not None and llm_reply:
        t0 = time.monotonic()
        list(tts.synthesize_stream(llm_reply))
        latency_tts = time.monotonic() - t0

    latency_total = time.monotonic() - t_start

    return {
        "question_id": qid,
        "category": row["category"],
        "question_text": row["question"],
        "reference_answer": row["reference_answer"],
        "transcript": transcript,
        "wer": round(wer, 4),
        "llm_reply": llm_reply,
        "auto_correct": _auto_correct(row["category"], row["reference_answer"], row.get("key_phrase", ""), llm_reply),
        "latency_stt_s": round(latency_stt, 3),
        "latency_llm_s": round(latency_llm, 3),
        "latency_tts_s": round(latency_tts, 3),
        "latency_total_s": round(latency_total, 3),
    }


async def main_async(args: argparse.Namespace) -> None:
    with open(QUESTIONS_CSV, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    stt = WhisperClient(config.REACHY_MINI_WHISPER_SERVER_URL)
    tts = None
    if not args.no_tts:
        if not config.REACHY_MINI_PIPER_MODEL_PATH:
            raise SystemExit("REACHY_MINI_PIPER_MODEL_PATH not set (needed unless --no-tts)")
        tts = PiperSynthesizer(config.REACHY_MINI_PIPER_MODEL_PATH, config.REACHY_MINI_PIPER_CONFIG_PATH)

    if not config.REACHY_MINI_LOCAL_BRAIN_BASE_URL:
        raise SystemExit("REACHY_MINI_LOCAL_BRAIN_BASE_URL not set")

    # The first request after a server sits idle is measurably slower (observed: 42.9s vs.
    # 11.9s for a similar-length reply) - almost certainly one-time cache/context setup, not
    # steady-state throughput. Warm both services up before any timed trial so latency numbers
    # reflect the pipeline itself, not a cold-start artifact.
    print("Warming up whisper-server and llama-server...")
    t0 = time.monotonic()
    await stt.transcribe(np.zeros(1600, dtype=np.int16))
    async for _ in stream_chat_completions(
        config.REACHY_MINI_LOCAL_BRAIN_BASE_URL, config.REACHY_MINI_LOCAL_BRAIN_MODEL,
        [{"role": "user", "content": "hi"}],
    ):
        pass
    print(f"Warm-up done in {time.monotonic() - t0:.1f}s\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"run_{args.condition}_{run_id}.csv"

    print(f"Condition: {args.condition!r} | {len(questions)} questions x {args.repeats} repeat(s)")
    print(f"whisper: {config.REACHY_MINI_WHISPER_SERVER_URL}  llm: {config.REACHY_MINI_LOCAL_BRAIN_BASE_URL}")
    print(f"Writing results to {out_path}\n")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()

        for repeat in range(1, args.repeats + 1):
            # Fresh dialog history per repeat, so later repeats aren't biased by earlier answers.
            dialog: list[dict[str, str]] = []
            for row in questions:
                result = await run_one_question(row, stt, tts, dialog)
                result["timestamp"] = datetime.now(timezone.utc).isoformat()
                result["condition"] = args.condition
                result["repeat"] = repeat
                writer.writerow(result)
                f.flush()
                print(
                    f"  [{repeat}/{args.repeats}] {result['question_id']:>4} "
                    f"wer={result['wer']:.2f} correct={result['auto_correct']:<13} "
                    f"stt={result['latency_stt_s']:.2f}s llm={result['latency_llm_s']:.2f}s "
                    f"tts={result['latency_tts_s']:.2f}s total={result['latency_total_s']:.2f}s"
                )

    print(f"\nDone. {len(questions) * args.repeats} trials written to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the thesis evaluation harness against the live STT/LLM services.")
    parser.add_argument("--condition", required=True, help="Label for this run, e.g. cpu_3b, gpu_3b, cpu_1b")
    parser.add_argument("--repeats", type=int, default=5, help="How many times to run the full question set")
    parser.add_argument("--no-tts", action="store_true", help="Skip TTS synthesis timing (faster STT/LLM-only runs)")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
