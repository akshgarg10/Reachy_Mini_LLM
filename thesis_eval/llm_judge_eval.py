"""Text-only LLM-as-judge eval: skips STT/TTS, talks to the brain directly.

score_live_run.py scores a real over-the-air run and needs the robot, both servers and
a live turn log. That's the right tool for measuring the deployed system, but overkill
when the only thing you want to check is "does the brain answer this question well" -
e.g. trying out a new question bank, or comparing prompts quickly.

This script sends each question's text straight to the configured brain (the same
REACHY_MINI_LOCAL_BRAIN_BASE_URL local-brain endpoint, or OpenAI
directly if that's not set but OPENAI_API_KEY is) and grades the reply with
thesis_eval.llm_judge.LLMJudge. Requires OPENAI_API_KEY for grading regardless of
which brain answers the questions.

Usage:
    python thesis_eval/llm_judge_eval.py --condition brisbane_local
    python thesis_eval/llm_judge_eval.py --condition brisbane_gpt4o \
        --questions thesis_eval/questions_brisbane_tourism.csv --repeats 3
"""

import csv
import sys
import time
import asyncio
import argparse
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_instructions
from reachy_mini_conversation_app.local_llm_client import stream_chat_completions

from llm_judge import LLMJudge

THESIS_EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = THESIS_EVAL_DIR / "questions_australia_tourism.csv"
RESULTS_DIR = THESIS_EVAL_DIR / "results"

RESULT_FIELDS = [
    "timestamp",
    "condition",
    "repeat",
    "question_id",
    "category",
    "question_text",
    "reference_answer",
    "llm_reply",
    "judge_verdict",
    "judge_score",
    "judge_justification",
    "judge_correct_answer",
    "latency_llm_s",
]


async def _get_reply(base_url: str, model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    t0 = time.monotonic()
    parts = []
    async for delta in stream_chat_completions(base_url, model, messages):
        parts.append(delta)
    return "".join(parts).strip(), time.monotonic() - t0


async def run_one_question(row: dict, base_url: str, model: str, dialog: list[dict[str, str]], judge: LLMJudge) -> dict:
    dialog.append({"role": "user", "content": row["question"]})
    messages = [{"role": "system", "content": get_session_instructions()}, *dialog[-12:]]

    llm_reply, latency_llm = await _get_reply(base_url, model, messages)
    dialog.append({"role": "assistant", "content": llm_reply})

    verdict = await judge.judge(
        question=row["question"],
        reference_answer=row["reference_answer"],
        candidate_answer=llm_reply,
        category=row["category"],
    )

    return {
        "question_id": row["id"],
        "category": row["category"],
        "question_text": row["question"],
        "reference_answer": row["reference_answer"],
        "llm_reply": llm_reply,
        "judge_verdict": verdict["verdict"],
        "judge_score": verdict["score"],
        "judge_justification": verdict["justification"],
        "judge_correct_answer": verdict["correct_answer"],
        "latency_llm_s": round(latency_llm, 3),
    }


async def main_async(args: argparse.Namespace) -> None:
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY not set (needed for the LLM judge)")

    base_url = args.base_url or config.REACHY_MINI_LOCAL_BRAIN_BASE_URL
    model = args.model or config.REACHY_MINI_LOCAL_BRAIN_MODEL
    if not base_url:
        raise SystemExit(
            "No brain endpoint configured: set REACHY_MINI_LOCAL_BRAIN_BASE_URL or pass --base-url/--model."
        )

    questions_path = Path(args.questions)
    with open(questions_path, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    judge = LLMJudge(api_key=config.OPENAI_API_KEY)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"judge_{args.condition}_{run_id}.csv"

    print(f"Condition: {args.condition!r} | questions: {questions_path.name} | {len(questions)} questions x {args.repeats} repeat(s)")
    print(f"brain: {base_url} ({model})  judge: {judge.model}")
    print(f"Writing results to {out_path}\n")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()

        for repeat in range(1, args.repeats + 1):
            dialog: list[dict[str, str]] = []
            for row in questions:
                result = await run_one_question(row, base_url, model, dialog, judge)
                result["timestamp"] = datetime.now(timezone.utc).isoformat()
                result["condition"] = args.condition
                result["repeat"] = repeat
                writer.writerow(result)
                f.flush()
                print(
                    f"  [{repeat}/{args.repeats}] {result['question_id']:>4} "
                    f"judge={result['judge_verdict']}({result['judge_score']}) "
                    f"llm={result['latency_llm_s']:.2f}s"
                )

    print(f"\nDone. {len(questions) * args.repeats} trials written to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-only LLM-as-judge eval against the configured brain.")
    parser.add_argument("--condition", required=True, help="Label for this run, e.g. brisbane_local, brisbane_gpt4o")
    parser.add_argument("--repeats", type=int, default=1, help="How many times to run the full question set")
    parser.add_argument(
        "--questions", default=str(QUESTIONS_CSV), help="Path to a questions CSV. Defaults to the Brisbane tourism set."
    )
    parser.add_argument("--base-url", default=None, help="Override the brain's OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="Override the brain model name")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
