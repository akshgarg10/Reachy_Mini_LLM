"""Score a live over-the-air run: join the robot's turn log to the question bank and grade it.

Feeding question WAVs straight into whisper-server over HTTP is perfectly reproducible
but skips the two things a live run is for: real acoustic capture through the robot's
own mic, and VAD turn-segmentation. This script covers that case - you play the questions aloud near the robot (see
play_questions_timed.ps1), the running app appends every completed turn to
REACHY_MINI_TURN_LOG, and this turns that log into a scored results CSV.

Turns are matched to questions by transcript similarity, NOT by clock time. That
matters for two reasons: the laptop playing the questions and the Jetson running the
robot have no shared clock, and a live run picks up extra turns the playback schedule
knows nothing about - room noise, or the robot's own reply looping back into its mic.
Those land as "unmatched" rows rather than silently shifting every later question by
one.

Usage:
    python thesis_eval/score_live_run.py --turn-log ~/turnlogs/live1.jsonl \\
        --condition live_local_3b
    python thesis_eval/score_live_run.py --turn-log ~/turnlogs/live1.jsonl \\
        --condition live_local_3b --no-judge
"""

import csv
import sys
import json
import statistics
import asyncio
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jiwer

from reachy_mini_conversation_app.config import config

from llm_judge import DEFAULT_JUDGE_MODEL, LLMJudge

THESIS_EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = THESIS_EVAL_DIR / "questions_brisbane_verifiable.csv"
RESULTS_DIR = THESIS_EVAL_DIR / "results"

# A transcript further than this from every question is almost certainly not one of
# them - the robot hearing itself, or a cough. Whisper on a clean 16kHz TTS voice
# played over a speaker typically lands well under 0.3 against the right question,
# and well over 1.0 against the wrong one, so the threshold is not delicate.
MATCH_WER_THRESHOLD = 0.6

RESULT_FIELDS = [
    # One-line digest of the fields you actually scan when reading a run, so the CSV is
    # readable without scrolling sideways. Every part of it is also its own column.
    "summary",
    "timestamp",
    "condition",
    "repeat",
    "turn",
    "question_id",
    "difficulty",
    "question_asked",
    "stt_transcript",
    "transcript_word_error_rate",
    "robot_reply",
    "search",
    "judge_verdict",
    "judge_score_1to10",
    "judge_justification",
    "judge_correct_answer",
    # Four points in one turn, all measured from the moment the guest stopped speaking:
    #   stt_transcribe_s        - whisper.cpp returns the transcript
    #   time_to_first_token_s   - the LLM emits its first token (prompt processing done)
    #   time_to_first_sentence_s- the LLM has written a full sentence (nothing audible yet)
    #   time_to_first_audio_s   - Piper's first chunk is queued: what the guest perceives
    "stt_transcribe_s",
    "time_to_first_token_s",
    "time_to_first_sentence_s",
    "time_to_first_audio_s",
]

# Turn logs written before these keys were renamed still need to score. Maps each current
# field to the older key it may appear under.
_LEGACY_TURN_KEYS = {
    "stt_transcribe_s": "latency_stt_s",
    "time_to_first_sentence_s": "latency_first_audio_s",
}


def _timing(turn: dict, field: str) -> object:
    """Read a timing field, falling back to its pre-rename key."""
    if field in turn and turn[field] is not None:
        return turn[field]
    legacy = _LEGACY_TURN_KEYS.get(field)
    if legacy and turn.get(legacy) is not None:
        return turn[legacy]
    return ""


SUMMARY_FIELDS = [
    "group",
    "question_id",
    "difficulty",
    "n_repeats",
    "mean_judge_score_1to10",
    "sd_judge_score",
    "pct_verdict_correct",
    "pct_verdict_partial",
    "pct_verdict_incorrect",
    "mean_word_error_rate",
    "mean_stt_transcribe_s",
    "mean_time_to_first_token_s",
    "mean_time_to_first_sentence_s",
    "mean_time_to_first_audio_s",
    "p95_time_to_first_sentence_s",
]


def _agg(rows: list[dict], question_id: str, group: str = "question",
         difficulty: str = "") -> dict:
    """Aggregate one question's repeats (or the whole run) into a single row.

    sd_score is the point of running repeats at all: a question that scores 5,5,5,5,5 and
    one that scores 2,5,3,5,2 have the same mean and mean very different things about
    whether the robot can be relied on.
    """

    def nums(field: str) -> list[float]:
        out = []
        for r in rows:
            v = r.get(field)
            if v not in ("", None):
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    pass
        return out

    def mean(field: str) -> str:
        vals = nums(field)
        return f"{statistics.fmean(vals):.2f}" if vals else ""

    def pct(pred) -> str:
        return f"{100 * sum(1 for r in rows if pred(r)) / len(rows):.0f}" if rows else ""

    scores = nums("judge_score_1to10")
    firsts = sorted(nums("time_to_first_sentence_s"))
    return {
        "group": group,
        "question_id": question_id,
        "difficulty": difficulty,
        "n_repeats": len(rows),
        "mean_judge_score_1to10": f"{statistics.fmean(scores):.2f}" if scores else "",
        "sd_judge_score": f"{statistics.stdev(scores):.2f}" if len(scores) > 1 else "",
        "pct_verdict_correct": pct(lambda r: r["judge_verdict"] == "correct"),
        "pct_verdict_partial": pct(lambda r: r["judge_verdict"] == "partial"),
        "pct_verdict_incorrect": pct(lambda r: r["judge_verdict"] == "incorrect"),
        "mean_word_error_rate": mean("transcript_word_error_rate"),
        "mean_stt_transcribe_s": mean("stt_transcribe_s"),
        "mean_time_to_first_token_s": mean("time_to_first_token_s"),
        "mean_time_to_first_sentence_s": mean("time_to_first_sentence_s"),
        "mean_time_to_first_audio_s": mean("time_to_first_audio_s"),
        # p95 over a handful of repeats is really "the worst one", and the worst case that
        # matters is how long the guest waited before hearing anything - not how long the
        # text took to finish, which plays out while the robot is already speaking.
        "p95_time_to_first_sentence_s": (
            f"{firsts[min(len(firsts) - 1, int(0.95 * len(firsts)))]:.2f}" if firsts else ""
        ),
    }


def rollup_rows(graded: list[dict], questions: list[dict]) -> list[dict]:
    """Build the summary table: a row per question, then per difficulty, and ALL.

    Grading happens externally (the results CSV is uploaded to a chat model, which fills the
    four judge columns and hands the file back), so this table is regenerated by re-running
    the scorer against the returned file.
    """
    rows = []
    for q in questions:
        qr = [r for r in graded if r["question_id"] == q["id"]]
        if qr:
            rows.append(_agg(qr, q["id"], difficulty=q.get("difficulty", "")))
    # Per-difficulty rollup. The headline question for a small local model is where it stops
    # coping, and the tiers are cut so that easy = one looked-up fact, medium = a route plus a
    # duration, hard = two facts combined or a policy that recently changed. A model that scores
    # 8 on easy and 3 on hard is a different finding from one that scores 5 flat, and neither the
    # per-question rows nor the ALL row separates them.
    for diff in dict.fromkeys(q.get("difficulty", "") for q in questions):
        if not diff:
            continue
        dr = [r for r in graded if r.get("difficulty") == diff]
        if dr:
            rows.append(_agg(dr, f"[{diff}]", group="difficulty", difficulty=diff))
    if graded:
        rows.append(_agg(graded, "ALL", group="all"))
    return rows


def _write_summary(out_path: Path, scored: list[dict], questions: list[dict]) -> Path:
    """Write per-question aggregates plus the rollups, and print the table."""
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    graded = [r for r in scored if r["question_id"] != "UNMATCHED"]
    rows = rollup_rows(graded, questions)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'qid':<20} {'n':>2} {'score':>6} {'sd':>5} {'%corr':>6} "
          f"{'wer':>5} {'stt':>6} {'1tok':>6} {'1sent':>6} {'1audio':>7} {'p95':>6}")
    print("-" * 86)
    prev_group = "question"
    for r in rows:
        if r["group"] != "question" and prev_group == "question":
            print("-" * 86)
        prev_group = r["group"]
        print(f"{r['question_id']:<20} {r['n_repeats']:>2} {r['mean_judge_score_1to10']:>6} "
              f"{r['sd_judge_score']:>5} {r['pct_verdict_correct']:>6} "
              f"{r['mean_word_error_rate']:>5} {r['mean_stt_transcribe_s']:>6} "
              f"{r['mean_time_to_first_token_s']:>6} {r['mean_time_to_first_sentence_s']:>6} "
              f"{r['mean_time_to_first_audio_s']:>7} {r['p95_time_to_first_sentence_s']:>6}")
    return summary_path


def _summarize(row: dict) -> str:
    """Compact digest of one row: who/what/how well/how fast, plus any red flags."""
    qid = row.get("question_id") or "?"
    rep = f"r{row['repeat']}" if row.get("repeat") else "-"
    w = row.get("transcript_word_error_rate")
    wer = f"wer {w:.2f}" if isinstance(w, float) else "wer -"
    verdict = row.get("judge_verdict") or "ungraded"
    score = row.get("judge_score_1to10")
    grade = f"{verdict}({score})" if score not in ("", None) else verdict
    first = row.get("time_to_first_sentence_s")
    speed = f"{first}s to speech" if first not in ("", None) else "no timing"
    return f"{qid} {rep} | {wer} | {grade} | {speed}"


def _capture_setup(args: argparse.Namespace, questions_path: Path, n_questions: int) -> dict:
    """Snapshot what actually produced this run, so a results CSV is interpretable later.

    Latency numbers are meaningless without the model, quantization, and VAD settings
    that produced them, and those live in .env rather than in the CSV.
    """

    def _cmd(*argv: str) -> str:
        try:
            return subprocess.run(argv, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    return {
        "condition": args.condition,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "turn_log": str(Path(args.turn_log).resolve()),
        "questions_csv": questions_path.name,
        "n_questions": n_questions,
        "capture": "live over-the-air (laptop speaker -> robot mic -> robot speaker)",
        "git_commit": _cmd("git", "-C", str(THESIS_EVAL_DIR.parent), "rev-parse", "HEAD"),
        "git_branch": _cmd("git", "-C", str(THESIS_EVAL_DIR.parent), "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_cmd("git", "-C", str(THESIS_EVAL_DIR.parent), "status", "--porcelain")),
        "llm_base_url": config.REACHY_MINI_LOCAL_BRAIN_BASE_URL,
        "llm_model": config.REACHY_MINI_LOCAL_BRAIN_MODEL,
        "whisper_server_url": config.REACHY_MINI_WHISPER_SERVER_URL,
        "piper_model_path": config.REACHY_MINI_PIPER_MODEL_PATH,
        "vad_threshold": config.REACHY_MINI_VAD_THRESHOLD,
        "vad_silence_ms": config.REACHY_MINI_VAD_SILENCE_MS,
        "vad_min_speech_ms": config.REACHY_MINI_VAD_MIN_SPEECH_MS,
        "judge_model": None if args.no_judge else DEFAULT_JUDGE_MODEL,
        "uname": _cmd("uname", "-a"),
        "jetpack_l4t": _cmd("cat", "/etc/nv_tegra_release"),
    }


def _match_turns(turns: list[dict], questions: list[dict]) -> list[tuple[dict, dict | None, float]]:
    """Pair each logged turn with its closest question by transcript WER.

    Returns (turn, question_or_None, wer). Repeat numbers are assigned by how many
    times a question has already been matched, so a dropped or duplicated turn shifts
    only itself rather than renumbering everything after it.
    """
    matched = []
    for turn in turns:
        transcript = (turn.get("transcript") or "").strip()
        best_q, best_wer = None, float("inf")
        for q in questions:
            try:
                wer = jiwer.wer(q["question"], transcript) if transcript else 1.0
            except Exception:
                wer = 1.0
            if wer < best_wer:
                best_q, best_wer = q, wer
        if best_wer > MATCH_WER_THRESHOLD:
            matched.append((turn, None, best_wer))
        else:
            matched.append((turn, best_q, best_wer))
    return matched


async def main_async(args: argparse.Namespace) -> None:
    turn_log_path = Path(args.turn_log).expanduser()
    if not turn_log_path.exists():
        raise SystemExit(f"Turn log not found: {turn_log_path}")

    turns = []
    for line_no, line in enumerate(turn_log_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            turns.append(json.loads(line))
        except json.JSONDecodeError:
            # A run killed mid-write can leave one truncated final line; everything
            # before it is still good data.
            print(f"  warning: skipping unparseable line {line_no} of the turn log")

    questions_path = Path(args.questions)
    with open(questions_path, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    judge = None
    if not args.no_judge:
        if not config.OPENAI_API_KEY:
            raise SystemExit("OPENAI_API_KEY not set (needed for the LLM judge; or pass --no-judge)")
        judge = LLMJudge(api_key=config.OPENAI_API_KEY)

    pairs = _match_turns(turns, questions)
    n_matched = sum(1 for _, q, _ in pairs if q is not None)

    print(f"Turn log      : {turn_log_path}  ({len(turns)} turns)")
    print(f"Question bank : {questions_path.name}  ({len(questions)} questions)")
    print(f"Matched       : {n_matched} turns; {len(turns) - n_matched} unmatched (noise / self-triggered)")
    print(f"Judge         : {judge.model if judge else 'disabled'}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"live_{args.condition}_{run_id}.csv"
    setup_path = RESULTS_DIR / f"live_{args.condition}_{run_id}_setup.json"

    setup = _capture_setup(args, questions_path, len(questions))
    setup_path.write_text(json.dumps(setup, indent=2), encoding="utf-8")

    seen: dict[str, int] = {}
    scored: list[dict] = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()

        for turn, question, wer in pairs:
            reply = turn.get("reply") or ""
            row = {
                "timestamp": turn.get("started_at", ""),
                "condition": args.condition,
                "turn": turn.get("turn", ""),
                "stt_transcript": turn.get("transcript", ""),
                "transcript_word_error_rate": round(wer, 4) if question is not None else "",
                "robot_reply": reply,
                "search": turn.get("search", ""),
                "stt_transcribe_s": _timing(turn, "stt_transcribe_s"),
                "time_to_first_token_s": _timing(turn, "time_to_first_token_s"),
                "time_to_first_sentence_s": _timing(turn, "time_to_first_sentence_s"),
                "time_to_first_audio_s": _timing(turn, "time_to_first_audio_s"),
            }

            if question is None:
                row.update(
                    question_id="UNMATCHED", difficulty="", repeat="",
                    question_asked="",
                    judge_verdict="", judge_score_1to10="",
                    judge_justification="", judge_correct_answer="",
                )
                row["summary"] = _summarize(row)
                scored.append(row)
                writer.writerow(row)
                f.flush()
                print(f"  turn {row['turn']:>3}  UNMATCHED  transcript={turn.get('transcript','')!r:.70}")
                continue

            qid = question["id"]
            seen[qid] = seen.get(qid, 0) + 1
            row.update(
                question_id=qid,
                difficulty=question.get("difficulty", ""),
                repeat=seen[qid],
                question_asked=question["question"],
            )

            if judge is not None:
                verdict = await judge.judge(
                    question=question["question"],
                    candidate_answer=reply,
                    difficulty=question.get("difficulty", ""),
                    transcript=turn.get("transcript", ""),
                    )
                row.update(
                    judge_verdict=verdict["verdict"],
                    judge_score_1to10=verdict["score"],
                    judge_justification=verdict["justification"],
                    judge_correct_answer=verdict["correct_answer"],
                )
            else:
                row.update(
                    judge_verdict="", judge_score_1to10="",
                    judge_justification="", judge_correct_answer="",
                )

            row["summary"] = _summarize(row)
            scored.append(row)
            writer.writerow(row)
            f.flush()
            print(f"  turn {row['turn']:>3}  {row['summary']}")

    # Coverage: which questions got fewer trials than expected, so a short run is
    # visible in the output rather than only in a row count.
    summary_path = _write_summary(out_path, scored, questions)

    expected = args.repeats
    short = {q["id"]: seen.get(q["id"], 0) for q in questions if seen.get(q["id"], 0) != expected}
    print(f"\nResults: {out_path}")
    print(f"Summary: {summary_path}")
    print(f"Setup   : {setup_path}")
    if short:
        print(f"Coverage: expected {expected} repeat(s) each; off-target -> {short}")
    else:
        print(f"Coverage: all {len(questions)} questions x {expected} repeat(s) present")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a live over-the-air robot run from its turn log.")
    parser.add_argument("--turn-log", required=True, help="Path to the JSONL written via REACHY_MINI_TURN_LOG")
    parser.add_argument("--condition", required=True, help="Label for this run, e.g. live_local_3b")
    parser.add_argument("--questions", default=str(QUESTIONS_CSV), help="Questions CSV the run played")
    parser.add_argument("--repeats", type=int, default=5, help="Expected repeats, for the coverage check")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM grading (no OPENAI_API_KEY needed)")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
