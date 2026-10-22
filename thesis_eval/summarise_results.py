"""Rebuild the summary table from a results CSV that has already been graded.

Grading happens outside this repo: the results CSV is uploaded to a chat model, which
fills judge_verdict / judge_score_1to10 / judge_justification / judge_correct_answer and
hands the file back. score_live_run.py builds its summary straight from a turn log and so
cannot see those scores, which is what this covers.

It also reports a normalised word error rate alongside the raw one. The raw figure counts
"eleven" -> "11" and ". Which" -> ", which" as errors, which overstates it by around 40% -
those are formatting differences, not misrecognitions.

Usage:
    python thesis_eval/summarise_results.py --results thesis_eval/results/graded.csv
"""

import re
import csv
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jiwer

from score_live_run import SUMMARY_FIELDS, _agg

QUESTIONS_CSV = Path(__file__).resolve().parent / "questions_brisbane_verifiable.csv"

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirty": "30",
}


def _normalise(text: str) -> str:
    """Lowercase, drop punctuation, and spell numbers as digits.

    Whisper writes "11" where the question said "eleven", and a comma where the question
    had a full stop. Both count as substitutions against the reference even though the
    words heard were right, so the raw WER is not a clean measure of misrecognition.
    """
    text = text.lower().replace("\n", " ")
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(_NUMBER_WORDS.get(word, word) for word in text.split())


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild the summary from a graded results CSV.")
    ap.add_argument("--results", required=True, help="results CSV with the judge columns filled in")
    ap.add_argument("--questions", default=str(QUESTIONS_CSV))
    args = ap.parse_args()

    results_path = Path(args.results)
    with open(results_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(args.questions, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    scored = [r for r in rows if r.get("question_id") not in ("UNMATCHED", "", None)]
    graded = [r for r in scored if r.get("judge_verdict")]
    print(f"  {len(rows)} rows | {len(scored)} scored | {len(graded)} graded")
    if not graded:
        raise SystemExit("  no judge verdicts found - has the graded file been uploaded?")
    if len(graded) < len(scored):
        missing = [r["turn"] for r in scored if not r.get("judge_verdict")]
        print(f"  warning: {len(missing)} scored rows ungraded (turns {', '.join(missing[:12])})")

    out = []
    for q in questions:
        qr = [r for r in graded if r["question_id"] == q["id"]]
        if qr:
            out.append(_agg(qr, q["id"], difficulty=q.get("difficulty", "")))
    for diff in dict.fromkeys(q.get("difficulty", "") for q in questions):
        dr = [r for r in graded if r.get("difficulty") == diff]
        if diff and dr:
            out.append(_agg(dr, f"[{diff}]", group="difficulty", difficulty=diff))
    out.append(_agg(graded, "ALL", group="all"))

    summary_path = results_path.with_name(results_path.stem + "_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(out)

    print(f"\n{'qid':<14}{'n':>3} {'score':>6} {'sd':>5} {'%corr':>6} {'%part':>6} {'%inc':>5} {'wer':>6} {'1audio':>7}")
    print("-" * 62)
    for r in out:
        if r["group"] != "question":
            print("-" * 62) if r is out[len(questions)] or r["question_id"] == "ALL" else None
        print(f"{r['question_id']:<14}{r['n_repeats']:>3} {r['mean_judge_score_1to10']:>6} "
              f"{r['sd_judge_score']:>5} {r['pct_verdict_correct']:>6} {r['pct_verdict_partial']:>6} "
              f"{r['pct_verdict_incorrect']:>5} {r['mean_word_error_rate']:>6} "
              f"{r['mean_time_to_first_audio_s']:>7}")

    raw = [float(r["transcript_word_error_rate"]) for r in scored if r.get("transcript_word_error_rate")]
    norm = [jiwer.wer(_normalise(r["question_asked"]), _normalise(r["stt_transcript"]))
            for r in scored if r.get("question_asked") and r.get("stt_transcript")]
    if raw and norm:
        print(f"\n  word error rate: {sum(raw)/len(raw):.3f} raw, "
              f"{sum(norm)/len(norm):.3f} normalised (digits/punctuation ignored)")
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
