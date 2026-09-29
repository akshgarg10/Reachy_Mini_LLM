# Live over-the-air evaluation run

Two harnesses exist, and they measure different things:

| Harness | Path exercised | Use it for |
|---|---|---|
| `llm_judge_eval.py` | question text → LLM | answer quality only, no speech at all |
| **`score_live_run.py`** | **laptop speaker → robot mic → VAD → STT → LLM → TTS → robot speaker** | **the real deployed system** |

This file covers the second: a genuinely acoustic run, which is the only one that
validates microphone capture and turn-segmentation.

## Question bank

`questions_australia_tourism.csv` — 10 questions (`a01`–`a10`) on Australian tourism
knowledge, each with a reference answer for the judge, in three categories:

| category | n | what it tests |
|---|---|---|
| `tourism_local` | 4 | Brisbane and Queensland specifics |
| `tourism_national` | 4 | Sydney, Melbourne, Uluru, the Great Barrier Reef |
| `tourism_transport` | 2 | durations and distances — where fabrication shows up most |

Audio in `audio/a01.wav`…`a10.wav`, 2.9–5.2s each, synthesized with `en_US-amy-medium`
so the asker's voice differs from Reachy's own (`en_US-lessac-medium`) and TTS artifacts
aren't mistaken for accuracy effects.

`questions_brisbane_tourism.csv` is kept only as the record of what produced the earlier
8B result set — it has no audio and should not be used for new runs.

Regenerate after editing the CSV:

```bash
python thesis_eval/generate_question_audio.py --questions thesis_eval/questions_australia_tourism.csv
```

## Running it

**On the Jetson** — the usual three terminals from `SETUP_GUIDE.md`, except terminal 3
sets a turn log first. Without it the run exists only as terminal scrollback:

```bash
export REACHY_MINI_TURN_LOG=~/turnlogs/live_$(date +%Y%m%dT%H%M%S).jsonl
reachy-mini-conversation-app --local-speech --debug --robot-host <robot-ip>
```

**On the laptop** — copy `audio/`, `questions_brisbane_tourism.csv`, and
`play_questions_timed.ps1` into one folder, put the speaker near the robot at normal
talking volume, then:

```powershell
powershell -ExecutionPolicy Bypass -File play_questions_timed.ps1
```

Defaults: 10 questions × 10 repeats, 90s apart — about 2h 30m.

**Scoring, back on the Jetson**, once playback finishes:

```bash
python thesis_eval/score_live_run.py --turn-log ~/turnlogs/live_<stamp>.jsonl \
    --condition local_8b --repeats 10
```

Writes `results/live_<condition>_<stamp>.csv` plus a `_setup.json` snapshot of the
models, VAD settings, git commit, and L4T version that produced it.

The CSV leads with a `summary` column - a one-line digest (`b02 r1 | wer 0.18 |
partial(2) | 13.4s total  [HALLUCINATED]`) so a run is readable without scrolling
twenty columns sideways. Every part of it is also its own column for analysis:
question/transcript/WER, reply, judge verdict/score/reasoning, `judge_hallucinated`
(+ `_detail` and `_entities_checked`), `judge_answered_different_question`, and the
four stage latencies.

It also writes `..._summary.csv`: one row per question plus an `ALL` row, with
`mean_score`, `sd_score`, `pct_correct/partial/incorrect`, `pct_hallucinated`,
`mean_wer`, and mean/p95 latency for each stage. The same table prints to the console
when scoring finishes.

`sd_score` is the reason to run repeats at all - 5,5,5,5,5 and 2,5,3,5,2 can share a
mean while saying completely different things about whether the robot can be relied on.
`p95_total_s` over five repeats is effectively "the worst turn", which is the number
that matters for a conversation: one 40-second reply ruins the exchange regardless of
the average.

### Notes on the judge

Grading uses `gpt-4.1` (override with `REACHY_MINI_JUDGE_MODEL`). Three things it does
deliberately:

- **The reference answer is one acceptable answer, not a checklist.** An earlier rubric
  marked replies down for omitting things the reference happened to list, which put 9 of
  10 trials on "partial" and left the metric with no discriminating power.
- **Hallucination is measured separately from quality.** A reply that invents a bus route
  and one that is merely thin used to score the same. `judge_hallucinated` is its own
  metric now; a flagged reply can still be "partial" if the fabrication is incidental,
  but never "correct".
- **It enumerates named entities before grading** (`judge_entities_checked`), which is
  what makes detection reliable - without that step it caught a Gold Coast landmark
  misplaced into Brisbane only 1 time in 4.

## How turns are matched to questions

By transcript similarity (lowest WER against each question), not by clock time. The
laptop and the Jetson share no clock, and a live run picks up turns the playback
schedule knows nothing about — room noise, or Reachy's own reply looping back through
its mic. Those become `UNMATCHED` rows instead of silently shifting every later
question by one. Repeat numbers count per-question, so one dropped turn costs one
trial rather than renumbering the rest.

## Two confounds worth knowing about

- **Self-triggering.** If Reachy's mic picks up its own speaker, the reply becomes a new
  user turn — visible as `UNMATCHED` rows, and it also pollutes the dialog history the
  next question sees. Check the turn log after the first repeat before committing to all five.
- **Rolling dialog history.** The handler keeps one conversation for the whole session
  (`_dialog[-12:]`), so repeat 2's first question still sees the tail of repeat 1. For
  strict independence, restart the app between repeats and score the turn logs separately.
