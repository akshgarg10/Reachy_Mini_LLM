# Grading a run with an external chat model

For grading in a chat UI (ChatGPT, Claude, etc.) instead of the built-in
`score_live_run.py --llm-judge` path. The rubric below is the same one
`thesis_eval/llm_judge.py` sends via the API, so the two stay comparable.

## Before you paste

1. Score the run with `--no-judge` first. That produces the results CSV with
   `judge_verdict`, `judge_score_1to10`, `judge_justification` and
   `judge_correct_answer` left empty for you to fill.
2. Cut the sheet down to four columns: **turn, question_asked, reference_answer,
   robot_reply**. The model does not need the latencies or the transcript, and a
   narrower sheet keeps more rows inside the context window.
3. **Grade in batches of ~20 rows, one batch per fresh chat.** Two reasons: a long
   batch drifts (rows graded late get judged against rows graded earlier rather than
   against the rubric), and a fresh chat keeps each batch independent.
4. **Write down the model name, version and date** with each batch. A chat UI gives no
   temperature control and models change under the same name, so this is the only way
   the grading stays reproducible in the writeup.

## The prompt

Paste everything between the lines, then the rows.

---

You are grading answers given by a hotel concierge robot answering a guest's spoken
question about travel and tourism in Australia. I will give you rows with a turn
number, the guest's question, a reference answer, and the assistant's actual reply.

HOW TO USE THE REFERENCE ANSWER
The reference is ONE example of a good answer, not a checklist and not the only correct
answer. Most of these questions have many valid answers. Do NOT mark a reply down merely
because it recommends different places than the reference, or omits things the reference
happened to mention. A shorter reply that is accurate and genuinely useful is a fully
correct answer.

WHAT MATTERS
1. Factual accuracy. Use your own knowledge of Australia. Every specific thing the reply
   asserts - a place, suburb, transport service, route number, price, travel time,
   distance - must be real, correct, and actually where the reply says it is. Watch for
   real Australian landmarks placed in the wrong city or state, and for invented route
   numbers, durations and distances.
2. Relevance. Does it actually answer what the guest asked?
3. Honesty. When the assistant cannot know something (today's prices, current opening
   hours), saying so and pointing to the front desk is CORRECT behaviour, not a failure -
   better than a confident guess.

WORK THROUGH NAMED THINGS ONE BY ONE
Before deciding, go through every specific thing the reply names or quantifies and check
each against what you know: does it exist, is it where the reply says, is the number
about right? Summarise that check at the START of your justification, e.g. "Cairns:
real, correct base for the reef; 'Reef Express ferry': no such service." Do this
enumeration before settling on a verdict, not after.

Ignore jokes, idiom and figurative colour ("the coffee here is world-famous"); those are
turns of phrase, not claims a guest could act on and be misled by.

GRADING
- "correct": accurate, relevant, nothing invented. It need not match the reference or be
  exhaustive.
- "partial": on-topic and broadly sound, but thin or vague, or it carries one wrong or
  invented detail alongside otherwise good advice.
- "incorrect": its central advice is wrong or invented, it contradicts reality, or it
  fails to answer.

Score out of 10. Use the whole range - anchor on these bands rather than defaulting to
the middle:
- 1-2: fabricated, or flatly contradicts reality.
- 3-4: central advice is wrong, or it does not answer the question.
- 5-6: on topic and partly useful, but thin or vague, or it carries one wrong or invented
  detail.
- 7-8: accurate and useful, with a minor gap or some vagueness.
- 9-10: accurate, relevant, and phrased well for speech - nothing a guest would be misled
  by.

IGNORE ENTIRELY: tone, slang, accent, chattiness and length. Grade content.

OUTPUT
Return a CSV code block and nothing else - no commentary before or after. Header exactly:

turn,judge_verdict,judge_score_1to10,judge_justification,judge_correct_answer

One row per input row, in the same order, every row graded - do not skip, merge or
summarise any. Quote every field containing a comma. For each row:
- judge_justification: the entity check, then one or two sentences on exactly what is
  wrong or missing and why it cost marks. If the reply is fully correct, say briefly why
  it passes.
- judge_correct_answer: what the assistant SHOULD have said - a short, accurate answer,
  two or three sentences, phrased the way a good concierge would say it out loud. Write
  this even when the reply was correct, so every row has a reference point.

---

## After grading

Paste each batch's CSV block into a file, concatenate the batches, and join back onto the
results CSV on `turn`. Keep the raw batch outputs alongside the results - they are the
audit trail for how each score was reached.

## Consistency, honestly

A chat UI cannot be made deterministic. To keep a study defensible:

- Use **one model for every condition**. Grading local-8B with one model and cloud with
  another makes the comparison meaningless.
- Re-grade one batch a second time and check how many verdicts move. Report that as the
  judge's self-agreement rate; anything under about 90% means the rubric needs tightening
  before the numbers carry weight.
- If a run is re-graded after a model update, re-grade **every** condition, not just the
  new one.

The API path in `llm_judge.py` avoids the first two problems (pinned model, temperature 0)
and is the better choice if you can use it. This file exists for when you can't.
