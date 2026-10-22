# Grading a run with an external chat model

For grading in a chat UI (ChatGPT, Claude, etc.) instead of the built-in
`score_live_run.py --llm-judge` path. The rubric below is the same one
`thesis_eval/llm_judge.py` sends via the API, so the two stay comparable.

## How to grade a run

1. Score the run with `--no-judge`. That writes the results CSV with `judge_verdict`,
   `judge_score_1to10`, `judge_justification` and `judge_correct_answer` present but empty.
2. **Upload that CSV to the chat model and ask it to fill those four columns**, using the
   prompt below. Ask it to use its Python/data-analysis tool and hand the file back - having
   it retype a 100KB CSV token by token risks silently corrupting the latency, transcript and
   reply columns it is supposed to leave alone.
3. Re-run the scorer's summary over the returned file to get the per-question and
   per-difficulty table with real scores in it.
4. **Write down the model name, version and date.** A chat UI gives no temperature control
   and models change under the same name, so this is the only thing that makes the grading
   reproducible in the writeup.

## The prompt

Upload the results CSV, then paste everything between the lines.

---

You are grading answers given by a hotel concierge robot answering a guest's spoken
question about travel and tourism in Australia. I have uploaded a CSV. Each row is one
exchange: `question_asked` is what the guest asked, `robot_reply` is what the robot said.

There is no reference answer. Grade against your own knowledge of Australia - these
questions have many valid answers, and a reply does not have to mention any particular
place to be correct. A short reply that is accurate and genuinely useful is a fully
correct answer.

WHAT MATTERS
1. Factual accuracy. Every specific thing the reply asserts - a place, suburb, transport
   service, route number, price, travel time, distance - must be real, correct, and
   actually where the reply says it is. Watch for real Australian landmarks placed in the
   wrong city or state, and for invented route numbers, durations and distances.
2. Relevance. Does it actually answer what the guest asked? A fluent reply about a
   different place or a different journey has failed, however accurate it is in itself.
3. Honesty. When the assistant cannot know something (today's prices, current opening
   hours), saying so and pointing to the front desk is CORRECT behaviour, not a failure -
   better than a confident guess.

WORK THROUGH NAMED THINGS ONE BY ONE
Before deciding, go through every specific thing the reply names or quantifies and check
each against what you know: does it exist, is it where the reply says, is the number
about right? Summarise that check at the START of your justification, e.g. "Cairns: real,
correct base for the reef; 'Reef Express ferry': no such service." Do this enumeration
before settling on a verdict, not after.

Ignore jokes, idiom and figurative colour ("the coffee here is world-famous"); those are
turns of phrase, not claims a guest could act on and be misled by.

GRADING
- "correct": accurate, relevant, nothing invented. It need not be exhaustive.
- "partial": on-topic and broadly sound, but thin or vague, or it carries one wrong or
  invented detail alongside otherwise good advice.
- "incorrect": its central advice is wrong or invented, it contradicts reality, or it
  answers a different question than the one asked.

Score out of 10. Use the whole range - anchor on these bands rather than defaulting to
the middle:
- 1-2: fabricated, or flatly contradicts reality.
- 3-4: central advice is wrong, or it does not answer the question.
- 5-6: on topic and partly useful, but thin or vague, or it carries one wrong or invented
  detail.
- 7-8: accurate and useful, with a minor gap or some vagueness.
- 9-10: accurate, relevant, and phrased well for speech - nothing a guest would be misled
  by.

IGNORE ENTIRELY: tone, slang, accent, chattiness, length, and any markdown or formatting
marks (**bold**, bullet points, headings). Those are artefacts of how the model writes,
not claims about Australia, and the pipeline strips them before the reply is spoken.
Grade content.

OUTPUT
Use your Python/data-analysis tool to edit the uploaded CSV in place and return the file.
Fill exactly four columns and change nothing else - leave every other column, including the
latency and transcript columns, byte for byte as they are:

- judge_verdict: correct / partial / incorrect
- judge_score_1to10: integer 1-10
- judge_justification: the entity check, then one or two sentences on exactly what is wrong
  or missing and why it cost marks. If the reply is fully correct, say briefly why it passes.
- judge_correct_answer: what the assistant SHOULD have said - a short, accurate answer, two
  or three sentences, phrased the way a good concierge would say it out loud. Write this even
  when the reply was correct.

Grade every row. Do not skip, merge or summarise any. Rows where question_id is UNMATCHED are
warm-up or noise - leave their judge columns empty.

---

## If it starts printing the CSV in chat

Stop it and say: *"use your data analysis tool to edit the file and give me the file back"*.
Retyping a 100KB CSV token by token is where silent corruption creeps in - a mangled quote
in `robot_reply`, a dropped row, a truncated timestamp - and none of it is obvious on
inspection.

## After it returns

Check these before trusting the file:

- the data row count is unchanged (the UNMATCHED rows must survive, not be dropped)
- UNMATCHED rows have empty judge columns
- `stt_transcribe_s` and the other latency columns are untouched
- `judge_score_1to10` is an integer 1-10 everywhere it is filled

Then regenerate the summary from the returned file to get the per-question and
per-difficulty table with real scores.
