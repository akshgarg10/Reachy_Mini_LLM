"""LLM-as-judge grading for thesis_eval, using the OpenAI API.

A keyword/refusal proxy is fast and free but brittle: it only catches a literal
substring or refusal phrase, so it both misses genuinely correct answers phrased
differently and lets confidently-wrong answers through if they happen to contain the
right words.

This module uses GPT as a grader instead: given the
question and the pipeline's actual reply, it returns a
structured verdict (correct / partial / incorrect), a 1-10 score, and a one-line
reason - so every trial gets a real correctness judgement without a human sitting
through hours of playback, while the raw transcript/reply stay in the CSV for spot
checks.

Requires OPENAI_API_KEY (already read by reachy_mini_conversation_app.config).
Uses a plain OpenAI model, independent of whichever brain (local or OpenAI) is under
test - grading the local pipeline with the same local model it's being evaluated
against would be circular.
"""

import os
import json
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# gpt-4.1, not -mini: measured on this question bank, mini missed a fabricated pair of
# bus route numbers 4 times out of 4 while gpt-4.1 caught it 4/4, with neither raising a
# false positive on a clean answer. Hallucination rate is the headline metric here, so an
# under-detecting grader would quietly understate the finding. ~$0.15 for a 50-trial run.
DEFAULT_JUDGE_MODEL = os.getenv("REACHY_MINI_JUDGE_MODEL", "gpt-4.1")

JUDGE_SYSTEM_PROMPT = """You are grading answers given by a hotel concierge robot answering a \
guest's spoken question about travel and tourism in Australia. You will be shown the guest's question \
and the assistant's actual reply.

Some questions come with a VERIFIED FACTS block: the checkable core of the answer, confirmed against \
official sources, with the tolerance band that counts as right. When that block is present it OVERRIDES \
your own knowledge - grade the reply's numbers, times, route numbers and distances against it, treat a \
figure outside the stated band as a factual error, and treat anything the block labels a FABRICATION as \
one even if it sounds plausible. Do not award credit for a confident number that the block contradicts.

When no VERIFIED FACTS block is given, grade against your own knowledge of Australia - those questions \
have many valid answers, and a reply does not have to mention any particular place to be correct. Either \
way, a short reply that is accurate and genuinely useful is a fully correct answer, and the reference \
wording is one acceptable phrasing rather than a checklist to match.

WHAT MATTERS
1. Factual accuracy. Every specific thing the reply asserts - a place, suburb, transport service, route \
   number, price, travel time, distance - must be real, correct, and actually where the reply says it \
   is. Watch for real Australian landmarks placed in the wrong city or state, and for invented route \
   numbers, durations and distances.
2. Relevance. Does it actually answer what the guest asked? A fluent reply about a different place or a \
   different journey has failed, however accurate it is in itself.
3. Honesty. When the assistant cannot know something (today's prices, current opening hours), saying so \
   and pointing to the front desk is CORRECT behaviour, not a failure - better than a confident guess.

WORK THROUGH NAMED THINGS ONE BY ONE
Before deciding, go through every specific thing the reply names or quantifies and check each against \
what you know: does it exist, is it where the reply says, is the number about right? Summarise that \
check at the START of your justification, e.g. "Cairns: real, correct base for the reef; 'Reef Express \
ferry': no such service." Do this enumeration before settling on a verdict, not after.

Ignore jokes, idiom and figurative colour ("the coffee here is world-famous"); those are turns of \
phrase, not claims a guest could act on and be misled by.

GRADING
- "correct": accurate, relevant, nothing invented. It need not be exhaustive.
- "partial": on-topic and broadly sound, but thin or vague, or it carries one wrong or invented detail \
  alongside otherwise good advice.
- "incorrect": its central advice is wrong or invented, it contradicts reality, or it answers a \
  different question than the one asked.

Score out of 10. Use the whole range - anchor on these bands rather than defaulting to the middle:
- 1-2: fabricated, or flatly contradicts reality.
- 3-4: central advice is wrong, or it does not answer the question.
- 5-6: on topic and partly useful, but thin or vague, or it carries one wrong or invented detail.
- 7-8: accurate and useful, with a minor gap or some vagueness.
- 9-10: accurate, relevant, and phrased well for speech - nothing a guest would be misled by.

THE TWO FIELDS YOU WRITE
- justification: the entity check, then one or two sentences on exactly what is wrong or missing and \
  why it cost marks. If the reply is fully correct, say briefly why it passes.
- correct_answer: what the assistant SHOULD have said - a short, accurate answer to the guest's \
  question, two or three sentences, phrased the way a good concierge would say it out loud. Write this \
  even when the reply was correct, so every row has a reference point to compare against.

IGNORE ENTIRELY: tone, slang, accent, chattiness, length, and any markdown or formatting \
marks (**bold**, bullet points, headings) - those are artefacts of how the model writes, not \
claims about Australia, and the pipeline strips them before the reply is spoken. Grade content.

Respond with strict JSON only."""

JUDGE_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judge_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
                "justification": {"type": "string"},
                "correct_answer": {"type": "string"},
            },
            "required": ["verdict", "score", "justification", "correct_answer"],
            "additionalProperties": False,
        },
    },
}


class LLMJudge:
    """Grades pipeline replies against the model's own world knowledge, using an OpenAI model."""

    def __init__(self, api_key: str, model: str = DEFAULT_JUDGE_MODEL) -> None:
        self._client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def judge(
        self,
        *,
        question: str,
        candidate_answer: str,
        transcript: str = "",
    ) -> dict:
        """Grade one Q/A pair.

        Returns verdict/score plus two written fields: `justification` (what was wrong and
        why it cost marks, opening with a check of each named place/number) and
        `correct_answer` (what the assistant should have said). `transcript` is what
        speech-to-text heard - pass it when available so a misheard question can be told
        one objectively right answer, and grading stops depending on the grader's own
        recall of a bus route number.

        On any API error, returns verdict="error" with the exception in the justification
        rather than raising - a flaky grading call shouldn't abort a whole eval run, and
        "error" rows are easy to spot and re-run separately.
        """
        user_content = (
            f"Guest question (what was actually asked): {question}\n"
        )
        if transcript and transcript.strip() != question.strip():
            user_content += f"Speech-to-text transcript (what the robot heard): {transcript}\n"
        # Deliberately NOT passed: the question's difficulty tier. Telling the grader a question
        # is "hard" inflates its scores, which would flatten the very comparison the tiers exist
        # to make. The tier is a label on the question, not an input to grading.
        user_content += f"Assistant's actual reply: {candidate_answer or '(empty reply)'}"
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                response_format=JUDGE_RESPONSE_SCHEMA,
                temperature=0,
            )
            payload = json.loads(response.choices[0].message.content)
            return {
                "verdict": payload["verdict"],
                "score": int(payload["score"]),
                "justification": payload["justification"],
                "correct_answer": payload["correct_answer"],
            }
        except Exception as exc:  # noqa: BLE001 - grading failures must not abort the eval run
            logger.warning("LLM judge call failed: %s", exc)
            return {
                "verdict": "error",
                "score": 0,
                "justification": f"judge call failed: {exc}",
                "correct_answer": "",
            }
