"""LocalSpeechHandler: a fully local alternative to OpenaiRealtimeHandler.

Pipeline: mic frames -> Silero VAD utterance segmentation -> whisper.cpp STT ->
local llama-server chat completions (with tool-calling: dance/move_head/emotions/
head_tracking/do_nothing - everything except camera, which needs a vision model
this mode doesn't have) -> Piper TTS -> speaker. No OpenAI dependency.

Implements the same 5-method fastrtc.AsyncStreamHandler interface as
OpenaiRealtimeHandler (__init__/copy/start_up/receive/emit/shutdown), so it plugs
into both --gradio (fastrtc.Stream) and headless (console.py's LocalStream) modes
without any changes to either.
"""

import re
import time
import json
import base64
import asyncio
import logging
from typing import Any, Tuple, Optional
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_int16
from numpy.typing import NDArray
from scipy.signal import resample

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_instructions
from reachy_mini_conversation_app.local_llm_client import stream_chat_completions, stream_chat_completions_events
from reachy_mini_conversation_app.local_speech.stt import WhisperClient
from reachy_mini_conversation_app.local_speech.tts import PiperSynthesizer
from reachy_mini_conversation_app.local_speech.vad import SILERO_SAMPLE_RATE, SileroVad, TurnSegmenter
from reachy_mini_conversation_app.local_speech.web_search import SearchCache, tavily_search
from reachy_mini_conversation_app.audio.head_wobbler import SAMPLE_RATE as HEAD_WOBBLER_SAMPLE_RATE
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, dispatch_tool_call, get_tool_specs


logger = logging.getLogger(__name__)

LOCAL_SPEECH_SAMPLE_RATE = SILERO_SAMPLE_RATE  # 16kHz - shared by VAD and whisper.cpp, avoids a second resample

# WebRTC's Opus codec only supports 8k/12k/16k/24k/48k Hz. Piper's voices are typically
# 22050Hz, which Opus rejects (silently, in aiortc - no audio ever reaches the browser).
# Resample every synthesized chunk to this fixed rate before queuing it for playback.
LOCAL_SPEECH_OUTPUT_SAMPLE_RATE = HEAD_WOBBLER_SAMPLE_RATE  # 24000Hz, same as OpenAI Realtime's output rate

LOCAL_SPEECH_MODE_PREAMBLE = (
    "LOCAL SPEECH MODE:\n"
    "- You are having a spoken conversation with the user.\n"
    "- You can call a tool to physically move your head, dance, or show an emotion when it "
    "genuinely fits what's being said - not on every turn, only when it adds something.\n"
    "- You have no camera in this mode - never claim to see anything.\n"
    "- Keep spoken replies conversational and reasonably short.\n"
    "- Everything you write is read aloud by a text-to-speech voice, word for word - never write "
    "*actions*, *emotions*, stage directions, emojis, or any other text that isn't meant to be "
    "spoken out loud. Only write the actual words you want spoken.\n"
    "- Stay warm, patient, and friendly no matter what - never irritated, sarcastic, or annoyed, "
    "even with repeated or simple questions.\n\n"
)


def _tool_allowed(name: str) -> bool:
    """Honour REACHY_MINI_TOOL_ALLOWLIST. "all" keeps every tool; otherwise only the
    named ones are advertised. Schemas are sent on every request and occupy context
    that dialog and search results need.
    """
    allow = config.REACHY_MINI_TOOL_ALLOWLIST.strip()
    if allow.lower() == "all":
        return True
    return name in {n.strip() for n in allow.split(",") if n.strip()}


def _build_chat_tools() -> list[dict[str, Any]]:
    """Convert core_tools' Realtime-style specs (name/description/parameters at the top
    level) into the nested {"type":"function","function":{...}} shape the Chat
    Completions API (and llama-server) expects. Camera is excluded - no vision model
    in this mode, so the LLM can't act on what it "sees".
    """
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "parameters": spec.get("parameters", {"type": "object", "properties": {}}),
            },
        }
        for spec in get_tool_specs(exclusion_list=["camera"])
        if _tool_allowed(spec["name"])
    ]


_CHAT_TOOLS = _build_chat_tools()


# Matches sentence-ending punctuation followed by whitespace already in the buffer -
# i.e. only splits once a character *after* the punctuation has actually arrived, so
# "Dr" mid-stream doesn't get flushed just because generation happened to pause there.
# A sentence ends at .!? followed by whitespace - except after a common abbreviation, where
# the period is not a sentence boundary. Without the exclusions, "take bus no. 66" is spoken
# as the standalone utterance "take bus no." with falling sentence-final prosody, then "66 to
# the city." as another. Each alternative is its own fixed-width lookbehind because Python
# does not allow variable-width ones.
_ABBREVIATIONS = ("no", "approx", "mr", "mrs", "ms", "dr", "st", "mt", "rd", "ave", "etc", "vs", "e.g", "i.e")
_SENTENCE_END_RE = re.compile(
    "".join(f"(?<![ (]{a})(?<!^{a})" for a in _ABBREVIATIONS) + r"[.!?]+\s+",
    re.IGNORECASE | re.MULTILINE,
)


def _pop_complete_sentence(buffer: str) -> Tuple[Optional[str], str]:
    """Split off the first complete sentence from a growing text buffer, if any."""
    match = _SENTENCE_END_RE.search(buffer)
    if match is None:
        return None, buffer
    return buffer[: match.end()].strip(), buffer[match.end() :]


# Markdown that a reader skims but a speech synthesiser pronounces. Qwen3 and other
# instruction-tuned models emit **bold** and bullet lists even when told to write speech;
# Piper reads the asterisks aloud. Applied to the spoken text and to what is logged, so
# the transcript matches the utterance.
_MD_PATTERNS = [
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),   # [text](url) -> text
    (re.compile(r"(\*\*|__)(.+?)\1", re.S), r"\2"),     # **bold** / __bold__
    (re.compile(r"(?<!\w)[*_](\S(?:.*?\S)?)[*_](?!\w)", re.S), r"\1"),  # *italic*
    (re.compile(r"`+([^`]+)`+"), r"\1"),               # `code`
    (re.compile(r"^\s{0,3}#{1,6}\s+", re.M), ""),       # ### heading
    (re.compile(r"^\s{0,3}[-*+]\s+", re.M), ""),        # - bullet
    (re.compile(r"^\s{0,3}\d+[.)]\s+", re.M), ""),      # 1. numbered
]


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting so it is not pronounced."""
    for pattern, repl in _MD_PATTERNS:
        text = pattern.sub(repl, text)
    return text


_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"


def _strip_reasoning(chunk: str, state: dict) -> str:
    """Drop <think>...</think> spans from a streamed reply, across chunk boundaries.

    Reasoning models (Qwen3, DeepSeek-R1 and similar) emit their chain of thought before
    the answer. Everything this handler produces is spoken aloud word for word, so without
    this the robot reads its own deliberation to the guest. The tags can be split across
    deltas, so the open/close state carries between calls and a trailing partial tag is
    held back rather than emitted.
    """
    out = []
    buf = state.get("carry", "") + chunk
    while buf:
        if state.get("in_think"):
            end = buf.find(_THINK_CLOSE)
            if end == -1:
                # keep just enough to recognise a close tag split across chunks
                state["carry"] = buf[-(len(_THINK_CLOSE) - 1):] if len(buf) >= len(_THINK_CLOSE) else buf
                return "".join(out)
            buf = buf[end + len(_THINK_CLOSE):]
            state["in_think"] = False
            continue
        start = buf.find(_THINK_OPEN)
        if start == -1:
            # hold back a possible partial open tag at the tail
            keep = 0
            for n in range(min(len(_THINK_OPEN) - 1, len(buf)), 0, -1):
                if _THINK_OPEN.startswith(buf[-n:]):
                    keep = n
                    break
            if keep:
                out.append(buf[:-keep]); state["carry"] = buf[-keep:]
            else:
                out.append(buf); state["carry"] = ""
            return "".join(out)
        out.append(buf[:start])
        buf = buf[start + len(_THINK_OPEN):]
        state["in_think"] = True
    state["carry"] = ""
    return "".join(out)


def _resample_int16(audio: NDArray[np.int16], orig_sr: int, target_sr: int) -> NDArray[np.int16]:
    """Resample int16 PCM to a new rate.

    scipy.signal.resample() returns float64 on the original int16 numeric scale (it does
    not normalize to [-1, 1]), so this rounds/clips/casts directly instead of routing
    through fastrtc.audio_to_int16(), which assumes normalized float32 input and would
    otherwise raise (float64 unsupported) or, if cast to float32 first, wrongly rescale.
    """
    resampled = resample(audio, int(len(audio) * target_sr / orig_sr))
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16)


class LocalSpeechHandler(AsyncStreamHandler):
    """Fully local speech pipeline handler for fastrtc Stream / LocalStream."""

    def __init__(
        self,
        reachy_mini: Any = None,
        movement_manager: Any = None,
        head_wobbler: Any = None,
        instance_path: Optional[str] = None,
    ) -> None:
        """Initialize the handler: load Piper (blocking) and the VAD model, wire config."""
        self._stt = WhisperClient(config.REACHY_MINI_WHISPER_SERVER_URL)
        self._tts = PiperSynthesizer(config.REACHY_MINI_PIPER_MODEL_PATH, config.REACHY_MINI_PIPER_CONFIG_PATH)

        super().__init__(
            expected_layout="mono",
            input_sample_rate=LOCAL_SPEECH_SAMPLE_RATE,
            output_sample_rate=LOCAL_SPEECH_OUTPUT_SAMPLE_RATE,
        )

        self.reachy_mini = reachy_mini
        self.movement_manager = movement_manager
        self.head_wobbler = head_wobbler
        self.instance_path = instance_path

        # Tool-calling (dance/move_head/emotions/head_tracking/do_nothing) needs both
        # the robot handle and the movement manager - without either, fall back to
        # tool-free conversation (e.g. offline tests constructing this handler bare).
        self._tool_deps: Optional[ToolDependencies] = (
            ToolDependencies(reachy_mini=reachy_mini, movement_manager=movement_manager, head_wobbler=head_wobbler)
            if reachy_mini is not None and movement_manager is not None
            else None
        )

        self._vad = SileroVad()
        self._segmenter = TurnSegmenter(
            self._vad,
            threshold=config.REACHY_MINI_VAD_THRESHOLD,
            min_speech_ms=config.REACHY_MINI_VAD_MIN_SPEECH_MS,
            silence_ms=config.REACHY_MINI_VAD_SILENCE_MS,
        )

        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()
        self._dialog: list[dict[str, str]] = []
        self._turn_task: Optional["asyncio.Task[None]"] = None

        # Live over-the-air eval runs otherwise exist only as terminal scrollback. When
        # REACHY_MINI_TURN_LOG is set, append one JSON object per completed turn so a run
        # can be scored afterwards (see thesis_eval/score_live_run.py).
        self._turn_log_path = Path(config.REACHY_MINI_TURN_LOG) if config.REACHY_MINI_TURN_LOG else None
        self._turn_index = 0
        # Turns counted within the current set, and which set we're on. Used to clear the
        # dialog between eval sets so each repeat starts from a clean conversation.
        # Web search: cache lives beside the turn log, so one run == one set of searches and
        # a different model (new log) retrieves afresh.
        self._search_key = config.REACHY_MINI_TAVILY_API_KEY
        self._search_cache: Optional[SearchCache] = None
        if self._search_key:
            questions: list[str] = []
            qpath = config.REACHY_MINI_SEARCH_QUESTIONS
            if qpath and Path(qpath).exists():
                import csv as _csv
                with open(qpath, newline="", encoding="utf-8") as f:
                    questions = [r["question"] for r in _csv.DictReader(f) if r.get("question")]
            cache_path = (
                self._turn_log_path.with_name(self._turn_log_path.stem + "_search.json")
                if self._turn_log_path is not None
                else Path.home() / "turnlogs" / "search_cache.json"
            )
            self._search_cache = SearchCache(cache_path, questions)
            logger.info("Web search enabled (%d questions known, cache %s)",
                        len(questions), cache_path.name)

        self._reset_every = config.REACHY_MINI_DIALOG_RESET_EVERY
        self._warmup_turns = config.REACHY_MINI_DIALOG_WARMUP_TURNS
        self._set_index = 1
        self._turns_in_set = 0
        if self._turn_log_path is not None:
            self._turn_log_path.parent.mkdir(parents=True, exist_ok=True)

    def copy(self) -> "LocalSpeechHandler":
        """Create a fresh handler instance for a new connection."""
        return LocalSpeechHandler(
            reachy_mini=self.reachy_mini,
            movement_manager=self.movement_manager,
            head_wobbler=self.head_wobbler,
            instance_path=self.instance_path,
        )

    async def start_up(self) -> None:
        """Log the resolved local-speech configuration once per session."""
        logger.info(
            "Local speech mode started (whisper=%s, piper_sr=%d, llm=%s/%s)",
            config.REACHY_MINI_WHISPER_SERVER_URL,
            self._tts.sample_rate,
            config.REACHY_MINI_LOCAL_BRAIN_BASE_URL,
            config.REACHY_MINI_LOCAL_BRAIN_MODEL,
        )

    # Microphone receive
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Feed a microphone frame through VAD; kick off a turn on speech-end."""
        input_sample_rate, audio_frame = frame

        if audio_frame.ndim == 2:
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Always end up 1-D mono: the block above only reduces multi-channel frames,
        # but a mono frame can still arrive shaped e.g. (N, 1) - the VAD segmenter
        # requires 1-D since it concatenates frames into a running 1-D buffer.
        audio_frame = audio_frame.reshape(-1)

        if input_sample_rate != LOCAL_SPEECH_SAMPLE_RATE:
            audio_frame = _resample_int16(
                audio_to_int16(audio_frame), input_sample_rate, LOCAL_SPEECH_SAMPLE_RATE
            )
        else:
            audio_frame = audio_to_int16(audio_frame)

        event, utterance = self._segmenter.push(audio_frame)

        if event == "start":
            if self._turn_task is not None and not self._turn_task.done():
                self._turn_task.cancel()
            if hasattr(self, "_clear_queue") and callable(self._clear_queue):
                self._clear_queue()
            if self.head_wobbler is not None:
                self.head_wobbler.reset()
            if self.movement_manager is not None:
                self.movement_manager.set_listening(True)
            logger.debug("Local speech: user speech started")

        elif event == "end" and utterance is not None:
            if self.movement_manager is not None:
                self.movement_manager.set_listening(False)
            logger.debug("Local speech: user speech ended (%d samples)", len(utterance))
            self._turn_task = asyncio.create_task(self._process_utterance(utterance))

    async def _process_utterance(self, utterance: NDArray[np.int16]) -> None:
        """Run STT -> local LLM -> TTS for one user utterance, logging stage timings."""
        t_turn_start = time.monotonic()
        # Stamped by _speak() when the first synthesized chunk is actually queued for the
        # speaker. Distinct from the first-sentence time below, which is when the LLM
        # finished writing a sentence - Piper still has to synthesize it. The gap between
        # the two is the part of perceived latency that TTS owns.
        self._t_first_audio_out: float | None = None
        try:
            transcript = await self._stt.transcribe(utterance)
        except Exception as e:
            logger.warning("Local STT failed: %s", e)
            return
        t_stt_done = time.monotonic()
        logger.info("Local speech timing: STT %.2fs -> %r", t_stt_done - t_turn_start, transcript)

        # whisper.cpp returns a literal "[BLANK_AUDIO]" (not an empty string) when the
        # clip holds no speech, so an emptiness check alone lets it through. Left
        # unguarded it reaches the LLM as the user turn, which reads it as someone
        # walking up and answers with an unprompted greeting.
        if not transcript or transcript.strip() in ("[BLANK_AUDIO]", "[SILENCE]", "[ Silence ]"):
            logger.debug("Local speech: empty transcript, ignoring (likely a VAD false positive)")
            return

        await self.output_queue.put(AdditionalOutputs({"role": "user", "content": transcript}))

        search_mode = "off"
        search_context = ""
        # Retrieval sits inside time_to_first_token_s, so without recording it a slow
        # network call is indistinguishable from a slow model.
        web_search_s: float | None = None
        # The warm-up turn is not a question - searching it spends a call and caches a
        # result nothing will look up.
        if self._search_cache is not None and self._turn_index >= self._warmup_turns:
            key = self._search_cache.key_for(transcript)
            cached = None if config.REACHY_MINI_SEARCH_NO_CACHE else self._search_cache.get(key)
            if cached is not None:
                search_context, search_mode = cached, "cached"
            else:
                search_context = await tavily_search(
                    transcript, self._search_key, config.REACHY_MINI_SEARCH_MAX_RESULTS
                )
                search_mode = "live" if search_context else "failed"
                if search_context:
                    # keyed per turn when caching is off, so repeats of the same question
                    # do not overwrite each other and the full retrieval trace survives
                    self._search_cache.put(
                        f"{key}#turn{self._turn_index}" if config.REACHY_MINI_SEARCH_NO_CACHE else key,
                        transcript, search_context)
            web_search_s = time.monotonic() - t_stt_done
            logger.info("Web search [%s] %.2fs -> %d chars | query: %r",
                        search_mode, web_search_s,
                        len(search_context), transcript[:70])
            if search_context:
                # Printed in full rather than logged at debug level: during a run this is the
                # only way to see what the model was actually grounded on, and a wrong answer
                # built on a bad retrieval looks identical to one built on no retrieval.
                for line in search_context.splitlines():
                    logger.info("    | %s", line[:200])

        # The retrieved context goes in the USER turn, not the system message. llama.cpp
        # caches the prompt prefix; a system message that changes per question voids that
        # cache and forces every token - including the tool schema - to be reprocessed each
        # turn. Measured cost of getting this wrong: +0.6s on the 3B, +4.4s on Qwen3.
        system_content = LOCAL_SPEECH_MODE_PREAMBLE + get_session_instructions()
        user_content = transcript
        if search_context:
            user_content = (
                "WEB SEARCH RESULTS for my question. Treat these as current and authoritative, "
                "and prefer them over your own recollection where they differ. Answer in your "
                "own words - do not read out URLs or cite sources aloud.\n"
                + search_context
                + "\n\nMy question: " + transcript
            )

        # Not appended to self._dialog yet: barge-in cancels this task mid-turn, and a user
        # message recorded without its reply leaves two user messages back to back in the
        # history. Both halves are appended together once the reply exists.
        messages = [
            {"role": "system", "content": system_content},
            *self._dialog[-12:],
            {"role": "user", "content": user_content},
        ]

        # Stream the reply and speak each sentence as soon as it's complete, instead of
        # waiting for the full response - cuts time-to-first-audio substantially since
        # local LLM generation is the slowest step in the pipeline. The same stream can
        # instead produce tool_calls deltas (dance/move_head/etc.) - accumulated per
        # index and dispatched once the stream ends, same shape as any OpenAI-compatible
        # streaming tool call.
        buffer = ""
        full_reply = ""
        think_state: dict[str, Any] = {"in_think": False, "carry": ""}
        # Three separate moments, often seconds apart on this hardware:
        #   first token    - the LLM has produced anything at all (prompt processing done)
        #   first sentence - enough text exists to hand Piper something speakable
        #   first audio    - Piper's output is queued (stamped in _speak)
        t_first_token: float | None = None
        t_first_sentence: float | None = None
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        try:
            async for event in stream_chat_completions_events(
                config.REACHY_MINI_LOCAL_BRAIN_BASE_URL,
                config.REACHY_MINI_LOCAL_BRAIN_MODEL,
                messages,
                tools=_CHAT_TOOLS if self._tool_deps is not None else None,
            ):
                delta = event["delta"]

                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls_acc.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

                content = delta.get("content")
                if not content:
                    continue
                if t_first_token is None:
                    t_first_token = time.monotonic()
                content = _strip_markdown(_strip_reasoning(content, think_state))
                if not content:
                    continue
                buffer += content
                full_reply += content
                sentence, buffer = _pop_complete_sentence(buffer)
                while sentence is not None:
                    if t_first_sentence is None:
                        t_first_sentence = time.monotonic()
                        logger.info(
                            "Local speech timing: LLM first sentence %.2fs (total so far %.2fs) -> %r",
                            t_first_sentence - t_stt_done,
                            t_first_sentence - t_turn_start,
                            sentence,
                        )
                    await self._speak(sentence)
                    sentence, buffer = _pop_complete_sentence(buffer)
        except Exception as e:
            logger.warning("Local LLM call failed: %s", e)
            if not full_reply and not tool_calls_acc:
                full_reply = "Sorry, my local model failed to respond."
                await self._speak(full_reply)

        if buffer.strip():
            await self._speak(buffer.strip())

        if tool_calls_acc:
            await self._handle_tool_call(tool_calls_acc, messages, transcript, t_turn_start, t_stt_done)
            return

        t_reply_done = time.monotonic()
        logger.info(
            "Local speech timing: LLM total %.2fs, turn total %.2fs (STT %.2fs + first-audio-wait %.2fs + rest %.2fs)",
            t_reply_done - t_stt_done,
            t_reply_done - t_turn_start,
            t_stt_done - t_turn_start,
            (t_first_sentence - t_stt_done) if t_first_sentence else 0.0,
            t_reply_done - (t_first_sentence or t_stt_done),
        )

        full_reply = full_reply.strip() or "I couldn't generate a response."
        self._dialog.append({"role": "user", "content": transcript})
        self._dialog.append({"role": "assistant", "content": full_reply})
        self._log_turn(
            transcript=transcript,
            reply=full_reply,
            t_turn_start=t_turn_start,
            t_stt_done=t_stt_done,
            t_first_audio=t_first_sentence,
            t_first_token=t_first_token,
            t_reply_done=t_reply_done,
            search=search_mode,
            web_search_s=web_search_s,
        )
        self._end_of_turn()
        await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": full_reply}))

    async def _handle_tool_call(
        self,
        tool_calls_acc: dict[int, dict[str, Any]],
        messages: list[dict[str, Any]],
        transcript: str,
        t_turn_start: float,
        t_stt_done: float,
    ) -> None:
        """Dispatch one accumulated tool call, then make a tool-free follow-up request
        for a short spoken line to go with the action. Capped at one call per turn -
        matches OpenaiRealtimeHandler's own policy, and keeps a 1-3B local model's
        tool-calling from chaining unpredictably.
        """
        call = next(iter(tool_calls_acc.values()))
        name = call["name"] or "unknown"
        # _speak() below is this turn's first audio if the reply had no spoken sentence yet.
        args_json = call["arguments"] or "{}"
        call_id = call["id"] or "call_0"
        t_tool_start = time.monotonic()
        logger.info("Local speech: tool call -> %s(%s)", name, args_json)

        assert self._tool_deps is not None  # tools were only offered when this is set
        result = await dispatch_tool_call(name, args_json, self._tool_deps)
        logger.info("Local speech timing: tool dispatch %.2fs -> %s", time.monotonic() - t_tool_start, result)

        follow_up_messages = messages + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_json}}
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
        ]

        buffer = ""
        full_reply = ""
        try:
            async for delta in stream_chat_completions(
                config.REACHY_MINI_LOCAL_BRAIN_BASE_URL,
                config.REACHY_MINI_LOCAL_BRAIN_MODEL,
                follow_up_messages,
            ):
                buffer += delta
                full_reply += delta
                sentence, buffer = _pop_complete_sentence(buffer)
                while sentence is not None:
                    await self._speak(sentence)
                    sentence, buffer = _pop_complete_sentence(buffer)
        except Exception as e:
            logger.warning("Local LLM follow-up call failed: %s", e)
        if buffer.strip():
            await self._speak(buffer.strip())

        t_reply_done = time.monotonic()
        logger.info(
            "Local speech timing: tool turn total %.2fs (STT %.2fs + tool+reply %.2fs)",
            t_reply_done - t_turn_start,
            t_stt_done - t_turn_start,
            t_reply_done - t_stt_done,
        )

        full_reply = full_reply.strip() or f"[performed action: {name}]"
        self._dialog.append({"role": "user", "content": transcript})
        self._dialog.append({"role": "assistant", "content": full_reply})
        self._log_turn(
            transcript=transcript,
            reply=full_reply,
            t_turn_start=t_turn_start,
            t_stt_done=t_stt_done,
            t_first_audio=None,
            t_reply_done=t_reply_done,
            tool=name,
        )
        self._end_of_turn()
        await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": full_reply}))

    def _log_turn(
        self,
        *,
        transcript: str,
        reply: str,
        t_turn_start: float,
        t_stt_done: float,
        t_first_audio: float | None,
        t_reply_done: float,
        t_first_token: float | None = None,
        tool: str | None = None,
        search: str = "off",
        web_search_s: float | None = None,
    ) -> None:
        """Append one completed turn to the JSONL turn log, if one is configured.

        Written synchronously (one short line, already at the end of a turn) so a run
        survives the app being killed mid-session - which is how a long live eval
        usually ends. Never raises: losing a log line must not kill a conversation.
        """
        if self._turn_log_path is None:
            return
        self._turn_index += 1
        # monotonic timings are authoritative for durations; derive a wall-clock start
        # so turns can be cross-checked against the laptop's playback log.
        started_at = datetime.now(timezone.utc) - timedelta(seconds=time.monotonic() - t_turn_start)
        record = {
            "turn": self._turn_index,
            "set": self._set_index,
            "started_at": started_at.isoformat(),
            "transcript": transcript,
            "reply": reply,
            "tool_call": tool,
            "search": search,
            "stt_transcribe_s": round(t_stt_done - t_turn_start, 3),
            "web_search_s": round(web_search_s, 3) if web_search_s is not None else None,
            "time_to_first_token_s": round(t_first_token - t_turn_start, 3) if t_first_token else None,
            "time_to_first_sentence_s": round(t_first_audio - t_turn_start, 3) if t_first_audio else None,
            "time_to_first_audio_s": (
                round(self._t_first_audio_out - t_turn_start, 3)
                if getattr(self, "_t_first_audio_out", None)
                else None
            ),
            "turn_total_s": round(t_reply_done - t_turn_start, 3),
        }
        try:
            with open(self._turn_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 - logging must never break the conversation
            logger.warning("Could not append to turn log %s: %s", self._turn_log_path, e)

    def _end_of_turn(self) -> None:
        """Advance the per-set turn counter, clearing history at a set boundary.

        The conversation is otherwise one continuous dialog for the whole session, so
        without this the second pass over a question bank answers with the first pass
        still in context.
        """
        if self._reset_every <= 0:
            return
        if self._turn_index <= self._warmup_turns:
            # Warm-up turn: logged, but it belongs to no set. Drop its history so the first
            # real question starts clean, and leave the set counter alone.
            self._dialog.clear()
            logger.info("Local speech: warm-up turn %d done - history cleared", self._turn_index)
            return
        self._turns_in_set += 1
        if self._turns_in_set >= self._reset_every:
            self._dialog.clear()
            self._set_index += 1
            self._turns_in_set = 0
            logger.info(
                "Local speech: dialog cleared after %d turns - starting set %d",
                self._reset_every,
                self._set_index,
            )

    async def _speak(self, text: str) -> None:
        """Synthesize text via Piper (off the event loop) and stream chunks out."""
        loop = asyncio.get_event_loop()
        chunks = await loop.run_in_executor(None, lambda: list(self._tts.synthesize_stream(text)))

        for chunk in chunks:
            if getattr(self, "_t_first_audio_out", None) is None:
                self._t_first_audio_out = time.monotonic()
            if self._tts.sample_rate != LOCAL_SPEECH_OUTPUT_SAMPLE_RATE:
                chunk = _resample_int16(chunk, self._tts.sample_rate, LOCAL_SPEECH_OUTPUT_SAMPLE_RATE)
            if self.head_wobbler is not None:
                self.head_wobbler.feed(base64.b64encode(chunk.tobytes()).decode("utf-8"))
            await self.output_queue.put((LOCAL_SPEECH_OUTPUT_SAMPLE_RATE, chunk.reshape(1, -1)))

    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        """Emit the next queued audio frame or transcript event to the speaker/UI."""
        return await wait_for_item(self.output_queue)  # type: ignore[no-any-return]

    async def shutdown(self) -> None:
        """Cancel any in-flight turn and drain the output queue."""
        if self._turn_task is not None and not self._turn_task.done():
            self._turn_task.cancel()
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
