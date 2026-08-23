import json
import base64
import random
import asyncio
import logging
import re
from typing import Any, Final, Tuple, Literal, Optional
from pathlib import Path
from datetime import datetime

import cv2
import httpx
import numpy as np
import gradio as gr
from openai import AsyncOpenAI
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_int16
from numpy.typing import NDArray
from scipy.signal import resample
from websockets.exceptions import ConnectionClosedError

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_voice, get_session_instructions
from reachy_mini_conversation_app.query_classifier import classify_query
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies,
    get_tool_specs,
    dispatch_tool_call,
    reload_tools,
)
from reachy_mini_conversation_app.itinerary_service import ItineraryService


logger = logging.getLogger(__name__)

OPEN_AI_INPUT_SAMPLE_RATE: Final[Literal[24000]] = 24000
OPEN_AI_OUTPUT_SAMPLE_RATE: Final[Literal[24000]] = 24000
ITINERARY_SCREEN_INSTRUCTIONS: Final[str] = (
    "You are preparing a guest itinerary for a phone screen.\n"
    "- Return the complete itinerary content only.\n"
    "- If the user asks to change an existing itinerary, revise the previous itinerary from the conversation history.\n"
    "- Include a short title, clear timings, locations, and practical notes.\n"
    "- Keep it useful for a hotel guest and concise enough to read on a phone.\n"
    "- Do not mention QR codes, screens, local servers, or implementation details."
)
ITINERARY_REQUEST_KEYWORDS: Final[tuple[str, ...]] = (
    "itinerary",
    "itenary",
    "itinary",
    "itenerary",
    "iterinary",
    "trip plan",
    "travel plan",
    "travel schedule",
    "tour plan",
    "tourist plan",
    "activity plan",
    "day plan",
    "plan my day",
    "plan our day",
    "plan a day",
    "plan for today",
    "plan for tomorrow",
    "make me a plan",
    "things to do",
    "places to visit",
    "where should i go",
    "what should i do",
    "what can i do",
    "recommend things",
    "nearby attractions",
    "schedule for",
)
ITINERARY_PLAN_CONTEXT_KEYWORDS: Final[tuple[str, ...]] = (
    "today",
    "tomorrow",
    "morning",
    "afternoon",
    "evening",
    "day",
    "trip",
    "tour",
    "tourism",
    "visit",
    "nearby",
    "attractions",
    "activities",
)
ITINERARY_UPDATE_ACTION_KEYWORDS: Final[tuple[str, ...]] = (
    "add",
    "remove",
    "replace",
    "swap",
    "change",
    "modify",
    "update",
    "include",
    "exclude",
    "instead",
    "make it",
    "make that",
)
ITINERARY_UPDATE_PREFERENCE_KEYWORDS: Final[tuple[str, ...]] = (
    "earlier",
    "later",
    "shorter",
    "longer",
    "family",
    "kids",
    "budget",
    "walking",
    "accessible",
)
ITINERARY_REFERENCE_KEYWORDS: Final[tuple[str, ...]] = (
    "it",
    "that",
    "plan",
    "itinerary",
    "itenary",
    "schedule",
)


class OpenaiRealtimeHandler(AsyncStreamHandler):
    """An OpenAI realtime handler for fastrtc Stream."""

    def __init__(
        self,
        deps: ToolDependencies,
        gradio_mode: bool = False,
        instance_path: Optional[str] = None,
        itinerary_service: ItineraryService | None = None,
    ):
        """Initialize the handler."""
        super().__init__(
            expected_layout="mono",
            output_sample_rate=OPEN_AI_OUTPUT_SAMPLE_RATE,
            input_sample_rate=OPEN_AI_INPUT_SAMPLE_RATE,
        )

        # Override typing of the sample rates to match OpenAI's requirements
        self.output_sample_rate: Literal[24000] = self.output_sample_rate
        self.input_sample_rate: Literal[24000] = self.input_sample_rate

        self.deps = deps
        try:
            reload_tools()
        except Exception as e:
            logger.warning("Failed to refresh tools during handler init: %s", e)

        # Override type annotations for OpenAI strict typing (only for values used in API)
        self.output_sample_rate = OPEN_AI_OUTPUT_SAMPLE_RATE
        self.input_sample_rate = OPEN_AI_INPUT_SAMPLE_RATE

        self.connection: Any = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.last_activity_time = asyncio.get_event_loop().time()
        self.start_time = asyncio.get_event_loop().time()
        self.is_idle_tool_call = False
        self._ignore_additional_idle_tool_calls = False
        self._assistant_response_in_progress = False
        self._tool_calls_this_turn = 0
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path
        self.itinerary_service = itinerary_service
        # Track how the API key was provided (env vs textbox) and its value
        self._key_source: Literal["env", "textbox"] = "env"
        self._provided_api_key: str | None = None

        # Debouncing for partial transcripts
        self.partial_transcript_task: asyncio.Task[None] | None = None
        self.partial_transcript_sequence: int = 0  # sequence counter to prevent stale emissions
        self.partial_debounce_delay = 0.5  # seconds

        # Internal lifecycle flags
        self._shutdown_requested: bool = False
        self._connected_event: asyncio.Event = asyncio.Event()

        # Smart routing state
        if config.ENABLE_SMART_ROUTING and config.SIMPLE_MODEL != config.COMPLEX_MODEL:
            self._current_model: str = config.SIMPLE_MODEL  # Start with simple model
        else:
            self._current_model: str = config.MODEL_NAME
        self._pending_model_switch: str | None = None
        self._waiting_for_response_completion: bool = False

        # Hybrid local-brain mode: OpenAI Realtime handles audio I/O, but text generation is done by a local model.
        self._local_brain_base_url: str | None = (
            (getattr(config, "REACHY_MINI_LOCAL_BRAIN_BASE_URL", None) or "").strip() or None
        )
        self._local_brain_model: str = getattr(config, "REACHY_MINI_LOCAL_BRAIN_MODEL", "llama")
        self._dialog: list[dict[str, str]] = []
        # Keywords that indicate in-scope questions, but also allow greetings
        self._scope_keywords: tuple[str, ...] = (
            "hotel",
            "breakfast",
            "check in",
            "check-in",
            "check out",
            "checkout",
            "restaurant",
            "room",
            "parking",
            "pool",
            "gym",
            "spa",
            "amenities",
            "concierge",
            "reservation",
            "booking",
            "lobby",
            "transport",
            "taxi",
            "airport",
            "nearby",
            "local",
            "directions",
            "museum",
            "tourism",
            "trip",
            "itinerary",
            "itenary",
        )
        # Greeting keywords that should be accepted only when the user is doing greeting-only small talk.
        self._greeting_keywords: tuple[str, ...] = (
            "hello",
            "hi",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
            "greetings",
            "howdy",
            "sup",
        )
        self._small_talk_keywords: tuple[str, ...] = (
            "how are you",
            "how are you doing",
            "how's it going",
            "what's up",
            "nice to meet",
            "thanks",
            "thank you",
            "cheers",
            "i'm good",
            "im good",
            "doing well",
            "doing good",
            "all good",
            "good thanks",
            "fine thanks",
        )
        self._capability_keywords: tuple[str, ...] = (
            "what can you help me with",
            "what can you help with",
            "what can help me today",
            "what can help me",
            "how can you help me",
            "how can you help",
            "what can you do",
            "what do you do",
            "what are you able to do",
            "what are you able to help with",
            "can you help me today",
        )

    def _scoped_response_instructions(self, extra: str) -> str:
        """Prefix extra instructions with gentle guidance on scope."""
        return (
            "Remember: Be conversational and friendly. Greetings and small talk are welcome. "
            "Guide conversations toward topics you can best help with.\n\n"
            + (extra or "").strip()
        ).strip()

    @staticmethod
    def _matches_keyword(text: str, keyword: str) -> bool:
        """Return whether a keyword or phrase appears as whole words in text."""
        escaped = re.escape(keyword.strip().lower()).replace(r"\ ", r"\s+")
        return re.search(rf"(?<!\w){escaped}(?!\w)", text) is not None

    @staticmethod
    def _normalize_small_talk_text(text: str) -> str:
        """Normalize punctuation-heavy greeting text for conservative small-talk matching."""
        normalized = re.sub(r"[^a-z0-9']+", " ", (text or "").strip().lower())
        return re.sub(r"\s+", " ", normalized).strip()

    def _strip_leading_phrase(self, text: str, phrases: tuple[str, ...]) -> str:
        """Remove one leading phrase if present, returning the remaining text."""
        for phrase in sorted(phrases, key=len, reverse=True):
            escaped = re.escape(phrase).replace(r"\ ", r"\s+")
            stripped = re.sub(rf"^{escaped}(?:\b|$)", "", text, count=1).strip()
            if stripped != text:
                return stripped
        return text

    def _is_small_talk_only(self, user_text: str) -> bool:
        """Return whether the utterance is only a greeting/small-talk opener and nothing else."""
        t = self._normalize_small_talk_text(user_text)
        if not t:
            return True

        if t in self._greeting_keywords or t in self._small_talk_keywords:
            return True

        remaining = self._strip_leading_phrase(t, self._greeting_keywords)
        if remaining == t:
            return False

        remaining = re.sub(r"^(there|mate|friend|reachy|reachy mini|bot)\b", "", remaining).strip()
        if not remaining:
            return True

        return remaining in self._small_talk_keywords

    def _is_in_scope(self, user_text: str) -> bool:
        """Check if user input is a greeting or in-scope question."""
        t = (user_text or "").strip().lower()
        if not t:
            return True
        # Allow only pure greetings/small talk, not arbitrary off-scope requests that start with "hey" or "hi".
        if self._is_small_talk_only(t):
            return True
        # Check if it's an in-scope topic
        return any(self._matches_keyword(t, keyword) for keyword in self._scope_keywords)

    def _is_itinerary_request(self, user_text: str) -> bool:
        """Return whether this transcript should create or update the itinerary page."""
        t = (user_text or "").strip().lower()
        if not t:
            return False
        if any(keyword in t for keyword in ITINERARY_REQUEST_KEYWORDS):
            return True
        if "plan" in t and any(keyword in t for keyword in ITINERARY_PLAN_CONTEXT_KEYWORDS):
            return True
        if self.itinerary_service is None or not self.itinerary_service.has_itinerary():
            return False
        if any(keyword in t for keyword in ITINERARY_UPDATE_ACTION_KEYWORDS):
            return True
        has_preference = any(keyword in t for keyword in ITINERARY_UPDATE_PREFERENCE_KEYWORDS)
        has_reference = any(keyword in t.split() for keyword in ITINERARY_REFERENCE_KEYWORDS)
        return has_preference and has_reference

    def _is_capability_question(self, user_text: str) -> bool:
        """Return whether the user is asking about the assistant's capabilities."""
        t = (user_text or "").strip().lower()
        if not t:
            return False
        return any(self._matches_keyword(t, keyword) for keyword in self._capability_keywords)

    def _tool_choice_for_current_profile(self) -> str:
        """Return the safest tool_choice for the currently active profile tools."""
        return "auto" if get_tool_specs() else "none"

    def _current_tool_names(self) -> set[str]:
        """Return the active tool names for the current profile/session."""
        return {
            str(spec.get("name"))
            for spec in get_tool_specs()
            if isinstance(spec.get("name"), str) and spec.get("name")
        }

    async def _create_realtime_response(self, response: dict[str, Any]) -> None:
        """Create a realtime response while marking the turn as active."""
        if self.connection is None:
            return
        self._assistant_response_in_progress = True
        self.last_activity_time = asyncio.get_event_loop().time()
        await self.connection.response.create(response=response)

    def _capabilities_reply_text(self) -> str:
        """Return a concise capability description that stays within the hotel domain."""
        return "I can help with hotel questions, nearby tourism, trip planning, and local guidance."

    def _out_of_scope_reply_text(self) -> str:
        """Return the fallback reply for out-of-scope requests."""
        return "I can only help with hotel questions, tourism, trip planning, and local guidance."

    def _guardrail_reply_text(self, user_text: str, *, is_itinerary_turn: bool | None = None) -> str | None:
        """Return a canned reply when the user asks about capabilities or goes out of scope."""
        if is_itinerary_turn is None:
            is_itinerary_turn = self.itinerary_service is not None and self._is_itinerary_request(user_text)

        if self._is_capability_question(user_text):
            return self._capabilities_reply_text()

        if not self._is_in_scope(user_text) and not is_itinerary_turn:
            return self._out_of_scope_reply_text()

        return None

    async def _speak_exact_text(self, text: str) -> None:
        """Ask the realtime model to speak a specific response verbatim."""
        if self.connection is None:
            return
        await self._create_realtime_response(
            response={
                "instructions": self._scoped_response_instructions(
                    "Speak EXACTLY the following text, verbatim, with no additions, paraphrasing, or extra words:\n"
                    f"{text}"
                )
            }
        )

    async def _publish_itinerary_update(self, *, content: str, source_prompt: str) -> str:
        """Store a fresh itinerary snapshot and emit the companion UI update."""
        if self.itinerary_service is None:
            return "I prepared the itinerary."

        snapshot = self.itinerary_service.update_itinerary(content=content, source_prompt=source_prompt)
        await self.output_queue.put(
            AdditionalOutputs(
                {
                    "role": "assistant",
                    "content": (
                        f"Itinerary page updated: {snapshot.title}\n"
                        f"QR display: {self.itinerary_service.display_url}\n"
                        f"Phone page: {self.itinerary_service.phone_url}"
                    ),
                }
            )
        )
        return (
            "I updated the itinerary and put it on the QR screen. "
            "Scan it to view the latest version on your phone."
        )

    def _current_itinerary_context(self) -> str:
        """Return the current itinerary content so update requests can revise it."""
        if self.itinerary_service is None:
            return ""

        latest = self.itinerary_service.latest()
        if not latest.get("has_itinerary"):
            return ""

        return (
            "\n\nCURRENT ITINERARY TO REVISE IF NEEDED:\n"
            f"Title: {latest.get('title', '')}\n"
            f"Original request: {latest.get('source_prompt', '')}\n"
            "Content:\n"
            f"{latest.get('content', '')}"
        )

    async def _generate_itinerary_with_openai(self, user_text: str) -> str:
        """Generate itinerary content using the OpenAI Responses API in direct mode."""
        if getattr(self, "client", None) is None:
            raise RuntimeError("OpenAI client not initialized")

        response = await self.client.responses.create(
            model=self._get_active_model(),
            instructions=get_session_instructions() + "\n\n" + ITINERARY_SCREEN_INSTRUCTIONS,
            input=(
                "Create or update a guest itinerary based on the request below.\n\n"
                f"GUEST REQUEST:\n{user_text.strip()}"
                + self._current_itinerary_context()
            ),
            temperature=0.4,
            max_output_tokens=900,
        )

        text = (getattr(response, "output_text", None) or "").strip()
        if not text:
            raise RuntimeError("OpenAI returned an empty itinerary response")
        return text

    async def _create_direct_openai_response(self, user_text: str) -> None:
        """Create a guarded response when OpenAI Realtime is acting as the text model."""
        if self.connection is None:
            return

        is_itinerary_turn = self.itinerary_service is not None and self._is_itinerary_request(user_text)
        if is_itinerary_turn and self.itinerary_service is not None:
            try:
                itinerary_text = await self._generate_itinerary_with_openai(user_text)
                reply_text = await self._publish_itinerary_update(content=itinerary_text, source_prompt=user_text)
            except Exception as e:
                logger.exception("Direct OpenAI itinerary generation failed")
                reply_text = f"Sorry, I couldn't update the itinerary right now: {e}"
            await self._speak_exact_text(reply_text)
            return

        guarded_reply = self._guardrail_reply_text(user_text, is_itinerary_turn=is_itinerary_turn)
        if guarded_reply is not None:
            await self._speak_exact_text(guarded_reply)
            return

        await self._create_realtime_response(
            response={
                "instructions": self._scoped_response_instructions(
                    "Answer the user's latest message while strictly following the session instructions. "
                    "If the user asks what you can help with, describe only your hotel, tourism, trip-planning, "
                    "and local-guidance scope. Only use tools when they are genuinely necessary. "
                    "Do not use the camera unless the user explicitly asks you to look at something visible, "
                    "describe what you can see, or inspect the surroundings."
                ),
                "tool_choice": self._tool_choice_for_current_profile(),
                "max_tool_calls": 1,
            }
        )

    async def _call_local_brain(self, user_text: str, extra_system_instructions: str | None = None) -> str:
        """Call the local OpenAI-compatible chat completions endpoint."""
        if not self._local_brain_base_url:
            raise RuntimeError("Local brain base URL not configured")

        self._dialog.append({"role": "user", "content": user_text})
        history = self._dialog[-12:]

        system_content = get_session_instructions()
        if extra_system_instructions:
            system_content = system_content + "\n\n" + extra_system_instructions.strip()

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}, *history]

        url = self._local_brain_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self._local_brain_model,
            "messages": messages,
            "temperature": 0.4,
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()

        try:
            text = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected local brain response shape: {data}") from e

        text = (text or "").strip()
        if not text:
            text = "I couldn't generate a response."

        self._dialog.append({"role": "assistant", "content": text})
        return text

    async def _build_hybrid_reply(self, user_text: str) -> str:
        """Build the spoken reply when OpenAI Realtime is only handling audio."""
        is_itinerary_turn = self.itinerary_service is not None and self._is_itinerary_request(user_text)
        guarded_reply = self._guardrail_reply_text(user_text, is_itinerary_turn=is_itinerary_turn)
        if guarded_reply is not None:
            return guarded_reply

        if self.itinerary_service is not None and is_itinerary_turn:
            itinerary_text = await self._call_local_brain(
                user_text,
                extra_system_instructions=ITINERARY_SCREEN_INSTRUCTIONS,
            )
            return await self._publish_itinerary_update(content=itinerary_text, source_prompt=user_text)

        return await self._call_local_brain(user_text)

    def copy(self) -> "OpenaiRealtimeHandler":
        """Create a copy of the handler."""
        return OpenaiRealtimeHandler(
            self.deps,
            self.gradio_mode,
            self.instance_path,
            self.itinerary_service,
        )

    async def apply_personality(self, profile: str | None) -> str:
        """Apply a new personality (profile) at runtime if possible.

        - Updates the global config's selected profile for subsequent calls.
        - If a realtime connection is active, sends a session.update with the
          freshly resolved instructions so the change takes effect immediately.

        Returns a short status message for UI feedback.
        """
        try:
            # Update the in-process config value and env
            from reachy_mini_conversation_app.config import config as _config
            from reachy_mini_conversation_app.config import set_custom_profile

            set_custom_profile(profile)
            reload_tools()
            logger.info(
                "Set custom profile to %r (config=%r)", profile, getattr(_config, "REACHY_MINI_CUSTOM_PROFILE", None)
            )

            try:
                instructions = get_session_instructions()
                voice = get_session_voice()
            except BaseException as e:  # catch SystemExit from prompt loader without crashing
                logger.error("Failed to resolve personality content: %s", e)
                return f"Failed to apply personality: {e}"

            # Attempt a live update first, then force a full restart to ensure it sticks
            if self.connection is not None:
                try:
                    tool_specs = get_tool_specs()
                    await self.connection.session.update(
                        session={
                            "type": "realtime",
                            "instructions": instructions,
                            "audio": {"output": {"voice": voice}},
                            "tools": tool_specs,  # type: ignore[typeddict-item]
                            "tool_choice": self._tool_choice_for_current_profile(),
                        },
                    )
                    logger.info(
                        "Applied personality via live update: %s (tools=%s)",
                        profile or "built-in default",
                        [spec.get("name") for spec in tool_specs],
                    )
                except Exception as e:
                    logger.warning("Live update failed; will restart session: %s", e)

                # Force a real restart to guarantee the new instructions/voice
                try:
                    await self._restart_session()
                    return "Applied personality and restarted realtime session."
                except Exception as e:
                    logger.warning("Failed to restart session after apply: %s", e)
                    return "Applied personality. Will take effect on next connection."
            else:
                logger.info(
                    "Applied personality recorded: %s (no live connection; will apply on next session)",
                    profile or "built-in default",
                )
                return "Applied personality. Will take effect on next connection."
        except Exception as e:
            logger.error("Error applying personality '%s': %s", profile, e)
            return f"Failed to apply personality: {e}"

    async def _emit_debounced_partial(self, transcript: str, sequence: int) -> None:
        """Emit partial transcript after debounce delay."""
        try:
            await asyncio.sleep(self.partial_debounce_delay)
            # Only emit if this is still the latest partial (by sequence number)
            if self.partial_transcript_sequence == sequence:
                await self.output_queue.put(AdditionalOutputs({"role": "user_partial", "content": transcript}))
                logger.debug(f"Debounced partial emitted: {transcript}")
        except asyncio.CancelledError:
            logger.debug("Debounced partial cancelled")
            raise

    async def start_up(self) -> None:
        """Start the handler with minimal retries on unexpected websocket closure."""
        # Check if using local LLM
        local_llm_base_url = config.LOCAL_LLM_BASE_URL

        if local_llm_base_url:
            # Using local LLM - API key is optional
            logger.info(f"Using local LLM at: {local_llm_base_url}")
            openai_api_key = config.OPENAI_API_KEY or "not-required"
            # Create client with custom base_url for local LLM
            self.client = AsyncOpenAI(api_key=openai_api_key, base_url=local_llm_base_url)
        else:
            # Using OpenAI - API key is required
            openai_api_key = config.OPENAI_API_KEY
            if self.gradio_mode and not openai_api_key:
                # api key was not found in .env or in the environment variables
                await self.wait_for_args()  # type: ignore[no-untyped-call]
                args = list(self.latest_args)
                textbox_api_key = args[3] if len(args[3]) > 0 else None
                if textbox_api_key is not None:
                    openai_api_key = textbox_api_key
                    self._key_source = "textbox"
                    self._provided_api_key = textbox_api_key
                else:
                    openai_api_key = config.OPENAI_API_KEY
            else:
                if not openai_api_key or not openai_api_key.strip():
                    # In headless console mode, LocalStream now blocks startup until the key is provided.
                    # However, unit tests may invoke this handler directly with a stubbed client.
                    # To keep tests hermetic without requiring a real key, fall back to a placeholder.
                    logger.warning("OPENAI_API_KEY missing. Proceeding with a placeholder (tests/offline).")
                    openai_api_key = "DUMMY"

            self.client = AsyncOpenAI(api_key=openai_api_key)

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                await self._run_realtime_session()
                # Normal exit from the session, stop retrying
                return
            except ConnectionClosedError as e:
                # Abrupt close (e.g., "no close frame received or sent") → retry
                logger.warning("Realtime websocket closed unexpectedly (attempt %d/%d): %s", attempt, max_attempts, e)
                if attempt < max_attempts:
                    # exponential backoff with jitter
                    base_delay = 2 ** (attempt - 1)  # 1s, 2s, 4s, 8s, etc.
                    jitter = random.uniform(0, 0.5)
                    delay = base_delay + jitter
                    logger.info("Retrying in %.1f seconds...", delay)
                    await asyncio.sleep(delay)
                    continue
                raise
            finally:
                # never keep a stale reference
                self.connection = None
                try:
                    self._connected_event.clear()
                except Exception:
                    pass

    async def _restart_session(self) -> None:
        """Force-close the current session and start a fresh one in background.

        Does not block the caller while the new session is establishing.
        """
        try:
            if self.connection is not None:
                try:
                    await self.connection.close()
                except Exception:
                    pass
                finally:
                    self.connection = None

            # Ensure we have a client (start_up must have run once)
            if getattr(self, "client", None) is None:
                logger.warning("Cannot restart: OpenAI client not initialized yet.")
                return

            # Fire-and-forget new session and wait briefly for connection
            try:
                self._connected_event.clear()
            except Exception:
                pass
            asyncio.create_task(self._run_realtime_session(), name="openai-realtime-restart")
            try:
                await asyncio.wait_for(self._connected_event.wait(), timeout=5.0)
                logger.info("Realtime session restarted and connected.")
            except asyncio.TimeoutError:
                logger.warning("Realtime session restart timed out; continuing in background.")
        except Exception as e:
            logger.warning("_restart_session failed: %s", e)

    def _get_active_model(self) -> str:
        """Get the model to use for the current session."""
        if config.ENABLE_SMART_ROUTING and config.SIMPLE_MODEL != config.COMPLEX_MODEL:
            # Use simple model by default, complex when needed
            return self._current_model if hasattr(self, "_current_model") else config.SIMPLE_MODEL
        return config.MODEL_NAME

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        model_to_use = self._get_active_model()
        async with self.client.realtime.connect(model=model_to_use) as conn:
            try:
                turn_detection: dict[str, Any] = {
                    "type": "server_vad",
                    "interrupt_response": True,
                    "silence_duration_ms": 2000,
                    "create_response": False,
                }

                tool_specs = get_tool_specs()
                await conn.session.update(
                    session={
                        "type": "realtime",
                        "instructions": (
                            (
                                "HYBRID MODE:\n"
                                "- You are responsible ONLY for: (1) transcribing user audio, and (2) speaking text that is explicitly provided.\n"
                                "- Do NOT answer the user's questions yourself. Do NOT generate new content.\n"
                                "- Wait for an explicit instruction to speak, then speak EXACTLY that text.\n\n"
                            )
                            if self._local_brain_base_url
                            else ""
                        )
                        + get_session_instructions(),
                        "audio": {
                            "input": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.input_sample_rate,
                                },
                                "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                                "turn_detection": turn_detection,
                            },
                            "output": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.output_sample_rate,
                                },
                                "voice": get_session_voice(),
                            },
                        },
                        "tools": tool_specs,  # type: ignore[typeddict-item]
                        "tool_choice": self._tool_choice_for_current_profile(),
                    },
                )
                logger.info(
                    "Realtime session initialized with model=%r profile=%r voice=%r tools=%s",
                    model_to_use,
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    get_session_voice(),
                    [spec.get("name") for spec in tool_specs],
                )
                # Log model info to console for visibility
                print(f"[Model] Currently using: {model_to_use}")
                # If we reached here, the session update succeeded which implies the API key worked.
                # Persist the key to a newly created .env (copied from .env.example) if needed.
                self._persist_api_key_if_needed()
            except Exception:
                logger.exception("Realtime session.update failed; aborting startup")
                return

            logger.info("Realtime session updated successfully")

            # Manage event received from the openai server
            self.connection = conn
            try:
                self._connected_event.set()
            except Exception:
                pass
            async for event in self.connection:
                logger.debug(f"OpenAI event: {event.type}")
                if event.type == "input_audio_buffer.speech_started":
                    if hasattr(self, "_clear_queue") and callable(self._clear_queue):
                        self._clear_queue()
                    if self.deps.head_wobbler is not None:
                        self.deps.head_wobbler.reset()
                    self.deps.movement_manager.set_listening(True)
                    self.last_activity_time = asyncio.get_event_loop().time()
                    self._assistant_response_in_progress = False
                    logger.debug("User speech started")

                if event.type == "input_audio_buffer.speech_stopped":
                    self.deps.movement_manager.set_listening(False)
                    logger.debug("User speech stopped - server will auto-commit with VAD")

                if event.type in (
                    "response.audio.done",  # GA
                    "response.output_audio.done",  # GA alias
                    "response.audio.completed",  # legacy (for safety)
                    "response.completed",  # text-only completion
                ):
                    logger.debug("response completed")
                    self._assistant_response_in_progress = False
                    # After response completes, switch model if needed for next query
                    if self._waiting_for_response_completion and self._pending_model_switch:
                        target_model = self._pending_model_switch
                        current_model = self._get_active_model()
                        if target_model != current_model:
                            logger.info(f"Response completed, switching from {current_model} to {target_model}")
                            print(f"[Model] Switching from {current_model} to {target_model}")
                            self._current_model = target_model
                            # Switch model by restarting session (for next query)
                            asyncio.create_task(self._restart_session(), name=f"switch-to-{target_model}")
                        self._pending_model_switch = None
                        self._waiting_for_response_completion = False

                if event.type == "response.created":
                    logger.debug("Response created")
                    self._assistant_response_in_progress = True

                if event.type == "response.done":
                    # Doesn't mean the audio is done playing
                    logger.debug("Response done")
                    self._assistant_response_in_progress = False

                # Handle partial transcription (user speaking in real-time)
                if event.type == "conversation.item.input_audio_transcription.partial":
                    logger.debug(f"User partial transcript: {event.transcript}")
                    self.last_activity_time = asyncio.get_event_loop().time()

                    # Early model switching: classify partial transcript and switch if needed
                    # This gives us a chance to switch before the query is fully processed
                    if config.ENABLE_SMART_ROUTING and config.SIMPLE_MODEL != config.COMPLEX_MODEL:
                        if len(event.transcript.strip()) > 10:  # Only classify if we have enough text
                            query_type = classify_query(event.transcript)
                            current_model = self._get_active_model()

                            # If we detect a complex query and we're on simple model, switch immediately
                            if query_type == "complex" and current_model == config.SIMPLE_MODEL:
                                if not hasattr(self, "_partial_switch_attempted") or not self._partial_switch_attempted:
                                    logger.info("Early detection: Complex query in partial transcript - switching model")
                                    print(f"[Model] Early detection: COMPLEX query - switching to {config.COMPLEX_MODEL}")
                                    self._current_model = config.COMPLEX_MODEL
                                    self._partial_switch_attempted = True
                                    # Switch model by restarting session
                                    asyncio.create_task(self._restart_session(), name="early-switch-to-complex")

                    # Increment sequence
                    self.partial_transcript_sequence += 1
                    current_sequence = self.partial_transcript_sequence

                    # Cancel previous debounce task if it exists
                    if self.partial_transcript_task and not self.partial_transcript_task.done():
                        self.partial_transcript_task.cancel()
                        try:
                            await self.partial_transcript_task
                        except asyncio.CancelledError:
                            pass

                    # Start new debounce timer with sequence number
                    self.partial_transcript_task = asyncio.create_task(
                        self._emit_debounced_partial(event.transcript, current_sequence)
                    )

                # Handle completed transcription (user finished speaking)
                if event.type == "conversation.item.input_audio_transcription.completed":
                    logger.debug(f"User transcript: {event.transcript}")
                    self.last_activity_time = asyncio.get_event_loop().time()
                    self._assistant_response_in_progress = True
                    self._tool_calls_this_turn = 0

                    # Cancel any pending partial emission
                    if self.partial_transcript_task and not self.partial_transcript_task.done():
                        self.partial_transcript_task.cancel()
                        try:
                            await self.partial_transcript_task
                        except asyncio.CancelledError:
                            pass

                    # Reset partial switch flag for next query
                    if hasattr(self, "_partial_switch_attempted"):
                        self._partial_switch_attempted = False

                    # Smart routing: classify query and switch model if needed
                    # If we didn't switch during partial transcript, check now and switch after response
                    if config.ENABLE_SMART_ROUTING and config.SIMPLE_MODEL != config.COMPLEX_MODEL:
                        query_type = classify_query(event.transcript)
                        current_model = self._get_active_model()

                        if query_type == "complex" and current_model == config.SIMPLE_MODEL:
                            logger.info("Complex query detected - will use complex model for next query")
                            print(f"[Model] Query classified as COMPLEX - will switch to {config.COMPLEX_MODEL} after response")
                            # Mark that we should switch after this response
                            self._pending_model_switch = config.COMPLEX_MODEL
                            self._waiting_for_response_completion = True
                        elif query_type == "simple" and current_model == config.COMPLEX_MODEL:
                            logger.info("Simple query detected - will use simple model for next query")
                            print(f"[Model] Query classified as SIMPLE - will switch to {config.SIMPLE_MODEL} after response")
                            # Mark to switch back to simple after response
                            self._pending_model_switch = config.SIMPLE_MODEL
                            self._waiting_for_response_completion = True
                        else:
                            # Log current model being used
                            print(f"[Model] Query classified as {query_type.upper()} - using {current_model}")

                    await self.output_queue.put(AdditionalOutputs({"role": "user", "content": event.transcript}))
                    self._ignore_additional_idle_tool_calls = False

                    # Hybrid: local model generates the reply, OpenAI Realtime only speaks it.
                    if self._local_brain_base_url and self.connection is not None:
                        try:
                            reply_text = await self._build_hybrid_reply(event.transcript)
                        except Exception as e:
                            logger.exception("Local brain call failed")
                            reply_text = f"Sorry, my local model failed: {e}"

                        await self._speak_exact_text(reply_text)
                    elif self.connection is not None:
                        await self._create_direct_openai_response(event.transcript)

                # Handle assistant transcription
                if event.type in ("response.audio_transcript.done", "response.output_audio_transcript.done"):
                    logger.debug(f"Assistant transcript: {event.transcript}")
                    await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": event.transcript}))

                # Handle audio delta
                if event.type in ("response.audio.delta", "response.output_audio.delta"):
                    if self.deps.head_wobbler is not None:
                        self.deps.head_wobbler.feed(event.delta)
                    self.last_activity_time = asyncio.get_event_loop().time()
                    logger.debug("last activity time updated to %s", self.last_activity_time)
                    await self.output_queue.put(
                        (
                            self.output_sample_rate,
                            np.frombuffer(base64.b64decode(event.delta), dtype=np.int16).reshape(1, -1),
                        ),
                    )

                # ---- tool-calling plumbing ----
                if event.type == "response.function_call_arguments.done":
                    tool_name = getattr(event, "name", None)
                    args_json_str = getattr(event, "arguments", None)
                    call_id = getattr(event, "call_id", None)

                    if getattr(self, "_ignore_additional_idle_tool_calls", False):
                        logger.info("Ignoring extra idle tool call until the next user turn: %s", tool_name)
                        if isinstance(call_id, str):
                            await self.connection.conversation.item.create(
                                item={
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps({"ignored": "extra_idle_tool_call"}),
                                },
                            )
                        continue

                    if not self.is_idle_tool_call and self._tool_calls_this_turn >= 1:
                        logger.info("Ignoring extra user-turn tool call after first tool: %s", tool_name)
                        if isinstance(call_id, str):
                            await self.connection.conversation.item.create(
                                item={
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps({"ignored": "extra_tool_call_after_first"}),
                                },
                            )
                        await self._create_realtime_response(
                            response={
                                "instructions": (
                                    "Answer the user's original request using the information already available. "
                                    "Do not call any more tools for this turn."
                                ),
                                "tool_choice": "none",
                            }
                        )
                        continue

                    if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                        logger.error("Invalid tool call: tool_name=%s, args=%s", tool_name, args_json_str)
                        continue

                    available_tool_names = self._current_tool_names()
                    if not self.is_idle_tool_call and tool_name not in available_tool_names:
                        logger.warning(
                            "Ignoring unavailable tool call for current profile: %s (available=%s)",
                            tool_name,
                            sorted(available_tool_names),
                        )
                        if isinstance(call_id, str):
                            await self.connection.conversation.item.create(
                                item={
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps({"ignored": "unavailable_tool_for_profile"}),
                                },
                            )
                        await self._create_realtime_response(
                            response={
                                "instructions": (
                                    "The requested tool is not available in this profile. "
                                    "Answer the user's original request directly using the conversation context "
                                    "and session instructions. Do not call any tools."
                                ),
                                "tool_choice": "none",
                            }
                        )
                        continue

                    if not self.is_idle_tool_call:
                        self._tool_calls_this_turn += 1
                    self.last_activity_time = asyncio.get_event_loop().time()

                    try:
                        tool_result = await dispatch_tool_call(tool_name, args_json_str, self.deps)
                        logger.debug("Tool '%s' executed successfully", tool_name)
                        logger.debug("Tool result: %s", tool_result)
                    except Exception as e:
                        logger.error("Tool '%s' failed", tool_name)
                        tool_result = {"error": str(e)}

                    try:
                        tool_args = json.loads(args_json_str or "{}")
                        if not isinstance(tool_args, dict):
                            tool_args = {}
                    except Exception:
                        tool_args = {}

                    # send the tool result back
                    if isinstance(call_id, str):
                        await self.connection.conversation.item.create(
                            item={
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(tool_result),
                            },
                        )

                    await self.output_queue.put(
                        AdditionalOutputs(
                            {
                                "role": "assistant",
                                "content": json.dumps(tool_result),
                                "metadata": {"title": f"🛠️ Used tool {tool_name}", "status": "done"},
                            },
                        ),
                    )

                    if tool_name == "camera" and "b64_im" in tool_result:
                        # use raw base64, don't json.dumps (which adds quotes)
                        b64_im = tool_result["b64_im"]
                        if not isinstance(b64_im, str):
                            logger.warning("Unexpected type for b64_im: %s", type(b64_im))
                            b64_im = str(b64_im)
                        camera_question = tool_args.get("question")
                        if not isinstance(camera_question, str) or not camera_question.strip():
                            camera_question = "Please answer the original visual request using this camera image."
                        await self.connection.conversation.item.create(
                            item={
                                "type": "message",
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": (
                                            "Use this camera snapshot to answer the original visual request: "
                                            f"{camera_question.strip()}"
                                        ),
                                    },
                                    {
                                        "type": "input_image",
                                        "image_url": f"data:image/jpeg;base64,{b64_im}",
                                    },
                                ],
                            },
                        )
                        logger.info("Added camera image to conversation")

                        if self.deps.camera_worker is not None:
                            np_img = self.deps.camera_worker.get_latest_frame()
                            if np_img is not None:
                                # Camera frames are BGR from OpenCV; convert so Gradio displays correct colors.
                                rgb_frame = cv2.cvtColor(np_img, cv2.COLOR_BGR2RGB)
                            else:
                                rgb_frame = None
                            img = gr.Image(value=rgb_frame)

                            await self.output_queue.put(
                                AdditionalOutputs(
                                    {
                                        "role": "assistant",
                                        "content": img,
                                    },
                                ),
                            )

                    # if this tool call was triggered by an idle signal, don't make the robot speak
                    # for other tool calls, let the robot reply out loud
                    if self.is_idle_tool_call:
                        self.is_idle_tool_call = False
                        self._ignore_additional_idle_tool_calls = True
                    else:
                        follow_up_response: dict[str, Any] = {
                            "instructions": (
                                "Use the tool result just returned and answer concisely in speech. "
                                "Do not immediately retry the same tool unless the user explicitly asks you to."
                            ),
                            "tool_choice": "none",
                        }
                        if tool_name == "camera":
                            follow_up_response = {
                                "instructions": (
                                    "Answer the original user request using the camera result that was just attached. "
                                    "Do not call the camera again for this same request. "
                                    "If the image is insufficient, say so briefly instead of retrying automatically."
                                ),
                                "tool_choice": "none",
                            }
                        await self._create_realtime_response(response=follow_up_response)

                    # re synchronize the head wobble after a tool call that may have taken some time
                    if self.deps.head_wobbler is not None:
                        self.deps.head_wobbler.reset()

                # server error
                if event.type == "error":
                    err = getattr(event, "error", None)
                    msg = getattr(err, "message", str(err) if err else "unknown error")
                    code = getattr(err, "code", "")

                    logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)

                    # Only show user-facing errors, not internal state errors
                    if code not in ("input_audio_buffer_commit_empty", "conversation_already_has_active_response"):
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"})
                        )

    # Microphone receive
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from the microphone and send it to the OpenAI server.

        Handles both mono and stereo audio formats, converting to the expected
        mono format for OpenAI's API. Resamples if the input sample rate differs
        from the expected rate.

        Args:
            frame: A tuple containing (sample_rate, audio_data).

        """
        if not self.connection:
            return

        input_sample_rate, audio_frame = frame

        # Reshape if needed
        if audio_frame.ndim == 2:
            # Scipy channels last convention
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            # Multiple channels -> Mono channel
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Resample if needed
        if self.input_sample_rate != input_sample_rate:
            audio_frame = resample(audio_frame, int(len(audio_frame) * self.input_sample_rate / input_sample_rate))

        # Cast if needed
        audio_frame = audio_to_int16(audio_frame)

        # Send to OpenAI (guard against races during reconnect)
        try:
            audio_message = base64.b64encode(audio_frame.tobytes()).decode("utf-8")
            await self.connection.input_audio_buffer.append(audio=audio_message)
        except Exception as e:
            logger.debug("Dropping audio frame: connection not ready (%s)", e)
            return

    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        """Emit audio frame to be played by the speaker."""
        # sends to the stream the stuff put in the output queue by the openai event handler
        # This is called periodically by the fastrtc Stream

        # Handle idle
        idle_duration = asyncio.get_event_loop().time() - self.last_activity_time
        if (
            idle_duration > 15.0
            and self.deps.movement_manager.is_idle()
            and not self._assistant_response_in_progress
            and bool(get_tool_specs())
        ):
            try:
                await self.send_idle_signal(idle_duration)
            except Exception as e:
                logger.warning("Idle signal skipped (connection closed?): %s", e)
                return None

            self.last_activity_time = asyncio.get_event_loop().time()  # avoid repeated resets

        return await wait_for_item(self.output_queue)  # type: ignore[no-any-return]

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        self._shutdown_requested = True
        # Cancel any pending debounce task
        if self.partial_transcript_task and not self.partial_transcript_task.done():
            self.partial_transcript_task.cancel()
            try:
                await self.partial_transcript_task
            except asyncio.CancelledError:
                pass

        if self.connection:
            try:
                await self.connection.close()
            except ConnectionClosedError as e:
                logger.debug(f"Connection already closed during shutdown: {e}")
            except Exception as e:
                logger.debug(f"connection.close() ignored: {e}")
            finally:
                self.connection = None

        # Clear any remaining items in the output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def format_timestamp(self) -> str:
        """Format current timestamp with date, time, and elapsed seconds."""
        loop_time = asyncio.get_event_loop().time()  # monotonic
        elapsed_seconds = loop_time - self.start_time
        dt = datetime.now()  # wall-clock
        return f"[{dt.strftime('%Y-%m-%d %H:%M:%S')} | +{elapsed_seconds:.1f}s]"

    async def get_available_voices(self) -> list[str]:
        """Try to discover available voices for the configured realtime model.

        Attempts to retrieve model metadata from the OpenAI Models API and look
        for any keys that might contain voice names. Falls back to a curated
        list known to work with realtime if discovery fails.
        """
        # Conservative fallback list with default first
        fallback = [
            "cedar",
            "alloy",
            "aria",
            "ballad",
            "verse",
            "sage",
            "coral",
        ]
        try:
            # Best effort discovery; safe-guarded for unexpected shapes
            model = await self.client.models.retrieve(config.MODEL_NAME)
            # Try common serialization paths
            raw = None
            for attr in ("model_dump", "to_dict"):
                fn = getattr(model, attr, None)
                if callable(fn):
                    try:
                        raw = fn()
                        break
                    except Exception:
                        pass
            if raw is None:
                try:
                    raw = dict(model)
                except Exception:
                    raw = None
            # Scan for voice candidates
            candidates: set[str] = set()

            def _collect(obj: object) -> None:
                try:
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            kl = str(k).lower()
                            if "voice" in kl and isinstance(v, (list, tuple)):
                                for item in v:
                                    if isinstance(item, str):
                                        candidates.add(item)
                                    elif isinstance(item, dict) and "name" in item and isinstance(item["name"], str):
                                        candidates.add(item["name"])
                            else:
                                _collect(v)
                    elif isinstance(obj, (list, tuple)):
                        for it in obj:
                            _collect(it)
                except Exception:
                    pass

            if isinstance(raw, dict):
                _collect(raw)
            # Ensure default present and stable order
            voices = sorted(candidates) if candidates else fallback
            if "cedar" not in voices:
                voices = ["cedar", *[v for v in voices if v != "cedar"]]
            return voices
        except Exception:
            return fallback

    async def send_idle_signal(self, idle_duration: float) -> None:
        """Send an idle signal to the openai server."""
        if not get_tool_specs():
            logger.debug("No tools available; skipping idle signal")
            return
        logger.debug("Sending idle signal")
        self.is_idle_tool_call = True
        self._ignore_additional_idle_tool_calls = False
        self._assistant_response_in_progress = True
        timestamp_msg = f"[Idle time update: {self.format_timestamp()} - No activity for {idle_duration:.1f}s] You've been idle for a while. Feel free to get creative - dance, show an emotion, look around, do nothing, or just be yourself!"
        if not self.connection:
            logger.debug("No connection, cannot send idle signal")
            return
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": timestamp_msg}],
            },
        )
        await self._create_realtime_response(
            response={
                "instructions": (
                    "You MUST respond with exactly one function call only and no speech or text. "
                    "Choose a single appropriate idle behavior."
                ),
                "tool_choice": "required",
                "max_tool_calls": 1,
            },
        )

    def _persist_api_key_if_needed(self) -> None:
        """Persist the API key into `.env` inside `instance_path/` when appropriate.

        - Only runs in Gradio mode when key came from the textbox and is non-empty.
        - Only saves if `self.instance_path` is not None.
        - Writes `.env` to `instance_path/.env` (does not overwrite if it already exists).
        - If `instance_path/.env.example` exists, copies its contents while overriding OPENAI_API_KEY.
        """
        try:
            if not self.gradio_mode:
                logger.warning("Not in Gradio mode; skipping API key persistence.")
                return

            if self._key_source != "textbox":
                logger.info("API key not provided via textbox; skipping persistence.")
                return

            key = (self._provided_api_key or "").strip()
            if not key:
                logger.warning("No API key provided via textbox; skipping persistence.")
                return
            if self.instance_path is None:
                logger.warning("Instance path is None; cannot persist API key.")
                return

            # Update the current process environment for downstream consumers
            try:
                import os

                os.environ["OPENAI_API_KEY"] = key
            except Exception:  # best-effort
                pass

            target_dir = Path(self.instance_path)
            env_path = target_dir / ".env"
            if env_path.exists():
                # Respect existing user configuration
                logger.info(".env already exists at %s; not overwriting.", env_path)
                return

            example_path = target_dir / ".env.example"
            content_lines: list[str] = []
            if example_path.exists():
                try:
                    content = example_path.read_text(encoding="utf-8")
                    content_lines = content.splitlines()
                except Exception as e:
                    logger.warning("Failed to read .env.example at %s: %s", example_path, e)

            # Replace or append the OPENAI_API_KEY line
            replaced = False
            for i, line in enumerate(content_lines):
                if line.strip().startswith("OPENAI_API_KEY="):
                    content_lines[i] = f"OPENAI_API_KEY={key}"
                    replaced = True
                    break
            if not replaced:
                content_lines.append(f"OPENAI_API_KEY={key}")

            # Ensure file ends with newline
            final_text = "\n".join(content_lines) + "\n"
            env_path.write_text(final_text, encoding="utf-8")
            logger.info("Created %s and stored OPENAI_API_KEY for future runs.", env_path)
        except Exception as e:
            # Never crash the app for QoL persistence; just log.
            logger.warning("Could not persist OPENAI_API_KEY to .env: %s", e)
