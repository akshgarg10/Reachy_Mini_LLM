import json
import re
import time
import uuid
import base64
import random
import asyncio
import logging
import platform
from typing import Any, Final, Tuple, Literal, Optional, cast
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse, urlunparse

import cv2
import httpx
import numpy as np
import gradio as gr
import websockets
from openai import AsyncOpenAI
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_int16
from numpy.typing import NDArray
from scipy.signal import resample
from websockets.exceptions import ConnectionClosedError
from cryptography.hazmat.primitives import serialization

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_voice, get_session_instructions
from reachy_mini_conversation_app.query_classifier import classify_query
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies,
    get_tool_specs,
    dispatch_tool_call,
)


logger = logging.getLogger(__name__)

OPEN_AI_INPUT_SAMPLE_RATE: Final[Literal[24000]] = 24000
OPEN_AI_OUTPUT_SAMPLE_RATE: Final[Literal[24000]] = 24000
OPENCLAW_DEFAULT_OPERATOR_SCOPES: Final[tuple[str, ...]] = (
    "operator.admin",
    "operator.approvals",
    "operator.pairing",
    "operator.read",
    "operator.write",
)


class OpenaiRealtimeHandler(AsyncStreamHandler):
    """An OpenAI realtime handler for fastrtc Stream."""

    def __init__(self, deps: ToolDependencies, gradio_mode: bool = False, instance_path: Optional[str] = None):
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

        # Override type annotations for OpenAI strict typing (only for values used in API)
        self.output_sample_rate = OPEN_AI_OUTPUT_SAMPLE_RATE
        self.input_sample_rate = OPEN_AI_INPUT_SAMPLE_RATE

        self.connection: Any = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.last_activity_time = asyncio.get_event_loop().time()
        self.start_time = asyncio.get_event_loop().time()
        self.is_idle_tool_call = False
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path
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
        self._openclaw_base_url: str | None = (
            (getattr(config, "REACHY_MINI_OPENCLAW_BASE_URL", None) or "").strip() or None
        )
        self._openclaw_agent: str = getattr(config, "REACHY_MINI_OPENCLAW_AGENT", "main")
        self._openclaw_backend_model: str | None = (
            (getattr(config, "REACHY_MINI_OPENCLAW_BACKEND_MODEL", None) or "").strip() or None
        )
        self._openclaw_token: str | None = (
            (getattr(config, "REACHY_MINI_OPENCLAW_TOKEN", None) or "").strip() or None
        )
        self._openclaw_password: str | None = (
            (getattr(config, "REACHY_MINI_OPENCLAW_PASSWORD", None) or "").strip() or None
        )
        self._openclaw_identity_path = Path(
            getattr(config, "REACHY_MINI_OPENCLAW_IDENTITY_PATH", "~/.openclaw/identity/device.json")
        ).expanduser()
        self._openclaw_enabled: bool = bool(self._openclaw_base_url)
        self._openclaw_agent_id = self._normalize_openclaw_agent_id(
            getattr(config, "REACHY_MINI_OPENCLAW_AGENT", "main")
        )
        self._last_whatsapp_send_request: tuple[str, str] | None = None
        self._last_whatsapp_send_time: float = 0.0
        self._openclaw_session_key = getattr(
            config,
            "REACHY_MINI_OPENCLAW_SESSION_KEY",
            f"agent:{self._openclaw_agent_id}:reachy-mini-{uuid.uuid4().hex[:8]}",
        )
        self._openclaw_session_bootstrapped = False
        self._dialog: list[dict[str, str]] = []
        self._scope_keywords: tuple[str, ...] = (
            "hotel",
            "tourism",
            "trip",
            "itinerary",
            "itenary",
        )
        self._brain_backend_name = "openclaw" if self._openclaw_enabled else "local_llm"

    def _scoped_response_instructions(self, extra: str) -> str:
        """Prefix extra instructions with a strict scope reminder."""
        return (
            "IMPORTANT: Follow the session instructions and scope restrictions. "
            "If the user's request is out-of-scope, refuse.\n\n"
            + (extra or "").strip()
        ).strip()

    def _is_in_scope(self, user_text: str) -> bool:
        """Hard gate to prevent out-of-scope answers regardless of model compliance."""
        t = (user_text or "").strip().lower()
        if not t:
            return True
        return any(k in t for k in self._scope_keywords)

    def _normalize_phone_number(self, raw_phone: str) -> str:
        """Normalize a phone number to E.164 format for WhatsApp send targets."""
        cleaned = re.sub(r"[^\d+]", "", (raw_phone or "").strip())
        if cleaned.startswith("00"):
            cleaned = "+" + cleaned[2:]
        if not cleaned.startswith("+"):
            cleaned = "+" + cleaned
        if not re.fullmatch(r"\+\d{8,15}", cleaned):
            raise ValueError("Phone number must be in E.164 format, e.g. +15551234567")
        return cleaned

    def _extract_whatsapp_send_request(self, user_text: str) -> dict[str, str] | None:
        """Detect a WhatsApp send request and extract phone + message payload."""
        if not user_text or "whatsapp" not in user_text.lower() or "send" not in user_text.lower():
            return None

        phone_match = re.search(r"(\+?\d[\d\s().-]{7,}\d)", user_text)
        if not phone_match:
            return None

        try:
            phone = self._normalize_phone_number(phone_match.group(1))
        except ValueError:
            return None

        tail = user_text[phone_match.end() :].strip()
        tail = re.sub(r"^(?:and|that|saying|with|to|please|message|whatsapp|,|:)+\s*", "", tail, flags=re.I)
        if not tail:
            prefix = user_text[: phone_match.start()].strip()
            prefix = re.sub(r"^(?:please\s*)?(?:send|send\s+a|send\s+an|text|message)\s*(?:a\s*)?(?:whatsapp\s*)?(?:message\s*)?(?:to\s*)?", "", prefix, flags=re.I).strip()
            tail = prefix

        if not tail:
            return None

        return {"phone": phone, "message": tail}

    def _build_chat_completions_url(self, base_url: str) -> str:
        """Normalize base URL to an OpenAI-compatible chat completions endpoint."""
        normalized = base_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            return normalized
        if normalized.endswith("/v1"):
            return normalized + "/chat/completions"
        return normalized + "/v1/chat/completions"

    def _openclaw_headers(self) -> dict[str, str]:
        """Build auth headers for OpenClaw gateway requests."""
        headers = {"Content-Type": "application/json"}
        credential = self._openclaw_token or self._openclaw_password
        if credential:
            headers["Authorization"] = f"Bearer {credential}"
        return headers

    def _normalize_openclaw_agent_id(self, agent: str) -> str:
        """Normalize a configured OpenClaw agent name to an agent id."""
        raw = (agent or "").strip()
        if not raw:
            return "main"

        candidate = raw.split("/")[-1].strip() or raw
        normalized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in candidate.lower()).strip("-")
        return normalized or "main"

    def _normalize_openclaw_ws_url(self, base_url: str) -> str:
        """Normalize a configured OpenClaw base URL to the gateway websocket endpoint."""
        raw = (base_url or "").strip()
        if not raw:
            raise RuntimeError("OpenClaw base URL not configured")

        parsed = urlparse(raw)
        if not parsed.scheme:
            parsed = urlparse(f"ws://{raw}")

        scheme = "wss" if parsed.scheme in {"https", "wss"} else "ws"
        return urlunparse((scheme, parsed.netloc, "", "", "", ""))

    def _openclaw_platform_label(self) -> str:
        """Normalize platform metadata for the OpenClaw device signature payload."""
        normalized = platform.system().strip().lower()
        return normalized or "linux"

    def _load_openclaw_identity(self) -> dict[str, str]:
        """Load the OpenClaw device identity used for signed gateway connections."""
        try:
            identity = json.loads(self._openclaw_identity_path.read_text())
        except FileNotFoundError as e:
            raise RuntimeError(
                f"OpenClaw identity file not found at {self._openclaw_identity_path}. "
                "Run `openclaw onboard --install-daemon` first."
            ) from e
        except json.JSONDecodeError as e:
            raise RuntimeError(f"OpenClaw identity file is not valid JSON: {self._openclaw_identity_path}") from e

        required_keys = ("deviceId", "publicKeyPem", "privateKeyPem")
        missing = [key for key in required_keys if not isinstance(identity.get(key), str) or not identity[key].strip()]
        if missing:
            raise RuntimeError(f"OpenClaw identity file is missing required fields: {', '.join(missing)}")

        return cast(dict[str, str], identity)

    def _b64url(self, data: bytes) -> str:
        """Encode bytes as unpadded base64url."""
        return base64.urlsafe_b64encode(data).decode().rstrip("=")

    def _build_openclaw_connect_request(self, nonce: str) -> dict[str, Any]:
        """Build a signed OpenClaw gateway connect request."""
        identity = self._load_openclaw_identity()
        signed_at = time.time_ns() // 1_000_000
        credential = self._openclaw_token or self._openclaw_password or ""
        platform_label = self._openclaw_platform_label()
        scope_string = ",".join(OPENCLAW_DEFAULT_OPERATOR_SCOPES)
        payload = "|".join(
            [
                "v3",
                identity["deviceId"],
                "gateway-client",
                "backend",
                "operator",
                scope_string,
                str(signed_at),
                credential,
                nonce,
                platform_label,
                platform_label,
            ]
        )

        private_key = serialization.load_pem_private_key(identity["privateKeyPem"].encode(), password=None)
        public_key = serialization.load_pem_public_key(identity["publicKeyPem"].encode())
        raw_public_key = public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

        auth: dict[str, str] = {}
        if self._openclaw_token:
            auth["token"] = self._openclaw_token
        if self._openclaw_password:
            auth["password"] = self._openclaw_password

        return {
            "type": "req",
            "id": str(uuid.uuid4()),
            "method": "connect",
            "params": {
                "minProtocol": 3,
                "maxProtocol": 3,
                "client": {
                    "id": "gateway-client",
                    "displayName": "Reachy Mini Hybrid Brain",
                    "version": "0.1",
                    "platform": platform_label,
                    "deviceFamily": platform_label,
                    "mode": "backend",
                    "instanceId": identity["deviceId"],
                },
                "auth": auth or None,
                "role": "operator",
                "scopes": list(OPENCLAW_DEFAULT_OPERATOR_SCOPES),
                "device": {
                    "id": identity["deviceId"],
                    "publicKey": self._b64url(raw_public_key),
                    "signature": self._b64url(private_key.sign(payload.encode())),
                    "signedAt": signed_at,
                    "nonce": nonce,
                },
            },
        }

    def _extract_openclaw_message_text(self, message: dict[str, Any] | None) -> str:
        """Extract assistant text from an OpenClaw chat event message."""
        if not message:
            return ""

        content = message.get("content")
        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        text_parts.append(text.strip())
            return "\n".join(text_parts).strip()

        text = message.get("text")
        if isinstance(text, str):
            return text.strip()
        return ""

    def _build_openclaw_message(self, user_text: str) -> str:
        """Build the user message sent through the OpenClaw gateway."""
        if self._openclaw_session_bootstrapped:
            return user_text

        instructions = get_session_instructions().strip()
        return (
            "SESSION INSTRUCTIONS:\n"
            f"{instructions}\n\n"
            "Apply the instructions above for this session. "
            "Do not mention this preamble in your answer.\n\n"
            f"User: {user_text}"
        ).strip()

    async def _openclaw_recv_json(self, websocket: Any, timeout: float = 60.0) -> dict[str, Any]:
        """Receive and decode a JSON websocket frame from OpenClaw."""
        raw = await asyncio.wait_for(websocket.recv(), timeout=timeout)
        if not isinstance(raw, str):
            raise RuntimeError(f"Unexpected OpenClaw frame type: {type(raw)!r}")
        return cast(dict[str, Any], json.loads(raw))

    async def _call_openclaw_brain(self, user_text: str) -> str:
        """Send a user turn through the real OpenClaw websocket gateway."""
        if not self._openclaw_base_url:
            raise RuntimeError("OpenClaw base URL not configured")

        gateway_url = self._normalize_openclaw_ws_url(self._openclaw_base_url)
        run_id = str(uuid.uuid4())
        user_message = self._build_openclaw_message(user_text)
        logger.info(
            "Hybrid brain request -> backend=openclaw gateway=%s session_key=%s agent_id=%s",
            gateway_url,
            self._openclaw_session_key,
            self._openclaw_agent_id,
        )

        async with websockets.connect(gateway_url, max_size=2**20) as websocket:
            challenge = await self._openclaw_recv_json(websocket, timeout=10.0)
            nonce = challenge.get("payload", {}).get("nonce")
            if challenge.get("type") != "event" or challenge.get("event") != "connect.challenge" or not isinstance(nonce, str):
                raise RuntimeError(f"Unexpected OpenClaw handshake frame: {challenge}")

            connect_request = self._build_openclaw_connect_request(nonce)
            await websocket.send(json.dumps(connect_request))
            connect_response = await self._openclaw_recv_json(websocket, timeout=10.0)
            if not connect_response.get("ok"):
                error = connect_response.get("error", {}).get("message", "unknown connect error")
                raise RuntimeError(f"OpenClaw connect failed: {error}")

            send_request = {
                "type": "req",
                "id": str(uuid.uuid4()),
                "method": "chat.send",
                "params": {
                    "sessionKey": self._openclaw_session_key,
                    "message": user_message,
                    "deliver": False,
                    "idempotencyKey": run_id,
                },
            }
            await websocket.send(json.dumps(send_request))

            while True:
                frame = await self._openclaw_recv_json(websocket, timeout=90.0)
                frame_type = frame.get("type")
                if frame_type == "res":
                    if frame.get("id") == send_request["id"] and not frame.get("ok"):
                        error = frame.get("error", {}).get("message", "unknown request error")
                        raise RuntimeError(f"OpenClaw chat.send failed: {error}")
                    continue

                if frame_type != "event" or frame.get("event") != "chat":
                    continue

                payload = frame.get("payload", {})
                if payload.get("runId") != run_id:
                    continue

                state = payload.get("state")
                if state == "delta":
                    logger.debug(
                        "OpenClaw streaming delta -> run_id=%s chars=%d",
                        run_id,
                        len(self._extract_openclaw_message_text(payload.get("message"))),
                    )
                    continue

                if state == "final":
                    text = self._extract_openclaw_message_text(payload.get("message"))
                    if not text:
                        text = "I couldn't generate a response."
                    self._openclaw_session_bootstrapped = True
                    logger.info("Hybrid brain response <- backend=openclaw chars=%d", len(text))
                    return text

                if state == "error":
                    error_message = payload.get("errorMessage") or "OpenClaw reported an error"
                    raise RuntimeError(str(error_message))

                if state == "aborted":
                    partial = self._extract_openclaw_message_text(payload.get("message"))
                    raise RuntimeError(partial or "OpenClaw response was aborted")

    def _extract_chat_text(self, data: dict[str, Any]) -> str:
        """Extract assistant text from an OpenAI-compatible chat completion payload."""
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected local brain response shape: {data}") from e

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        text_parts.append(text.strip())
            if text_parts:
                return " ".join(text_parts).strip()

        return ""

    def _build_brain_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Build the chat completion payload for the selected brain backend."""
        if self._openclaw_enabled:
            payload: dict[str, Any] = {
                "model": self._openclaw_agent,
                "messages": messages,
                "temperature": 0.4,
            }
            if self._openclaw_backend_model:
                payload["extra_body"] = {"backend_model": self._openclaw_backend_model}
            return payload

        return {
            "model": self._local_brain_model,
            "messages": messages,
            "temperature": 0.4,
        }

    async def _call_local_brain(self, user_text: str) -> str:
        """Call the configured hybrid brain backend."""
        if self._openclaw_enabled:
            self._dialog.append({"role": "user", "content": user_text})
            text = await self._call_openclaw_brain(user_text)
            self._dialog.append({"role": "assistant", "content": text})
            return text

        base_url = self._openclaw_base_url or self._local_brain_base_url
        if not base_url:
            raise RuntimeError("Local brain base URL not configured")

        self._dialog.append({"role": "user", "content": user_text})
        history = self._dialog[-12:]

        messages: list[dict[str, str]] = [{"role": "system", "content": get_session_instructions()}, *history]
        url = self._build_chat_completions_url(base_url)
        payload = self._build_brain_payload(messages)
        headers = self._openclaw_headers() if self._openclaw_enabled else None

        logger.info(
            "Hybrid brain request -> backend=%s endpoint=%s model=%s",
            self._brain_backend_name,
            url,
            payload.get("model"),
        )
        if self._openclaw_enabled and self._openclaw_backend_model:
            logger.info("OpenClaw backend model override -> %s", self._openclaw_backend_model)

        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            data = cast(dict[str, Any], r.json())

        text = self._extract_chat_text(data)
        if not text:
            text = "I couldn't generate a response."

        self._dialog.append({"role": "assistant", "content": text})
        logger.info(
            "Hybrid brain response <- backend=%s chars=%d",
            self._brain_backend_name,
            len(text),
        )
        return text

    def copy(self) -> "OpenaiRealtimeHandler":
        """Create a copy of the handler."""
        return OpenaiRealtimeHandler(self.deps, self.gradio_mode, self.instance_path)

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
                    await self.connection.session.update(
                        session={
                            "type": "realtime",
                            "instructions": instructions,
                            "audio": {"output": {"voice": voice}},
                        },
                    )
                    logger.info("Applied personality via live update: %s", profile or "built-in default")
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
        if self._openclaw_enabled and self._local_brain_base_url:
            logger.warning(
                "Both OpenClaw and direct local brain URLs are configured. "
                "OpenClaw will be used as the hybrid brain wrapper."
            )
        if self._openclaw_enabled:
            logger.info(
                "OpenClaw wrapper enabled for hybrid brain mode: gateway=%s agent_id=%s session_key=%s identity=%s",
                self._openclaw_base_url,
                self._openclaw_agent_id,
                self._openclaw_session_key,
                self._openclaw_identity_path,
            )
            print(
                "[OpenClaw] Enabled: "
                f"gateway={self._normalize_openclaw_ws_url(self._openclaw_base_url)} "
                f"agent_id={self._openclaw_agent_id} session_key={self._openclaw_session_key}"
            )
            if self._openclaw_backend_model:
                logger.warning(
                    "REACHY_MINI_OPENCLAW_BACKEND_MODEL=%s is configured, but the gateway websocket flow "
                    "uses the model selected inside OpenClaw. Run `openclaw models set ...` to change it.",
                    self._openclaw_backend_model,
                )
        elif self._local_brain_base_url:
            logger.info(
                "Direct local brain mode enabled: base_url=%s model=%s",
                self._local_brain_base_url,
                self._local_brain_model,
            )
            print(
                "[LocalBrain] Enabled: "
                f"base_url={self._local_brain_base_url} model={self._local_brain_model}"
            )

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
                    # Be less aggressive so short pauses don't cut the user off
                    # Docs: threshold ∈ [0,1], silence_duration_ms in milliseconds
                    "threshold": 0.5,
                    "silence_duration_ms": 1200,
                    "interrupt_response": True,
                }
                if self._openclaw_enabled or self._local_brain_base_url:
                    turn_detection["create_response"] = False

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
                            if self._openclaw_enabled or self._local_brain_base_url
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
                        "tools": get_tool_specs(),  # type: ignore[typeddict-item]
                        "tool_choice": "auto",
                    },
                )
                logger.info(
                    "Realtime session initialized with model=%r profile=%r voice=%r",
                    model_to_use,
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    get_session_voice(),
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

                if event.type == "response.done":
                    # Doesn't mean the audio is done playing
                    logger.debug("Response done")

                # Handle partial transcription (user speaking in real-time)
                if event.type == "conversation.item.input_audio_transcription.partial":
                    logger.debug(f"User partial transcript: {event.transcript}")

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

                    # Hybrid: local model or OpenClaw brain generates the reply, OpenAI Realtime only speaks it.
                    if (self._local_brain_base_url or self._openclaw_enabled) and self.connection is not None:
                        whatsapp_request = self._extract_whatsapp_send_request(event.transcript)
                        if whatsapp_request is not None:
                            same_request = (
                                self._last_whatsapp_send_request == (whatsapp_request["phone"], whatsapp_request["message"])
                            )
                            if same_request and (asyncio.get_event_loop().time() - self._last_whatsapp_send_time) < 10.0:
                                logger.info(
                                    "Skipping duplicate WhatsApp send request for %s",
                                    whatsapp_request["phone"],
                                )
                                reply_text = (
                                    f"I already sent that WhatsApp message to {whatsapp_request['phone']} recently."
                                )
                            else:
                                try:
                                    logger.info(
                                        "Sending WhatsApp message to %s: %s",
                                        whatsapp_request["phone"],
                                        whatsapp_request["message"],
                                    )
                                    tool_result = await dispatch_tool_call(
                                        "send_whatsapp_message",
                                        json.dumps(whatsapp_request),
                                        self.deps,
                                    )
                                    if isinstance(tool_result, dict) and tool_result.get("error"):
                                        reply_text = (
                                            "Sorry, I couldn't send the WhatsApp message: "
                                            f"{tool_result.get('error')}"
                                        )
                                    else:
                                        reply_text = (
                                            f"WhatsApp message sent to {whatsapp_request['phone']}."
                                        )
                                        self._last_whatsapp_send_request = (
                                            whatsapp_request["phone"],
                                            whatsapp_request["message"],
                                        )
                                        self._last_whatsapp_send_time = asyncio.get_event_loop().time()
                                except Exception as e:
                                    logger.exception("WhatsApp tool execution failed")
                                    reply_text = f"Sorry, I couldn't send the WhatsApp message: {e}"
                        elif not self._is_in_scope(event.transcript):
                            reply_text = (
                                "I can only help with hotels, tourism, trip planning/guidance, "
                                "Ask me something within that scope."
                            )
                        else:
                            try:
                                reply_text = await self._call_local_brain(event.transcript)
                            except Exception as e:
                                logger.exception("Local brain call failed")
                                reply_text = f"Sorry, my local model failed: {e}"

                        await self.connection.response.create(
                            response={
                                "instructions": self._scoped_response_instructions(
                                    "Speak EXACTLY the following text, verbatim, with no additions, paraphrasing, or extra words:\n"
                                    f"{reply_text}"
                                )
                            }
                        )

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

                    if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                        logger.error("Invalid tool call: tool_name=%s, args=%s", tool_name, args_json_str)
                        continue

                    try:
                        tool_result = await dispatch_tool_call(tool_name, args_json_str, self.deps)
                        logger.debug("Tool '%s' executed successfully", tool_name)
                        logger.debug("Tool result: %s", tool_result)
                    except Exception as e:
                        logger.error("Tool '%s' failed", tool_name)
                        tool_result = {"error": str(e)}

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
                        await self.connection.conversation.item.create(
                            item={
                                "type": "message",
                                "role": "user",
                                "content": [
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
                    else:
                        await self.connection.response.create(
                            response={
                                "instructions": "Use the tool result just returned and answer concisely in speech.",
                            },
                        )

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

        # Idle behavior is disabled for now because idle tool calls were interrupting
        # normal assistant responses and causing robot motion/emotion when not asked.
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
        """Idle behavior is disabled for now to avoid interrupting active assistant replies."""
        logger.debug("Idle behavior disabled; skipping idle signal.")
        return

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
