import asyncio
import logging
from typing import Any
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.openai_realtime as rt_mod
from reachy_mini_conversation_app.openai_realtime import OpenaiRealtimeHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def _build_handler(loop: asyncio.AbstractEventLoop) -> OpenaiRealtimeHandler:
    asyncio.set_event_loop(loop)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    return OpenaiRealtimeHandler(deps)


def test_format_timestamp_uses_wall_clock() -> None:
    """Test that format_timestamp uses wall clock time."""
    loop = asyncio.new_event_loop()
    try:
        print("Testing format_timestamp...")
        handler = _build_handler(loop)
        formatted = handler.format_timestamp()
        print(f"Formatted timestamp: {formatted}")
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    # Extract year from "[YYYY-MM-DD ...]"
    year = int(formatted[1:5])
    assert year == datetime.now(timezone.utc).year


def test_build_chat_completions_url_variants() -> None:
    """The helper should accept either a raw gateway URL or a /v1 base URL."""
    loop = asyncio.new_event_loop()
    try:
        handler = _build_handler(loop)
        assert handler._build_chat_completions_url("http://localhost:8080") == "http://localhost:8080/v1/chat/completions"
        assert handler._build_chat_completions_url("http://localhost:8080/v1") == "http://localhost:8080/v1/chat/completions"
        assert (
            handler._build_chat_completions_url("http://localhost:8080/v1/chat/completions")
            == "http://localhost:8080/v1/chat/completions"
        )
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def test_normalize_openclaw_ws_url_variants() -> None:
    """OpenClaw websocket URLs should normalize from ws/http gateway inputs."""
    loop = asyncio.new_event_loop()
    try:
        handler = _build_handler(loop)
        assert handler._normalize_openclaw_ws_url("ws://127.0.0.1:18789") == "ws://127.0.0.1:18789"
        assert handler._normalize_openclaw_ws_url("http://127.0.0.1:18789/v1") == "ws://127.0.0.1:18789"
        assert handler._normalize_openclaw_ws_url("https://hotel.example:9443/api") == "wss://hotel.example:9443"
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def test_extract_chat_text_handles_string_and_parts() -> None:
    """Hybrid brain parsing should accept common OpenAI-compatible content formats."""
    loop = asyncio.new_event_loop()
    try:
        handler = _build_handler(loop)
        assert handler._extract_chat_text({"choices": [{"message": {"content": "hello"}}]}) == "hello"
        assert (
            handler._extract_chat_text(
                {
                    "choices": [
                        {
                            "message": {
                                "content": [
                                    {"type": "output_text", "text": "hello"},
                                    {"type": "output_text", "text": "there"},
                                ]
                            }
                        }
                    ]
                }
            )
            == "hello there"
        )
    finally:
        asyncio.set_event_loop(None)
        loop.close()


@pytest.mark.asyncio
async def test_start_up_retries_on_abrupt_close(monkeypatch: Any, caplog: Any) -> None:
    """First connection dies with ConnectionClosedError during iteration -> retried.

    Second connection iterates cleanly (no events) -> start_up returns without raising.
    Ensures handler clears self.connection at the end.
    """
    caplog.set_level(logging.WARNING)

    # Use a local Exception as the module's ConnectionClosedError to avoid ws dependency
    FakeCCE = type("FakeCCE", (Exception,), {})
    monkeypatch.setattr(rt_mod, "ConnectionClosedError", FakeCCE)

    # Make asyncio.sleep return immediately (for backoff)
    async def _fast_sleep(*_a: Any, **_kw: Any) -> None: return None
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep, raising=False)

    attempt_counter = {"n": 0}

    class FakeConn:
        """Minimal realtime connection stub."""

        def __init__(self, mode: str):
            self._mode = mode

            class _Session:
                async def update(self, **_kw: Any) -> None: return None
            self.session = _Session()

            class _InputAudioBuffer:
                async def append(self, **_kw: Any) -> None: return None
            self.input_audio_buffer = _InputAudioBuffer()

            class _Item:
                async def create(self, **_kw: Any) -> None: return None

            class _Conversation:
                item = _Item()
            self.conversation = _Conversation()

            class _Response:
                async def create(self, **_kw: Any) -> None: return None
                async def cancel(self, **_kw: Any) -> None: return None
            self.response = _Response()

        async def __aenter__(self) -> "FakeConn": return self
        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool: return False
        async def close(self) -> None: return None

        # Async iterator protocol
        def __aiter__(self) -> "FakeConn": return self
        async def __anext__(self) -> None:
            if self._mode == "raise_on_iter":
                raise FakeCCE("abrupt close (simulated)")
            raise StopAsyncIteration  # clean exit (no events)

    class FakeRealtime:
        def connect(self, **_kw: Any) -> FakeConn:
            attempt_counter["n"] += 1
            mode = "raise_on_iter" if attempt_counter["n"] == 1 else "clean"
            return FakeConn(mode)

    class FakeClient:
        def __init__(self, **_kw: Any) -> None: self.realtime = FakeRealtime()

    # Patch the OpenAI client used by the handler
    monkeypatch.setattr(rt_mod, "AsyncOpenAI", FakeClient)

    # Build handler with minimal deps
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)

    # Run: should retry once and exit cleanly
    await handler.start_up()

    # Validate: two attempts total (fail -> retry -> succeed), and connection cleared
    assert attempt_counter["n"] == 2
    assert handler.connection is None

    # Optional: confirm we logged the unexpected close once
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and "closed unexpectedly" in r.msg]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_call_local_brain_uses_openclaw_wrapper(monkeypatch: Any, caplog: Any) -> None:
    """OpenClaw mode should use the websocket gateway handshake and chat events."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_BASE_URL", "ws://127.0.0.1:18789")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_AGENT", "hotel-agent")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_BACKEND_MODEL", "ollama/llama3")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_TOKEN", "secret-token")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_PASSWORD", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_SESSION_KEY", "agent:hotel-agent:reachy-mini")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_LOCAL_BRAIN_BASE_URL", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_LOCAL_BRAIN_MODEL", "unused")

    captured: dict[str, Any] = {"sent": []}

    class FakeWebSocket:
        def __init__(self) -> None:
            self._recv_queue: asyncio.Queue[str] = asyncio.Queue()
            self._recv_queue.put_nowait(
                rt_mod.json.dumps(
                    {
                        "type": "event",
                        "event": "connect.challenge",
                        "payload": {"nonce": "nonce-123", "ts": 0},
                    }
                )
            )

        async def __aenter__(self) -> "FakeWebSocket":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def recv(self) -> str:
            return await self._recv_queue.get()

        async def send(self, message: str) -> None:
            payload = rt_mod.json.loads(message)
            captured["sent"].append(payload)
            if payload["method"] == "connect":
                self._recv_queue.put_nowait(
                    rt_mod.json.dumps(
                        {
                            "type": "res",
                            "id": payload["id"],
                            "ok": True,
                            "payload": {"type": "hello-ok", "protocol": 3},
                        }
                    )
                )
            elif payload["method"] == "chat.send":
                run_id = payload["params"]["idempotencyKey"]
                self._recv_queue.put_nowait(
                    rt_mod.json.dumps(
                        {
                            "type": "res",
                            "id": payload["id"],
                            "ok": True,
                            "payload": {"runId": run_id, "status": "started"},
                        }
                    )
                )
                self._recv_queue.put_nowait(
                    rt_mod.json.dumps(
                        {
                            "type": "event",
                            "event": "chat",
                            "payload": {
                                "runId": run_id,
                                "sessionKey": payload["params"]["sessionKey"],
                                "state": "final",
                                "message": {
                                    "role": "assistant",
                                    "content": [{"type": "text", "text": "Welcome to the hotel."}],
                                },
                            },
                        }
                    )
                )

    monkeypatch.setattr(rt_mod.websockets, "connect", lambda *args, **kwargs: FakeWebSocket())

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)
    monkeypatch.setattr(
        handler,
        "_build_openclaw_connect_request",
        lambda nonce: {
            "type": "req",
            "id": "connect-1",
            "method": "connect",
            "params": {"auth": {"token": "secret-token"}, "nonce": nonce},
        },
    )

    response = await handler._call_local_brain("Send me a hotel summary.")

    assert response == "Welcome to the hotel."
    assert captured["sent"][0]["method"] == "connect"
    assert captured["sent"][1]["method"] == "chat.send"
    assert captured["sent"][1]["params"]["sessionKey"] == "agent:hotel-agent:reachy-mini"
    assert "SESSION INSTRUCTIONS:" in captured["sent"][1]["params"]["message"]
    assert any("backend=openclaw" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_call_local_brain_uses_direct_local_backend(monkeypatch: Any) -> None:
    """Direct local brain mode should keep the previous OpenAI-compatible behavior."""
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_BASE_URL", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_AGENT", "main")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_BACKEND_MODEL", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_TOKEN", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_OPENCLAW_PASSWORD", None)
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_LOCAL_BRAIN_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setattr(rt_mod.config, "REACHY_MINI_LOCAL_BRAIN_MODEL", "llama")

    captured: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": [{"text": "Hello"}, {"text": "traveler"}]}}]}

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str] | None = None) -> FakeResponse:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(rt_mod.httpx, "AsyncClient", FakeClient)

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)

    response = await handler._call_local_brain("Hello")

    assert response == "Hello traveler"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["json"]["model"] == "llama"
    assert captured["headers"] is None
