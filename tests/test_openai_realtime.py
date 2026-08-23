import asyncio
import logging
from typing import Any
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.openai_realtime as rt_mod
from reachy_mini_conversation_app.config import config as app_config
from reachy_mini_conversation_app.openai_realtime import OpenaiRealtimeHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.itinerary_service import ItineraryService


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


def test_guardrail_reply_text_scopes_capabilities_and_out_of_scope() -> None:
    """Capability questions should stay narrow, and off-topic requests should be refused."""
    loop = asyncio.new_event_loop()
    try:
        handler = _build_handler(loop)
        assert (
            handler._guardrail_reply_text("What can you help me with today?")
            == "I can help with hotel questions, nearby tourism, trip planning, and local guidance."
        )
        assert (
            handler._guardrail_reply_text("Tell me how to make butter chicken.")
            == "I can only help with hotel questions, tourism, trip planning, and local guidance."
        )
        assert (
            handler._guardrail_reply_text("Hey, can you help me on making butter chicken?")
            == "I can only help with hotel questions, tourism, trip planning, and local guidance."
        )
        assert (
            handler._guardrail_reply_text("Hey, I wanted to fix my car, so the tire is flat. How can I fix it?")
            == "I can only help with hotel questions, tourism, trip planning, and local guidance."
        )
        assert (
            handler._guardrail_reply_text("What can help me today?")
            == "I can help with hotel questions, nearby tourism, trip planning, and local guidance."
        )
        assert handler._guardrail_reply_text("Hey") is None
        assert handler._guardrail_reply_text("Hey, how are you?") is None
        assert handler._guardrail_reply_text("What time is breakfast?") is None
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
async def test_direct_openai_responses_are_manually_guarded() -> None:
    """Direct OpenAI mode should disable auto-response and inject a scoped manual reply."""
    response_calls: list[dict[str, Any]] = []
    session_updates: list[dict[str, Any]] = []
    original_profile = getattr(app_config, "REACHY_MINI_CUSTOM_PROFILE", None)
    app_config.REACHY_MINI_CUSTOM_PROFILE = "Hilton_surfers_paradise"

    try:
        class FakeConn:
            def __init__(self) -> None:
                self._events = iter(
                    [
                        SimpleNamespace(
                            type="conversation.item.input_audio_transcription.completed",
                            transcript="What can you help me with today?",
                        )
                    ]
                )

                class _Session:
                    async def update(_self, **kwargs: Any) -> None:
                        session_updates.append(kwargs)

                class _InputAudioBuffer:
                    async def append(_self, **_kw: Any) -> None:
                        return None

                class _Item:
                    async def create(_self, **_kw: Any) -> None:
                        return None

                class _Conversation:
                    item = _Item()

                class _Response:
                    async def create(_self, **kwargs: Any) -> None:
                        response_calls.append(kwargs)

                    async def cancel(_self, **_kw: Any) -> None:
                        return None

                self.session = _Session()
                self.input_audio_buffer = _InputAudioBuffer()
                self.conversation = _Conversation()
                self.response = _Response()

            async def __aenter__(self) -> "FakeConn":
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

            async def close(self) -> None:
                return None

            def __aiter__(self) -> "FakeConn":
                return self

            async def __anext__(self) -> Any:
                try:
                    return next(self._events)
                except StopIteration as exc:
                    raise StopAsyncIteration from exc

        class FakeRealtime:
            def connect(self, **_kw: Any) -> FakeConn:
                return FakeConn()

        class FakeClient:
            def __init__(self) -> None:
                self.realtime = FakeRealtime()

        deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
        handler = rt_mod.OpenaiRealtimeHandler(deps)
        handler.client = FakeClient()

        await handler._run_realtime_session()

        assert session_updates[0]["session"]["audio"]["input"]["turn_detection"]["create_response"] is False
        assert session_updates[0]["session"]["tool_choice"] == "none"
        assert session_updates[0]["session"]["tools"] == []
        assert len(response_calls) == 1
        instructions = response_calls[0]["response"]["instructions"]
        assert "Speak EXACTLY the following text" in instructions
        assert "I can help with hotel questions, nearby tourism, trip planning, and local guidance." in instructions
    finally:
        app_config.REACHY_MINI_CUSTOM_PROFILE = original_profile


@pytest.mark.asyncio
async def test_direct_openai_itinerary_updates_service_and_confirms() -> None:
    """Direct OpenAI itinerary turns should update the service state and speak a confirmation."""
    service = ItineraryService(
        host="127.0.0.1",
        port=8765,
        public_base_url="http://127.0.0.1:8765",
    )
    response_calls: list[dict[str, Any]] = []

    class FakeResponseAPI:
        async def create(self, **kwargs: Any) -> Any:
            assert kwargs["model"]
            assert "Return the complete itinerary content only." in kwargs["instructions"]
            return SimpleNamespace(output_text="Gold Coast Afternoon\n1:00 Lunch\n3:00 Beach walk")

    class FakeConn:
        class _Response:
            async def create(self, **kwargs: Any) -> None:
                response_calls.append(kwargs)

        response = _Response()

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps, itinerary_service=service)
    handler.client = SimpleNamespace(responses=FakeResponseAPI())
    handler.connection = FakeConn()

    await handler._create_direct_openai_response("Can you make me an itinerary for this afternoon?")

    latest = service.latest()
    assert latest["has_itinerary"] is True
    assert latest["version"] == 1
    assert "Beach walk" in latest["content"]
    assert len(response_calls) == 1
    instructions = response_calls[0]["response"]["instructions"]
    assert "Speak EXACTLY the following text" in instructions
    assert "I updated the itinerary and put it on the QR screen." in instructions

    output = await handler.output_queue.get()
    assert isinstance(output, rt_mod.AdditionalOutputs)
    assert "Itinerary page updated: Gold Coast Afternoon" in output.args[0]["content"]


@pytest.mark.asyncio
async def test_hybrid_itinerary_updates_and_continues(monkeypatch: Any) -> None:
    """Itinerary turns update the QR page while later hotel questions keep using the local brain."""
    service = ItineraryService(
        host="127.0.0.1",
        port=8765,
        public_base_url="http://127.0.0.1:8765",
    )
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps, itinerary_service=service)
    responses = iter(
        [
            "Brisbane River Afternoon\n1:00 Lunch\n2:30 Museum visit",
            "Breakfast starts at 7:00 AM.",
            "Brisbane River Afternoon\n1:00 Lunch\n2:00 Museum visit\n4:00 Riverside walk",
        ]
    )
    calls: list[tuple[str, str | None]] = []

    async def fake_call_local_brain(user_text: str, extra_system_instructions: str | None = None) -> str:
        calls.append((user_text, extra_system_instructions))
        return next(responses)

    monkeypatch.setattr(handler, "_call_local_brain", fake_call_local_brain)

    first_reply = await handler._build_hybrid_reply("Can you make an itinerary for this afternoon?")
    assert "QR screen" in first_reply
    assert service.latest()["version"] == 1
    assert "Museum visit" in service.latest()["content"]
    assert calls[-1][1] is not None

    assert handler._is_itinerary_request("Make me a plan for today") is True
    assert handler._is_itinerary_request("What should I do today?") is True
    assert handler._is_itinerary_request("Can you give me a travel schedule?") is True

    second_reply = await handler._build_hybrid_reply("What time is breakfast?")
    assert second_reply == "Breakfast starts at 7:00 AM."
    assert service.latest()["version"] == 1
    assert calls[-1][1] is None

    assert handler._is_itinerary_request("What is the hotel budget range?") is False

    third_reply = await handler._build_hybrid_reply("Add a riverside walk instead")
    assert "QR screen" in third_reply
    assert service.latest()["version"] == 2
    assert "Riverside walk" in service.latest()["content"]
    assert calls[-1][1] is not None


@pytest.mark.asyncio
async def test_camera_tool_follow_up_uses_image_without_retry(monkeypatch: Any) -> None:
    """Camera follow-up should answer from the returned image without calling camera again."""
    response_calls: list[dict[str, Any]] = []
    conversation_items: list[dict[str, Any]] = []

    async def fake_dispatch_tool_call(tool_name: str, args_json: str, deps: Any) -> dict[str, Any]:
        assert tool_name == "camera"
        assert "front of you" in args_json
        return {"b64_im": "abc123"}

    monkeypatch.setattr(rt_mod, "dispatch_tool_call", fake_dispatch_tool_call)

    class FakeConn:
        def __init__(self) -> None:
            self._events = iter(
                [
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        name="camera",
                        arguments='{"question":"What is in front of you?"}',
                        call_id="call_1",
                    )
                ]
            )

            class _Session:
                async def update(_self, **_kw: Any) -> None:
                    return None

            class _InputAudioBuffer:
                async def append(_self, **_kw: Any) -> None:
                    return None

            class _Item:
                async def create(_self, **kwargs: Any) -> None:
                    conversation_items.append(kwargs)

            class _Conversation:
                item = _Item()

            class _Response:
                async def create(_self, **kwargs: Any) -> None:
                    response_calls.append(kwargs)

                async def cancel(_self, **_kw: Any) -> None:
                    return None

            self.session = _Session()
            self.input_audio_buffer = _InputAudioBuffer()
            self.conversation = _Conversation()
            self.response = _Response()

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def close(self) -> None:
            return None

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class FakeRealtime:
        def connect(self, **_kw: Any) -> FakeConn:
            return FakeConn()

    class FakeClient:
        def __init__(self) -> None:
            self.realtime = FakeRealtime()

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), camera_worker=None)
    handler = rt_mod.OpenaiRealtimeHandler(deps)
    handler.client = FakeClient()

    await handler._run_realtime_session()

    assert len(conversation_items) == 2
    assert conversation_items[0]["item"]["type"] == "function_call_output"
    assert conversation_items[1]["item"]["type"] == "message"
    content = conversation_items[1]["item"]["content"]
    assert content[0]["type"] == "input_text"
    assert "What is in front of you?" in content[0]["text"]
    assert content[1]["type"] == "input_image"

    assert len(response_calls) == 1
    response = response_calls[0]["response"]
    assert response["tool_choice"] == "none"
    assert "Do not call the camera again" in response["instructions"]


@pytest.mark.asyncio
async def test_non_camera_tool_follow_up_disables_additional_tool_calls(monkeypatch: Any) -> None:
    """After a user-triggered tool call, the follow-up reply should not be allowed to call more tools."""
    response_calls: list[dict[str, Any]] = []
    conversation_items: list[dict[str, Any]] = []

    async def fake_dispatch_tool_call(tool_name: str, args_json: str, deps: Any) -> dict[str, Any]:
        assert tool_name == "do_nothing"
        return {"status": "idle"}

    monkeypatch.setattr(rt_mod, "dispatch_tool_call", fake_dispatch_tool_call)

    class FakeConn:
        def __init__(self) -> None:
            self._events = iter(
                [
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        name="do_nothing",
                        arguments="{}",
                        call_id="call_idle_1",
                    )
                ]
            )

            class _Session:
                async def update(_self, **_kw: Any) -> None:
                    return None

            class _InputAudioBuffer:
                async def append(_self, **_kw: Any) -> None:
                    return None

            class _Item:
                async def create(_self, **kwargs: Any) -> None:
                    conversation_items.append(kwargs)

            class _Conversation:
                item = _Item()

            class _Response:
                async def create(_self, **kwargs: Any) -> None:
                    response_calls.append(kwargs)

                async def cancel(_self, **_kw: Any) -> None:
                    return None

            self.session = _Session()
            self.input_audio_buffer = _InputAudioBuffer()
            self.conversation = _Conversation()
            self.response = _Response()

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def close(self) -> None:
            return None

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class FakeRealtime:
        def connect(self, **_kw: Any) -> FakeConn:
            return FakeConn()

    class FakeClient:
        def __init__(self) -> None:
            self.realtime = FakeRealtime()

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)
    handler.client = FakeClient()

    await handler._run_realtime_session()

    assert len(conversation_items) == 1
    assert conversation_items[0]["item"]["type"] == "function_call_output"
    assert len(response_calls) == 1
    response = response_calls[0]["response"]
    assert response["tool_choice"] == "none"
    assert "Do not immediately retry the same tool" in response["instructions"]


@pytest.mark.asyncio
async def test_second_tool_call_in_same_user_turn_is_ignored(monkeypatch: Any) -> None:
    """Only one user-triggered tool call should be allowed per prompt."""
    response_calls: list[dict[str, Any]] = []
    conversation_items: list[dict[str, Any]] = []
    dispatched_tools: list[str] = []

    async def fake_dispatch_tool_call(tool_name: str, args_json: str, deps: Any) -> dict[str, Any]:
        dispatched_tools.append(tool_name)
        return {"status": f"handled:{tool_name}"}

    monkeypatch.setattr(rt_mod, "dispatch_tool_call", fake_dispatch_tool_call)

    class FakeConn:
        def __init__(self) -> None:
            self._events = iter(
                [
                    SimpleNamespace(
                        type="conversation.item.input_audio_transcription.completed",
                        transcript="Please check the hotel breakfast details.",
                    ),
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        name="do_nothing",
                        arguments="{}",
                        call_id="call_1",
                    ),
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        name="dance",
                        arguments='{"name":"wiggle"}',
                        call_id="call_2",
                    ),
                ]
            )

            class _Session:
                async def update(_self, **_kw: Any) -> None:
                    return None

            class _InputAudioBuffer:
                async def append(_self, **_kw: Any) -> None:
                    return None

            class _Item:
                async def create(_self, **kwargs: Any) -> None:
                    conversation_items.append(kwargs)

            class _Conversation:
                item = _Item()

            class _Response:
                async def create(_self, **kwargs: Any) -> None:
                    response_calls.append(kwargs)

                async def cancel(_self, **_kw: Any) -> None:
                    return None

            self.session = _Session()
            self.input_audio_buffer = _InputAudioBuffer()
            self.conversation = _Conversation()
            self.response = _Response()

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def close(self) -> None:
            return None

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class FakeRealtime:
        def connect(self, **_kw: Any) -> FakeConn:
            return FakeConn()

    class FakeClient:
        def __init__(self) -> None:
            self.realtime = FakeRealtime()

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)
    handler.client = FakeClient()

    await handler._run_realtime_session()

    assert dispatched_tools == ["do_nothing"]
    ignored_outputs = [item for item in conversation_items if item["item"].get("call_id") == "call_2"]
    assert ignored_outputs
    assert "extra_tool_call_after_first" in ignored_outputs[0]["item"]["output"]
    assert any(
        call["response"].get("tool_choice") == "none"
        and "Do not call any more tools for this turn." in call["response"].get("instructions", "")
        for call in response_calls
    )


@pytest.mark.asyncio
async def test_unavailable_tool_for_toolless_profile_is_ignored(monkeypatch: Any) -> None:
    """If a stale or hallucinated tool call appears, Hilton mode should answer without exposing tool errors."""
    original_profile = getattr(app_config, "REACHY_MINI_CUSTOM_PROFILE", None)
    app_config.REACHY_MINI_CUSTOM_PROFILE = "Hilton_surfers_paradise"
    response_calls: list[dict[str, Any]] = []
    conversation_items: list[dict[str, Any]] = []

    async def fake_dispatch_tool_call(tool_name: str, args_json: str, deps: Any) -> dict[str, Any]:
        raise AssertionError(f"dispatch_tool_call should not run for unavailable tool {tool_name!r}")

    monkeypatch.setattr(rt_mod, "dispatch_tool_call", fake_dispatch_tool_call)

    class FakeConn:
        def __init__(self) -> None:
            self._events = iter(
                [
                    SimpleNamespace(
                        type="conversation.item.input_audio_transcription.completed",
                        transcript="Can you check if breakfast is included at Hilton Surfers Paradise?",
                    ),
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        name="perform_idle_behavior",
                        arguments="{}",
                        call_id="call_1",
                    ),
                ]
            )

            class _Session:
                async def update(_self, **_kw: Any) -> None:
                    return None

            class _InputAudioBuffer:
                async def append(_self, **_kw: Any) -> None:
                    return None

            class _Item:
                async def create(_self, **kwargs: Any) -> None:
                    conversation_items.append(kwargs)

            class _Conversation:
                item = _Item()

            class _Response:
                async def create(_self, **kwargs: Any) -> None:
                    response_calls.append(kwargs)

                async def cancel(_self, **_kw: Any) -> None:
                    return None

            self.session = _Session()
            self.input_audio_buffer = _InputAudioBuffer()
            self.conversation = _Conversation()
            self.response = _Response()

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        async def close(self) -> None:
            return None

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class FakeRealtime:
        def connect(self, **_kw: Any) -> FakeConn:
            return FakeConn()

    class FakeClient:
        def __init__(self) -> None:
            self.realtime = FakeRealtime()

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = rt_mod.OpenaiRealtimeHandler(deps)
    handler.client = FakeClient()

    try:
        await handler._run_realtime_session()
    finally:
        app_config.REACHY_MINI_CUSTOM_PROFILE = original_profile

    ignored_outputs = [item for item in conversation_items if item["item"].get("call_id") == "call_1"]
    assert ignored_outputs
    assert "unavailable_tool_for_profile" in ignored_outputs[0]["item"]["output"]
    assert any(
        call["response"].get("tool_choice") == "none"
        and "not available in this profile" in call["response"].get("instructions", "")
        for call in response_calls
    )


@pytest.mark.asyncio
async def test_idle_signal_is_skipped_when_no_tools_are_available(monkeypatch: Any) -> None:
    """Hilton-style tool-less profiles should not trigger idle tool calls at all."""
    original_profile = getattr(app_config, "REACHY_MINI_CUSTOM_PROFILE", None)
    app_config.REACHY_MINI_CUSTOM_PROFILE = "Hilton_surfers_paradise"
    loop = asyncio.get_running_loop()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    deps.movement_manager.is_idle.return_value = True
    try:
        handler = rt_mod.OpenaiRealtimeHandler(deps)
        handler.connection = SimpleNamespace()
        handler.last_activity_time = loop.time() - 30.0
        idle_calls: list[float] = []

        async def fake_wait_for_item(queue: Any) -> None:
            return None

        async def fake_send_idle_signal(idle_duration: float) -> None:
            idle_calls.append(idle_duration)

        monkeypatch.setattr(rt_mod, "wait_for_item", fake_wait_for_item)
        monkeypatch.setattr(handler, "send_idle_signal", fake_send_idle_signal)

        await handler.emit()

        assert handler.is_idle_tool_call is False
        assert idle_calls == []
    finally:
        app_config.REACHY_MINI_CUSTOM_PROFILE = original_profile
