"""Tests for the local-speech whisper.cpp STT client.

Stubs httpx.AsyncClient so this runs without a live whisper-server and without
the onnxruntime/piper-tts extras installed (stt.py has no ML dependencies).
"""

from typing import Any

import numpy as np
import pytest

import reachy_mini_conversation_app.local_speech.stt as stt_mod
from reachy_mini_conversation_app.local_speech.stt import WhisperClient


class FakeResponse:
    """Stand-in for an httpx.Response."""

    def __init__(self, json_data: dict) -> None:
        """Store the canned JSON body."""
        self._json_data = json_data

    def raise_for_status(self) -> None:
        """No-op: the fake response is always considered successful."""

    def json(self) -> dict:
        """Return the canned JSON body."""
        return self._json_data


class FakeAsyncClient:
    """Stand-in for httpx.AsyncClient that records the last POST and returns a canned response."""

    last_files: Any = None
    last_data: Any = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accept and ignore any constructor args."""

    async def __aenter__(self) -> "FakeAsyncClient":
        """Support use as an async context manager."""
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Support use as an async context manager."""

    async def post(self, url: str, files: Any = None, data: Any = None) -> FakeResponse:
        """Record the request and return a canned transcript response."""
        FakeAsyncClient.last_files = files
        FakeAsyncClient.last_data = data
        return FakeResponse({"text": "hello world"})


@pytest.mark.asyncio
async def test_transcribe_returns_text_from_whisper_server(monkeypatch: Any) -> None:
    """transcribe() should POST a WAV file and return the server's transcript text."""
    monkeypatch.setattr(stt_mod.httpx, "AsyncClient", FakeAsyncClient)

    client = WhisperClient("http://127.0.0.1:8081")
    pcm = np.zeros(1600, dtype=np.int16)

    text = await client.transcribe(pcm)

    assert text == "hello world"
    assert FakeAsyncClient.last_data == {"response_format": "json"}
    assert "file" in FakeAsyncClient.last_files


@pytest.mark.asyncio
async def test_transcribe_strips_whitespace(monkeypatch: Any) -> None:
    """transcribe() should strip leading/trailing whitespace from the server's text."""

    class WhitespaceClient(FakeAsyncClient):
        """Returns a transcript padded with whitespace."""

        async def post(self, url: str, files: Any = None, data: Any = None) -> FakeResponse:
            """Return a whitespace-padded transcript."""
            return FakeResponse({"text": "  hi there  \n"})

    monkeypatch.setattr(stt_mod.httpx, "AsyncClient", WhitespaceClient)

    client = WhisperClient("http://127.0.0.1:8081")
    text = await client.transcribe(np.zeros(1600, dtype=np.int16))

    assert text == "hi there"


@pytest.mark.asyncio
async def test_transcribe_handles_missing_text_field(monkeypatch: Any) -> None:
    """transcribe() should return an empty string if the server response has no text field."""

    class EmptyClient(FakeAsyncClient):
        """Returns a response with no "text" field."""

        async def post(self, url: str, files: Any = None, data: Any = None) -> FakeResponse:
            """Return an empty JSON body."""
            return FakeResponse({})

    monkeypatch.setattr(stt_mod.httpx, "AsyncClient", EmptyClient)

    client = WhisperClient("http://127.0.0.1:8081")
    text = await client.transcribe(np.zeros(1600, dtype=np.int16))

    assert text == ""
