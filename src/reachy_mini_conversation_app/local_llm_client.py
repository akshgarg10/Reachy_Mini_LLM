"""Shared client for calling a local OpenAI-compatible chat completions endpoint."""

import json
from typing import Any, AsyncIterator, Optional

import httpx


async def call_chat_completions(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float = 60.0,
    temperature: float = 0.4,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint and return the reply text."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()

    try:
        text = data["choices"][0]["message"]["content"]
    except Exception as e:
        raise RuntimeError(f"Unexpected local brain response shape: {data}") from e

    return (text or "").strip()


async def stream_chat_completions(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float = 60.0,
    temperature: float = 0.4,
) -> AsyncIterator[str]:
    """Stream an OpenAI-compatible /chat/completions response, yielding text deltas as they arrive."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0]["delta"].get("content")
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta


async def stream_chat_completions_events(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    timeout: float = 60.0,
    temperature: float = 0.4,
) -> AsyncIterator[dict[str, Any]]:
    """Stream raw per-chunk events (content and/or tool_calls deltas), for callers that
    need to branch on tool calls rather than just concatenating text (see
    stream_chat_completions above for the plain-text-only case).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    choice = chunk["choices"][0]
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                yield {"delta": choice.get("delta") or {}, "finish_reason": choice.get("finish_reason")}
