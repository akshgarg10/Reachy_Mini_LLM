"""Tavily web search with a per-run, per-question cache.

The evaluation asks each question ten times. Searching on every one of those would
make 100 calls per run and, worse, let the retrieved context drift between repeats -
so a difference between repeat 1 and repeat 9 could be the search results changing
rather than the model. Instead the first pass over the question bank performs the
searches and the remaining nine reuse them, which keeps the grounding identical across
repeats while still giving each model run its own fresh retrieval.

The cache is keyed by the closest question in the bank rather than by the raw
transcript: speech recognition renders the same question differently from one repeat to
the next ("Surfers Paradise" came back as "Sir First Paradise"), and keying on the
transcript would miss the cache and fire a second search for the same question.
"""

import json
import logging
import difflib
from pathlib import Path

import time
import httpx

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
_MATCH_CUTOFF = 0.55          # below this the transcript is treated as an unknown question


class SearchCache:
    """Per-run store of one search result per question."""

    def __init__(self, path: Path, questions: list[str]) -> None:
        self._path = path
        self._questions = questions
        self._entries: dict[str, dict] = {}
        if path.exists():
            try:
                self._entries = json.loads(path.read_text(encoding="utf-8"))
                logger.info("Web search: reusing %d cached results from %s", len(self._entries), path.name)
            except Exception as e:  # noqa: BLE001 - a corrupt cache must not stop a run
                logger.warning("Web search: could not read cache %s: %s", path, e)

    def key_for(self, transcript: str) -> str:
        """Closest question in the bank, or the transcript itself if nothing matches."""
        if not self._questions:
            return transcript.strip().lower()
        best = difflib.get_close_matches(transcript, self._questions, n=1, cutoff=_MATCH_CUTOFF)
        return best[0] if best else transcript.strip().lower()

    def get(self, key: str) -> str | None:
        entry = self._entries.get(key)
        return entry.get("context") if entry else None

    def put(self, key: str, query: str, context: str) -> None:
        self._entries[key] = {"query": query, "context": context}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._entries, indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.warning("Web search: could not write cache %s: %s", self._path, e)


# One client reused across turns. Building a fresh httpx.AsyncClient per search means a
# new TCP + TLS handshake to a remote API on every turn, which on this link costs several
# hundred milliseconds of pure overhead on the critical path to first audio.
_client: "httpx.AsyncClient | None" = None


async def _get_client(timeout: float) -> httpx.AsyncClient:
    """Return the shared client, creating it on first use inside the running loop."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_keepalive_connections=2, keepalive_expiry=300.0),
        )
    return _client


async def tavily_search(query: str, api_key: str, max_results: int = 4,
                        timeout: float = 12.0) -> str:
    """Return a short plain-text digest of the top results, or "" on any failure.

    Never raises: a search outage should degrade the answer, not drop the turn.
    """
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": True,
    }
    # The caller times this whole coroutine, which bills any event-loop stall to the
    # search. Timing the HTTP round trip separately separates "the API was slow" from
    # "this await was not serviced", which are different problems with different fixes.
    t_enter = time.monotonic()
    try:
        client = await _get_client(timeout)
        t_post = time.monotonic()
        r = await client.post(TAVILY_URL, json=payload)
        http_s = time.monotonic() - t_post
        r.raise_for_status()
        data = r.json()
        logger.info("Tavily timing: http %.2fs | total in-coroutine %.2fs",
                    http_s, time.monotonic() - t_enter)
    except Exception as e:  # noqa: BLE001
        logger.warning("Web search failed for %r: %s", query[:60], e)
        return ""

    lines = []
    if answer := (data.get("answer") or "").strip():
        lines.append(answer)
    for item in (data.get("results") or [])[:max_results]:
        content = (item.get("content") or "").strip().replace("\n", " ")
        if content:
            lines.append(f"- {content[:320]}")
    return "\n".join(lines).strip()
