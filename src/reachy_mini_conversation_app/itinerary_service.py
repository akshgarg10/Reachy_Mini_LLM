"""Local itinerary web service and QR display for hotel concierge flows."""

from __future__ import annotations
import html
import json
import time
import socket
import logging
import threading
import webbrowser
import uuid
from typing import Any
from datetime import datetime, timezone
from dataclasses import dataclass

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse


logger = logging.getLogger(__name__)


@dataclass
class ItinerarySnapshot:
    """Current itinerary content shared by the display and phone pages."""

    title: str
    content: str
    source_prompt: str
    updated_at: str
    version: int


@dataclass
class ItineraryRating:
    """A guest satisfaction rating associated with an itinerary answer."""

    id: str
    score: int
    submitted_at: str
    itinerary_version: int
    itinerary_title: str
    source_prompt: str


class ItineraryService:
    """Serve a local QR display and a mobile itinerary page."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        public_base_url: str | None = None,
        open_on_update: bool = False,
    ) -> None:
        """Initialize the service with bind and public QR URL settings."""
        self.host = host
        self.port = port
        self.open_on_update = open_on_update
        self.public_base_url = (public_base_url or self._build_public_base_url()).rstrip("/")
        self.local_base_url = f"http://127.0.0.1:{self.port}"
        self.app = FastAPI(title="Reachy Mini Itinerary")
        self._lock = threading.Lock()
        self._snapshot: ItinerarySnapshot | None = None
        self._ratings: dict[str, ItineraryRating] = {}
        self._version = 0
        self._display_open_attempted = False
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._mount_routes()

    @property
    def phone_url(self) -> str:
        """Return the URL encoded into the QR code."""
        return f"{self.public_base_url}/itinerary/current"

    @property
    def display_url(self) -> str:
        """Return the local HDMI/kiosk display URL."""
        return f"{self.local_base_url}/display"

    def has_itinerary(self) -> bool:
        """Return whether an itinerary has been generated during this run."""
        with self._lock:
            return self._snapshot is not None

    def latest(self) -> dict[str, Any]:
        """Return the current itinerary state as JSON-safe data."""
        with self._lock:
            snapshot = self._snapshot
            rating_summary = self._rating_summary_locked()

        if snapshot is None:
            return {
                "has_itinerary": False,
                "title": "Waiting for an itinerary",
                "content": "",
                "source_prompt": "",
                "updated_at": None,
                "version": self._version,
                "phone_url": self.phone_url,
                "display_url": self.display_url,
                "ratings": rating_summary,
            }

        return {
            "has_itinerary": True,
            "title": snapshot.title,
            "content": snapshot.content,
            "source_prompt": snapshot.source_prompt,
            "updated_at": snapshot.updated_at,
            "version": snapshot.version,
            "phone_url": self.phone_url,
            "display_url": self.display_url,
            "ratings": rating_summary,
        }

    def update_itinerary(self, *, content: str, source_prompt: str) -> ItinerarySnapshot:
        """Store a complete itinerary and make it visible to all pages."""
        clean_content = (content or "").strip()
        if not clean_content:
            clean_content = "The itinerary is being prepared. Please ask Reachy Mini to try again."

        with self._lock:
            self._version += 1
            snapshot = ItinerarySnapshot(
                title=self._extract_title(clean_content),
                content=clean_content,
                source_prompt=(source_prompt or "").strip(),
                updated_at=datetime.now(timezone.utc).isoformat(),
                version=self._version,
            )
            self._snapshot = snapshot

        logger.info("Itinerary updated: version=%s title=%r", snapshot.version, snapshot.title)
        if self.open_on_update and not self._display_open_attempted:
            self.open_display()
        return snapshot

    def submit_rating(
        self,
        *,
        score: int,
        itinerary_version: int | None = None,
        itinerary_title: str | None = None,
    ) -> dict[str, Any]:
        """Store a guest rating for the current or displayed itinerary."""
        if score < 1 or score > 5:
            raise ValueError("score must be an integer from 1 to 5")

        with self._lock:
            snapshot = self._snapshot
            resolved_version = itinerary_version if itinerary_version is not None else (
                snapshot.version if snapshot is not None else self._version
            )
            resolved_title = (itinerary_title or "").strip()
            if not resolved_title and snapshot is not None and snapshot.version == resolved_version:
                resolved_title = snapshot.title
            resolved_prompt = snapshot.source_prompt if snapshot is not None and snapshot.version == resolved_version else ""

            rating = ItineraryRating(
                id=str(uuid.uuid4()),
                score=score,
                submitted_at=datetime.now(timezone.utc).isoformat(),
                itinerary_version=resolved_version,
                itinerary_title=resolved_title,
                source_prompt=resolved_prompt,
            )
            self._ratings[rating.id] = rating

        logger.info(
            "Itinerary rating recorded: id=%s score=%s itinerary_version=%s",
            rating.id,
            rating.score,
            rating.itinerary_version,
        )
        return self._rating_to_dict(rating)

    def ratings(self) -> list[dict[str, Any]]:
        """Return all recorded ratings in insertion order."""
        with self._lock:
            ratings = list(self._ratings.values())
        return [self._rating_to_dict(rating) for rating in ratings]

    def rating_summary(self) -> dict[str, Any]:
        """Return aggregate rating stats for lightweight UI use."""
        with self._lock:
            return self._rating_summary_locked()

    def open_display(self, *, force: bool = False) -> bool:
        """Open the local display page in the default browser."""
        if self._display_open_attempted and not force:
            return False
        self._display_open_attempted = True
        try:
            opened = webbrowser.open_new_tab(self.display_url)
            if not opened:
                logger.warning("Browser did not report opening itinerary display: %s", self.display_url)
            return opened
        except Exception:
            logger.exception("Failed to open itinerary display: %s", self.display_url)
            return False

    def start(self) -> None:
        """Start the local itinerary server in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._run_server, name="itinerary-server", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 3.0
        while self._server is not None and not self._server.started and time.monotonic() < deadline:
            if self._thread is None or not self._thread.is_alive():
                break
            time.sleep(0.05)

        logger.info("Itinerary display: %s", self.display_url)
        logger.info("Itinerary QR target: %s", self.phone_url)

    def stop(self) -> None:
        """Stop the local itinerary server if it is running."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
        self._thread = None
        self._server = None

    def _run_server(self) -> None:
        try:
            if self._server is not None:
                self._server.run()
        except Exception:
            logger.exception("Itinerary server failed")

    def _mount_routes(self) -> None:
        @self.app.get("/", response_class=HTMLResponse)
        def _root() -> HTMLResponse:
            return HTMLResponse(self._redirect_page(self.display_url))

        @self.app.get("/display", response_class=HTMLResponse)
        def _display() -> HTMLResponse:
            return HTMLResponse(self._display_page())

        @self.app.get("/itinerary/current", response_class=HTMLResponse)
        def _itinerary_current() -> HTMLResponse:
            return HTMLResponse(self._itinerary_page())

        @self.app.get("/api/latest")
        def _latest() -> JSONResponse:
            return JSONResponse(self.latest())

        @self.app.get("/api/ratings")
        async def _ratings() -> JSONResponse:
            return JSONResponse({"ratings": self.ratings(), "summary": self.rating_summary()})

        @self.app.post("/api/ratings")
        async def _submit_rating(payload: dict[str, Any]) -> JSONResponse:
            try:
                raw_score = payload.get("score")
                if raw_score is None:
                    raise ValueError("score is required")
                score = int(raw_score)

                raw_version = payload.get("itinerary_version")
                itinerary_version = int(raw_version) if raw_version not in (None, "") else None

                raw_title = payload.get("itinerary_title")
                itinerary_title = str(raw_title) if raw_title is not None else None

                return JSONResponse(
                    self.submit_rating(
                        score=score,
                        itinerary_version=itinerary_version,
                        itinerary_title=itinerary_title,
                    ),
                    status_code=201,
                )
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @self.app.get("/qr.png")
        def _qr_png() -> Response:
            return Response(content=self._qr_png_bytes(self.phone_url), media_type="image/png")

        @self.app.get("/favicon.ico")
        def _favicon() -> Response:
            return Response(status_code=204)

    def _qr_png_bytes(self, value: str) -> bytes:
        encoder = cv2.QRCodeEncoder_create()
        qr = encoder.encode(value)
        if qr.ndim == 3:
            qr = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY)
        qr = np.asarray(qr, dtype=np.uint8)

        # A four-module quiet zone is required by QR readers.
        quiet_zone_modules = 4
        qr = np.pad(
            qr,
            ((quiet_zone_modules, quiet_zone_modules), (quiet_zone_modules, quiet_zone_modules)),
            constant_values=255,
        )
        scale = max(8, 640 // max(qr.shape))
        qr = cv2.resize(qr, (qr.shape[1] * scale, qr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        ok, encoded = cv2.imencode(".png", qr)
        if not ok:
            raise RuntimeError("Failed to encode QR image")
        return encoded.tobytes()

    def _build_public_base_url(self) -> str:
        public_host = self.host
        if public_host in {"0.0.0.0", "::"}:
            public_host = self._guess_lan_ip()
        return f"http://{public_host}:{self.port}"

    @staticmethod
    def _guess_lan_ip() -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("8.8.8.8", 80))
                return str(sock.getsockname()[0])
        except Exception:
            try:
                return socket.gethostbyname(socket.gethostname())
            except Exception:
                return "127.0.0.1"

    @staticmethod
    def _extract_title(content: str) -> str:
        for raw_line in content.splitlines():
            line = raw_line.strip().strip("#").strip()
            if line:
                return line[:80]
        return "Hotel Itinerary"

    @staticmethod
    def _rating_to_dict(rating: ItineraryRating) -> dict[str, Any]:
        return {
            "id": rating.id,
            "score": rating.score,
            "submitted_at": rating.submitted_at,
            "itinerary_version": rating.itinerary_version,
            "itinerary_title": rating.itinerary_title,
            "source_prompt": rating.source_prompt,
        }

    def _rating_summary_locked(self) -> dict[str, Any]:
        scores = [rating.score for rating in self._ratings.values()]
        if not scores:
            return {"count": 0, "average": None}
        average = round(sum(scores) / len(scores), 2)
        return {"count": len(scores), "average": average}

    @staticmethod
    def _redirect_page(target: str) -> str:
        safe_target = html.escape(target, quote=True)
        return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta http-equiv="refresh" content="0; url={safe_target}" />
    <title>Reachy Mini Itinerary</title>
  </head>
  <body>
    <a href="{safe_target}">Open itinerary display</a>
  </body>
</html>"""

    def _display_page(self) -> str:
        state = self.latest()
        has_itinerary = bool(state.get("has_itinerary"))
        title = str(state.get("title") or "Waiting for an itinerary")
        summary = (
            "Scan the QR code to open the latest itinerary. Updates appear on the same page."
            if has_itinerary
            else "Ask Reachy Mini for an itinerary, then scan this code to view it on your phone."
        )
        status = f"Updated v{int(state.get('version') or 0)}" if has_itinerary else "Ready"
        initial_state = self._json_for_script(state)
        return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Reachy Mini Itinerary QR</title>
    <style>
      :root {{
        color-scheme: light;
        --ink: #18211d;
        --muted: #5b665f;
        --line: #d8dfd2;
        --paper: #f7f5ee;
        --accent: #0f766e;
        --accent-soft: #d6eee9;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        min-height: 100vh;
        font-family: Georgia, "Times New Roman", serif;
        color: var(--ink);
        background:
          linear-gradient(120deg, rgba(15, 118, 110, 0.16), transparent 36%),
          linear-gradient(300deg, rgba(176, 84, 35, 0.13), transparent 42%),
          var(--paper);
      }}
      main {{
        min-height: 100vh;
        display: grid;
        grid-template-columns: minmax(320px, 0.95fr) minmax(360px, 1.05fr);
        gap: clamp(28px, 5vw, 72px);
        align-items: center;
        padding: clamp(28px, 5vw, 72px);
      }}
      .qr-panel {{
        display: grid;
        justify-items: center;
        gap: 22px;
      }}
      .qr-wrap {{
        width: min(68vh, 78vw, 620px);
        aspect-ratio: 1;
        padding: clamp(14px, 2.5vw, 26px);
        background: white;
        border: 1px solid var(--line);
        box-shadow: 0 28px 70px rgba(24, 33, 29, 0.16);
      }}
      .qr-wrap img {{
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
      }}
      .kicker {{
        margin: 0 0 18px;
        font-family: Verdana, sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.82rem;
        color: var(--accent);
      }}
      h1 {{
        margin: 0;
        font-size: clamp(2.8rem, 6.2vw, 6.8rem);
        line-height: 0.95;
        font-weight: 500;
        letter-spacing: 0;
      }}
      .summary {{
        margin-top: 30px;
        max-width: 820px;
        font-family: Verdana, sans-serif;
        font-size: clamp(1rem, 1.9vw, 1.45rem);
        line-height: 1.55;
        color: var(--muted);
      }}
      .url {{
        width: min(68vh, 78vw, 620px);
        overflow-wrap: anywhere;
        text-align: center;
        font: 600 clamp(0.82rem, 1.2vw, 1rem) Verdana, sans-serif;
        color: var(--muted);
      }}
      .badge {{
        display: inline-flex;
        align-items: center;
        min-height: 34px;
        padding: 7px 12px;
        border: 1px solid var(--line);
        background: var(--accent-soft);
        font: 700 0.78rem Verdana, sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }}
      @media (max-width: 860px) {{
        main {{
          grid-template-columns: 1fr;
          text-align: center;
        }}
        .qr-panel {{
          order: 2;
        }}
        .summary {{
          margin-left: auto;
          margin-right: auto;
        }}
      }}
    </style>
  </head>
  <body>
    <main>
      <section class="qr-panel" aria-label="Scan QR code">
        <div class="qr-wrap">
          <img src="/qr.png" alt="QR code for the current itinerary" />
        </div>
        <div class="url">{html.escape(self.phone_url)}</div>
      </section>
      <section>
        <p class="kicker">Reachy Mini Concierge</p>
        <h1 id="title">{html.escape(title)}</h1>
        <p id="summary" class="summary">{html.escape(summary)}</p>
        <p><span id="status" class="badge">{html.escape(status)}</span></p>
      </section>
    </main>
    <script>
      const initialState = {initial_state};

      function applyState(data) {{
        const hasItinerary = Boolean(data.has_itinerary);
        document.getElementById('title').textContent = data.title || 'Waiting for an itinerary';
        document.getElementById('summary').textContent = hasItinerary
          ? 'Scan the QR code to open the latest itinerary. Updates appear on the same page.'
          : 'Ask Reachy Mini for an itinerary, then scan this code to view it on your phone.';
        document.getElementById('status').textContent = hasItinerary
          ? `Updated v${{Number(data.version || 0)}}`
          : 'Ready';
      }}

      async function refresh() {{
        try {{
          const response = await fetch('/api/latest', {{ cache: 'no-store' }});
          if (!response.ok) {{
            throw new Error(`Status ${{response.status}}`);
          }}
          const data = await response.json();
          applyState(data);
        }} catch (_error) {{
          // Keep the last rendered state on screen if polling fails temporarily.
        }}
      }}
      applyState(initialState);
      refresh();
      setInterval(refresh, 2000);
    </script>
  </body>
</html>"""

    def _itinerary_page(self) -> str:
        state = self.latest()
        has_itinerary = bool(state.get("has_itinerary"))
        title = str(state.get("title") or ("Waiting for an itinerary" if has_itinerary else "Loading itinerary"))
        content = str(state.get("content") or "Ask Reachy Mini to create an itinerary, then this page will update automatically.")
        meta = (
            f"Updated {self._format_client_timestamp(str(state.get('updated_at') or ''))}"
            if has_itinerary
            else "Waiting for Reachy Mini to prepare your itinerary."
        )
        rating_status = (
            "How satisfied are you with Reachy Mini's itinerary answer?"
            if has_itinerary
            else "Rating becomes available after an itinerary is created."
        )
        initial_state = self._json_for_script(state)
        disabled_attr = "" if has_itinerary else " disabled"
        return """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Reachy Mini Itinerary</title>
    <style>
      :root {
        color-scheme: light;
        --ink: #17211d;
        --muted: #626b64;
        --line: #d8dfd2;
        --paper: #faf8f0;
        --card: #ffffff;
        --accent: #0f766e;
      }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        min-height: 100vh;
        font-family: Georgia, "Times New Roman", serif;
        color: var(--ink);
        background:
          linear-gradient(140deg, rgba(15, 118, 110, 0.13), transparent 34%),
          linear-gradient(320deg, rgba(176, 84, 35, 0.1), transparent 45%),
          var(--paper);
      }
      main {
        width: min(920px, calc(100vw - 32px));
        margin: 0 auto;
        padding: 42px 0 56px;
      }
      .kicker {
        margin: 0 0 12px;
        font-family: Verdana, sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.76rem;
        color: var(--accent);
      }
      h1 {
        margin: 0;
        font-size: clamp(2.1rem, 11vw, 4.8rem);
        line-height: 0.98;
        font-weight: 500;
        letter-spacing: 0;
      }
      .meta {
        margin: 18px 0 28px;
        font: 0.92rem Verdana, sans-serif;
        color: var(--muted);
      }
      article {
        border: 1px solid var(--line);
        background: rgba(255, 255, 255, 0.76);
        padding: clamp(20px, 5vw, 38px);
        box-shadow: 0 18px 48px rgba(24, 33, 29, 0.08);
      }
      #content {
        white-space: pre-wrap;
        font: 1.04rem/1.75 Verdana, sans-serif;
        color: var(--ink);
      }
      .feedback {
        margin-top: 22px;
        border: 1px solid var(--line);
        background: rgba(255, 255, 255, 0.68);
        padding: 18px 20px 20px;
        box-shadow: 0 16px 40px rgba(24, 33, 29, 0.06);
      }
      .feedback h2 {
        margin: 0 0 10px;
        font-size: 1.05rem;
        font-family: Verdana, sans-serif;
      }
      .feedback p {
        margin: 0;
        font: 0.92rem/1.6 Verdana, sans-serif;
        color: var(--muted);
      }
      .rating-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 14px;
      }
      .rating-dot {
        width: 46px;
        height: 46px;
        border-radius: 999px;
        border: 2px solid var(--accent);
        background: transparent;
        color: var(--accent);
        font: 700 0.95rem Verdana, sans-serif;
        cursor: pointer;
        transition: transform 120ms ease, background 120ms ease, color 120ms ease, box-shadow 120ms ease;
      }
      .rating-dot:hover:not(:disabled),
      .rating-dot:focus-visible {
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(15, 118, 110, 0.18);
        outline: none;
      }
      .rating-dot.is-active {
        background: var(--accent);
        color: white;
      }
      .rating-dot:disabled {
        opacity: 0.45;
        cursor: not-allowed;
        box-shadow: none;
      }
      .rating-status {
        margin-top: 12px;
        min-height: 1.5em;
      }
      .rating-status[data-state="error"] {
        color: #9f1239;
      }
      @media (max-width: 560px) {
        main { padding-top: 28px; }
        article { padding: 18px; }
        #content { font-size: 0.98rem; line-height: 1.65; }
      }
    </style>
  </head>
  <body>
    <main>
      <p class="kicker">Reachy Mini Concierge</p>
      <h1 id="title">""" + html.escape(title) + """</h1>
      <p id="meta" class="meta">""" + html.escape(meta) + """</p>
      <article>
        <div id="content">""" + html.escape(content) + """</div>
      </article>
      <section class="feedback" aria-labelledby="feedback-title">
        <h2 id="feedback-title">Rate Reachy Mini's itinerary answer</h2>
        <p>Tap a circle to rate how satisfied you are with this itinerary.</p>
        <div class="rating-row" role="radiogroup" aria-label="Rate from 1 to 5">
          <button class="rating-dot" type="button" data-score="1" aria-label="Rate 1 out of 5" """ + disabled_attr + """>1</button>
          <button class="rating-dot" type="button" data-score="2" aria-label="Rate 2 out of 5" """ + disabled_attr + """>2</button>
          <button class="rating-dot" type="button" data-score="3" aria-label="Rate 3 out of 5" """ + disabled_attr + """>3</button>
          <button class="rating-dot" type="button" data-score="4" aria-label="Rate 4 out of 5" """ + disabled_attr + """>4</button>
          <button class="rating-dot" type="button" data-score="5" aria-label="Rate 5 out of 5" """ + disabled_attr + """>5</button>
        </div>
        <p id="rating-status" class="rating-status">""" + html.escape(rating_status) + """</p>
      </section>
    </main>
    <script>
      const initialState = """ + initial_state + """;
      let currentVersion = Number(initialState.version || 0);
      let currentTitle = initialState.title || '';
      let currentHasItinerary = Boolean(initialState.has_itinerary);
      const ratingButtons = Array.from(document.querySelectorAll('.rating-dot'));

      function formatDate(value) {
        if (!value) return '';
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return '';
        return date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
      }

      function setRatingEnabled(enabled) {
        for (const button of ratingButtons) {
          button.disabled = !enabled;
        }
      }

      function setActiveRating(score) {
        for (const button of ratingButtons) {
          button.classList.toggle('is-active', Number(button.dataset.score) === score);
        }
      }

      function setRatingStatus(message, state = 'idle') {
        const node = document.getElementById('rating-status');
        node.textContent = message;
        node.dataset.state = state;
      }

      function applyState(data) {
        currentVersion = Number(data.version || 0);
        currentTitle = data.title || '';
        currentHasItinerary = Boolean(data.has_itinerary);
        document.getElementById('title').textContent = data.title || 'Waiting for an itinerary';
        document.getElementById('content').textContent = data.content
          || 'Ask Reachy Mini to create an itinerary, then this page will update automatically.';
        document.getElementById('meta').textContent = data.has_itinerary
          ? `Updated ${formatDate(data.updated_at)}`
          : 'Waiting for Reachy Mini to prepare your itinerary.';
        setRatingEnabled(currentHasItinerary);
      }

      async function submitRating(score) {
        if (!currentHasItinerary) {
          setRatingStatus('Rating becomes available after an itinerary is created.', 'error');
          return;
        }

        try {
          const response = await fetch('/api/ratings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              score,
              itinerary_version: currentVersion,
              itinerary_title: currentTitle,
            }),
          });
          const data = await response.json();
          if (!response.ok) {
            throw new Error(data.detail || 'Could not save your rating.');
          }

          setActiveRating(score);
          setRatingStatus(`Thanks. Saved your ${score}/5 rating with ID ${data.id}.`, 'ok');
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Could not save your rating.';
          setRatingStatus(message, 'error');
        }
      }

      for (const button of ratingButtons) {
        button.addEventListener('click', () => submitRating(Number(button.dataset.score)));
      }

      async function refresh() {
        try {
          const response = await fetch('/api/latest', { cache: 'no-store' });
          if (!response.ok) {
            throw new Error(`Status ${response.status}`);
          }
          const data = await response.json();
          const previousVersion = currentVersion;
          applyState(data);
          if (!currentHasItinerary) {
            setActiveRating(0);
            setRatingStatus('Rating becomes available after an itinerary is created.');
          } else if (currentVersion !== previousVersion) {
            setActiveRating(0);
            setRatingStatus('How satisfied are you with Reachy Mini\'s itinerary answer?');
          }
        } catch (error) {
          if (!currentHasItinerary) {
            const message = error instanceof Error ? error.message : 'Could not refresh the itinerary yet.';
            document.getElementById('meta').textContent = `Checking for the latest version... (${message})`;
          }
        }
      }
      applyState(initialState);
      if (!currentHasItinerary) {
        setActiveRating(0);
        setRatingStatus('Rating becomes available after an itinerary is created.');
      } else {
        setRatingStatus('How satisfied are you with Reachy Mini\'s itinerary answer?');
      }
      refresh();
      setInterval(refresh, 2000);
    </script>
  </body>
</html>"""

    @staticmethod
    def _json_for_script(data: dict[str, Any]) -> str:
        """Serialize JSON safely for inline script embedding."""
        return json.dumps(data).replace("</", "<\\/")

    @staticmethod
    def _format_client_timestamp(value: str) -> str:
        """Best-effort human formatting for server-rendered timestamps."""
        if not value:
            return ""
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
        return parsed.strftime("%b %d, %Y, %I:%M %p")
