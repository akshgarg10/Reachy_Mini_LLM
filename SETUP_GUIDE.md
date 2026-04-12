# Setup Guide: Current Reachy Mini Implementation

This guide matches the app’s current hybrid implementation:
- **OpenAI Realtime** for audio input, speech transcription, and TTS
- **Optional local brain** for text generation via `REACHY_MINI_LOCAL_BRAIN_BASE_URL`
- **Optional OpenClaw gateway** wrapper via `REACHY_MINI_OPENCLAW_BASE_URL`
- **Reachy daemon** for robot simulation or real hardware
- **Gradio conversation app** for the UI

---

## Prerequisites

- A working Python virtual environment in `./.venv` created from the repository root
- Your repository checkout in the folder where you are running the app
- `OPENAI_API_KEY` for OpenAI Realtime
- Optional local model server that offers an OpenAI-compatible `/v1/chat/completions` endpoint
- Optional OpenClaw daemon if using OpenClaw as a backend wrapper

---

## 0) Configure `.env`

The repo loads `.env` from the current working directory or any parent directory, so ensure the file exists in the repo root.

Minimal `.env` for OpenAI Realtime only:

```env
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME="gpt-realtime"
REACHY_MINI_CUSTOM_PROFILE=""
```

Hybrid local brain example:

```env
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME="gpt-realtime"
REACHY_MINI_CUSTOM_PROFILE=""
REACHY_MINI_LOCAL_BRAIN_BASE_URL="http://127.0.0.1:8080/v1"
```

Optional system prompt override:

```env
REACHY_MINI_SYSTEM_PROMPT="You are a hotel assistant. Only answer hotel, tourism, trip itinerary, or trip guidance questions. Refuse all other topics."
# or use a file:
REACHY_MINI_SYSTEM_PROMPT_FILE="path/to/system_prompt.txt"
```

## 1) Start the local brain server (optional)

If you are using `REACHY_MINI_LOCAL_BRAIN_BASE_URL`, start a compatible local LLM server first.

Verify the server is reachable

Verify chat completions:

```

If you are not using a local brain, the app still uses OpenAI Realtime for both audio and generation.

---

## 2) Start the Reachy daemon

For headless use:

```bash
cd <repo-root>
source .venv/bin/activate
reachy-mini-daemon --mockup-sim
```

For desktop simulation:

```bash
cd <repo-root>
source .venv/bin/activate
reachy-mini-daemon --sim
```

---

## 3) Start the conversation app

Run the app with Gradio and no camera for most headless setups:

```bash
cd <repo-root>
source .venv/bin/activate
reachy-mini-conversation-app --gradio --debug --no-camera
```

Open the web UI:
- `http://127.0.0.1:7860/`

---

## 4) Validate the app

### Confirm the app is using the expected profile
- `REACHY_MINI_CUSTOM_PROFILE` selects `src/reachy_mini_conversation_app/profiles/<profile>/instructions.txt`
- If unset, the default prompt is loaded from `src/reachy_mini_conversation_app/prompts/default_prompt.txt`

### Confirm local brain usage
- Stop the local brain server and ask a question
- If the app is running in hybrid mode, it should fail or log a local brain error when the brain endpoint is unavailable

### Confirm OpenClaw usage
- If `REACHY_MINI_OPENCLAW_BASE_URL` is set, the app connects to the OpenClaw gateway websocket
- Ensure your OpenClaw identity file exists and the gateway is reachable

---
