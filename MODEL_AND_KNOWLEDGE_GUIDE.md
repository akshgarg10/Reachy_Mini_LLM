# Model, Architecture, and Adding Custom Knowledge

This guide explains the current Reachy Mini architecture, how prompts and profiles are loaded, and how to add custom knowledge.

## 🤖 Current Model Setup

### Primary Model
- **Default model**: `gpt-realtime`
- Configured by `MODEL_NAME` in `.env`
- Used for OpenAI Realtime audio sessions, including speech transcription and TTS

### Hybrid Local Brain
- Optional hybrid mode uses a local LLM server for text generation while still using OpenAI Realtime for audio I/O.
- Enable it by setting:
  - `REACHY_MINI_LOCAL_BRAIN_BASE_URL=http://127.0.0.1:8080/v1`
  - `REACHY_MINI_LOCAL_BRAIN_MODEL=your_model_name_here`
- The local brain must expose an OpenAI-compatible `/v1/chat/completions` endpoint.

### Optional OpenClaw Wrapper
- If `REACHY_MINI_OPENCLAW_BASE_URL` is set, the app uses the OpenClaw gateway websocket as a wrapper for the local brain.
- Configure:
  - `REACHY_MINI_OPENCLAW_BASE_URL`
  - `REACHY_MINI_OPENCLAW_AGENT`
  - `REACHY_MINI_OPENCLAW_SESSION_KEY`
  - `REACHY_MINI_OPENCLAW_IDENTITY_PATH`
  - `REACHY_MINI_OPENCLAW_TOKEN` or `REACHY_MINI_OPENCLAW_PASSWORD`
- The wrapper connects to OpenClaw and sends chat messages to the configured agent.

### Smart Routing
- The app supports simple/complex model routing via:
  - `SIMPLE_MODEL`
  - `COMPLEX_MODEL`
  - `ENABLE_SMART_ROUTING`
- When enabled, the app may choose a faster model for short queries and a more capable model for complex queries.

### Vision
- Default vision uses the OpenAI realtime vision capability when the camera tool is enabled.
- Optional local vision model can be configured with `LOCAL_VISION_MODEL` and `--local-vision`.

## 🧠 Prompt and Profile Loading

### System prompt layer
- `REACHY_MINI_SYSTEM_PROMPT` is loaded from `.env` and prepended to the selected profile instructions.
- If set, it is treated as a strict, highest-priority rule layer.
- `REACHY_MINI_SYSTEM_PROMPT_FILE` can load the prompt from a file path.

### Profile selection
- `REACHY_MINI_CUSTOM_PROFILE` selects a profile folder under `src/reachy_mini_conversation_app/profiles/`.
- If unset, the app loads the default prompt from `src/reachy_mini_conversation_app/prompts/default_prompt.txt`.
- If the selected profile is missing or lacks `instructions.txt`, the app exits with an error.

### Instruction expansion
- `instructions.txt` may contain placeholders like `[filename]`.
- These are expanded from `src/reachy_mini_conversation_app/prompts/`.
- Example: `[identities/witty_identity]` loads `src/reachy_mini_conversation_app/prompts/identities/witty_identity.txt`.

### Voice selection
- Profiles may include `voice.txt` to override the default voice.
- If absent, the default voice is `cedar`.

### Tools and behavior
- Each profile may define `tools.txt` to list allowed tools.
- If a custom profile does not include `tools.txt`, the app falls back to the default profile tools.
- Use `tools.txt` to restrict movement and emotion tools so the assistant stays focused on text answers.

## 🔄 Architecture Flow

1. User speaks into the microphone.
2. OpenAI Realtime transcribes speech with `gpt-4o-transcribe`.
3. The app constructs session instructions from:
   - optional system prompt layer
   - selected profile `instructions.txt`
   - expanded `[filename]` content
4. The selected brain backend generates a response:
   - direct OpenAI realtime generation if no local brain is configured
   - local brain server if `REACHY_MINI_LOCAL_BRAIN_BASE_URL` is configured
   - OpenClaw gateway if `REACHY_MINI_OPENCLAW_BASE_URL` is configured
5. The response is converted to audio and played back.
6. If the model triggers a tool call, the app executes it and may follow up with spoken output.

## 📂 Key Files

- `src/reachy_mini_conversation_app/config.py` — environment loading and config defaults
- `src/reachy_mini_conversation_app/prompts.py` — profile loading and prompt expansion
- `src/reachy_mini_conversation_app/openai_realtime.py` — realtime audio and brain integration
- `src/reachy_mini_conversation_app/tools/core_tools.py` — tool dispatch and profile tool loading
- `src/reachy_mini_conversation_app/profiles/<profile>/instructions.txt` — profile-specific knowledge and behavior
- `src/reachy_mini_conversation_app/profiles/<profile>/tools.txt` — allowed tools for each profile
- `src/reachy_mini_conversation_app/prompts/` — shared prompt snippets and identity files

## 📚 Adding Custom Knowledge

### Option 1: Add knowledge directly to the profile

Edit `src/reachy_mini_conversation_app/profiles/<profile>/instructions.txt` and add your facts at the top.

Example:

```text
## HOTEL KNOWLEDGE BASE
- Check-in time: 2:00 PM
- Check-out time: 11:00 AM
- Breakfast: 6:30 AM to 10:00 AM in the dining area
- Extra towels, pillows, and blankets: available on request at no extra cost
- Front desk is open 24 hours for guest assistance

## BEHAVIOR
Answer questions about the hotel directly and clearly.
Do not make up details or hallucinate hotel policies.
If the guest asks about something not listed, say "I’m not sure; please ask the front desk."
```

### Option 2: Use modular prompt files

Create a file under `src/reachy_mini_conversation_app/prompts/`:

```text
## HOTEL KNOWLEDGE
- Standard check-in: 2:00 PM
- Standard check-out: 11:00 AM
- Extra towels and blankets: available on request
```

Then include it in the profile:

```text
[hotel_knowledge]

[identities/witty_identity]

When asked about the hotel, answer using the knowledge above.
If the answer is not in the knowledge base, say "I’m not sure; please ask the front desk."
```

### Option 3: Create a new custom profile

1. Create a folder:
   - `src/reachy_mini_conversation_app/profiles/my_profile`
2. Add `instructions.txt` and `tools.txt`.
3. Set `REACHY_MINI_CUSTOM_PROFILE=my_profile` in `.env`.

## ✅ Best Practices for Knowledge Prompts

- Use clear headings: `##`, `###`
- Keep facts short and factual
- Avoid vague or speculative statements
- Add explicit refusal behavior for out-of-scope questions
- Test by asking direct questions and verifying answers

## 📝 Example: Hotel Knowledge Instructions

```text
## HOTEL KNOWLEDGE BASE
- Check-in time: 2:00 PM
- Check-out time: 11:00 AM
- Breakfast: 6:30 AM to 10:00 AM in the dining area
- Extra towels, pillows, and blankets: available on request at no extra cost
- Front desk is open 24 hours for guest assistance

## BEHAVIOR
Answer questions about the hotel directly and clearly.
Do not make up details or hallucinate hotel policies.
If the guest asks about something not listed, say "I’m not sure; please ask the front desk."
```

## 🧩 How Prompts Are Loaded

1. `REACHY_MINI_CUSTOM_PROFILE` chooses the profile folder
2. `instructions.txt` is read from that folder
3. Any `[filename]` entries are expanded from `src/reachy_mini_conversation_app/prompts/`
4. Optional system prompt is prepended in a strict rule layer
5. The full combined prompt is sent to the model

## 🔒 Scope and Hallucination Control

- Use `REACHY_MINI_SYSTEM_PROMPT` to enforce the desired scope
- Include explicit instructions in `instructions.txt` to avoid hallucination
- Add a fallback statement like:
  - `If the information is not in the facts above, say "I’m not sure; please ask the front desk."`


