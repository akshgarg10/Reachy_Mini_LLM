# Reachy Mini Conversation App - Run Guide

Run the app in separate terminals.

## Terminal 1: Start the daemon

### Simulation

```bash
cd /path/to/Reachy_Mini_LLM
source .venv/bin/activate
reachy-mini-daemon --mockup-sim --headless
```

### Physical robot

```bash
cd /path/to/Reachy_Mini_LLM
source .venv/bin/activate
reachy-mini-daemon
```

## Terminal 2: Start the local model

```bash
cd /path/to/llama.cpp
./build/bin/llama-server -m /path/to/models/llama-1b-q4km.gguf -ngl 0 -c 2048 --host 127.0.0.1 --port 8080
```

## Terminal 3: Start the conversation app

```bash
cd /path/to/Reachy_Mini_LLM
source .venv/bin/activate
REACHY_MINI_LOCAL_BRAIN_BASE_URL=http://127.0.0.1:8080/v1 reachy-mini-conversation-app --gradio --itinerary-open-on-update
```

Then open `http://127.0.0.1:7860/`.

The itinerary QR display is served locally at `http://127.0.0.1:8765/display`.
With `--itinerary-open-on-update`, Chromium opens that display when the first
guest itinerary is generated. Use `--itinerary-display` instead if you want the
display open immediately on startup. Reachy Mini updates the QR target at
`http://<ai-computer-lan-ip>:8765/itinerary/current`.
