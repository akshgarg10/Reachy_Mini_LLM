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
reachy-mini-conversation-app --gradio
```

Then open `http://127.0.0.1:7860/`.
