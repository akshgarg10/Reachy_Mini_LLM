# Reachy Mini - Fully Local Speech Pipeline - Run Guide

This repo runs a fully local, offline conversation pipeline on the physical Reachy Mini
(wireless version): Silero VAD → whisper.cpp (STT) → local llama.cpp LLM → Piper (TTS),
speaking and listening through the robot's own onboard mic/speaker. No OpenAI, no
browser, no cloud dependency anywhere in the loop.

## One-time setup

### 1. Local LLM (llama.cpp, CUDA)

`-DCMAKE_CUDA_ARCHITECTURES=87` targets the Orin NX's exact GPU (`sm_87`) with a real,
precompiled kernel - **not optional**, see the whisper.cpp warning below.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp-cuda
cd ~/llama.cpp-cuda
export PATH=/usr/local/cuda-12.6/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j$(nproc)
```

Download the model (Llama 3.2 3B Instruct, Q4_K_M GGUF) to `~/models/llama-3b-q4km.gguf`.

### 2. Local STT (whisper.cpp, CUDA)

`-DCMAKE_CUDA_ARCHITECTURES=87` is required here, not just faster: without it, the
default multi-arch build has no precompiled kernel for the Orin's `sm_87` and falls
back to a JIT/kernel-selection path that **hangs indefinitely on the very first
transcription** (0% GPU utilization, process alive but stuck - confirmed, not a
timing fluke). With `=87` explicit, transcription is fast and correct
(~0.4-0.7s per utterance, vs. ~6s on the CPU build):

```bash
git clone https://github.com/ggml-org/whisper.cpp ~/whisper.cpp-cuda
cd ~/whisper.cpp-cuda
export PATH=/usr/local/cuda-12.6/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j$(nproc)
./models/download-ggml-model.sh small.en
```

### 3. Local TTS (Piper voice)

```bash
mkdir -p ~/models/piper
curl -L -o ~/models/piper/en_US-lessac-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
curl -L -o ~/models/piper/en_US-lessac-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

### 4. Python environment

```bash
cd /path/to/Reachy_Mini_LLM
source .venv/bin/activate
pip install -e '.[local_speech]'
```

(The Silero VAD model downloads automatically to
`~/.cache/reachy_mini_conversation_app/` on first run.)

### 5. Robot audio path (private GStreamer 1.28)

The robot streams its own mic/speaker over WebRTC (GStreamer's `webrtcsink`/`webrtcsrc`),
at a protocol version (~1.28) well past what this Jetson's system GStreamer ships
(1.20.3, from JetPack/L4T - not safely upgradable in place, since NVIDIA's own
camera/video plugins are built against it). Fix: a **private, isolated** GStreamer 1.28
build that never touches the system install.

```bash
# Rust toolchain + cargo-c (builds the GStreamer-loadable plugin)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
cargo install cargo-c --locked

# System packages for ICE/nice - the only step that needs sudo
sudo apt-get update && sudo apt-get install -y libnice-dev gstreamer1.0-nice

# Private GStreamer 1.28 core + base/good/bad plugins (~30-40 min compile)
pip install meson ninja
git clone --depth 1 --branch 1.28.0 https://gitlab.freedesktop.org/gstreamer/gstreamer.git ~/gstreamer-1.28-src
cd ~/gstreamer-1.28-src
meson setup build --prefix="$HOME/gstreamer-1.28-priv" --buildtype=release \
  -Dauto_features=auto -Dintrospection=enabled \
  -Dbase=enabled -Dgood=enabled -Dbad=enabled \
  -Dugly=disabled -Dlibav=disabled -Dpython=disabled -Drtsp_server=disabled \
  -Ddevtools=disabled -Dges=disabled -Dgst-examples=disabled \
  -Dtests=disabled -Dexamples=disabled -Ddoc=disabled -Dgtk_doc=disabled \
  -Dlibnice=enabled
ninja -C build -j$(nproc)
ninja -C build install

# gst-plugins-rs's webrtc plugin, built against that private GStreamer, at the tag
# matching the robot's own onboard daemon version (gstreamer-1.28.0) - matters: this
# needs to be the SAME implementation the robot runs, not just "a" WebRTC stack. A
# different implementation (tried Python's aiortc) negotiates signalling/ICE fine but
# fails the DTLS handshake - that pairing is barely tested by either project.
git clone --depth 1 https://gitlab.freedesktop.org/gstreamer/gst-plugins-rs.git ~/gst-plugins-rs
cd ~/gst-plugins-rs
git fetch --depth 1 origin tag gstreamer-1.28.0 && git checkout gstreamer-1.28.0
export PKG_CONFIG_PATH="$HOME/gstreamer-1.28-priv/lib/aarch64-linux-gnu/pkgconfig"
export LD_LIBRARY_PATH="$HOME/gstreamer-1.28-priv/lib/aarch64-linux-gnu"
cargo cbuild -p gst-plugin-webrtc --release
```

Two upstream GStreamer meson bugs needed a local one-line patch each (both in
`docs/meson.build` files under `~/gstreamer-1.28-src/subprojects/*/docs/`, guarding
doc-metadata generation behind `if get_option('doc').disabled(): subdir_done()`, placed
after `plugins_cache_generator` is defined) - already applied in the tree on this
Jetson; only relevant if rebuilding from a fresh clone.

## Running it

Three terminals. The robot's own onboard daemon runs the wireless robot directly -
**don't** run `reachy-mini-daemon` on this machine, there's nothing to start for that.

Find the robot's IP first (Pollen's "Reachy Mini" desktop app shows it under "Reachy
WiFi", or curl a candidate IP - a live robot answers `"state":"running"`):

```bash
curl -s http://<candidate-ip>:8000/api/daemon/status
```

### Terminal 1: local LLM server

`-c 8192` (not 2048) - the tool-calling schemas (dance/move_head/emotions, see below)
add ~3700 tokens to every request; 2048 fails every call with "exceeds the available
context size":

```bash
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
~/llama.cpp-cuda/build/bin/llama-server -m ~/models/llama-3b-q4km.gguf -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

### Terminal 2: local STT server

```bash
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
~/whisper.cpp-cuda/build/bin/whisper-server -m ~/whisper.cpp-cuda/models/ggml-small.en.bin --host 127.0.0.1 --port 8081 -t 4
```

### Terminal 3: the conversation app

```bash
cd /path/to/Reachy_Mini_LLM
source .venv/bin/activate
source scripts/robot_audio_env.sh
reachy-mini-conversation-app --local-speech --debug --robot-host <robot-ip>
# reachy-mini-conversation-app --local-speech --debug --robot-host 10.76.245.58
# reachy-mini-conversation-app --local-speech --debug --robot-host 172.30.175.58

```

No `--gradio`, no browser. `scripts/robot_audio_env.sh` points the process at the
private GStreamer build. Watch this terminal for `Local speech mode started` and
`Audio recording started at 16000 Hz`, and for per-turn timing (STT/LLM/TTS breakdown)
once `--debug` is on - then just talk to Reachy.

On startup the app also wakes the robot up via the daemon's REST API
(`POST /api/move/play/wake_up`) - not the SDK's `robot.wake_up()`, which completes
without error but never actually reaches the motors on this robot.

## Tuning

- **Turn-taking**: `REACHY_MINI_VAD_THRESHOLD` (default `0.5`), `REACHY_MINI_VAD_MIN_SPEECH_MS`
  (default `250`), `REACHY_MINI_VAD_SILENCE_MS` (default `1000`) in `.env` - too short a
  silence window chops sentences into fragments, hurting transcription accuracy.
- **STT accuracy vs. latency**: swap `small.en` for `base.en`/`tiny.en` (faster, less
  accurate) or `medium.en` (slower, more accurate) in the whisper.cpp download/server
  commands.
- **Topic scope**: `REACHY_MINI_SYSTEM_PROMPT` in `.env` scopes Reachy to specific
  topics (currently a hotel-assistant persona) and softly redirects anything else.
  Clear it for no topic scoping at all.

## Tool-calling

Llama 3.2 3B reliably returns structured tool calls through llama-server's standard
OpenAI-compatible API. Reachy can dance, move its head, and play emotions
mid-conversation when it naturally fits - not on every turn. Camera is the one
exception, excluded since this mode has no vision model to back it.
