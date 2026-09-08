# Project History

Short log of the key decisions made building the fully-local Reachy Mini speech
pipeline - what changed, and why. Not a full diff log; see git history for that.

| Date | Area | Before | After | Why |
|---|---|---|---|---|
| 2026-08-24 | Pipeline | OpenAI Realtime (STT/TTS) + local LLM (hybrid mode) | Fully local: Silero VAD → whisper.cpp → local LLM → Piper TTS (`--local-speech`) | Drop OpenAI/cloud dependency entirely |
| 2026-08-24 | LLM | Llama 3.2 1B | Llama 3.2 3B Instruct (Q4_K_M) | Noticeably better reply quality/coherence |
| 2026-08-24 | STT | whisper `base.en` | whisper `small.en` | `base.en` recognition wasn't reliable on real speech |
| 2026-08-26 | Compute (LLM) | llama.cpp on CPU | llama.cpp CUDA build (`~/llama.cpp-cuda`, `-ngl 99`) | ~2.2x faster token generation, ~1.8x faster prompt processing |
| 2026-08-26 | Robot audio | Browser mic/speaker (`--gradio` + `--robot-host`) | Robot's own onboard mic/speaker, headless | Real deployment path - audio never touched the robot itself before |
| 2026-08-26 | Robot audio (impl.) | Tried pure-Python `aiortc` client | Private/isolated GStreamer 1.28 + `gst-plugins-rs` webrtc plugin, matched to the robot's own protocol version | `aiortc` negotiated signalling/ICE fine but failed the DTLS handshake - that pairing is barely tested by either project; matching GStreamer implementations on both ends fixed it immediately |
| 2026-08-26 | Wake-up | SDK's `robot.wake_up()` (WebSocket task-queue) | Daemon REST API directly (`POST /api/move/play/wake_up`) | SDK call completed without error but never reached the motors on this robot |
| 2026-08-26 | Tool-calling | Conversation-only in `--local-speech` mode | dance/move_head/emotion tool-calling via llama-server's OpenAI-compatible API | Llama 3.2 3B returns structured tool calls reliably; camera excluded (no vision model in this mode) |
| 2026-08-26 | LLM context | `-c 2048` | `-c 8192` | Tool schemas alone are ~3700 tokens - every call failed "exceeds context size" at 2048 |
| 2026-09-02 | Compute (STT) | whisper.cpp on CPU (~6s/utterance) | whisper.cpp CUDA build, `-DCMAKE_CUDA_ARCHITECTURES=87` (~0.4-0.7s/utterance) | STT was the largest share of turn latency (6s of a 9.6s turn). Without `=87` explicit, the default multi-arch build has no precompiled kernel for the Orin's `sm_87` and hangs indefinitely on the first transcription (0% GPU util, confirmed not just slow) |
| 2026-09-02 | Prompt | Base local-speech prompt | Added explicit "no stage directions" + "stay warm regardless" rules | Live testing surfaced `*action*`-style text read aloud literally by TTS, and tone drifting sarcastic/irritated over a conversation |
