# Reachy Mini Conversation App - Setup and Running Guide

This guide explains how to run the Reachy Mini Conversation App with the daemon in two separate terminals.

## Prerequisites

1. ✅ Python 3.10+ installed
2. ✅ Virtual environment created and activated
3. ✅ Dependencies installed (`pip install -e .`)
4. ✅ `.env` file created with your `OPENAI_API_KEY`
5. ✅ Reachy Mini SDK installed (comes with dependencies)

## Quick Start

### Terminal 1: Start the Daemon

The daemon is required for the conversation app to connect to the robot (or simulation).

#### For Simulation Mode (No Physical Robot)

```powershell
# Navigate to project directory
cd "C:\Users\akshk\Desktop\Reachy Mini Conversation Github\reachy_mini_conversation_app"

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

**Alternative: Full MuJoCo Simulation** (requires MuJoCo installation):
```powershell
reachy-mini-daemon --sim
```

#### For Physical Robot

```powershell
# Navigate to project directory
cd "C:\Users\akshk\Desktop\Reachy Mini Conversation Github\reachy_mini_conversation_app"

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start daemon (auto-detects physical robot)
reachy-mini-daemon
```

**With custom robot name:**
```powershell
reachy-mini-daemon --robot-name my_robot
```

### Terminal 2: Start the Conversation App

Once the daemon is running in Terminal 1, start the conversation app in a **new terminal window**:

```powershell
# Navigate to project directory
cd "C:\Users\akshk\Desktop\Reachy Mini Conversation Github\reachy_mini_conversation_app"

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start conversation app with Gradio web interface
reachy-mini-conversation-app --gradio
```

**Other useful options:**
```powershell
# With face tracking (requires mediapipe_vision extra)
reachy-mini-conversation-app --gradio --head-tracker mediapipe

# Without camera (audio-only)
reachy-mini-conversation-app --gradio --no-camera

# With debug logging
reachy-mini-conversation-app --gradio --debug
```

## Accessing the App

Once both terminals are running:

1. Open your web browser
2. Navigate to: **http://127.0.0.1:7860/**
3. You should see the Gradio interface

## Important Notes

### API Key Setup

- The app will read `OPENAI_API_KEY` from your `.env` file
- If the key is missing from `.env`, you can enter it directly in the Gradio UI textbox
- Make sure your API key is valid and has credits

### Order of Operations

1. **Always start Terminal 1 (daemon) first**
2. Wait for the daemon to fully initialize
3. Then start Terminal 2 (conversation app)
4. If you get connection errors, restart both in order

### Stopping the Services

- **Terminal 1 (Daemon)**: Press `Ctrl+C` to stop
- **Terminal 2 (App)**: Press `Ctrl+C` to stop
- Always stop Terminal 2 first, then Terminal 1

## Troubleshooting

### Connection Timeout Error

If you see:
```
TimeoutError: Timeout while waiting for connection with the server.
```

**Solution:**
1. Make sure Terminal 1 (daemon) is running
2. Restart the daemon: Stop it (`Ctrl+C`) and start it again
3. Wait a few seconds for it to initialize
4. Then restart Terminal 2 (conversation app)

### API Key Not Working

**Symptoms:**
- App starts but doesn't respond to voice input
- Logs show "API key not provided via textbox"

**Solution:**
1. Check your `.env` file has `OPENAI_API_KEY=your-key-here`
2. Or enter the API key in the Gradio UI textbox at http://127.0.0.1:7860/
3. Restart the conversation app after adding the key

### Audio Issues

**Symptoms:**
- No audio input/output
- Warnings about "No Reachy Mini Audio USB device found"

**Solution:**
- This is normal if you don't have a physical robot
- The app will use your default system audio devices
- Make sure your microphone is working and not muted

### MuJoCo Required Error

**Symptoms:**
- Error when using `--sim` flag

**Solution:**
- Use `--mockup-sim` instead (no MuJoCo required)
- Or install MuJoCo: `pip install mujoco`

## Complete Example Workflow

### Step-by-Step for First Time Setup

1. **Open Terminal 1:**
   ```powershell
   cd "C:\Users\akshk\Desktop\Reachy Mini Conversation Github\reachy_mini_conversation_app"
   .\.venv\Scripts\Activate.ps1
   reachy-mini-daemon --mockup-sim --headless
   ```
   Wait for it to start (you'll see connection messages)

2. **Open Terminal 2 (new window):**
   ```powershell
   cd "C:\Users\akshk\Desktop\Reachy Mini Conversation Github\reachy_mini_conversation_app"
   .\.venv\Scripts\Activate.ps1
   reachy-mini-conversation-app --gradio
   ```
   Wait for "Running on local URL: http://127.0.0.1:7860"

3. **Open Browser:**
   - Go to http://127.0.0.1:7860/
   - Enter your OpenAI API key if prompted
   - Start talking!

## Daemon Options Reference

| Option | Description |
|--------|-------------|
| `--mockup-sim` | Mockup simulation (no MuJoCo) |
| `--sim` | Full MuJoCo simulation |
| `--headless` | Run without GUI |
| `--robot-name NAME` | Custom robot name |
| `--log-level DEBUG` | Debug logging |

## Conversation App Options Reference

| Option | Description |
|--------|-------------|
| `--gradio` | Launch web UI (required for simulation) |
| `--head-tracker {yolo,mediapipe}` | Enable face tracking |
| `--no-camera` | Disable camera (audio-only) |
| `--local-vision` | Use local vision model |
| `--debug` | Enable debug logging |
| `--robot-name NAME` | Match daemon's robot name |

## Need Help?

- Check the main [README.md](README.md) for more details
- Review terminal logs for error messages
- Ensure both services are running before testing
- Make sure your OpenAI API key is valid and has credits

---

**Last Updated:** Based on working setup with mockup simulation mode

