#!/bin/bash
# Source this before running reachy-mini-conversation-app in headless mode
# against a wireless Reachy Mini's own mic/speaker (--robot-host, no --gradio).
#
# Points the process at the private GStreamer 1.28 build + matching
# gst-plugins-rs webrtc plugin (~/gstreamer-1.28-priv, ~/gst-plugins-rs) instead
# of the system's GStreamer 1.20.3 - built this way so NVIDIA's own camera/video
# plugins on the system GStreamer are never touched. See SETUP_GUIDE.md for how
# these were built and why the system version alone isn't enough.
#
# Usage:
#   source scripts/robot_audio_env.sh
#   reachy-mini-conversation-app --local-speech --debug --robot-host <robot-ip>

export LD_LIBRARY_PATH="$HOME/gstreamer-1.28-priv/lib/aarch64-linux-gnu"
export GST_PLUGIN_SYSTEM_PATH_1_0=""
export GST_PLUGIN_PATH="$HOME/gstreamer-1.28-priv/lib/aarch64-linux-gnu/gstreamer-1.0:$HOME/gst-plugins-rs/target/aarch64-unknown-linux-gnu/release"
export GI_TYPELIB_PATH="$HOME/gstreamer-1.28-priv/lib/aarch64-linux-gnu/girepository-1.0"
