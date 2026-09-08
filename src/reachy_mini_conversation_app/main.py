"""Entrypoint for the Reachy Mini conversation app."""

import os
import sys
import time
import asyncio
import argparse
import threading
from typing import Any, Dict, List, Optional

import httpx
import gradio as gr
from fastapi import FastAPI
from fastrtc import Stream
from gradio.utils import get_space

from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini_conversation_app.utils import (
    parse_args,
    setup_logger,
    handle_vision_stuff,
    log_connection_troubleshooting,
)


def update_chatbot(chatbot: List[Dict[str, Any]], response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Update the chatbot with AdditionalOutputs."""
    chatbot.append(response)
    return chatbot


def main() -> None:
    """Entrypoint for the Reachy Mini conversation app."""
    args, _ = parse_args()
    run(args)


def run(
    args: argparse.Namespace,
    robot: ReachyMini = None,
    app_stop_event: Optional[threading.Event] = None,
    settings_app: Optional[FastAPI] = None,
    instance_path: Optional[str] = None,
) -> None:
    """Run the Reachy Mini conversation app."""
    # Putting these dependencies here makes the dashboard faster to load when the conversation app is installed
    from reachy_mini_conversation_app.moves import MovementManager
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.openai_realtime import OpenaiRealtimeHandler
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
    from reachy_mini_conversation_app.audio.head_wobbler import HeadWobbler

    logger = setup_logger(args.debug)
    logger.info("Starting Reachy Mini Conversation App")

    if args.no_camera and args.head_tracker is not None:
        logger.warning(
            "Head tracking disabled: --no-camera flag is set. "
            "Remove --no-camera to enable head tracking."
        )

    if args.local_speech:
        missing = [
            name
            for name, value in (
                ("REACHY_MINI_LOCAL_BRAIN_BASE_URL", config.REACHY_MINI_LOCAL_BRAIN_BASE_URL),
                ("REACHY_MINI_PIPER_MODEL_PATH", config.REACHY_MINI_PIPER_MODEL_PATH),
            )
            if not value
        ]
        if missing:
            logger.error(
                "--local-speech requires the following env vars to be set (no OpenAI fallback in this mode): %s",
                ", ".join(missing),
            )
            sys.exit(1)

    if robot is None:
        try:
            robot_kwargs = {}
            if args.robot_name is not None:
                robot_kwargs["robot_name"] = args.robot_name
            if args.robot_host is not None:
                robot_kwargs["host"] = args.robot_host
                robot_kwargs["connection_mode"] = "network"
                if args.gradio:
                    # --gradio mode streams audio through the browser's mic/speaker
                    # (fastrtc), not the robot's own hardware, so media can be skipped
                    # entirely here - only the motor-control channel is needed.
                    robot_kwargs["media_backend"] = "no_media"
                else:
                    # Headless mode drives the robot's own mic/speaker directly via
                    # robot.media, which for a wireless robot means real GStreamer
                    # WebRTC (requires the private GStreamer 1.28 build + matching
                    # gst-plugins-rs webrtc plugin - see SETUP_GUIDE.md).
                    robot_kwargs["media_backend"] = "default_no_video"
            elif args.no_camera:
                # Prevent Reachy SDK from initializing camera hardware/backends.
                # The SDK treats any media_backend containing "no_video" as audio-only.
                robot_kwargs["media_backend"] = "default_no_video"

            logger.info("Initializing ReachyMini (SDK will auto-detect appropriate backend)")
            robot = ReachyMini(**robot_kwargs)

        except TimeoutError as e:
            logger.error(
                "Connection timeout: Failed to connect to Reachy Mini daemon. "
                f"Details: {e}"
            )
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except ConnectionError as e:
            logger.error(
                "Connection failed: Unable to establish connection to Reachy Mini. "
                f"Details: {e}"
            )
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except Exception as e:
            logger.error(
                f"Unexpected error during robot initialization: {type(e).__name__}: {e}"
            )
            logger.error("Please check your configuration and try again.")
            sys.exit(1)

    # Check if running in simulation mode without --gradio
    status = robot.client.get_status()
    simulation_enabled = False
    try:
        # Newer SDKs return a typed DaemonStatus object
        simulation_enabled = bool(getattr(status, "simulation_enabled", False))
    except Exception:
        simulation_enabled = False
    if not simulation_enabled:
        try:
            # Backward-compatible: older SDKs may return a dict-like object
            simulation_enabled = bool(status["simulation_enabled"])  # type: ignore[index]
        except Exception:
            simulation_enabled = False

    if simulation_enabled and not args.gradio:
        logger.error(
            "Simulation mode requires Gradio interface. Please use --gradio flag when running in simulation mode."
        )
        robot.client.disconnect()
        sys.exit(1)

    # The robot's own daemon only runs its wake-up-on-start cycle once, when the
    # daemon itself boots - not on every client (re)connection, which is what this is.
    # Without an explicit wake-up here Reachy just stays in whatever pose it was last
    # left in (folded/resting) every time this app is (re)started.
    #
    # Deliberately NOT robot.wake_up() - that goes through the SDK's WebSocket
    # task-queue (send_task_request/wait_for_task_completion), which completed
    # without error but never actually reached the motors on this robot (confirmed:
    # backend_status stayed ready=false/last_alive=null throughout, and nothing moved).
    # The daemon's own REST API (POST /api/move/play/wake_up - same endpoint the
    # daemon's dashboard buttons use) reached the motors immediately in testing, so
    # that's the path used here instead.
    daemon_host = args.robot_host or "127.0.0.1"
    try:
        with httpx.Client(timeout=5.0) as http_client:
            http_client.post(f"http://{daemon_host}:8000/api/motors/set_mode/enabled")
            http_client.post(f"http://{daemon_host}:8000/api/move/play/wake_up")
    except Exception as e:
        logger.warning(f"Wake-up via daemon REST API failed, continuing anyway: {type(e).__name__}: {e}")

    camera_worker, _, vision_manager = handle_vision_stuff(args, robot)

    movement_manager = MovementManager(
        current_robot=robot,
        camera_worker=camera_worker,
    )

    head_wobbler = HeadWobbler(set_speech_offsets=movement_manager.set_speech_offsets)

    current_file_path = os.path.dirname(os.path.abspath(__file__))
    logger.debug(f"Current file absolute path: {current_file_path}")
    chatbot = gr.Chatbot(
        type="messages",
        resizable=True,
        avatar_images=(
            os.path.join(current_file_path, "images", "user_avatar.png"),
            os.path.join(current_file_path, "images", "reachymini_avatar.png"),
        ),
    )
    logger.debug(f"Chatbot avatar images: {chatbot.avatar_images}")

    if args.local_speech:
        from reachy_mini_conversation_app.local_speech.handler import LocalSpeechHandler

        handler = LocalSpeechHandler(
            reachy_mini=robot,
            movement_manager=movement_manager,
            head_wobbler=head_wobbler,
            instance_path=instance_path,
        )
    else:
        deps = ToolDependencies(
            reachy_mini=robot,
            movement_manager=movement_manager,
            camera_worker=camera_worker,
            vision_manager=vision_manager,
            head_wobbler=head_wobbler,
        )
        handler = OpenaiRealtimeHandler(
            deps,
            gradio_mode=args.gradio,
            instance_path=instance_path,
        )

    stream_manager: gr.Blocks | LocalStream | None = None

    if args.gradio:
        additional_inputs = [chatbot]
        personality_ui = None
        if not args.local_speech:
            api_key_textbox = gr.Textbox(
                label="OPENAI API Key",
                type="password",
                value=os.getenv("OPENAI_API_KEY") if not get_space() else "",
            )

            from reachy_mini_conversation_app.gradio_personality import PersonalityUI

            personality_ui = PersonalityUI()
            personality_ui.create_components()
            additional_inputs += [api_key_textbox, *personality_ui.additional_inputs_ordered()]

        stream = Stream(
            handler=handler,
            mode="send-receive",
            modality="audio",
            additional_inputs=additional_inputs,
            additional_outputs=[chatbot],
            additional_outputs_handler=update_chatbot,
            ui_args={"title": "Talk with Reachy Mini"},
        )
        stream_manager = stream.ui
        if not settings_app:
            app = FastAPI()
        else:
            app = settings_app

        if personality_ui is not None:
            personality_ui.wire_events(handler, stream_manager)

        app = gr.mount_gradio_app(app, stream.ui, path="/")
    else:
        # In headless mode, wire settings_app + instance_path to console LocalStream
        stream_manager = LocalStream(
            handler,
            robot,
            settings_app=settings_app,
            instance_path=instance_path,
        )

    # Each async service → its own thread/loop
    movement_manager.start()
    head_wobbler.start()
    if camera_worker:
        camera_worker.start()
    if vision_manager:
        vision_manager.start()

    def poll_stop_event() -> None:
        """Poll the stop event to allow graceful shutdown."""
        if app_stop_event is not None:
            app_stop_event.wait()

        logger.info("App stop event detected, shutting down...")
        try:
            stream_manager.close()
        except Exception as e:
            logger.error(f"Error while closing stream manager: {e}")

    if app_stop_event:
        threading.Thread(target=poll_stop_event, daemon=True).start()

    try:
        stream_manager.launch()
    except KeyboardInterrupt:
        logger.info("Keyboard interruption in main thread... closing server.")
    finally:
        movement_manager.stop()
        head_wobbler.stop()
        if camera_worker:
            camera_worker.stop()
        if vision_manager:
            vision_manager.stop()

        # Ensure media is explicitly closed before disconnecting
        try:
            robot.media.close()
        except Exception as e:
            logger.debug(f"Error closing media during shutdown: {e}")

        # prevent connection to keep alive some threads
        robot.client.disconnect()
        time.sleep(1)
        logger.info("Shutdown complete.")


class ReachyMiniConversationApp(ReachyMiniApp):  # type: ignore[misc]
    """Reachy Mini Apps entry point for the conversation app."""

    custom_app_url = "http://0.0.0.0:7860/"
    dont_start_webserver = False

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the Reachy Mini conversation app."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        args, _ = parse_args()

        # is_wireless = reachy_mini.client.get_status()["wireless_version"]
        # args.head_tracker = None if is_wireless else "mediapipe"

        instance_path = self._get_instance_path().parent
        run(
            args,
            robot=reachy_mini,
            app_stop_event=stop_event,
            settings_app=self.settings_app,
            instance_path=instance_path,
        )


if __name__ == "__main__":
    app = ReachyMiniConversationApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
