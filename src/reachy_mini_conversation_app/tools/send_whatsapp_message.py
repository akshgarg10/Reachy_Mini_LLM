import asyncio
import json
import logging
import re
import shutil
import subprocess
import sys
from typing import Any, Dict

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies

logger = logging.getLogger(__name__)

PHONE_RE = re.compile(r"^\+\d{8,15}$")


def _normalize_phone(phone: str) -> str:
    if not isinstance(phone, str):
        raise ValueError("phone must be a string")

    normalized = re.sub(r"[^\d+]", "", phone.strip())
    if normalized.startswith("00"):
        normalized = "+" + normalized[2:]
    if not normalized.startswith("+"):
        normalized = "+" + normalized

    if not PHONE_RE.match(normalized):
        raise ValueError(
            "phone must be in E.164 format, for example +15551234567"
        )
    return normalized


def _openclaw_command() -> list[str]:
    openclaw_path = shutil.which("openclaw")
    if openclaw_path:
        return [openclaw_path]
    return [sys.executable, "-m", "openclaw"]


class SendWhatsAppMessage(Tool):
    """Send a WhatsApp text message to a phone number via OpenClaw."""

    name = "send_whatsapp_message"
    description = "Send a WhatsApp text message to a phone number using the OpenClaw gateway."
    parameters_schema = {
        "type": "object",
        "properties": {
            "phone": {
                "type": "string",
                "description": "Recipient phone number in E.164 format, e.g. +15551234567.",
            },
            "message": {
                "type": "string",
                "description": "Text message to send to the WhatsApp recipient.",
            },
            "account": {
                "type": "string",
                "description": "Optional OpenClaw WhatsApp account ID if multiple accounts are configured.",
            },
            "channel": {
                "type": "string",
                "description": "Optional OpenClaw channel name; defaults to WhatsApp.",
            },
        },
        "required": ["phone", "message"],
        "additionalProperties": False,
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        phone = kwargs.get("phone")
        message = kwargs.get("message")
        account = kwargs.get("account")
        channel = kwargs.get("channel") or getattr(
            config, "REACHY_MINI_OPENCLAW_WHATSAPP_CHANNEL", "whatsapp"
        )

        if not isinstance(phone, str) or not phone.strip():
            return {"error": "phone is required and must be a non-empty string"}
        if not isinstance(message, str) or not message.strip():
            return {"error": "message is required and must be a non-empty string"}
        if not isinstance(channel, str) or not channel.strip():
            channel = "whatsapp"

        try:
            normalized_phone = _normalize_phone(phone)
        except ValueError as exc:
            return {"error": str(exc)}

        command = _openclaw_command() + [
            "message",
            "send",
            "--channel",
            channel,
            "--target",
            normalized_phone,
            "-m",
            message,
            "--json",
        ]
        if account:
            command.extend(["--account", str(account)])

        def _run_openclaw() -> subprocess.CompletedProcess:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )

        try:
            result = await asyncio.to_thread(_run_openclaw)
        except FileNotFoundError as exc:
            return {"error": f"OpenClaw CLI not found: {exc}. Ensure openclaw is installed and on PATH."}
        except subprocess.TimeoutExpired:
            return {"error": "OpenClaw message send timed out"}
        except OSError as exc:
            return {"error": f"Failed to execute OpenClaw: {exc}"}

        if result.returncode != 0:
            stderr = result.stderr.strip()
            stdout = result.stdout.strip()
            return {
                "error": "OpenClaw message send failed",
                "details": stderr or stdout,
            }

        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            return {"message": result.stdout.strip()}
