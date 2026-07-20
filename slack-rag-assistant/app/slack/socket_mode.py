# app/slack/socket_mode.py
"""
Slack Socket Mode runner.
Socket Mode lets the bot receive events via a persistent WebSocket
connection to Slack — no public URL or ngrok required.
This module is launched as a background asyncio task from main.py.
"""
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
from app.slack.events import create_slack_app
from app.config import get_settings
from app.middleware.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def start_socket_mode() -> None:
    """
    Connect to Slack via Socket Mode and start listening for events.
    Runs indefinitely until the process exits.
    """
    if not settings.slack_app_token:
        logger.error("❌ Cannot start Socket Mode — SLACK_APP_TOKEN is not set")
        return

    slack_app = create_slack_app()
    handler = AsyncSocketModeHandler(slack_app, settings.slack_app_token)

    logger.info("🔌 Socket Mode handler connecting to Slack...")
    logger.info("✅ Connecting to Slack via WebSocket...")
    await handler.start_async()
