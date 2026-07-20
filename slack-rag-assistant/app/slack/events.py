# app/slack/events.py
import re
from typing import Any

from slack_bolt.async_app import AsyncApp

from app.config import get_settings
from app.llm.chain import generate_answer
from app.middleware.logging import get_logger
from app.rag.pipeline import get_vectorstore

logger = get_logger(__name__)
settings = get_settings()

_GREETINGS = {
    "hi", "hello", "hey", "hiya", "howdy", "sup", "yo",
    "good morning", "good afternoon", "good evening",
    "hi there", "hello there", "hey there",
}


def _is_greeting(text: str) -> bool:
    """Return True if the message is a simple greeting with no real question."""
    return text.strip().lower().rstrip("!.,?") in _GREETINGS


def create_slack_app() -> AsyncApp:
    """Create and configure the Slack Bolt async app with event handlers."""
    app = AsyncApp(
        token=settings.slack_bot_token,
        signing_secret=settings.slack_signing_secret,
    )

    @app.event("app_mention")
    async def handle_mention(event: dict, say: Any) -> None:
        """Handle @mention events in channels."""
        user_id: str = event.get("user") or "unknown"
        text: str = event.get("text", "")
        thread_ts: str = event.get("thread_ts") or event.get("ts") or ""

        # Strip the bot mention tag from the message
        clean_text: str = re.sub(r"<@[A-Z0-9]+>", "", text).strip()
        if not clean_text or _is_greeting(clean_text):
            await say(
                text="Hi! Ask me anything about your company documents. Try asking about IT support, HR policies, expenses, onboarding, or data privacy.",
                thread_ts=thread_ts,
            )
            return

        vectorstore = get_vectorstore()
        if vectorstore is None:
            await say(
                text="No documents loaded yet. Please add documents to the documents/ folder and restart.",
                thread_ts=thread_ts,
            )
            return

        try:
            result = generate_answer(vectorstore=vectorstore, question=clean_text)
            answer: str = str(result["answer"])
            sources: list = list(result["sources"])  # type: ignore[arg-type]
            response_text = answer
            if sources:
                response_text += f"\n\nSources: {', '.join(sources)}"
            await say(text=response_text, thread_ts=thread_ts)
            logger.info(f"RAG reply sent to {user_id}")
        except Exception as e:
            logger.error(f"RAG error: {e}")
            await say(
                text="Sorry, I encountered an error. Please try again.",
                thread_ts=thread_ts,
            )

    @app.event("message")
    async def handle_message(event: dict, say: Any) -> None:
        """Handle direct messages sent to the bot."""
        # Ignore bot messages and message subtypes (edits, deletions, etc.)
        if event.get("bot_id"):
            return
        if event.get("subtype"):
            return

        user_id: str = event.get("user") or "unknown"
        text: str = event.get("text", "")
        if not text.strip():
            return

        logger.info(f"Message from {user_id}: {text}")

        # Greetings get a helpful welcome reply — no RAG needed
        if _is_greeting(text):
            await say(
                text="Hi! Ask me anything about your company documents. Try asking about IT support, HR policies, expenses, onboarding, or data privacy."
            )
            return

        vectorstore = get_vectorstore()
        if vectorstore is None:
            await say(
                text="No documents loaded yet. Please add documents to the documents/ folder and restart."
            )
            return

        try:
            result = generate_answer(vectorstore=vectorstore, question=text)
            answer: str = str(result["answer"])
            sources: list = list(result["sources"])  # type: ignore[arg-type]
            response_text = answer
            if sources:
                response_text += f"\n\nSources: {', '.join(sources)}"
            await say(text=response_text)
            logger.info(f"RAG reply sent to {user_id}")
        except Exception as e:
            logger.error(f"RAG error: {e}")
            await say(text="Sorry, I encountered an error. Please try again.")

    @app.error
    async def handle_errors(error: Exception, body: dict) -> None:
        """Global Slack error handler."""
        logger.error(f"Slack error: {error}")
        logger.error(f"Request body: {body}")

    return app
