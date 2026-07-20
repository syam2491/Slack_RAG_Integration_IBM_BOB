# app/middleware/logging.py
import logging
import time
from typing import Callable

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# Configure root logger once at import time
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("slack_rag")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request: method, path, status code, and response time."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable,
    ) -> Response:
        start_time = time.time()
        response: Response = await call_next(request)
        duration_ms = round((time.time() - start_time) * 1000, 2)
        logger.info(
            "%s %s -> %s [%sms]",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger for use anywhere in the app.

    Usage:
        from app.middleware.logging import get_logger
        logger = get_logger(__name__)
    """
    return logging.getLogger(name)
