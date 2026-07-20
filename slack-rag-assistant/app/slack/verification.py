# app/slack/verification.py
"""
Slack request verification.
Every request Slack sends to our server is signed
using our Signing Secret.
We MUST verify this before processing any event.
Why this matters:
- Without this, anyone could send fake events to our bot
- Slack requires this for security
- If verification fails we return 403 immediately
How Slack signing works:
1. Slack creates a signature using:
   - Our Signing Secret
   - Request body
   - Current timestamp
2. Slack sends the signature in X-Slack-Signature header
3. We recreate the same signature on our side
4. If they match = genuine Slack request
5. If they dont match = reject immediately
"""
import hmac
import hashlib
import time
from app.middleware.logging import get_logger
logger = get_logger(__name__)
def verify_slack_signature(
    signing_secret: str,
    request_body: bytes,
    timestamp: str,
    signature: str,
) -> bool:
    """
    Verify that a request genuinely came from Slack.
    Args:
        signing_secret : Your app signing secret from api.slack.com
        request_body   : Raw request body as bytes
        timestamp      : X-Slack-Request-Timestamp header value
        signature      : X-Slack-Signature header value
    Returns:
        True  if signature is valid
        False if signature is invalid or request is too old
    """
    # ── Step 1: Reject old requests ──────────────────────────
    # If timestamp is more than 5 minutes old, reject it.
    # This prevents replay attacks where someone captures
    # a valid request and resends it later.
    try:
        current_time = time.time()
        request_time = float(timestamp)
        if abs(current_time - request_time) > 60 * 5:
            logger.warning("Slack request rejected: timestamp too old")
            return False
    except ValueError:
        logger.warning("Slack request rejected: invalid timestamp")
        return False
    # ── Step 2: Build the signature base string ───────────────
    # Slack builds the signature base string like this:
    # "v0:{timestamp}:{raw_body}"
    sig_basestring = f"v0:{timestamp}:{request_body.decode('utf-8')}"
    # ── Step 3: Create our own signature ─────────────────────
    # We use HMAC-SHA256 with our signing secret as the key
    my_signature = (
        "v0="
        + hmac.new(
            signing_secret.encode("utf-8"),
            sig_basestring.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()  # type: ignore[attr-defined]
    )
    # ── Step 4: Compare signatures safely ────────────────────
    # We use hmac.compare_digest instead of == to prevent
    # timing attacks where attackers measure response time
    # to guess the signature one character at a time
    is_valid = hmac.compare_digest(my_signature, signature)
    if not is_valid:
        logger.warning("Slack request rejected: signature mismatch")
    return is_valid