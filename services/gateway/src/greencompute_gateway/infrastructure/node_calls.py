"""How the gateway proves itself to a machine's node agent.

Every call carries its own signed pass: made for one machine, one request
(method, path and body) and a minute. The gateway signs with a private key;
machines hold only the public key. So nothing kept on a machine can be used
to call any machine, and a pass that reaches the wrong party is useless
anywhere else and stops working by itself.

GREENCOMPUTE_NODE_CALL_SIGNING_KEY is the private key (base64, 32 bytes).
While GREENCOMPUTE_INFERENCE_AUTH_SECRET is also set, it travels beside the
pass so a machine that has not been given the public key yet keeps working.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import secrets
import time
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

PREFIX = "gct1."
LIFETIME_SECONDS = 60
HEADER = "X-Agent-Auth"
FALLBACK_HEADER = "X-Agent-Auth-Fallback"

_cached: tuple[str, object] | None = None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _signing_key():
    """The gateway's signing key, or None when none is configured."""
    global _cached
    raw = (os.environ.get("GREENCOMPUTE_NODE_CALL_SIGNING_KEY") or "").strip()
    if not raw:
        return None
    if _cached is not None and _cached[0] == raw:
        return _cached[1]
    try:
        from nacl.signing import SigningKey

        seed = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_", validate=True)
        key = SigningKey(seed)
    except (ImportError, binascii.Error, ValueError, TypeError) as exc:
        log.error("GREENCOMPUTE_NODE_CALL_SIGNING_KEY is not usable (%s); calls to machines are not signed",
                  type(exc).__name__)
        key = None
    _cached = (raw, key)
    return key


def public_key() -> str | None:
    """The public half, as machines are given it (base64)."""
    key = _signing_key()
    return base64.b64encode(bytes(key.verify_key)).decode() if key is not None else None


def audience(url: str) -> str:
    """Which machine a URL addresses: its host and port."""
    return urlsplit(url).netloc.rsplit("@", 1)[-1].lower()


def _selector(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path or "/"
    return f"{path}?{parts.query}" if parts.query else path


def call_pass(method: str, url: str, body: bytes | None = None, *, now: float | None = None) -> str | None:
    """A pass for exactly this request, or None when no key is configured."""
    key = _signing_key()
    if key is None:
        return None
    issued = int(now if now is not None else time.time())
    claims = {
        "aud": audience(url),
        "bh": hashlib.sha256(body or b"").hexdigest(),
        "exp": issued + LIFETIME_SECONDS,
        "iat": issued,
        "m": method.upper(),
        "n": secrets.token_urlsafe(12),
        "p": _selector(url),
    }
    signed = PREFIX + _b64(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode())
    return f"{signed}.{_b64(key.sign(signed.encode()).signature)}"


def auth_headers(method: str, url: str, body: bytes | None = None, *, legacy_secret: str | None = None) -> dict[str, str]:
    """The headers that authenticate one call to a machine."""
    if legacy_secret is None:
        legacy_secret = os.environ.get("GREENCOMPUTE_INFERENCE_AUTH_SECRET") or None
    signed = call_pass(method, url, body)
    if signed is None:
        return {HEADER: legacy_secret} if legacy_secret else {}
    headers = {HEADER: signed}
    if legacy_secret:
        headers[FALLBACK_HEADER] = legacy_secret
    return headers
