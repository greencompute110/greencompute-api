"""How many new accounts may be opened.

Per visitor address: PER_ADDRESS_PER_DAY new accounts in 24 hours. The
address is the website visitor's, passed on by the website server, or the
caller's own when the API can see it.

When the address can't be seen (a host network that shows every caller under
one private address), those sign-ups share one allowance instead:
UNSEEN_PER_HOUR and UNSEEN_PER_DAY in all. Without it, nothing would bound
how many accounts one caller opens there.

Only a sign-up that would create an account counts; signing in to an
existing account never does. Counts are kept in memory (a restart clears
them). A limit of 0 turns that limit off:
GREENCOMPUTE_SIGNUPS_PER_ADDRESS_PER_DAY (default 10),
GREENCOMPUTE_SIGNUPS_UNSEEN_PER_HOUR (10), GREENCOMPUTE_SIGNUPS_UNSEEN_PER_DAY (30).
"""
from __future__ import annotations

import ipaddress
import logging
import math
import os
import time

from greencompute_persistence import FixedWindowRateLimiter

log = logging.getLogger(__name__)

HOUR = 3600
DAY = 24 * HOUR
_ALERT_EVERY_SECONDS = HOUR

_limiter = FixedWindowRateLimiter()
_last_alert_at: float | None = None


class SignupLimited(Exception):
    """Too many new accounts; try again in `retry_after_seconds`."""

    def __init__(self, scope: str, retry_after_seconds: int) -> None:
        super().__init__(scope)
        self.scope = scope
        self.retry_after_seconds = retry_after_seconds


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "") or default))
    except ValueError:
        return default


def visitor_address(value: str | None) -> str | None:
    """`value` as an address that tells visitors apart, else None: a private,
    loopback or otherwise non-public address is the network's, not a visitor's.
    An IPv6 address counts as its /64, which one subscriber holds whole."""
    try:
        ip = ipaddress.ip_address((value or "").strip().split("%", 1)[0])
    except ValueError:
        return None
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global:
        return None
    return str(ip) if ip.version == 4 else str(ipaddress.ip_network((ip, 64), strict=False))


def reset() -> None:
    """Forget every count (tests)."""
    global _limiter, _last_alert_at
    _limiter = FixedWindowRateLimiter()
    _last_alert_at = None


def _spend(namespace: str, key: str, limit: int, window: int, scope: str) -> None:
    if limit <= 0:
        return
    result = _limiter.check(namespace, key, limit=limit, window_seconds=window)
    if not result.allowed:
        retry = max(1, math.ceil(result.reset_at - time.time()))
        _tell_staff(scope, limit, window)
        raise SignupLimited(scope, retry)


def _tell_staff(scope: str, limit: int, window: int) -> None:
    """One alert an hour at most while sign-ups are being refused."""
    global _last_alert_at
    now = time.monotonic()
    if _last_alert_at is not None and now - _last_alert_at < _ALERT_EVERY_SECONDS:
        return
    _last_alert_at = now
    per = "hour" if window == HOUR else "24 hours"
    who = "one address" if scope == "address" else "callers whose address the API can't see"
    try:
        from greencompute_gateway.infrastructure.alerts import send_payment_alert

        send_payment_alert(
            f"New accounts are being refused: {who} reached the limit of {limit} new accounts in {per}. "
            "Existing accounts are not affected."
        )
    except Exception as exc:  # an alert must never fail a sign-up check
        log.warning("sign-up limit alert not sent: %s", type(exc).__name__)


def check_new_account(client_ip: str | None) -> None:
    """Count one new account for `client_ip`; SignupLimited when over."""
    address = visitor_address(client_ip)
    if address is not None:
        _spend("signup_address", address, _limit("GREENCOMPUTE_SIGNUPS_PER_ADDRESS_PER_DAY", 10), DAY, "address")
        return
    _spend("signup_unseen_hour", "all", _limit("GREENCOMPUTE_SIGNUPS_UNSEEN_PER_HOUR", 10), HOUR, "unseen")
    _spend("signup_unseen_day", "all", _limit("GREENCOMPUTE_SIGNUPS_UNSEEN_PER_DAY", 30), DAY, "unseen")
