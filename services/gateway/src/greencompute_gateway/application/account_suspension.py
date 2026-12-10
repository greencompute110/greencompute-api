"""Suspending an account: staff close its access to the API.

A suspended account's API keys, and requests signed with its wallet, are
refused with 403 `account_suspended`, and its wallets can't sign in. Nothing
is deleted: the balance, keys and history stay, and lifting the suspension
gives the access back. Rentals already running are not stopped by this;
staff end them separately.

`users.suspended_at` holds it. Requests are checked against a copy of the
suspended ids kept in memory and reloaded every CACHE_SECONDS: a suspension
made in this process applies at once, one made elsewhere within that time.
If the list can't be read, the last one read stays in force until it can.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import UTC, datetime

from greencompute_persistence import session_scope
from greencompute_persistence.orm import DeploymentORM, UserORM
from sqlalchemy import func, select

logger = logging.getLogger(__name__)

CACHE_SECONDS = 30.0
SUPPORT = "support@green-compute.com"
MESSAGE = f"This account is suspended. Contact {SUPPORT}."
MAX_REASON_CHARS = 255
# Addresses no mail reaches (reserved and test domains): never written to.
_NOT_REAL = re.compile(r"@(?:.*\.)?(?:example\.(?:com|org|net)|test\.com|localhost)$|\.(?:invalid|test|example|local)$")
#: Deployment states that still hold a machine.
_LIVE_STATES = ("pending", "scheduled", "pulling", "starting", "ready", "draining", "suspended")

_lock = threading.Lock()
_ids: frozenset[str] = frozenset()
_loaded_at: float | None = None


def forget() -> None:
    """Drop the in-memory copy, so the next check reads the database."""
    global _loaded_at
    with _lock:
        _loaded_at = None


def _suspended_ids(session_factory) -> frozenset[str]:
    global _ids, _loaded_at
    now = time.monotonic()
    with _lock:
        if _loaded_at is not None and now - _loaded_at < CACHE_SECONDS:
            return _ids
    try:
        with session_scope(session_factory) as session:
            ids = frozenset(session.scalars(select(UserORM.user_id).where(UserORM.suspended_at.is_not(None))))
    except Exception:  # noqa: BLE001 - a failed read must not refuse every request
        logger.exception("could not read the suspended accounts; keeping the last list")
        with _lock:
            _loaded_at = now
            return _ids
    with _lock:
        _ids, _loaded_at = ids, now
    return ids


def is_suspended(session_factory, user_id: str | None) -> bool:
    return bool(user_id) and user_id in _suspended_ids(session_factory)


def _iso(value: datetime | None) -> str | None:
    """UTC ISO time; a stored time read back without a zone is UTC."""
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _out(user: UserORM, *, changed: bool, running: int) -> dict:
    return {
        "user_id": user.user_id,
        "suspended": user.suspended_at is not None,
        "suspended_at": _iso(user.suspended_at),
        "suspended_reason": user.suspended_reason,
        "emailed_at": _iso(user.suspended_notified_at),
        "changed": changed,
        "has_email": bool((user.email or "").strip()) and not _NOT_REAL.search((user.email or "").strip().lower()),
        "running_deployments": running,
    }


def _running(session, user_id: str) -> int:
    return int(session.scalar(
        select(func.count()).select_from(DeploymentORM)
        .where(DeploymentORM.owner_user_id == user_id, DeploymentORM.state.in_(_LIVE_STATES))
    ) or 0)


def suspend(session_factory, user_id: str, reason: str | None = None) -> dict | None:
    """Suspend the account (None: no such account). Suspending one that is
    already suspended changes nothing, its first date and reason included."""
    with session_scope(session_factory) as session:
        user = session.get(UserORM, user_id)
        if user is None:
            return None
        changed = user.suspended_at is None
        if changed:
            user.suspended_at = datetime.now(UTC)
            user.suspended_reason = (reason or "").strip()[:MAX_REASON_CHARS] or None
        out = _out(user, changed=changed, running=_running(session, user_id))
    forget()
    return out


def unsuspend(session_factory, user_id: str) -> dict | None:
    """Lift the suspension (None: no such account)."""
    with session_scope(session_factory) as session:
        user = session.get(UserORM, user_id)
        if user is None:
            return None
        changed = user.suspended_at is not None
        user.suspended_at = None
        user.suspended_reason = None
        user.suspended_notified_at = None
        out = _out(user, changed=changed, running=_running(session, user_id))
    forget()
    return out


def mark_emailed(session_factory, user_id: str) -> str | None:
    """Note that a suspended account was emailed about it: the time, or None
    when the account isn't suspended."""
    with session_scope(session_factory) as session:
        user = session.get(UserORM, user_id)
        if user is None or user.suspended_at is None:
            return None
        user.suspended_notified_at = user.suspended_notified_at or datetime.now(UTC)
        return _iso(user.suspended_notified_at)


def suspensions(session_factory) -> dict[str, dict]:
    """user_id -> {suspended_at, suspended_reason, suspended_emailed_at} for
    every suspended account, for the staff account list."""
    with session_scope(session_factory) as session:
        rows = session.execute(
            select(UserORM.user_id, UserORM.suspended_at, UserORM.suspended_reason, UserORM.suspended_notified_at)
            .where(UserORM.suspended_at.is_not(None))
        ).all()
    return {r.user_id: {"suspended_at": _iso(r.suspended_at), "suspended_reason": r.suspended_reason,
                        "suspended_emailed_at": _iso(r.suspended_notified_at)}
            for r in rows}
