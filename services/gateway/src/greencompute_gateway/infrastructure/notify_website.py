"""Payment emails for users: a payment was added to their balance, or a
payment review was received or resolved. The gateway credits payments but the
email templates live in the website (greencompute-ui lib/billing-emails.ts),
so the gateway tells the website what happened and the website renders and
sends the email (POST /api/internal/notify).

- WEBSITE_NOTIFY_URL: where to post (default
  https://www.green-compute.com/api/internal/notify)
- GREENCOMPUTE_PROVISION_SECRET: the secret the website already uses to call
  the gateway, sent as X-Provision-Secret. Unset = no emails.
- GREENCOMPUTE_PAYMENT_EMAILS_ENABLED (default true): kill switch

Best-effort, like alerts.py: called only after a credit has committed, and
the user lookup and the POST run on a background thread with a short timeout
and one retry. A failure is logged (event type and HTTP status only, never
the address) and never reaches the credit. Each event carries an event_id the
website sends at most one email for, so the retry can't send it twice.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4

from greencompute_persistence import session_scope
from greencompute_persistence.orm import UserORM

log = logging.getLogger(__name__)

DEFAULT_NOTIFY_URL = "https://www.green-compute.com/api/internal/notify"
_TIMEOUT_SECONDS = 5.0
_RETRY_DELAY_SECONDS = 2.0


def _enabled() -> bool:
    flag = (os.environ.get("GREENCOMPUTE_PAYMENT_EMAILS_ENABLED") or "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def notify_user(session_factory, user_id: str, kind: str, fields: dict, *, event_id: str | None = None) -> None:
    """Email `user_id` about `kind` (payment_received, review_received,
    review_resolved) through the website, in the background. Never raises."""
    try:
        secret = (os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip()
        if not secret or not _enabled() or not user_id:
            return
        url = (os.environ.get("WEBSITE_NOTIFY_URL") or "").strip() or DEFAULT_NOTIFY_URL
        body = {"type": kind, "event_id": event_id or f"{kind}:{uuid4().hex}", **fields}
        threading.Thread(
            target=_send, args=(session_factory, user_id, body, url, secret), daemon=True, name="payment-email"
        ).start()
    except Exception as exc:  # never let an email reach the credit
        log.warning("payment email (%s) not sent: %s", kind, type(exc).__name__)


def notify_support(text: str) -> None:
    """Email a payment alert (an unmatched payment, a billing-monitor finding,
    the daily summary) to the support inbox through the website, in the
    background. Never raises."""
    try:
        secret = (os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip()
        if not secret or not _enabled() or not text:
            return
        url = (os.environ.get("WEBSITE_NOTIFY_URL") or "").strip() or DEFAULT_NOTIFY_URL
        data = json.dumps({"type": "ops_alert", "event_id": f"ops_alert:{uuid4().hex}", "text": text[:4000]}).encode()
        threading.Thread(target=_send_support, args=(url, secret, data), daemon=True, name="support-alert").start()
    except Exception as exc:
        log.warning("support alert not sent: %s", type(exc).__name__)


def _send_support(url: str, secret: str, data: bytes) -> None:
    for attempt in (1, 2):
        status = _post(url, secret, data)
        if status is not None and status < 500:
            if status >= 300:
                log.warning("support alert refused by the website: HTTP %s", status)
            return
        if attempt == 1:
            time.sleep(_RETRY_DELAY_SECONDS)
    log.warning("support alert not sent: website unreachable")


def _recipient(session_factory, user_id: str) -> tuple[str, str | None] | None:
    """(email, name) to write to, or None for an account without an email
    address or one that was deleted (anonymised to "deleted-<id>")."""
    with session_scope(session_factory) as session:
        user = session.get(UserORM, user_id)
        if user is None:
            return None
        email = (user.email or "").strip()
        if not email or (user.username or "").startswith("deleted-"):
            return None
        return email, (user.display_name or user.username or "").strip() or None


def _send(session_factory, user_id: str, body: dict, url: str, secret: str) -> None:
    kind = body["type"]
    try:
        recipient = _recipient(session_factory, user_id)
    except Exception as exc:
        log.warning("payment email (%s) not sent: user lookup failed (%s)", kind, type(exc).__name__)
        return
    if recipient is None:
        return
    data = json.dumps({**body, "to": recipient[0], "name": recipient[1]}).encode()
    status = None
    for attempt in (1, 2):
        status = _post(url, secret, data)
        if status is not None and status < 500:
            if status >= 300:
                log.warning("payment email (%s) refused by the website: HTTP %s", kind, status)
            return
        if attempt == 1:
            time.sleep(_RETRY_DELAY_SECONDS)
    log.warning("payment email (%s) not sent: website unreachable (%s)", kind, status or "no response")


def _post(url: str, secret: str, data: bytes) -> int | None:
    """POST to the website; the HTTP status, or None when it can't be reached."""
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Provision-Secret": secret,
            # Hosts' firewalls often refuse urllib's default "Python-urllib/x.y".
            "User-Agent": "GreenCompute-Gateway/1.0 (payment emails)",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_SECONDS) as resp:  # noqa: S310
            resp.read()
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception as exc:
        # The body carries the user's address, so log the error kind only.
        log.info("payment email post failed: %s", type(exc).__name__)
        return None


def email_user_now(session_factory, user_id: str, kind: str, fields: dict) -> tuple[bool, str | None]:
    """Email `user_id` about `kind` through the website and wait for its
    answer: (sent, why not). For a sender that has to know, such as one that
    stops when the mail service's quota is used up. A try the website never
    answered is repeated under the same event id, so nothing is sent twice.
    Never raises."""
    try:
        secret = (os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip()
        if not secret or not _enabled():
            return False, "email is off"
        recipient = _recipient(session_factory, user_id)
        if recipient is None:
            return False, "no email address"
        url = (os.environ.get("WEBSITE_NOTIFY_URL") or "").strip() or DEFAULT_NOTIFY_URL
        data = json.dumps({"type": kind, "event_id": f"{kind}:{uuid4().hex}", **fields,
                           "to": recipient[0], "name": recipient[1]}).encode()
        why: str | None = "website unreachable"
        for attempt in (1, 2):
            status, answer = _ask(url, secret, data)
            if status is not None and status < 500:
                if status >= 300:
                    return False, f"website HTTP {status}"
                if answer.get("sent") or answer.get("duplicate"):
                    return True, None
                reason = answer.get("reason") or (
                    f"HTTP {answer['provider_status']}" if answer.get("provider_status") else None)
                return False, str(reason)[:80] if reason else "not sent"
            why = f"website HTTP {status}" if status else "website unreachable"
            if attempt == 1:
                time.sleep(_RETRY_DELAY_SECONDS)
        return False, why
    except Exception as exc:  # noqa: BLE001
        log.warning("email (%s) not sent: %s", kind, type(exc).__name__)
        return False, "not sent"


def _ask(url: str, secret: str, data: bytes) -> tuple[int | None, dict]:
    """POST to the website: (HTTP status, its JSON answer); (None, {}) when
    it can't be reached."""
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json", "X-Provision-Secret": secret,
                 "User-Agent": "GreenCompute-Gateway/1.0 (account emails)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            raw = resp.read()
            try:
                answer = json.loads(raw or b"{}")
            except ValueError:
                answer = {}
            return resp.status, answer if isinstance(answer, dict) else {}
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except Exception as exc:  # noqa: BLE001
        log.info("account email post failed: %s", type(exc).__name__)
        return None, {}
