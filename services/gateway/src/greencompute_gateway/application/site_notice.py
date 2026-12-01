"""The site notice: one short line the owner puts on the website while
something is in progress (asked for on 1 December 2026, while miners and
GPUs are re-onboarded after the on-chain changes): shown in a red box on the
network report, the revenue page, the capacity page, the dashboard and the
rental page.

It is a switch and a text, kept in key_value_state, so it goes up, changes
and comes down from the admin page without a deploy. The public only ever
gets the text while it is switched on.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select

from greencompute_persistence import session_scope
from greencompute_persistence.orm import KeyValueStateORM, UserORM

log = logging.getLogger(__name__)

KEY = "site:notice"
MAX_LENGTH = 400
# The owner's wording, tidied. "GPU providers" is the site's word for miners.
DEFAULT_TEXT = ("Following recent on-chain updates, we are re-onboarding GPU providers. "
                "If the GPUs you need are fully rented, more capacity will be available shortly.")


class NoticeError(ValueError):
    """A change that can't be made as asked; the message says why."""


def get(session_factory) -> dict:
    """The notice as staff see it: the switch, the text and when it changed."""
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, KEY)
        stored = {}
        if row is not None and row.value:
            try:
                stored = json.loads(row.value)
            except ValueError:
                stored = {}
        updated = row.updated_at if row is not None else None
    text = stored.get("text") if isinstance(stored.get("text"), str) and stored.get("text").strip() else DEFAULT_TEXT
    return {"enabled": bool(stored.get("enabled")), "text": text,
            "updated_at": updated.isoformat() if updated else None}


def public(session_factory) -> dict:
    """What anyone gets: the text only while the notice is on."""
    notice = get(session_factory)
    return {"enabled": True, "text": notice["text"]} if notice["enabled"] else {"enabled": False, "text": ""}


def update(session_factory, changes: dict) -> dict:
    """{"enabled": true | false, "text": "…"}; either may be left out."""
    current = get(session_factory)
    for key in changes or {}:
        if key not in ("enabled", "text"):
            raise NoticeError(f"unknown field {key!r}; choose from ['enabled', 'text']")
    enabled, text = current["enabled"], current["text"]
    if "enabled" in (changes or {}):
        if not isinstance(changes["enabled"], bool):
            raise NoticeError("enabled must be true or false")
        enabled = changes["enabled"]
    if "text" in (changes or {}):
        if not isinstance(changes["text"], str):
            raise NoticeError("text must be a string")
        text = " ".join(changes["text"].split())  # one line, single spaces
        if not text:
            raise NoticeError("text can't be empty; switch the notice off instead")
        if len(text) > MAX_LENGTH:
            raise NoticeError(f"text is too long (at most {MAX_LENGTH} characters)")
        if any(ord(ch) < 32 for ch in text):
            raise NoticeError("text can't hold control characters")
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, KEY) or KeyValueStateORM(key=KEY)
        row.value = json.dumps({"enabled": enabled, "text": text})
        row.updated_at = datetime.now(UTC)
        session.add(row)
    return get(session_factory)


# --- the notice by email, to every account -------------------------------------------
#
# Asked for with the notice itself: the same text, once, to every account that
# has an email address. The email is built and sent by the website (it holds
# the templates and the mail key), one request per recipient, as for the
# payment emails (infrastructure/notify_website.py). A send is a "campaign":
# its progress is kept in key_value_state, each recipient is sent at most once
# per campaign (the website refuses a repeated event id, and the ids already
# sent are remembered here), and a second campaign with the same text within a
# week is refused unless asked for again on purpose.

EMAIL_KEY = "site:notice:email"
EMAIL_SUBJECT = "Green Compute: capacity update"
SECONDS_BETWEEN_EMAILS = 0.7
SAME_TEXT_WAIT_DAYS = 7
# Addresses nobody reads: our own test accounts.
_NOT_REAL = re.compile(r"@(?:.*\.)?(?:example\.(?:com|org|net)|test\.com|localhost)$|\.(?:invalid|test|example|local)$")
_running = threading.Lock()


def recipients(session_factory) -> list[dict]:
    """Every account to write to: it has an email address, it wasn't
    deleted, and the address isn't a test one. One entry per address."""
    with session_scope(session_factory) as session:
        rows = session.execute(select(
            UserORM.user_id, UserORM.email, UserORM.username, UserORM.display_name, UserORM.profile_metadata,
        ).order_by(UserORM.created_at, UserORM.user_id)).all()
    out, seen = [], set()
    for user_id, email, username, display_name, meta in rows:
        address = (email or "").strip()
        key = address.lower()
        if not address or "@" not in address or key in seen:
            continue
        if (username or "").startswith("deleted-") or (meta or {}).get("deleted_at"):
            continue
        if _NOT_REAL.search(key):
            continue
        seen.add(key)
        out.append({"user_id": user_id, "email": address,
                    "name": (display_name or username or "").strip() or None})
    return out


def _state(session_factory) -> dict:
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, EMAIL_KEY)
        try:
            return json.loads(row.value) if row is not None and row.value else {}
        except ValueError:
            return {}


def _save_state(session_factory, state: dict) -> None:
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, EMAIL_KEY) or KeyValueStateORM(key=EMAIL_KEY)
        row.value = json.dumps(state)
        row.updated_at = datetime.now(UTC)
        session.add(row)


def email_status(session_factory) -> dict:
    """How many accounts would be written to now, and the last send."""
    state = _state(session_factory)
    last = {k: v for k, v in state.items() if k != "sent_ids"} if state else None
    return {"recipients": len(recipients(session_factory)), "subject": EMAIL_SUBJECT, "last": last,
            "configured": bool((os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip())}


def _post(event: dict) -> str | None:
    """Ask the website to send one email. "sent" when it says it sent;
    "duplicate" when it had already handled this event (an earlier try got
    through); "failed" when it refused or the mail service did; None when
    the website couldn't be reached."""
    from greencompute_gateway.infrastructure.notify_website import DEFAULT_NOTIFY_URL

    secret = (os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip()
    url = (os.environ.get("WEBSITE_NOTIFY_URL") or "").strip() or DEFAULT_NOTIFY_URL
    request = urllib.request.Request(
        url, data=json.dumps(event).encode(), method="POST",
        headers={"Content-Type": "application/json", "X-Provision-Secret": secret,
                 "User-Agent": "greencompute-gateway"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            answer = json.loads(response.read() or b"{}")
            return "sent" if answer.get("sent") else "duplicate" if answer.get("duplicate") else "failed"
    except urllib.error.HTTPError as exc:
        log.warning("site notice email refused by the website: HTTP %s", exc.code)
        return "failed" if exc.code < 500 else None
    except Exception as exc:  # noqa: BLE001 - unreachable, timeout, bad JSON
        log.warning("site notice email not sent: %s", type(exc).__name__)
        return None


def send_test(session_factory, to: str) -> dict:
    """One email, as everyone would get it, to an address that is already an
    account's (so this can't be used to write to anybody else)."""
    address = str(to or "").strip().lower()
    match = next((r for r in recipients(session_factory) if r["email"].lower() == address), None)
    if match is None:
        raise NoticeError("a test goes to the email address of an existing account")
    if not email_status(session_factory)["configured"]:
        raise NoticeError("email isn't configured on this server")
    sent = _post({"type": "site_notice", "event_id": f"site_notice:test:{uuid4().hex}", "to": match["email"],
                  "name": match["name"], "subject": EMAIL_SUBJECT, "text": get(session_factory)["text"]})
    return {"sent": sent == "sent"}


def start_email(session_factory, *, by: str | None = None, again: bool = False) -> dict:
    """Send the notice's text to every account, once. Returns the campaign;
    the sending runs in the background (`email_status` shows its progress).
    Refused while one is running, and for the same text within a week unless
    `again`. An unfinished campaign with the same text is carried on, not
    started over, so nobody is written to twice."""
    text = get(session_factory)["text"]
    if not email_status(session_factory)["configured"]:
        raise NoticeError("email isn't configured on this server")
    if not _running.acquire(blocking=False):
        raise NoticeError("an email send is already running")
    try:
        state = _state(session_factory)
        unfinished = bool(state) and not state.get("finished_at") and state.get("text") == text
        if state and state.get("finished_at") and state.get("text") == text and not again:
            finished = datetime.fromisoformat(state["finished_at"])
            if (datetime.now(UTC) - finished).days < SAME_TEXT_WAIT_DAYS:
                raise NoticeError(f"this text was already emailed on {finished.date().isoformat()}; "
                                  "send it again only on purpose (again: true)")
        if not unfinished:
            state = {"campaign_id": uuid4().hex[:12], "text": text, "subject": EMAIL_SUBJECT, "by": by,
                     "started_at": datetime.now(UTC).isoformat(timespec="seconds"), "finished_at": None,
                     "total": 0, "sent": 0, "failed": 0, "sent_ids": []}
        people = recipients(session_factory)
        state["total"] = len(people)
        _save_state(session_factory, state)
    except Exception:
        _running.release()
        raise
    threading.Thread(target=_run_email, args=(session_factory, state, people), daemon=True,
                     name="site-notice-email").start()
    return {k: v for k, v in state.items() if k != "sent_ids"}


def _deliver(state: dict, person: dict) -> bool:
    """One account's email, with a second try. A try the website never
    answered is repeated under the same event id, so if the first did get
    through the second is refused as a duplicate and nothing is sent twice.
    A try the mail service failed is repeated under a new id, after a pause
    (the first id is used up, and nothing went out under it)."""
    event = {"type": "site_notice", "event_id": f"site_notice:{state['campaign_id']}:{person['user_id']}",
             "to": person["email"], "name": person["name"], "subject": state["subject"], "text": state["text"]}
    result = _post(event)
    if result is None:
        time.sleep(3)
        result = _post(event)
    elif result == "failed":
        time.sleep(2)
        result = _post({**event, "event_id": event["event_id"] + ":2"})
    return result in ("sent", "duplicate")


def _run_email(session_factory, state: dict, people: list[dict]) -> None:
    """The sending itself. Progress is saved every ten, so a restart of the
    gateway loses at most those; the website refuses a repeated event id for
    a day, which covers them."""
    try:
        done = set(state.get("sent_ids") or [])
        failed = 0
        for index, person in enumerate(people):
            if person["user_id"] in done:
                continue
            if _deliver(state, person):
                done.add(person["user_id"])
            else:
                failed += 1
            if index % 10 == 9:
                state.update(sent=len(done), failed=failed, sent_ids=sorted(done))
                _save_state(session_factory, state)
            time.sleep(SECONDS_BETWEEN_EMAILS)
        state.update(sent=len(done), failed=failed, sent_ids=sorted(done),
                     finished_at=datetime.now(UTC).isoformat(timespec="seconds"))
        _save_state(session_factory, state)
        log.info("site notice email: campaign %s finished, %d sent, %d failed", state["campaign_id"], len(done), failed)
    except Exception:
        log.exception("site notice email: campaign %s stopped", state.get("campaign_id"))
    finally:
        _running.release()
