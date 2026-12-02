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
from datetime import UTC, datetime, timedelta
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
# This many accounts refused in a row means the mail service has stopped
# taking our emails (a sending quota): the send pauses there, and what is
# left goes out when it is started again.
FAILURES_IN_A_ROW_BEFORE_PAUSE = 5
# Daily batches: so many accounts a day until everyone has the email, so a
# send never takes the mail service's whole daily quota from the emails
# customers need (password resets, payment and low-credit notices).
HOURS_BETWEEN_BATCHES = 24
BATCH_CHECK_SECONDS = 300
# Addresses nobody reads: our own test accounts.
_NOT_REAL = re.compile(r"@(?:.*\.)?(?:example\.(?:com|org|net)|test\.com|localhost)$|\.(?:invalid|test|example|local)$")
_running = threading.Lock()


def recipients(session_factory, *, created_by: datetime | None = None) -> list[dict]:
    """Every account to write to: it has an email address, it wasn't
    deleted, and the address isn't a test one. One entry per address.
    `created_by`: only accounts that existed by then. A send goes to the
    accounts there were when it started; one opened afterwards sees the
    notice on the site, and is not written to days later by a batch."""
    with session_scope(session_factory) as session:
        rows = session.execute(select(
            UserORM.user_id, UserORM.email, UserORM.username, UserORM.display_name, UserORM.profile_metadata,
            UserORM.created_at,
        ).order_by(UserORM.created_at, UserORM.user_id)).all()
    out, seen = [], set()
    for user_id, email, username, display_name, meta, created_at in rows:
        if created_by is not None and created_at is not None:
            created = created_at if created_at.tzinfo else created_at.replace(tzinfo=UTC)
            if created > created_by:
                continue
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
    if last:
        # Who the send is for: the accounts there were when it started.
        last["total"] = len(_campaign_people(session_factory, state))
        last["failed"] = max(0, last["total"] - int(last.get("sent") or 0))
    return {"recipients": len(recipients(session_factory)), "subject": EMAIL_SUBJECT, "last": last,
            "configured": bool((os.environ.get("GREENCOMPUTE_PROVISION_SECRET") or "").strip())}


def _campaign_people(session_factory, state: dict) -> list[dict]:
    """The accounts a campaign is for: those that existed when it started."""
    started = state.get("started_at")
    return recipients(session_factory, created_by=datetime.fromisoformat(started) if started else None)


def _post(event: dict) -> tuple[str | None, str | None]:
    """Ask the website to send one email: (outcome, why). The outcome is
    "sent" when it says it sent; "duplicate" when it had already handled
    this event (an earlier try got through); "failed" when it refused or the
    mail service did, with the service's own name for it when given (such
    as "daily_quota_exceeded"); None when the website couldn't be reached."""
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
            if answer.get("sent"):
                return "sent", None
            if answer.get("duplicate"):
                return "duplicate", None
            why = answer.get("reason") or (f"HTTP {answer['provider_status']}" if answer.get("provider_status") else None)
            return "failed", str(why)[:80] if why else None
    except urllib.error.HTTPError as exc:
        log.warning("site notice email refused by the website: HTTP %s", exc.code)
        return ("failed", f"website HTTP {exc.code}") if exc.code < 500 else (None, f"website HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001 - unreachable, timeout, bad JSON
        log.warning("site notice email not sent: %s", type(exc).__name__)
        return None, "website unreachable"


def send_test(session_factory, to: str) -> dict:
    """One email, as everyone would get it, to an address that is already an
    account's (so this can't be used to write to anybody else)."""
    address = str(to or "").strip().lower()
    match = next((r for r in recipients(session_factory) if r["email"].lower() == address), None)
    if match is None:
        raise NoticeError("a test goes to the email address of an existing account")
    if not email_status(session_factory)["configured"]:
        raise NoticeError("email isn't configured on this server")
    outcome, why = _post({"type": "site_notice", "event_id": f"site_notice:test:{uuid4().hex}",
                          "to": match["email"], "name": match["name"], "subject": EMAIL_SUBJECT,
                          "text": get(session_factory)["text"]})
    return {"sent": outcome == "sent", "reason": why}


def start_email(session_factory, *, by: str | None = None, again: bool = False, limit: int | None = None) -> dict:
    """Send the notice's text to every account, once. Returns the campaign;
    the sending runs in the background (`email_status` shows its progress).

    A campaign with the same text that didn't reach everyone (it paused on
    the mail service's quota, the gateway restarted, or some sends failed)
    is carried on: only the accounts not written to yet get it, so nobody
    gets it twice. Refused while one is running, and, once a text has
    reached everyone, for that text again within a week unless `again`.

    `limit`: write to at most this many accounts in this run, oldest
    accounts first; the rest wait for the next run. For a mail service with
    a daily quota, so a send leaves room for the emails customers need
    (password resets, payment and low-credit notices)."""
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100_000):
        raise NoticeError("limit must be a whole number of accounts, 1 or more")
    text = get(session_factory)["text"]
    if not email_status(session_factory)["configured"]:
        raise NoticeError("email isn't configured on this server")
    if not _running.acquire(blocking=False):
        raise NoticeError("an email send is already running")
    try:
        state = _state(session_factory)
        same = bool(state) and state.get("text") == text
        # Carried on: still the accounts there were when it started. New: everyone there is now.
        people = _campaign_people(session_factory, state) if same else recipients(session_factory)
        left = [p for p in people if p["user_id"] not in set(state.get("sent_ids") or [])] if same else people
        if same and left and not again:
            # Carry on: a new round, so its event ids are fresh (the website
            # refuses an id it has seen, even one whose email failed).
            state.update(round=int(state.get("round") or 1) + 1, finished_at=None, paused=None)
        elif same and not again:
            finished = datetime.fromisoformat(state["finished_at"]) if state.get("finished_at") else datetime.now(UTC)
            if (datetime.now(UTC) - finished).days < SAME_TEXT_WAIT_DAYS:
                raise NoticeError(f"this text was already emailed on {finished.date().isoformat()}; "
                                  "send it again only on purpose (again: true)")
            state = {}
        else:
            state = {}
        if not state:
            people = recipients(session_factory)
            state = {"campaign_id": uuid4().hex[:12], "text": text, "subject": EMAIL_SUBJECT, "by": by,
                     "started_at": datetime.now(UTC).isoformat(timespec="seconds"), "finished_at": None,
                     "round": 1, "paused": None, "total": 0, "sent": 0, "failed": 0, "sent_ids": []}
        state["total"] = len(people)
        _save_state(session_factory, state)
        already = set(state.get("sent_ids") or [])
        this_run = [p for p in people if p["user_id"] not in already][:limit]
    except Exception:
        _running.release()
        raise
    threading.Thread(target=_run_email, args=(session_factory, state, people, this_run), daemon=True,
                     name="site-notice-email").start()
    return {k: v for k, v in state.items() if k != "sent_ids"}


def _deliver(state: dict, person: dict) -> tuple[bool, str | None]:
    """One account's email, with a second try: (delivered, why not). A try
    the website never answered is repeated under the same event id, so if
    the first did get through the second is refused as a duplicate and
    nothing is sent twice. A try the mail service failed is repeated under a
    new id, after a pause (the first id is used up, and nothing went out
    under it)."""
    round_no = int(state.get("round") or 1)
    event_id = f"site_notice:{state['campaign_id']}:{person['user_id']}" + (f":r{round_no}" if round_no > 1 else "")
    event = {"type": "site_notice", "event_id": event_id, "to": person["email"], "name": person["name"],
             "subject": state["subject"], "text": state["text"]}
    outcome, why = _post(event)
    if outcome is None:
        time.sleep(3)
        outcome, why = _post(event)
    elif outcome == "failed":
        time.sleep(2)
        outcome, why = _post({**event, "event_id": event_id + ":2"})
    return outcome in ("sent", "duplicate"), why


def _run_email(session_factory, state: dict, people: list[dict], this_run: list[dict] | None = None) -> None:
    """The sending itself, to `this_run` (everyone still without it, or
    the first so many of them). Progress is saved every ten, so a restart of the
    gateway loses at most those; the website refuses a repeated event id for
    a day, which covers them. When the mail service refuses several accounts
    in a row it has stopped taking our emails: the send pauses there
    (`paused` says why) and the rest go out when it is started again."""
    try:
        done = set(state.get("sent_ids") or [])
        failed, in_a_row, paused = 0, 0, None
        for index, person in enumerate(people if this_run is None else this_run):
            if person["user_id"] in done:
                continue
            delivered, why = _deliver(state, person)
            if delivered:
                done.add(person["user_id"])
                in_a_row = 0
            else:
                failed += 1
                in_a_row += 1
                if in_a_row >= FAILURES_IN_A_ROW_BEFORE_PAUSE:
                    paused = why or "the mail service refused"
                    break
            if index % 10 == 9:
                state.update(sent=len(done), failed=failed, sent_ids=sorted(done))
                _save_state(session_factory, state)
            time.sleep(SECONDS_BETWEEN_EMAILS)
        # `failed` is who is still without it, whatever the reason.
        finished = datetime.now(UTC)
        state.update(sent=len(done), failed=len(people) - len(done), sent_ids=sorted(done), paused=paused,
                     finished_at=finished.isoformat(timespec="seconds"))
        # Daily batches: the next one a day from now, while anyone is left.
        state["next_batch_at"] = ((finished + timedelta(hours=HOURS_BETWEEN_BATCHES)).isoformat(timespec="seconds")
                                  if state.get("daily_limit") and len(done) < len(people) else None)
        _save_state(session_factory, state)
        log.warning("site notice email: campaign %s %s, %d of %d sent", state["campaign_id"],
                    f"paused ({paused})" if paused else "finished", len(done), len(people))
    except Exception:
        log.exception("site notice email: campaign %s stopped", state.get("campaign_id"))
    finally:
        _running.release()


# --- daily batches ---------------------------------------------------------------------


def set_daily(session_factory, limit: int | None, *, now: datetime | None = None) -> dict:
    """Send what is left of the current campaign in daily batches of
    `limit` accounts (None stops the batches; what is left then waits for a
    send by hand). The first batch goes a day after the last send finished,
    so the two never share one day's quota; then one every 24 hours until
    everyone has it. Batches stop by themselves when the notice is switched
    off or its text changes."""
    now = now or datetime.now(UTC)
    state = _state(session_factory)
    if not state or state.get("text") != get(session_factory)["text"]:
        raise NoticeError("there is no send of the current text to carry on; start one first")
    if limit is None:
        state.update(daily_limit=None, next_batch_at=None)
    else:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 10_000:
            raise NoticeError("daily must be a whole number of accounts a day, 1 or more")
        last = datetime.fromisoformat(state["finished_at"]) if state.get("finished_at") else now
        first = max(now, last + timedelta(hours=HOURS_BETWEEN_BATCHES))
        state.update(daily_limit=limit, next_batch_at=first.isoformat(timespec="seconds"))
    _save_state(session_factory, state)
    return email_status(session_factory)


def run_due_batch(session_factory, *, now: datetime | None = None) -> bool:
    """Start the next daily batch if one is due. True when it started. Never
    raises: this runs from the gateway's background loop."""
    try:
        now = now or datetime.now(UTC)
        state = _state(session_factory)
        limit, due = state.get("daily_limit"), state.get("next_batch_at")
        if not limit or not due or now < datetime.fromisoformat(due):
            return False
        notice = get(session_factory)
        if not notice["enabled"] or notice["text"] != state.get("text"):
            # The notice came down, or says something else now: nothing more goes out.
            state.update(daily_limit=None, next_batch_at=None)
            _save_state(session_factory, state)
            log.warning("site notice email: daily batches stopped (the notice is off or its text changed)")
            return False
        sent = set(state.get("sent_ids") or [])
        if not [p for p in _campaign_people(session_factory, state) if p["user_id"] not in sent]:
            state.update(daily_limit=None, next_batch_at=None)
            _save_state(session_factory, state)
            return False
        start_email(session_factory, by="daily batch", limit=int(limit))
        return True
    except NoticeError as exc:
        log.warning("site notice email: daily batch not started (%s)", exc)
        return False
    except Exception:
        log.exception("site notice email: daily batch failed to start")
        return False


async def email_batches_loop() -> None:
    """Background task (gateway lifespan): every few minutes, start the
    daily batch when it is due."""
    import asyncio

    from greencompute_gateway.transport import security

    while True:
        await asyncio.sleep(BATCH_CHECK_SECONDS)
        try:
            await asyncio.to_thread(run_due_batch, security.credential_store.session_factory)
        except Exception:  # noqa: BLE001 - never let the loop die
            log.exception("site notice email: batch loop tick failed")
