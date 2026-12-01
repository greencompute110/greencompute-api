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
from datetime import UTC, datetime

from greencompute_persistence import session_scope
from greencompute_persistence.orm import KeyValueStateORM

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
