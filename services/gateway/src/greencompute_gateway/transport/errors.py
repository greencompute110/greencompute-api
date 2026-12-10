"""Every error the API returns carries a machine-readable `error` object next
to the existing `detail` (which is unchanged, so nothing that reads it breaks):

    {"detail": ..., "error": {"code": "no_capacity", "message": "...",
                              "retryable": true, "retry_after_seconds": 60}}

- `code` is stable and separates the cases a client acts on differently:
  capacity, credit, authentication, permission, quota, validation, conflict,
  so a client never has to match message text to decide whether to retry.
- `message` says in plain English what happened and what to do next.
- `retryable` says whether the same request may succeed later, and
  `retry_after_seconds` when (from the Retry-After header when there is one).

Routes raise `coded(status, code, detail)` where the code matters (or
HTTPException as before, whose code is then inferred from the status);
`install_error_handlers` adds the object on the way out, also for request
validation errors, and `CrashToJSON` (added inside CORS, so browsers can read
it) turns an unexpected crash, which used to be plain-text "Internal Server
Error", into the same JSON.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger(__name__)

SUPPORT = "support@green-compute.com"

#: Codes whose request may succeed if sent again later, unchanged.
RETRYABLE = frozenset({
    "no_capacity", "rate_limited", "idempotency_in_progress", "model_not_ready", "model_unavailable", "unavailable",
    "server_error", "terminal_limit", "account_busy", "signup_limit",
})

#: Every code, its usual status, and what it means: the table in the docs.
#: On the terminal's WebSocket an error arrives as an `error` message and then
#: close code 4000 + status (terminal_idle and terminal_session_limit only
#: ever arrive that way).
CODES: dict[str, tuple[int, str]] = {
    "invalid_request": (400, "The request can't be done as sent; `message` says why. From /v1, also when the "
                             "model itself refused it (then `detail.upstream_status` is its status, kept when "
                             "it is 413 or 422)."),
    "invalid_cursor": (400, "The paging `cursor` isn't one the API gave out, or was changed; send the previous "
                            "page's X-Next-Cursor unchanged, or start again without one."),
    "gpu_unavailable": (400, "None of the GPU models asked for is offered; `detail.available` lists those that are."),
    "unauthenticated": (401, "The API key is missing or not valid."),
    "api_key_expired": (401, "The API key is past its expiry (`expires_at`); create a new key. Rentals it "
                             "started keep running."),
    "insufficient_balance": (402, "The balance doesn't cover an hour of what you're starting."),
    "forbidden": (403, "This key or account may not do this."),
    "scope_required": (403, "The key lacks a scope; `detail.required_scope` names it."),
    "unrestricted_key_required": (403, "Raising or clearing an account limit needs a key with full access and no "
                                       "limits or expiry of its own, such as the website's; any full-access key may "
                                       "lower one."),
    "key_limit": (403, "The key is at one of its limits (rentals at once, or spend per 24 hours)."),
    "account_spend_limit_reached": (403, "The account (every key together) reached the spend limit per 24 hours its "
                                         "owner set; running rentals are paused too (suspended, resumable once under it). `detail` has the numbers."),
    "account_rental_limit_reached": (403, "The account has as many rentals running as the limit its owner set; "
                                          "stop one or raise the limit."),
    "new_account_limit": (403, "A wallet account's first 7 days: at most 2 rentals at once and $50 of spend per 24 hours."),
    "wallet_blocked": (403, "This wallet can't be used with Green Compute; contact support@green-compute.com."),
    "account_suspended": (403, "The account is suspended; contact support@green-compute.com."),
    "approval_required": (403, "This change needs a signature from a wallet that already signs in to the account; `detail.sign_with` lists them."),
    "wallet_sign_in_off": (403, "This wallet is linked to an account to pay in, not to sign in; sign in another way and turn wallet sign-in on under Billing > Verified wallets."),
    "signature_invalid": (401, "The wallet signature doesn't match the sign-in message; request a new challenge and sign it unchanged."),
    "signed_request_invalid": (401, "A btauth/1 signed request failed a check; `detail.reason` says which "
                                    "(malformed, wrong_receiver, stale, bad_signature, replayed, "
                                    "unsupported_crypto). Sign every attempt again with a fresh nonce."),
    "gamma_payment_required": (402, "The hotkey that signed the request has no account here yet: spend SN110 "
                                    "gamma at our service hotkey (`detail.pay` has the commands), or sign in "
                                    "with the hotkey."),
    "challenge_invalid": (400, "The sign-in message is unknown, already used or expired; request a new challenge."),
    "terminal_ticket_invalid": (401, "The terminal ticket is unknown, already used, expired (60 s) or for another "
                                     "rental or key; request a new one."),
    "not_found": (404, "No such resource on this account."),
    "model_not_found": (404, "No model by that name, id or address that this key may use; GET /v1/models lists "
                             "the ones it can call."),
    "unknown_endpoint": (404, "No such endpoint; check the path against /openapi.json."),
    "method_not_allowed": (405, "That HTTP method isn't used on this path."),
    "conflict": (409, "The resource's current state doesn't allow this."),
    "active_deployments": (409, "Stop the running rentals and models first."),
    "account_busy": (409, "Another rental is being started for this account right now (it has a limit on rentals "
                          "at once, so they start one at a time); send it again after `retry_after_seconds`."),
    "idempotency_in_progress": (409, "A request with this Idempotency-Key is still running."),
    "model_not_ready": (409, "The model has a replica starting and none ready yet; retry after "
                             "`retry_after_seconds`."),
    "model_not_running": (409, "Your model isn't running: it paused after sitting idle (resume it), or its last "
                               "deployment ended (deploy it again). `detail.deployment_id` names it."),
    "terminal_idle": (408, "The terminal closed after 15 minutes with no input or output; open a new one."),
    "terminal_session_limit": (410, "The terminal reached its 4-hour limit; open a new one."),
    "validation_error": (422, "Fields are missing or invalid; `detail` lists each one."),
    "idempotency_key_reused": (422, "This Idempotency-Key was used with a different body."),
    "rate_limited": (429, "Too many requests (or, on /v1, as many requests in progress to shared models as the "
                          "account may have at once); wait `retry_after_seconds`."),
    "too_many_invoices": (429, "Too many unpaid crypto invoices are open."),
    "signup_limit": (429, "Too many new accounts were opened recently; try again after `retry_after_seconds`. "
                          "Signing in to an existing account is not affected."),
    "auth_throttled": (429, "Too many failed API-key checks from this address; fix the key, then wait."),
    "terminal_limit": (429, "Too many terminals are open: at most 3 per account at once, and a few per machine; "
                            "close one first."),
    "server_error": (500, "Something failed on our side."),
    "not_implemented": (501, "This endpoint is turned off."),
    "no_capacity": (503, "No GPU that fits is free; nothing was created. Join the waitlist (capacity alerts), "
                         "retry after `retry_after_seconds`, or ask the team for more."),
    "unavailable": (503, "Temporarily unavailable."),
    "model_unavailable": (503, "The model exists but no replica can answer right now (its health check fails, "
                               "one is being started, or every one is at capacity); it comes back by itself. "
                               "Retry after `retry_after_seconds`."),
    "screening_unavailable": (503, "New wallets can't be checked right now; request a new challenge and try again in a few minutes."),
    "upstream_error": (502, "The model is up but failed on this request; `message` has its reason. Sent "
                            "unchanged it will most likely fail again."),
    "exec_unknown": (504, "A command was sent but no answer came back in time: it may or may not have run."),
    "upstream_timeout": (504, "The model is up but didn't finish this request in time. Stream it or ask for "
                              "fewer tokens; sent unchanged it will most likely time out again."),
}


def coded(status_code: int, code: str, detail: Any, headers: dict | None = None) -> HTTPException:
    """An HTTPException whose `error.code` is `code`, set where it's raised
    rather than inferred from its text. `detail` is unchanged on the wire."""
    exc = HTTPException(status_code=status_code, detail=detail, headers=headers)
    exc.error_code = code  # type: ignore[attr-defined]
    return exc


def _sentence(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    first = text.split(" ", 1)[0]
    if first.isalpha() and first.islower():  # not "rtx4090", "metadata.env", …
        text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def _retry_after(headers: dict | None, detail: dict) -> int | None:
    for k, v in (headers or {}).items():
        if k.lower() == "retry-after":
            try:
                return int(v)
            except (TypeError, ValueError):
                break  # an HTTP-date or a fraction: fall back to the detail
    value = detail.get("retry_after_seconds")
    return int(value) if isinstance(value, (int, float)) else None


def _code(status: int, detail: Any, text: str, explicit: str | None = None) -> str:
    """The code set at the raise site, else one inferred from the status.
    Text matching is only a fallback for raise sites not yet coded."""
    if explicit:
        return explicit
    d = detail if isinstance(detail, dict) else {}
    if isinstance(d.get("code"), str) and d["code"]:
        return d["code"]
    lower = text.lower()
    if status == 400:
        return "gpu_unavailable" if "none of the requested gpu models" in lower else "invalid_request"
    if status == 401:
        return "unauthenticated"
    if status == 402:
        return "insufficient_balance"
    if status == 403:
        return "scope_required" if d.get("required_scope") else "forbidden"
    if status == 404:
        # Starlette's own reply for a path no route matches.
        return "unknown_endpoint" if text == "Not Found" else "not_found"
    if status == 405:
        return "method_not_allowed"
    if status == 409:
        return "idempotency_in_progress" if "idempotency-key" in lower else "conflict"
    if status == 422:
        return "idempotency_key_reused" if "idempotency-key" in lower else "validation_error"
    if status == 429:
        return "too_many_invoices" if "invoice" in lower else "rate_limited"
    if status == 501:
        return "not_implemented"
    if status == 503:
        return "unavailable"
    if status >= 500:
        return "server_error"
    return "invalid_request" if 400 <= status < 500 else "error"


def _message(code: str, detail: Any, text: str, retry_after: int | None) -> str:
    d = detail if isinstance(detail, dict) else {}
    if code == "unauthenticated":
        return ("Your API key is missing or not valid. Send it as `Authorization: Bearer <key>`; "
                "you can create one at https://www.green-compute.com/settings.")
    if code == "api_key_expired":
        when = re.search(r"expired at (\S+?)[.;,]?(?:\s|$)", text)
        at = f" at {when.group(1)}" if when else ""
        return (f"This API key expired{at}. Create a new key at https://www.green-compute.com/settings "
                "(or with POST /platform/api-keys and a key that still works) and send it as "
                "`Authorization: Bearer <key>`.")
    if code in ("account_spend_limit_reached", "account_rental_limit_reached"):
        how = ("raise or clear the limit under Settings > Account limits at https://www.green-compute.com/settings "
               "(or PUT /platform/account/limits with a full-access key)")
        if code == "account_spend_limit_reached" and isinstance(d.get("daily_spend_limit_usd"), (int, float)):
            spent = d.get("spent_last_24h_usd")
            spent_txt = f"${spent:.2f}" if isinstance(spent, (int, float)) else "its limit"
            return (f"This account has spent {spent_txt} in the last 24 hours, and its limit is "
                    f"${d['daily_spend_limit_usd']:.2f}. Wait for earlier spending to fall out of the 24-hour "
                    f"window, or {how}.")
        if code == "account_rental_limit_reached" and isinstance(d.get("max_active_rentals"), int):
            return (f"This account has {d.get('active_rentals')} rentals running, and its limit is "
                    f"{d['max_active_rentals']}. Stop one, or {how}.")
        return f"{_sentence(text)} You can {how}."
    if code == "insufficient_balance":
        short = None
        if isinstance(d.get("required_cents"), int) and isinstance(d.get("current_cents"), int):
            short = max(0, d["required_cents"] - d["current_cents"])
        base = _sentence(text) or "Your balance is too low for this."
        add = f" Add at least ${short / 100:.2f}" if short else " Add credit"
        return f"{base}{add} at https://www.green-compute.com/billing, then send the request again."
    if code == "scope_required":
        return (f"This API key doesn't have the `{d.get('required_scope')}` scope. Use a key that has it, "
                "or create one at https://www.green-compute.com/settings.")
    if code == "gpu_unavailable":
        available = ", ".join(d.get("available") or []) or "none right now"
        return f"None of the GPUs you asked for is offered right now. You can rent: {available}."
    if code == "rate_limited":
        wait = f"{retry_after} seconds" if retry_after else "a minute"
        generic = not text or text.lower() == "rate limit exceeded"
        return f"Too many requests. Wait {wait}, then send it again." if generic else _sentence(text)
    if code == "auth_throttled":
        return ("Too many requests with a missing or wrong API key came from your address. Check the key "
                "(`Authorization: Bearer <key>`), then try again in a few minutes.")
    if code == "unknown_endpoint":
        return "There's no such endpoint. Check the path against https://api.green-compute.com/openapi.json."
    if code == "not_implemented":
        return _sentence(text) or "This endpoint is turned off."
    if code == "validation_error":
        first = None
        if isinstance(detail, list) and detail and isinstance(detail[0], dict):
            parts = list(detail[0].get("loc", []))
            if parts and parts[0] in ("body", "query", "path", "header", "cookie"):
                parts = parts[1:]  # where it came from, not a field name
            loc = ".".join(str(p) for p in parts)
            first = f"{loc}: {detail[0].get('msg')}" if loc else detail[0].get("msg")
        return (f"Some fields are missing or invalid ({first}). `detail` lists each one."
                if first else "Some fields are missing or invalid. `detail` lists each one.")
    if code == "server_error":
        return f"Something went wrong on our side. Try again in a minute; if it keeps happening, write to {SUPPORT}."
    if code == "not_found":
        return _sentence(text or "Not found") + " Check the id; it may belong to another account."
    if code == "model_not_found":
        return _sentence(text or "Unknown model") + " GET /v1/models lists the models this key can call."
    if code == "unavailable" and not text:
        return "The service is busy. Try again in a minute."
    return _sentence(text) or _sentence(CODES.get(code, (0, "The request failed."))[1])


def describe_error(status: int, detail: Any, headers: dict | None = None, code: str | None = None) -> dict[str, Any]:
    d = detail if isinstance(detail, dict) else {}
    text = detail if isinstance(detail, str) else next(
        (d[k] for k in ("message", "reason", "error", "hint") if isinstance(d.get(k), str) and d[k]), "")
    code = _code(status, detail, text, code)
    retry_after = _retry_after(headers, d)
    out: dict[str, Any] = {
        "code": code,
        "message": _message(code, detail, text, retry_after),
        "retryable": code in RETRYABLE,
    }
    if retry_after is not None:
        out["retry_after_seconds"] = retry_after
    return out


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        if exc.status_code in (204, 304):
            return Response(status_code=exc.status_code, headers=exc.headers)
        body = {"detail": exc.detail, "error": describe_error(
            exc.status_code, exc.detail, exc.headers, getattr(exc, "error_code", None))}
        return JSONResponse(jsonable_encoder(body), status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        detail = jsonable_encoder(exc.errors())
        return JSONResponse({"detail": detail, "error": describe_error(422, detail)}, status_code=422)



class CrashToJSON:
    """ASGI middleware: an exception no handler took becomes the JSON 500
    above. Add it BEFORE CORSMiddleware (so CORS wraps it and a browser can
    read the reply); a crash after the response started is re-raised."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:
            if started:
                raise
            log.exception("unhandled error on %s %s", scope.get("method"), scope.get("path"))
            response = JSONResponse(
                {"detail": "internal server error", "error": describe_error(500, "internal server error")},
                status_code=500,
            )
            await response(scope, receive, send)
