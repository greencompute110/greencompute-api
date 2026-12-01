"""The site notice (application/site_notice.py) over HTTP.

- GET /platform/notice: public, CORS *; `{"enabled", "text"}`, the text only
  while the notice is on.
- GET and PUT /platform/admin/notice: staff (admin key), kept out of the
  public spec.
- GET /platform/admin/notice/email: how many accounts the notice would be
  emailed to, and the last send. POST: {"test_to": "<an account's email>"}
  sends one test; {"send": true} emails every account once, carrying on
  with whoever a previous send didn't reach ({"limit": n} for at most n
  accounts in this run; {"again": true} to repeat a text everyone has);
  {"daily": n} sends what is left n accounts a day ({"daily": null} stops).
"""
from __future__ import annotations

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse

from greencompute_gateway.application import site_notice
from greencompute_gateway.transport.errors import coded

router = APIRouter()


def _sf():
    from greencompute_gateway.transport import security

    return security.credential_store.session_factory


def _admin(authorization, x_api_key):
    from greencompute_gateway.transport import security

    return security.require_api_key(authorization, x_api_key, admin_required=True)


@router.get("/platform/notice", tags=["status"], summary="Site notice")
def notice() -> JSONResponse:
    """A short notice from Green Compute, shown on the website while it is
    on (`enabled`), for example while capacity is being added. `text` is
    empty when there is none."""
    return JSONResponse(site_notice.public(_sf()),
                        headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "public, max-age=30"})


@router.get("/platform/admin/notice", include_in_schema=False)
def admin_notice(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return {**site_notice.get(_sf()), "max_length": site_notice.MAX_LENGTH, "default_text": site_notice.DEFAULT_TEXT}


@router.put("/platform/admin/notice", include_in_schema=False)
def admin_set_notice(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    try:
        return {**site_notice.update(_sf(), payload), "max_length": site_notice.MAX_LENGTH,
                "default_text": site_notice.DEFAULT_TEXT}
    except site_notice.NoticeError as exc:
        raise coded(400, "invalid_request", str(exc)) from exc



@router.get("/platform/admin/notice/email", include_in_schema=False)
def admin_notice_email_status(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return site_notice.email_status(_sf())


@router.post("/platform/admin/notice/email", include_in_schema=False)
def admin_notice_email(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    key = _admin(authorization, x_api_key)
    sf = _sf()
    try:
        if "daily" in payload:
            # {"daily": 50}: what is left goes out 50 accounts a day; {"daily": null} stops that.
            return site_notice.set_daily(sf, payload["daily"])
        if payload.get("test_to"):
            return site_notice.send_test(sf, payload["test_to"])
        if payload.get("send") is True:
            return site_notice.start_email(sf, by=getattr(key, "key_id", None), again=payload.get("again") is True,
                                           limit=payload.get("limit"))
    except site_notice.NoticeError as exc:
        raise coded(400, "invalid_request", str(exc)) from exc
    raise coded(400, "invalid_request", 'send {"test_to": "<email>"}, {"send": true} or {"daily": <accounts a day>}')
