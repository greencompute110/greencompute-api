"""The site notice (application/site_notice.py) over HTTP.

- GET /platform/notice: public, CORS *; `{"enabled", "text"}`, the text only
  while the notice is on.
- GET and PUT /platform/admin/notice: staff (admin key), kept out of the
  public spec.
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
