"""The site notice: a switch and a text staff set, shown on the website
while it is on."""
import json

from tests.unit.test_network_report import call, env  # noqa: F401  (the app, an admin key and a clean database)

from greencompute_gateway.application import site_notice


def test_nothing_is_shown_until_staff_switch_it_on(env):
    status, body = call("GET", "/platform/notice")
    assert status == 200 and body == {"enabled": False, "text": ""}
    assert call.last_headers.get("access-control-allow-origin") == "*"
    # Staff see the wording that is ready to go.
    status, body = call("GET", "/platform/admin/notice", key="gk_admin")
    assert status == 200 and body["enabled"] is False and body["text"] == site_notice.DEFAULT_TEXT
    assert "re-onboarding GPU providers" in body["text"] and body["max_length"] == 400

    status, body = call("PUT", "/platform/admin/notice", {"enabled": True}, key="gk_admin")
    assert status == 200 and body["enabled"] is True and body["updated_at"]
    assert call("GET", "/platform/notice")[1] == {"enabled": True, "text": site_notice.DEFAULT_TEXT}

    # The wording can be changed; it is kept on one line.
    status, body = call("PUT", "/platform/admin/notice", {"text": "  More GPUs\n arrive   on Friday. "},
                        key="gk_admin")
    assert status == 200 and body["text"] == "More GPUs arrive on Friday."
    assert call("GET", "/platform/notice")[1] == {"enabled": True, "text": "More GPUs arrive on Friday."}

    # Off: the public gets no text at all, and the wording is kept for next time.
    call("PUT", "/platform/admin/notice", {"enabled": False}, key="gk_admin")
    assert call("GET", "/platform/notice")[1] == {"enabled": False, "text": ""}
    assert call("GET", "/platform/admin/notice", key="gk_admin")[1]["text"] == "More GPUs arrive on Friday."


def test_only_staff_change_it_and_bad_values_are_refused(env):
    assert call("GET", "/platform/admin/notice")[0] == 401
    assert call("PUT", "/platform/admin/notice", {"enabled": True})[0] == 401
    for bad in ({"enabled": "yes"}, {"text": ""}, {"text": "   "}, {"text": "x" * 401}, {"text": 5},
                {"colour": "red"}):
        assert call("PUT", "/platform/admin/notice", bad, key="gk_admin")[0] == 400, bad
    assert call("GET", "/platform/notice")[1] == {"enabled": False, "text": ""}
    # In the public spec; the staff routes are not.
    from greencompute_gateway.main import app

    app.openapi_schema = None
    paths = app.openapi()["paths"]
    app.openapi_schema = None
    assert "/platform/notice" in paths and "/platform/admin/notice" not in paths
    assert json.dumps(paths["/platform/notice"])
