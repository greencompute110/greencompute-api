"""The limit on new accounts: per visitor address when it is known, one
shared allowance when it isn't; signing in to an existing account never
counts."""
import asyncio
import json

import pytest
from eth_keys import keys

from greencompute_gateway.application import signup_limits
from greencompute_gateway.main import app
from tests.unit.test_wallet_sign_in import (  # noqa: F401  (the app and a clean database)
    PROVISION,
    call,
    challenge,
    env,
    evm_sign,
    sign_in_evm,
    verify,
)


def _wallet(i: int):
    return keys.PrivateKey((1000 + i).to_bytes(32, "big"))


def _sign_up(i: int, *, ip="203.0.113.7"):
    """A first sign-in with wallet `i`, called straight on the API from `ip`."""
    key = _wallet(i)
    status, ch = call("POST", "/platform/auth/wallet/challenge", {"address": key.public_key.to_checksum_address()}, ip=ip)
    assert status == 200, ch
    return call("POST", "/platform/auth/wallet/verify",
                {"nonce": ch["nonce"], "signature": evm_sign(ch["message"], key)}, ip=ip)


def _website_sign_up(i: int, visitor: str | None):
    """A first sign-in with wallet `i` on the website, for visitor address `visitor`."""
    key = _wallet(i)
    ch = challenge(key.public_key.to_checksum_address())
    raw = json.dumps({"nonce": ch["nonce"], "signature": evm_sign(ch["message"], key)}).encode()
    headers = [(b"content-type", b"application/json"), (b"host", b"api.test"),
               (b"authorization", f"Bearer {PROVISION}".encode())]
    if visitor:
        headers.append((b"x-client-ip", visitor.encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/platform/auth/wallet/website-session", "raw_path": b"/platform/auth/wallet/website-session",
        "query_string": b"", "headers": headers, "client": ("198.51.100.9", 1234), "server": ("api.test", 80),
    }
    sent = {"status": None, "body": b""}
    chunks = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]
        elif message["type"] == "http.response.body":
            sent["body"] += message.get("body", b"")

    asyncio.run(app(scope, receive, send))
    return sent["status"], json.loads(sent["body"] or b"null")


@pytest.mark.parametrize("value, expected", [
    ("8.8.8.8", "8.8.8.8"), (" 8.8.8.8 ", "8.8.8.8"), ("::ffff:9.9.9.9", "9.9.9.9"),
    ("2606:4700:4700::1111", "2606:4700:4700::/64"), ("2606:4700:4700:0:aa:bb:cc:dd", "2606:4700:4700::/64"),
    ("2606:4700:4700:1::1", "2606:4700:4700:1::/64"),
    ("172.16.110.1", None), ("10.0.0.4", None), ("127.0.0.1", None), ("203.0.113.7", None),
    ("unknown", None), ("", None), (None, None),
])
def test_only_a_public_address_tells_visitors_apart(value, expected):
    assert signup_limits.visitor_address(value) == expected


def test_callers_whose_address_cant_be_seen_share_ten_new_accounts_an_hour(env):
    for i in range(10):
        status, body = _sign_up(i)
        assert status == 200 and body["account_created"] is True, body
    status, body = _sign_up(10)
    assert status == 429 and body["error"]["code"] == "signup_limit"
    assert body["error"]["retryable"] is True and 0 < body["error"]["retry_after_seconds"] <= 3600
    # No account was made for the refused wallet, staff were told once,
    # and a wallet that has an account still signs in.
    assert _sign_up(11)[0] == 429
    assert len([a for a in env.alerts if "New accounts are being refused" in a]) == 1
    status, body = _sign_up(3)
    assert status == 200 and body["account_created"] is False


def test_one_visitor_address_opens_ten_accounts_a_day_and_others_are_not_affected(env):
    for i in range(10):
        status, body = _sign_up(i, ip="8.8.4.4")
        assert status == 200 and body["account_created"] is True, body
    status, body = _sign_up(10, ip="8.8.4.4")
    assert status == 429 and body["error"]["code"] == "signup_limit"
    assert 3600 < body["error"]["retry_after_seconds"] <= 86400
    status, body = _sign_up(11, ip="9.9.9.9")
    assert status == 200 and body["account_created"] is True


def test_the_website_passes_the_visitors_address_on(env):
    for i in range(10):
        status, body = _website_sign_up(i, "8.8.4.4")
        assert status == 200 and body["account_created"] is True, body
    status, body = _website_sign_up(10, "8.8.4.4")
    assert status == 429 and body["error"]["code"] == "signup_limit"
    assert _website_sign_up(11, "1.1.1.1")[0] == 200
    # A visitor header from anyone but the website server is not believed:
    # a direct call is counted under the caller's own address.
    assert _sign_up(12, ip="8.8.4.4")[0] == 429


def test_the_limits_can_be_changed_or_turned_off(env, monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_SIGNUPS_UNSEEN_PER_HOUR", "2")
    assert [_sign_up(i)[0] for i in range(3)] == [200, 200, 429]
    signup_limits.reset()
    monkeypatch.setenv("GREENCOMPUTE_SIGNUPS_UNSEEN_PER_HOUR", "0")
    monkeypatch.setenv("GREENCOMPUTE_SIGNUPS_UNSEEN_PER_DAY", "4")
    assert [_sign_up(i)[0] for i in range(10, 15)] == [200, 200, 200, 200, 429]
    signup_limits.reset()
    monkeypatch.setenv("GREENCOMPUTE_SIGNUPS_PER_ADDRESS_PER_DAY", "0")
    assert all(_sign_up(i, ip="8.8.4.4")[0] == 200 for i in range(20, 32))
