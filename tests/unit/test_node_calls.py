"""Calls to machines carry a signed pass for one machine, one request and a
minute; the shared secret travels beside it only while one is still set."""
import base64
import hashlib
import json

import pytest

pytest.importorskip("nacl")

from greencompute_gateway.infrastructure import node_calls  # noqa: E402
from greencompute_gateway.infrastructure.inference_client import HttpInferenceClient  # noqa: E402
from nacl.signing import SigningKey, VerifyKey  # noqa: E402

KEY = SigningKey.generate()
URL = "http://203.0.113.7:8007/pods/d1/exec?wait=1"


@pytest.fixture()
def signing(monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_NODE_CALL_SIGNING_KEY", base64.b64encode(bytes(KEY)).decode())
    monkeypatch.delenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", raising=False)


def claims_of(token: str) -> dict:
    signed, _, signature = token.rpartition(".")
    pad = lambda text: text + "=" * (-len(text) % 4)  # noqa: E731
    VerifyKey(bytes(KEY.verify_key)).verify(signed.encode(), base64.urlsafe_b64decode(pad(signature)))
    assert signed.startswith(node_calls.PREFIX)
    return json.loads(base64.urlsafe_b64decode(pad(signed[len(node_calls.PREFIX):])))


def test_a_pass_names_the_machine_the_request_and_a_minute(signing):
    body = b'{"command":"nvidia-smi"}'
    claims = claims_of(node_calls.call_pass("post", URL, body, now=1_800_000_000))
    assert claims["aud"] == "203.0.113.7:8007"
    assert claims["m"] == "POST" and claims["p"] == "/pods/d1/exec?wait=1"
    assert claims["bh"] == hashlib.sha256(body).hexdigest()
    assert claims["iat"] == 1_800_000_000 and claims["exp"] - claims["iat"] == 60
    assert claims_of(node_calls.call_pass("GET", URL))["bh"] == hashlib.sha256(b"").hexdigest()


def test_every_call_gets_its_own_pass(signing):
    a, b = node_calls.call_pass("GET", URL), node_calls.call_pass("GET", URL)
    assert a != b and claims_of(a)["n"] != claims_of(b)["n"]


def test_headers_carry_the_pass_and_no_secret_once_none_is_set(signing):
    headers = node_calls.auth_headers("GET", URL)
    assert set(headers) == {"X-Agent-Auth"} and headers["X-Agent-Auth"].startswith(node_calls.PREFIX)
    assert node_calls.public_key() == base64.b64encode(bytes(KEY.verify_key)).decode()


def test_old_secret_travels_beside_the_pass_while_it_is_still_set(signing, monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", "old-shared-secret")
    headers = node_calls.auth_headers("GET", URL)
    assert headers["X-Agent-Auth"].startswith(node_calls.PREFIX)
    assert headers["X-Agent-Auth-Fallback"] == "old-shared-secret"


def test_without_a_key_the_old_behaviour_is_kept(monkeypatch):
    monkeypatch.delenv("GREENCOMPUTE_NODE_CALL_SIGNING_KEY", raising=False)
    monkeypatch.delenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", raising=False)
    assert node_calls.auth_headers("GET", URL) == {}
    assert node_calls.public_key() is None
    monkeypatch.setenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", "old-shared-secret")
    assert node_calls.auth_headers("GET", URL) == {"X-Agent-Auth": "old-shared-secret"}


def test_an_unusable_key_signs_nothing(monkeypatch):
    monkeypatch.delenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", raising=False)
    for bad in ("not base64 !!", base64.b64encode(b"short").decode()):
        monkeypatch.setenv("GREENCOMPUTE_NODE_CALL_SIGNING_KEY", bad)
        assert node_calls.auth_headers("GET", URL) == {}


def test_inference_calls_are_signed_for_their_own_body(signing):
    client = HttpInferenceClient()
    body = b'{"model":"m","messages":[]}'
    url = "http://203.0.113.7:8007/inference/d1/v1/chat/completions"
    headers = client._base_headers("req-1", "POST", url, body)
    assert headers["x-request-id"] == "req-1" and "X-Gateway-Auth" not in headers
    claims = claims_of(headers["X-Agent-Auth"])
    assert claims["aud"] == "203.0.113.7:8007" and claims["p"] == "/inference/d1/v1/chat/completions"
    assert claims["bh"] == hashlib.sha256(body).hexdigest()
