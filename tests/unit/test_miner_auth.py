"""How a miner signs in, and what a signed-in miner may say and see.

1 December 2026: the control plane (and the validator) accepted a shared-secret
signature whenever the caller asked for that mode, checked against the secret
the miner registered with. The operator miner's was the example from the docs,
so a caller who guessed it WAS the operator miner: it re-registered it with its
own payout address and reported a third party's tunnel as the address of both
catalog models, which the gateway then sent requests (and the node secret) to.

So: shared-secret sign-in is off unless switched on (local development), a
model's reported address must be on one of the miner's own machines, and the
miner list routes give a miner its own deployments and machines only.
"""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from greencompute_control_plane import config as cp_config
from greencompute_control_plane.transport import routes as cp_routes
from greencompute_control_plane.transport import security as cp_security
from greencompute_protocol import DeploymentRecord, DeploymentState, sign_payload
from greencompute_validator import config as v_config
from greencompute_validator.transport import security as v_security

HOTKEY = "5FmpATtoNvMUisuqPNeanXxXDkhaDpYJShCNi4Xm4cXkwWKH"
SECRET = "your-shared-secret"  # the docs' example: what the operator miner really had


def test_shared_secret_sign_in_is_off_unless_it_is_switched_on():
    assert cp_config.Settings().miner_hmac_auth_enabled is False
    assert v_config.Settings().miner_hmac_auth_enabled is False


def _signed(body: bytes) -> dict:
    signed = sign_payload(SECRET, HOTKEY, body)
    return {"x_miner_hotkey": HOTKEY, "x_miner_signature": signed.signature, "x_miner_nonce": signed.nonce,
            "x_miner_timestamp": str(signed.timestamp)}


@pytest.mark.parametrize("mode", [None, "hmac", "HOTKEY", "none", ""])
def test_the_control_plane_refuses_a_shared_secret_signature_even_a_correct_one(monkeypatch, mode):
    monkeypatch.setattr(cp_security.settings, "miner_hmac_auth_enabled", False)

    def never(hotkey):
        raise AssertionError("the secret on file must not even be looked up")

    monkeypatch.setattr(cp_security.service.repository, "get_miner", never)
    body = b'{"hotkey": "%s", "healthy": true}' % HOTKEY.encode()
    with pytest.raises(HTTPException) as refused:
        cp_security.require_miner_request(HOTKEY, body, **_signed(body), x_miner_auth_mode=mode)
    assert refused.value.status_code == 401 and "hotkey" in refused.value.detail
    # A first registration can't bring a secret and sign with it either.
    with pytest.raises(HTTPException) as refused:
        cp_security.require_miner_request(HOTKEY, body, **_signed(body), x_miner_auth_mode=mode,
                                          allow_unregistered=True, registration_secret=SECRET)
    assert refused.value.status_code == 401


def test_the_validator_refuses_a_shared_secret_signature_too(monkeypatch):
    monkeypatch.setattr(v_security.settings, "miner_hmac_auth_enabled", False)

    def never(hotkey):
        raise AssertionError("the secret on file must not even be looked up")

    monkeypatch.setattr(v_security.control_plane_repository, "get_miner", never)
    body = b"{}"
    for mode in (None, "hmac"):
        with pytest.raises(HTTPException) as refused:
            v_security.require_miner_request(HOTKEY, body, **_signed(body), x_miner_auth_mode=mode)
        assert refused.value.status_code == 401 and "hotkey" in refused.value.detail


def test_a_hotkey_signature_still_signs_a_miner_in(monkeypatch):
    pytest.importorskip("substrateinterface")
    from substrateinterface import Keypair

    from greencompute_protocol import sign_payload_hotkey

    seed = "0x" + "11" * 32
    hotkey = Keypair.create_from_seed(seed).ss58_address
    monkeypatch.setattr(cp_security.settings, "miner_hmac_auth_enabled", False)
    monkeypatch.setattr(cp_security.service.repository, "is_hotkey_whitelisted", lambda h: h == hotkey)
    body = b'{"hotkey": "x", "healthy": true}'
    signed = sign_payload_hotkey(seed, hotkey, body)
    cp_security.require_miner_request(hotkey, body, hotkey, signed.signature, signed.nonce, str(signed.timestamp),
                                      x_miner_auth_mode="hotkey")
    # The same signature over other bytes, or for another hotkey, is refused.
    other = sign_payload_hotkey(seed, hotkey, body)
    with pytest.raises(HTTPException):
        cp_security.require_miner_request(hotkey, body + b" ", hotkey, other.signature, other.nonce,
                                          str(other.timestamp), x_miner_auth_mode="hotkey")
    with pytest.raises(HTTPException):
        cp_security.require_miner_request(HOTKEY, body, HOTKEY, other.signature, "n2", str(other.timestamp),
                                          x_miner_auth_mode="hotkey")


# ---------------------------------------------------------------- what a miner may report and read

HEADERS = {"X-Miner-Hotkey": "m", "X-Miner-Signature": "sig", "X-Miner-Nonce": "n", "X-Miner-Timestamp": "1",
           "Content-Type": "application/json"}


def _node(hotkey, node_id, api_base_url):
    return SimpleNamespace(hotkey=hotkey, node_id=node_id, api_base_url=api_base_url,
                           model_dump=lambda mode=None: {"hotkey": hotkey, "node_id": node_id,
                                                         "api_base_url": api_base_url})


@pytest.fixture()
def miner(monkeypatch):
    """The control plane's routes with the caller signed in as miner "m",
    which has one machine; miner "other" has another."""
    monkeypatch.setattr(cp_routes, "require_miner_request", lambda *a, **k: None)
    nodes = [_node("m", "node-a", "http://172.16.10.12:8007"), _node("other", "node-b", "http://10.0.0.9:8007")]
    deployments = [
        DeploymentRecord(deployment_id="d1", workload_id="w1", hotkey="m", node_id="node-a",
                         state=DeploymentState.READY, endpoint="http://172.16.10.12:8007/inference/d1",
                         ssh_private_key="-----BEGIN KEY-----"),
        DeploymentRecord(deployment_id="d2", workload_id="w2", hotkey="other", node_id="node-b",
                         state=DeploymentState.READY, endpoint="http://10.0.0.9:8007/inference/d2",
                         ssh_private_key="-----BEGIN OTHER KEY-----"),
        DeploymentRecord(deployment_id="d3", workload_id="w1", hotkey="m", node_id="node-a",
                         state=DeploymentState.PENDING),
    ]
    saved = []
    monkeypatch.setattr(cp_routes.service, "list_nodes", lambda: nodes)
    monkeypatch.setattr(cp_routes.service, "list_deployments", lambda: deployments)
    monkeypatch.setattr(cp_routes.service, "list_leases", lambda hotkey: [])
    monkeypatch.setattr(cp_routes.service, "list_workloads", lambda: [])
    monkeypatch.setattr(cp_routes.service, "usage_summary", lambda: {"d1": {"requests": 3.0}, "d2": {"requests": 9.0}})
    monkeypatch.setattr(cp_routes.service, "repository", SimpleNamespace(
        get_deployment=lambda i: next((d for d in deployments if d.deployment_id == i), None),
        list_assignments=lambda hotkey=None, statuses=None: [1, 2] if hotkey == "m" else [1, 2, 3, 4]))

    def update(payload):
        saved.append(payload)
        return SimpleNamespace(model_dump=lambda mode=None: {"state": payload.state.value})

    monkeypatch.setattr(cp_routes.service, "update_deployment_status", update)
    app = FastAPI()
    app.include_router(cp_routes.router)
    return SimpleNamespace(client=TestClient(app), saved=saved, nodes=nodes)


def _report(miner, endpoint, deployment_id="d1"):
    body = {"deployment_id": deployment_id, "state": "ready"}
    if endpoint is not None:
        body["endpoint"] = endpoint
    return miner.client.post(f"/miner/v1/deployments/{deployment_id}/status", content=json.dumps(body),
                             headers=HEADERS)


@pytest.mark.parametrize("endpoint", [
    "https://yisfp-82-29-54-119.run.pinggy-free.link",          # what was reported on 1 December
    "https://yisfp-82-29-54-119.run.pinggy-free.link/inference/d1",
    "http://172.16.10.12:8007.evil.example/inference/d1",       # looks like the machine, isn't
    "http://172.16.10.12:8007@evil.example/inference/d1",
    "http://172.16.10.12:9999/inference/d1",                    # another port
    "https://172.16.10.12:8007/inference/d1",                   # another scheme
    "http://172.16.10.12:8007/inference/d2",                    # another deployment's path
    "http://172.16.10.12:8007/inference/d1/../../x",
    "http://172.16.10.12:8007/inference/d1?to=evil.example",
    "http://172.16.10.12:8007",
    "http://10.0.0.9:8007/inference/d1",                        # another miner's machine
    "http://[bad/inference/d1",
])
def test_a_model_address_that_is_not_on_the_miners_machines_is_refused(miner, endpoint):
    res = _report(miner, endpoint)
    assert res.status_code == 400, res.text
    assert "machines" in res.json()["detail"]
    assert miner.saved == []


@pytest.mark.parametrize("endpoint", [
    "http://172.16.10.12:8007/inference/d1",
    "http://172.16.10.12:8007/inference/d1/",
    "http://172.16.10.12:8007/vms/d1",
    "ssh://root@217.138.104.12:30001",   # a rented pod: not an http address
    None,                                # pulling / starting / failed reports carry none
])
def test_the_addresses_a_node_agent_reports_are_accepted(miner, endpoint):
    res = _report(miner, endpoint)
    assert res.status_code == 200, res.text
    assert [p.endpoint for p in miner.saved] == [endpoint]


def test_a_miner_whose_machines_report_no_address_is_not_judged(miner):
    miner.nodes[0].api_base_url = None
    assert _report(miner, "http://172.16.10.12:8007/inference/d1").status_code == 200


def test_a_machine_address_under_a_path_is_matched_whole(miner):
    miner.nodes[0].api_base_url = "https://box.example/agent/"
    assert _report(miner, "https://box.example/agent/inference/d1").status_code == 200
    assert _report(miner, "https://box.example/inference/d1").status_code == 400


def _stream(res):
    return [json.loads(line[6:]) for line in res.text.splitlines()
            if line.startswith("data: ") and line != "data: NO_ITEMS"]


def test_a_miner_reads_its_own_deployments_and_machines_only(miner):
    get = lambda path: miner.client.get(path, headers=HEADERS)  # noqa: E731
    instances = _stream(get("/miner/v1/instances"))
    assert [d["deployment_id"] for d in instances] == ["d1", "d3"]
    active = get("/miner/v1/active_instances").json()
    assert [d["deployment_id"] for d in active] == ["d1"]
    inventory = get("/miner/v1/inventory").json()
    assert [d["deployment_id"] for d in inventory["deployments"]] == ["d1", "d3"]
    assert [n["node_id"] for n in inventory["nodes"]] == ["node-a"]
    assert [n["node_id"] for n in _stream(get("/miner/v1/nodes"))] == ["node-a"]
    assert get("/miner/v1/stats").json() == {"deployments": 2, "leases": 2}
    assert _stream(get("/miner/v1/metrics")) == [{"deployment_id": "d1", "requests": 3.0}]
    # No stored SSH private key in any of the lists, and nothing of the other miner's.
    for text in (json.dumps(instances), json.dumps(active), json.dumps(inventory)):
        assert "ssh_private_key" not in text and "BEGIN" not in text and "10.0.0.9" not in text and "d2" not in text
