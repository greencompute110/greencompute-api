"""Adding a provider server: staff only, the SSH connection goes to the vetted
IP, and the gateway's node secret never reaches the box."""
import socket

import pytest
from greencompute_gateway.application.services import service
from greencompute_gateway.infrastructure import server_provisioner as sp
from greencompute_protocol import ProviderServerCreateRequest


def _req(**kw):
    base = dict(hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                ssh_host="203.0.113.10", ssh_password="pw")
    base.update(kw)
    return ProviderServerCreateRequest(**base)


def test_non_admin_cannot_add_a_server(monkeypatch):
    monkeypatch.setattr(service, "_hotkey_whitelisted", lambda hk: True)
    with pytest.raises(PermissionError):
        service.create_provider_server(_req(), user_id="u1", admin=False)


def _fake_dns(answers):
    """getaddrinfo that answers from a list, one answer per call."""
    calls = iter(answers)

    def getaddrinfo(host, port, *a, **k):
        try:
            ip = ipaddress_literal(host)
        except ValueError:
            ip = next(calls)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    return getaddrinfo


def ipaddress_literal(host):
    import ipaddress
    return str(ipaddress.ip_address(host))


def test_connect_ip_is_the_vetted_one(monkeypatch):
    # First lookup public, any later lookup internal: the pinned IP stays public.
    monkeypatch.setattr(sp.socket, "getaddrinfo", _fake_dns(["8.8.8.8", "8.8.8.8", "172.18.0.4"]))
    assert sp.resolve_guarded_ip("rebind.example", 22) == "8.8.8.8"


def test_internal_answer_is_refused(monkeypatch):
    monkeypatch.setattr(sp.socket, "getaddrinfo", _fake_dns(["172.18.0.4"] * 3))
    with pytest.raises(sp.HostNotAllowedError):
        sp.resolve_guarded_ip("rebind.example", 22)


def test_node_env_never_carries_the_gateway_secret(monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", "s" * 64)
    env = sp._render_env(hotkey="hk", payout="", auth_secret="a", api_base_url="http://x:8007",
                         node_id="n", gpu_model="rtx4090", gpu_count=1, vram_gb=24, cpu_cores=8,
                         memory_gb=64, hf_token="", control_plane_url="http://cp",
                         validator_url="http://v")
    assert "s" * 64 not in env
    assert "GREENCOMPUTE_INFERENCE_AUTH_SECRET=\n" in env


@pytest.mark.parametrize("address", ["100.64.0.1", "::ffff:172.18.0.2", "::ffff:127.0.0.1", "2002:ac12:2::1"])
def test_addresses_that_are_not_public_are_refused(address):
    with pytest.raises(sp.HostNotAllowedError):
        sp.resolve_and_guard_host(address, 22)
