"""/_metrics is for staff and a configured scraper, not the public."""
import pytest
from fastapi import HTTPException
from greencompute_persistence.metrics import metrics_access


def test_nobody_reads_metrics_without_a_key(monkeypatch):
    for name in ("GREENCOMPUTE_METRICS_TOKEN", "GREENCOMPUTE_ADMIN_API_KEY", "ADMIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert not metrics_access(None, None)
    assert not metrics_access("Bearer anything", None)
    assert not metrics_access(None, "")


def test_staff_key_or_metrics_token_reads_metrics(monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_ADMIN_API_KEY", "staff-key")
    monkeypatch.setenv("GREENCOMPUTE_METRICS_TOKEN", "scrape-token")
    assert metrics_access("Bearer staff-key", None)
    assert metrics_access(None, "staff-key")
    assert metrics_access("Bearer scrape-token", None)
    assert not metrics_access("Bearer wrong", None)
    assert not metrics_access("Basic staff-key", None)
    assert not metrics_access(None, "staff-ke")


@pytest.mark.parametrize("module", [
    "greencompute_gateway.main", "greencompute_control_plane.main",
    "greencompute_validator.main", "greencompute_builder.main",
])
def test_every_service_hides_metrics_from_the_public(monkeypatch, module):
    import importlib
    main = importlib.import_module(module)
    monkeypatch.setenv("GREENCOMPUTE_ADMIN_API_KEY", "staff-key")
    with pytest.raises(HTTPException) as refused:
        main.prometheus_metrics(authorization=None, x_api_key=None)
    assert refused.value.status_code == 404
    with pytest.raises(HTTPException):
        main.prometheus_metrics(authorization="Bearer nope", x_api_key=None)


def test_staff_read_the_gateway_metrics(monkeypatch):
    from greencompute_gateway import main
    monkeypatch.setenv("GREENCOMPUTE_ADMIN_API_KEY", "staff-key")
    text = main.prometheus_metrics(authorization="Bearer staff-key", x_api_key=None).body.decode()
    assert "greencompute_service_info" in text
