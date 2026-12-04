"""The public list of whitelisted miner hotkeys: hotkeys only, sorted, and
whether the whitelist is enforced."""
from datetime import UTC, datetime
from types import SimpleNamespace

from greencompute_validator.transport import routes


def test_public_whitelist_lists_hotkeys_only(monkeypatch):
    entries = [
        SimpleNamespace(hotkey="5HGjWAeFDfFCWPsjFQdVV2Msvz2XtMktvgocEZcCj68kUMaw", label="staff label",
                        notes="staff notes", energy_source="biogas", approved_at=datetime.now(UTC)),
        SimpleNamespace(hotkey="5CiPPseXPECbkjWCa6MnjNokrgYjMqmKndv2rSnekmSK2DjL", label="", notes=None,
                        energy_source="", approved_at=datetime.now(UTC)),
    ]
    monkeypatch.setattr(routes.service.repository, "list_whitelist", lambda: entries)
    monkeypatch.setattr(routes.validator_settings, "whitelist_enabled", True)
    out = routes.get_whitelisted_miners()
    assert out == {"enabled": True, "hotkeys": [
        "5CiPPseXPECbkjWCa6MnjNokrgYjMqmKndv2rSnekmSK2DjL", "5HGjWAeFDfFCWPsjFQdVV2Msvz2XtMktvgocEZcCj68kUMaw"]}  # //Ferdie, //Eve
    monkeypatch.setattr(routes.validator_settings, "whitelist_enabled", False)
    assert routes.get_whitelisted_miners()["enabled"] is False
