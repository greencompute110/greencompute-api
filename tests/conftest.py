from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("GREENCOMPUTE_BUILD_EXECUTION_MODE", "simulated")
# Tests never email anyone: payment emails are off and point nowhere unless a
# test turns them on (tests/unit/test_payment_emails.py, with the POST mocked).
os.environ["GREENCOMPUTE_PAYMENT_EMAILS_ENABLED"] = "false"
os.environ["WEBSITE_NOTIFY_URL"] = "http://127.0.0.1:9/api/internal/notify"
# Sanctions screening never reaches the network in tests: the Chainalysis
# oracle is off unless a test turns it on with its RPC call mocked, and the
# lists are loaded from fixtures (tests/unit/test_sanctions.py).
os.environ["GREENCOMPUTE_SANCTIONS_ORACLE_ENABLED"] = "false"
# The TLS certificate watch never connects anywhere in tests
# (tests/unit/test_tls_watch.py calls it with the connection faked).
os.environ["GREENCOMPUTE_TLS_WATCH_ENABLED"] = "false"
# Miners sign with a shared secret in most tests (the local development
# mode); it is off by default everywhere else. tests/unit/test_miner_auth.py
# covers the default.
os.environ["GREENCOMPUTE_MINER_HMAC_AUTH"] = "true"

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
SRC_PATHS = [
    WORKSPACE_ROOT / "greencompute/protocol/src",
    ROOT / "packages/persistence/src",
    ROOT / "services/gateway/src",
    ROOT / "services/control-plane/src",
    ROOT / "services/validator/src",
    ROOT / "services/builder/src",
]

for path in SRC_PATHS:
    sys.path.insert(0, str(path))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_key_rate_limits():
    """Each test starts with every API key's request allowance full (the
    per-key rate limit is per process; tests reuse key ids)."""
    from greencompute_gateway.transport import security

    security.key_rate_limiter.clear()
    yield


@pytest.fixture(autouse=True)
def _fresh_account_gates():
    """Suspended accounts and new-account counts are remembered per process;
    each test has its own database and starts with none."""
    from greencompute_gateway.application import account_suspension, signup_limits

    account_suspension.forget()
    signup_limits.reset()
    yield
    account_suspension.forget()
    signup_limits.reset()


@pytest.fixture(autouse=True)
def _fresh_unmatched_alerts():
    """The gateway remembers, per process, which unmatched payments it already
    alerted on; tests reuse deposit refs, so each starts with none."""
    from greencompute_gateway.application import billing_service

    billing_service._ALERTED_UNMATCHED.clear()
    yield
