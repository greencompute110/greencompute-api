"""The network report const asked subnet 110 to publish: GPUs by type and by
farmer, revenue, buybacks, and farmers' monthly statements.

Covered: nothing is public until published; what counts as revenue (real
payments without bonuses, never staff credit; card chargebacks; excluded
accounts; the counting-from date); GPU-hours and revenue per machine; which
machines are listed, online, hidden and whose; farmers and their labels;
the buyback sum (gamma payments already bought back, treasury spends
count), due only once its period (a quarter by default) has ended;
contracts as a revenue stream and as capacity; the public GPU bands and
shares (rounded down, never exact unless staff choose); statements and
payments; and that every staff route needs an admin key."""
import asyncio
import json
import time
import types
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from greencompute_gateway.application import network_report as report
from greencompute_gateway.infrastructure.repository import GatewayRepository
from greencompute_gateway.main import app
from greencompute_gateway.transport import routes, security
from greencompute_persistence import CredentialStore, FixedWindowRateLimiter, session_scope
from greencompute_persistence.orm import (
    APIKeyORM,
    CryptoInvoiceORM,
    DeploymentORM,
    GammaSpendORM,
    KeyValueStateORM,
    LedgerEntryORM,
    NodeFarmerORM,
    NodeInventoryORM,
    UserORM,
    WorkloadORM,
)

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)   # a Tuesday, in the fourth quarter
JANUARY = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)  # the quarter NOW is in has ended
G = 10**9


@pytest.fixture(autouse=True)
def _fixed_list_prices(monkeypatch):
    """The figures in these tests are worked out by hand at these list
    prices, so they don't change when the price list does."""
    from greencompute_protocol import GPU_RATE_CENTS_PER_HOUR

    monkeypatch.setitem(GPU_RATE_CENTS_PER_HOUR, "rtx4090", 40)
    monkeypatch.setitem(GPU_RATE_CENTS_PER_HOUR, "rtx5090", 70)


@pytest.fixture
def env(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'gc.sqlite'}"
    repo = GatewayRepository(database_url=url, bootstrap=True)
    monkeypatch.setattr(routes.service, "repository", repo)
    monkeypatch.setattr(security, "credential_store", CredentialStore(session_factory=repo.session_factory))
    monkeypatch.setattr(security, "rate_limiter", FixedWindowRateLimiter())
    monkeypatch.setenv("GREENCOMPUTE_GAMMA_SERVICE_HOTKEYS", "5CwckYmAV3fET8V9KTKfqds6BnRGACAgofECQqdYfa2Q9rvp")
    monkeypatch.setattr("greencompute_gateway.infrastructure.price_feed.get_price", lambda currency: 400.0)
    report._forget_cache()
    sf = repo.session_factory
    # The scenarios below read the public split by payment method; that it is off as shipped
    # is checked by test_the_public_report_gives_usd_totals_only.
    monkeypatch.setitem(report.DEFAULT_SETTINGS, "show_currencies", True)
    with session_scope(sf) as s:
        for uid in ("cust", "staff-test"):
            s.add(UserORM(user_id=uid, username=uid, email=f"{uid}@x.io", display_name=uid, profile_metadata={},
                          balance_credits=0, created_at=NOW))
        s.add(APIKeyORM(key_id="admin", user_id=None, name="admin", admin=True, scopes=[], secret="gk_admin"))
        s.add(APIKeyORM(key_id="user", user_id="cust", name="user", admin=False, scopes=[], secret="gk_user"))
        for node_id, model, count, seen in (
            ("node-a1", "rtx4090", 8, NOW - timedelta(minutes=2)),
            ("node-a2", "RTX 4090", 8, NOW - timedelta(days=5)),      # silent for 5 days: listed, offline
            ("node-b1", "rtx5090", 8, NOW - timedelta(minutes=1)),
            ("node-old", "a4000", 10, NOW - timedelta(days=160)),     # long gone: not listed
        ):
            s.add(NodeInventoryORM(node_id=node_id, hotkey="hk", server_id="srv",
                                   payload={"gpu_model": model, "gpu_count": count}, observed_at=seen))
        s.add(WorkloadORM(workload_id="w1", owner_user_id="cust", name="w", image="i", kind="pod",
                          security_tier="standard", pricing_class="standard", requirements={}, runtime={},
                          lifecycle={}, metadata_json={}, tags=[]))
        for dep, node in (("dep-a", "node-a1"), ("dep-b", "node-b1")):
            s.add(DeploymentORM(deployment_id=dep, workload_id="w1", owner_user_id="cust", node_id=node,
                                state="ready", hotkey="hk", requested_instances=1))
    return types.SimpleNamespace(sf=sf)


def ledger(env, entry_id, cents, *, kind="topup", ref=None, when=NOW, user="cust", reference=None, description="x"):
    with session_scope(env.sf) as s:
        s.add(LedgerEntryORM(entry_id=entry_id, user_id=user, amount_cents=cents, balance_after=0, kind=kind,
                             deposit_ref=ref, reference_id=reference, description=description, created_at=when))


def call(method, path, body=None, *, key=None, query=b""):
    raw = json.dumps(body).encode() if body is not None else b""
    headers = [(b"content-type", b"application/json"), (b"host", b"api.test")]
    if key:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": query, "headers": headers,
        "client": ("203.0.113.9", 1), "server": ("api.test", 80),
    }
    sent = {"status": None, "body": b"", "headers": {}}
    chunks = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]
            sent["headers"] = {k.decode().lower(): v.decode() for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            sent["body"] += message.get("body", b"")

    asyncio.run(app(scope, receive, send))
    call.last_headers = sent["headers"]
    return sent["status"], json.loads(sent["body"] or b"null")


# --- published or not ---------------------------------------------------------------


def test_nothing_is_public_until_published(env):
    assert report.get_settings(env.sf)["published"] is False
    status, body = call("GET", "/platform/report")
    assert status == 404 and body["error"]["code"] == "not_found"
    status, _ = call("PUT", "/platform/admin/report/settings", {"published": True}, key="gk_admin")
    assert status == 200
    status, body = call("GET", "/platform/report")
    assert status == 200 and body["published"] is True and body["netuid"] == 110
    assert call.last_headers.get("access-control-allow-origin") == "*"
    # Unpublishing takes it down at once, cache or not.
    call("PUT", "/platform/admin/report/settings", {"published": False}, key="gk_admin")
    assert call("GET", "/platform/report")[0] == 404


def test_gpus_and_money_are_two_public_pages_kept_apart(env):
    """The network report is the GPUs and nothing about money; revenue and
    buybacks are a page of their own with no GPU counts. Each has its own
    switch, and neither switch moves the other page."""
    ledger(env, "e1", 1200, ref="stripe:cs_1", when=NOW - timedelta(days=9))
    assert call("GET", "/platform/revenue")[0] == 404
    status, settings = call("PUT", "/platform/admin/report/settings", {"published": True}, key="gk_admin")
    assert status == 200 and (settings["published"], settings["revenue_published"]) == (True, False)
    assert call("GET", "/platform/revenue")[0] == 404  # publishing the GPUs publishes no money
    status, gpus = call("GET", "/platform/report")
    assert status == 200 and set(gpus) == {"generated_at", "netuid", "published", "gpus", "revenue_published"}
    assert gpus["revenue_published"] is False
    text = json.dumps(gpus).lower().replace("revenue_published", "")
    assert not [w for w in ("usd", "revenue", "buyback", "gamma", "since", "period", "paid") if w in text]

    call("PUT", "/platform/admin/report/settings", {"revenue_published": True}, key="gk_admin")
    status, money = call("GET", "/platform/revenue")
    assert status == 200 and call.last_headers.get("access-control-allow-origin") == "*"
    assert set(money) == {"generated_at", "netuid", "published", "since", "period", "revenue", "buybacks",
                          "contracts", "report_published"}
    assert money["published"] is True and money["report_published"] is True
    assert "gpus" not in money and money["revenue"]["total_usd"] == "12.00"
    assert call("GET", "/platform/report")[1]["revenue_published"] is True
    # Together the two give what the one build holds, and nothing else.
    whole = report.build(env.sf)
    assert gpus["gpus"] == whole["gpus"] and money["buybacks"] == whole["buybacks"]
    assert {k: money[k] for k in ("since", "period", "contracts")} == {k: whole[k] for k in ("since", "period", "contracts")}

    # Each switch takes down its own page only, at once.
    call("PUT", "/platform/admin/report/settings", {"published": False}, key="gk_admin")
    assert call("GET", "/platform/report")[0] == 404
    status, money = call("GET", "/platform/revenue")
    assert status == 200 and money["report_published"] is False and money["published"] is True
    call("PUT", "/platform/admin/report/settings", {"published": True, "revenue_published": False}, key="gk_admin")
    assert call("GET", "/platform/revenue")[0] == 404 and call("GET", "/platform/report")[0] == 200
    assert call("PUT", "/platform/admin/report/settings", {"revenue_published": "yes"}, key="gk_admin")[0] == 400


def test_settings_saved_when_the_two_were_one_page_keep_both_public(env):
    """Settings stored before the pages were split have one switch. Read
    back, the revenue page is as public as the report was; the first save
    writes that down, and from then on the two switches are separate."""
    with session_scope(env.sf) as s:
        s.add(KeyValueStateORM(key=report.SETTINGS_KEY, value=json.dumps({"published": True, "period": "quarter"}),
                               updated_at=NOW))
    assert report.get_settings(env.sf)["revenue_published"] is True
    assert report.public_report(env.sf) is not None and report.public_revenue(env.sf) is not None
    report.update_settings(env.sf, {"period": "month"})  # an unrelated change moves neither page
    assert (report.get_settings(env.sf)["published"], report.get_settings(env.sf)["revenue_published"]) == (True, True)
    report.update_settings(env.sf, {"published": False})  # the report's switch only
    assert report.public_report(env.sf) is None and report.public_revenue(env.sf) is not None
    # And one stored unpublished stays unpublished on both.
    with session_scope(env.sf) as s:
        s.get(KeyValueStateORM, report.SETTINGS_KEY).value = json.dumps({"published": False})
    report._forget_cache()
    assert report.get_settings(env.sf)["revenue_published"] is False and report.public_revenue(env.sf) is None


def test_public_report_cache_is_single_flight_and_never_outlives_a_change(env, monkeypatch):
    import threading

    report.update_settings(env.sf, {"published": True})
    builds, real_build = [], report.build
    gate = threading.Event()

    def slow_build(session_factory, **kwargs):
        builds.append(1)
        gate.wait(5)
        return real_build(session_factory, **kwargs)

    monkeypatch.setattr(report, "build", slow_build)
    results = []
    threads = [threading.Thread(target=lambda: results.append(report.public_report(env.sf))) for _ in range(6)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(10)
    assert len(builds) == 1 and len(results) == 6 and all(r is not None for r in results)
    # A build in flight when the report is unpublished is thrown away.
    report._forget_cache()
    gate.clear()
    out = []
    t = threading.Thread(target=lambda: out.append(report.public_report(env.sf)))
    t.start()
    while len(builds) < 2:
        pass
    report.update_settings(env.sf, {"published": False})
    gate.set()
    t.join(10)
    assert out == [None] and report.public_report(env.sf) is None
    # One build serves both pages.
    monkeypatch.setattr(report, "build", real_build)
    report.update_settings(env.sf, {"published": True, "revenue_published": True})
    counted = []
    monkeypatch.setattr(report, "build", lambda sf, **kw: (counted.append(1), real_build(sf, **kw))[1])
    assert report.public_report(env.sf) and report.public_revenue(env.sf) and report.public_report(env.sf)
    assert len(counted) == 1


def test_staff_routes_need_an_admin_key(env):
    for method, path, body in (
        ("GET", "/platform/admin/report", None),
        ("PUT", "/platform/admin/report/settings", {"published": True}),
        ("POST", "/platform/admin/farmers", {"name": "X"}),
        ("PATCH", "/platform/admin/farmers/f1", {"name": "Y"}),
        ("PUT", "/platform/admin/machines/node-a1", {"hidden": True}),
        ("GET", "/platform/admin/buyback", None),
        ("POST", "/platform/admin/farmers/f1/payments", {"month": "2026-11", "amount_usd": 5}),
        ("DELETE", "/platform/admin/farmer-payments/p1", None),
    ):
        assert call(method, path, body)[0] == 401, path
        assert call(method, path, body, key="gk_user")[0] == 403, path
    assert call("GET", "/platform/admin/farmers/f1/statement", key="gk_user", query=b"month=2026-11")[0] == 403
    assert report.get_settings(env.sf)["published"] is False


def test_contract_routes_need_an_admin_key(env):
    for method, path, body in (
        ("POST", "/platform/admin/contracts", {"name": "X", "starts_on": "2026-11-01"}),
        ("PATCH", "/platform/admin/contracts/c1", {"name": "Y"}),
        ("POST", "/platform/admin/contracts/c1/payments", {"received_on": "2026-11-02", "amount_usd": 5}),
        ("PATCH", "/platform/admin/contract-payments/p1", {"amount_usd": 6}),
        ("DELETE", "/platform/admin/contract-payments/p1", None),
        ("DELETE", "/platform/admin/contracts/c1", None),
    ):
        assert call(method, path, body)[0] == 401, path
        assert call(method, path, body, key="gk_user")[0] == 403, path
    assert report.list_contracts(env.sf) == []


def test_settings_are_checked(env):
    # What the owner asked for is the default: quarters, bands, no GPU-hours.
    defaults = report.get_settings(env.sf)
    assert (defaults["period"], defaults["gpu_detail"], defaults["show_providers"], defaults["show_gpu_hours"]) == (
        "quarter", "bands", True, False)
    for bad in ({"since": "yesterday"}, {"revenue_basis": "profit"}, {"listed_within_days": 0},
                {"published": "yes"}, {"excluded_user_ids": "cust"}, {"colour": "green"}, {"period": "year"},
                {"period": None}, {"gpu_detail": "rough"}, {"show_providers": "no"}, {"show_gpu_hours": 1}):
        with pytest.raises(report.ReportError):
            report.update_settings(env.sf, bad)
    out = report.update_settings(env.sf, {"since": "2026-10-01", "revenue_basis": "usage", "listed_within_days": 7,
                                          "excluded_user_ids": ["b", "a", "a"], "period": "month",
                                          "gpu_detail": "exact", "show_providers": False, "show_gpu_hours": True})
    assert out["excluded_user_ids"] == ["a", "b"] and report.get_settings(env.sf) == out
    assert (out["period"], out["gpu_detail"], out["show_providers"], out["show_gpu_hours"]) == (
        "month", "exact", False, True)
    status, body = call("PUT", "/platform/admin/report/settings", {"since": "soon"}, key="gk_admin")
    assert status == 400 and "YYYY-MM-DD" in body["detail"]


# --- revenue ------------------------------------------------------------------------


def test_revenue_is_what_customers_paid_without_bonuses_or_staff_credit(env):
    with session_scope(env.sf) as s:
        s.add(CryptoInvoiceORM(invoice_id="inv1", user_id="cust", currency="usdc-base", amount_usd=20.0,
                               amount_crypto=20.0, bonus_pct=0.05, total_credits=2100, deposit_address="0xabc",
                               status="confirmed", created_at=NOW, expires_at=NOW))
    ledger(env, "card", 2000, ref="stripe:cs_1", when=NOW - timedelta(days=1))
    ledger(env, "usdc", 2100, ref="usdc-base:0xabc:1", reference="inv1", when=NOW - timedelta(days=2))  # +5% bonus
    ledger(env, "alpha", 1100, ref="alpha:9:4", when=NOW - timedelta(days=2))        # +10% alpha bonus, no invoice
    ledger(env, "manual", 5000, ref="manual:tao:0xdead", when=NOW - timedelta(days=9))  # staff confirmed a real tx
    ledger(env, "gamma", 700, ref="gamma:110:0:svc:hk:7", when=NOW - timedelta(days=3))
    ledger(env, "gift", 9900, ref=None, when=NOW - timedelta(days=1))                 # staff credit: not revenue
    ledger(env, "cb", -500, kind="chargeback", when=NOW)                              # a card payment reversed
    ledger(env, "ours", 4000, ref="stripe:cs_2", user="staff-test", when=NOW)         # our own test account
    ledger(env, "early", 7700, ref="stripe:cs_0", when=datetime(2026, 10, 30, tzinfo=UTC))  # before the start
    report.update_settings(env.sf, {"excluded_user_ids": ["staff-test"], "period": "week"})
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]  # staff: up to now
    by = {m["method"]: m["usd"] for m in revenue["by_method"]}
    assert by == {"gamma": "7.00", "contract": "0.00", "card": "15.00", "crypto": "80.00"}
    assert [m["method"] for m in revenue["by_method"]] == ["gamma", "contract", "card", "crypto"]
    assert revenue["total_usd"] == "102.00" and revenue["basis"] == "paid" and revenue["through"] == "2026-11-24"
    this_week = revenue["periods"][0]
    assert (this_week["start"], this_week["end"], this_week["complete"], this_week["card_usd"]) == (
        "2026-11-23", "2026-11-29", False, "15.00")
    last_week = revenue["periods"][1]
    assert (last_week["crypto_usd"], last_week["gamma_usd"], last_week["usd"], last_week["complete"]) == (
        "30.00", "7.00", "37.00", True)
    assert last_week["to_buy_back_usd"] == "30.00" and last_week["counted_from"] is None
    assert revenue["days"][0] == {"day": "2026-11-24", "usd": "-5.00"}
    # By quarter, the default: one row, the quarter in progress, counted from the start date.
    report.update_settings(env.sf, {"period": "quarter"})
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert [(q["start"], q["end"], q["counted_from"], q["complete"], q["usd"]) for q in revenue["periods"]] == [
        ("2026-10-01", "2026-12-31", "2026-11-01", False, "102.00")]
    # Counting from October includes the earlier payment.
    report.update_settings(env.sf, {"since": "2026-10-01"})
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["total_usd"] == "179.00"


def test_the_public_report_stops_at_the_last_completed_period(env):
    """By week, NOW being a Tuesday: the public sees money and GPU-hours
    through Sunday the 22nd, totals included, so polling can't show a payment
    as it lands or how many GPUs are rented this minute. That is so whatever
    the period is (public_through "week", the default); "day" runs through
    yesterday, and "period" shows completed periods only."""
    assert report.get_settings(env.sf)["public_through"] == "week"
    report.update_settings(env.sf, {"period": "week", "show_gpu_hours": True})
    ledger(env, "last-week", 3000, ref="usdc-base:0x1:1", when=datetime(2026, 11, 20, 9, tzinfo=UTC))
    ledger(env, "sunday-night", 700, ref="stripe:cs_s", when=datetime(2026, 11, 22, 23, 59, tzinfo=UTC))
    ledger(env, "monday", 4321, ref="usdc-base:0x2:1", when=datetime(2026, 11, 23, 0, 30, tzinfo=UTC))
    ledger(env, "today", 900, ref="stripe:cs_t", when=NOW)
    ledger(env, "use-old", -400, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
           when=datetime(2026, 11, 21, tzinfo=UTC))
    ledger(env, "use-now", -800, kind="usage", reference="dep-a", description="GPU usage 2× GPU @ $0.40/hr")
    public = report.build(env.sf, now=NOW)
    revenue = public["revenue"]
    assert revenue["through"] == "2026-11-22" and revenue["total_usd"] == "37.00"
    assert {m["method"]: m["usd"] for m in revenue["by_method"]} == {
        "gamma": "0.00", "contract": "0.00", "card": "7.00", "crypto": "30.00"}
    assert revenue["periods"][0]["start"] == "2026-11-16" and "days" not in revenue
    assert all(w["complete"] for w in revenue["periods"])
    assert revenue["next_figures_on"] == "2026-11-30"      # when the week in progress will show
    assert revenue["compute_delivered"] == {"usd": "4.00", "gpu_hours": "10.0"}
    assert revenue["periods"][0]["gpu_hours"] == "10.0"
    assert public["buybacks"]["to_buy_back_usd"] == "37.00" and public["buybacks"]["next_due"] == "2026-11-30"
    assert public["buybacks"]["accruing_usd"] == "0.00" and "settle_now_usd" not in public["buybacks"]
    assert revenue["public_through"] == "week"
    # GPU-hours and compute charged are off the public report unless staff turn them on.
    report.update_settings(env.sf, {"show_gpu_hours": False})
    quiet = report.build(env.sf, now=NOW)["revenue"]
    assert "compute_delivered" not in quiet
    assert not [k for row in quiet["periods"] for k in row if k in ("gpu_hours", "compute_usd")]
    # Staff see up to now, GPU-hours included, whatever the public setting.
    staff = report.build(env.sf, admin=True, now=NOW)
    assert staff["revenue"]["total_usd"] == "89.21" and staff["revenue"]["compute_delivered"]["gpu_hours"] == "30.0"
    assert staff["revenue"]["next_figures_on"] is None and "public_through" not in staff["revenue"]
    assert (staff["buybacks"]["to_buy_back_usd"], staff["buybacks"]["accruing_usd"]) == ("37.00", "52.21")
    # Before the first completed week there is nothing to show yet.
    report.update_settings(env.sf, {"since": "2026-11-23"})
    early = report.build(env.sf, now=NOW)["revenue"]
    assert (early["through"], early["total_usd"], early["periods"]) == (None, "0.00", [])
    # By quarter, the public still sees through the last completed week: the quarter in progress, so far.
    report.update_settings(env.sf, {"since": "2026-11-01", "period": "quarter"})
    public = report.build(env.sf, now=NOW)
    assert (public["period"], public["revenue"]["through"], public["revenue"]["total_usd"]) == (
        "quarter", "2026-11-22", "37.00")
    assert [(q["start"], q["end"], q["complete"], q["usd"]) for q in public["revenue"]["periods"]] == [
        ("2026-10-01", "2026-12-31", False, "37.00")]
    assert public["revenue"]["next_figures_on"] == "2026-11-30"
    # None of it is due yet: it builds up until the quarter ends.
    assert (public["buybacks"]["to_buy_back_usd"], public["buybacks"]["accruing_usd"],
            public["buybacks"]["next_due"]) == ("0.00", "37.00", "2027-01-01")
    # "day": through yesterday (Monday the 23rd), never today.
    report.update_settings(env.sf, {"public_through": "day"})
    daily = report.build(env.sf, now=NOW)["revenue"]
    assert (daily["through"], daily["total_usd"], daily["next_figures_on"], daily["public_through"]) == (
        "2026-11-23", "80.21", "2026-11-25", "day")
    # "now": everything to date, today included, the same totals staff see.
    report.update_settings(env.sf, {"public_through": "now"})
    live = report.build(env.sf, now=NOW)["revenue"]
    staff = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert (live["through"], live["total_usd"], live["next_figures_on"], live["public_through"]) == (
        NOW.date().isoformat(), staff["total_usd"], None, "now")
    # "period": nothing of the quarter in progress is public; it all shows once it has ended.
    report.update_settings(env.sf, {"public_through": "period"})
    public = report.build(env.sf, now=NOW)
    assert (public["revenue"]["through"], public["revenue"]["total_usd"]) == (None, "0.00")
    assert public["revenue"]["periods"] == [] and public["revenue"]["next_figures_on"] == "2027-01-01"
    assert (public["buybacks"]["to_buy_back_usd"], public["buybacks"]["accruing_usd"],
            public["buybacks"]["next_due"]) == ("0.00", "0.00", "2027-01-01")
    later = report.build(env.sf, now=JANUARY)
    assert (later["revenue"]["through"], later["revenue"]["total_usd"]) == ("2026-12-31", "89.21")
    assert [(q["start"], q["end"], q["counted_from"], q["complete"], q["usd"], q["to_buy_back_usd"])
            for q in later["revenue"]["periods"]] == [
        ("2026-10-01", "2026-12-31", "2026-11-01", True, "89.21", "89.21")]
    assert (later["buybacks"]["to_buy_back_usd"], later["buybacks"]["next_due"]) == ("89.21", "2027-04-01")


def test_compute_delivered_and_the_usage_basis(env):
    for i in range(10):
        ledger(env, f"a{i}", -40, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
               when=NOW - timedelta(hours=i))
    ledger(env, "b0", -280, kind="usage", reference="dep-b", description="GPU usage 2× GPU @ $0.70/hr (final minute)")
    ledger(env, "pm", -80, kind="usage", reference="dep-a", description="Private model Llama · 1 GPU at $0.40/hr")
    ledger(env, "inf", -3, kind="inference", description="Inference m: 1 in + 1 out tokens")
    ledger(env, "sto", -100, kind="storage", reference="dep-a", description="Saved-pod storage $1.00/day")
    ledger(env, "adj", -5000, kind="adjustment", description="Manual admin debit")  # not compute
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert revenue["compute_delivered"] == {"usd": "8.63", "gpu_hours": "16.0"}  # 10 + 4 + 2 GPU-hours
    assert revenue["total_usd"] == "0.00"  # nothing was paid in
    report.update_settings(env.sf, {"revenue_basis": "usage"})
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert revenue["total_usd"] == "8.63" and revenue["basis"] == "usage"
    _, _, by_node = report.compute_delivered(env.sf, NOW - timedelta(days=30))
    assert by_node["node-a1"]["cents"] == 480 and round(by_node["node-a1"]["gpu_hours"], 1) == 12.0
    assert by_node["node-b1"]["cents"] == 280 and round(by_node["node-b1"]["gpu_hours"], 1) == 4.0


# --- GPUs, machines and farmers -----------------------------------------------------


def test_gpus_by_type_and_by_farmer(env):
    a = report.create_farmer(env.sf, name="Acme Hosting")
    b = report.create_farmer(env.sf, name="Nordic GPUs")
    assert (a["public_label"], b["public_label"]) == ("Farmer A", "Farmer B")
    report.assign_machine(env.sf, "node-a1", farmer_id=a["farmer_id"])
    report.assign_machine(env.sf, "node-a2", farmer_id=a["farmer_id"])
    report.update_settings(env.sf, {"gpu_detail": "exact"})
    gpus = report.build(env.sf, now=NOW)["gpus"]
    assert gpus["detail"] == "exact"
    assert (gpus["gpus"], gpus["online_gpus"], gpus["machines"], gpus["machines_online"]) == (24, 16, 3, 2)
    assert (gpus["contract_gpus"], gpus["total_gpus"]) == (0, 24)
    assert [(m["label"], m["gpus"], m["online_gpus"]) for m in gpus["by_model"]] == [
        ("RTX 4090", 16, 8), ("RTX 5090", 8, 8)]
    assert [(f["farmer"], f["gpus"], f["online_gpus"]) for f in gpus["by_farmer"]] == [
        ("Farmer A", 16, 8), ("Unassigned", 8, 8)]
    # Shares are of capacity at list price: 16 x $0.40 against 8 x $0.70.
    assert [f["share_pct"] for f in gpus["by_farmer"]] == [53.3, 46.7]
    assert "usd_per_hour" not in gpus["by_farmer"][0]
    # The public report never carries a farmer's name or id; staff's does.
    assert "Acme" not in json.dumps(report.build(env.sf, now=NOW))
    admin = report.build(env.sf, admin=True, now=NOW)["gpus"]["by_farmer"][0]
    assert admin["name"] == "Acme Hosting" and admin["farmer_id"] == a["farmer_id"]
    assert admin["usd_per_hour"] == "6.40"
    # A hidden machine and one silent past the listing window are left out.
    report.assign_machine(env.sf, "node-b1", hidden=True)
    report.update_settings(env.sf, {"listed_within_days": 3})
    gpus = report.build(env.sf, now=NOW)["gpus"]
    assert (gpus["gpus"], gpus["machines"]) == (8, 1)
    listed = {m["node_id"]: m["listed"] for m in report.machines(env.sf, now=NOW)}
    assert listed == {"node-a1": True, "node-a2": False, "node-b1": False, "node-old": False}


def test_a_farmers_miner_hotkey_is_set_through_the_staff_routes(env):
    """A provider's own miner hotkey on the subnet (its proxy miner): the
    hotkey whose on-chain capacity commitment the validator audits against
    that provider's machines and contracts."""
    hotkey = "5D53sX6AwAzXUB24G85Ch35hYr5rCpXjYFWpFTe4uzBb75sL"
    status, made = call("POST", "/platform/admin/farmers", {"name": "Acme", "hotkey": hotkey}, key="gk_admin")
    assert status == 200 and made["hotkey"] == hotkey
    status, plain = call("POST", "/platform/admin/farmers", {"name": "Plain"}, key="gk_admin")
    assert status == 200 and plain["hotkey"] is None
    # One provider's only, and a real address.
    status, body = call("POST", "/platform/admin/farmers", {"name": "Copy", "hotkey": hotkey}, key="gk_admin")
    assert status == 400 and "already Farmer A's" in body["error"]["message"]
    status, body = call("PATCH", f"/platform/admin/farmers/{plain['farmer_id']}", {"hotkey": "nope"}, key="gk_admin")
    assert status == 400 and "Bittensor address" in body["error"]["message"]
    status, cleared = call("PATCH", f"/platform/admin/farmers/{made['farmer_id']}", {"hotkey": ""}, key="gk_admin")
    assert status == 200 and cleared["hotkey"] is None
    status, body = call("GET", "/platform/admin/report", key="gk_admin")
    assert {f["name"]: f["hotkey"] for f in body["farmers"]} == {"Acme": None, "Plain": None}
    # No capacity audit yet: the report has no such part, for staff or for the public.
    assert "capacity_audit" not in body["report"] and "on_chain" not in body["preview"]


def test_farmers_labels_terms_and_changes(env):
    first = report.create_farmer(env.sf, name="  Acme   Hosting ", terms={"revenue_share_pct": 70})
    assert first["name"] == "Acme Hosting" and first["terms"]["revenue_share_pct"] == 70.0
    for _ in range(26):
        last = report.create_farmer(env.sf, name=f"F{_}")
    assert last["public_label"] == "Farmer AA"
    for bad in ({"name": "Acme Hosting"}, {"name": "New", "public_label": "Farmer A"}, {"name": ""},
                {"name": "T", "terms": {"revenue_share_pct": 140}}, {"name": "T", "terms": {"usd_per_gpu_hour": -1}}):
        with pytest.raises(report.ReportError):
            report.create_farmer(env.sf, **bad)
    changed = report.update_farmer(env.sf, first["farmer_id"], {"public_label": "Provider One", "archived": True})
    assert changed["public_label"] == "Provider One" and changed["archived"] is True
    # Changing one term keeps the others.
    report.update_farmer(env.sf, first["farmer_id"], {"terms": {"usd_per_gpu_hour": 0.25, "monthly_fee_usd": 500}})
    kept = report.update_farmer(env.sf, first["farmer_id"], {"terms": {"revenue_share_pct": 60}})
    assert kept["terms"] == {"usd_per_gpu_hour": 0.25, "revenue_share_pct": 60.0, "monthly_fee_usd": 500.0}
    with pytest.raises(report.ReportError):
        report.create_farmer(env.sf, name={"a": 1})
    with pytest.raises(report.ReportError):
        report.update_farmer(env.sf, first["farmer_id"], {"public_label": "Farmer B"})
    assert report.update_farmer(env.sf, "nope", {"name": "x"}) is None
    assert report.assign_machine(env.sf, "no-such-node", farmer_id=None) is None
    with pytest.raises(report.ReportError):
        report.assign_machine(env.sf, "node-a1", farmer_id="no-such-farmer")
    status, body = call("PUT", "/platform/admin/machines/node-a1", {"farmer_id": first["farmer_id"]}, key="gk_admin")
    assert status == 200 and body["farmer_id"] == first["farmer_id"]
    status, body = call("PUT", "/platform/admin/machines/node-a1", {"farmer_id": None}, key="gk_admin")
    assert status == 200 and body["farmer_id"] is None
    with session_scope(env.sf) as s:
        assert s.get(NodeFarmerORM, "node-a1").farmer_id is None


# --- buybacks -----------------------------------------------------------------------


def _treasury_spend(env, spend_id, gamma, when=NOW):
    with session_scope(env.sf) as s:
        s.add(GammaSpendORM(spend_id=spend_id, netuid=110, subnet_counter=0, service_hotkey="svc", hotkey="tre",
                            kind="treasury", amount_raw=gamma * G, total_raw=gamma * G, block_number=9_577_000,
                            tx_hash="0x" + "ab" * 32, observed_at=when))


def test_buyback_owes_card_and_crypto_revenue_less_what_was_bought_back(env):
    ledger(env, "card", 6000, ref="stripe:cs_1")
    ledger(env, "tao", 4000, ref="tao:9:1")
    ledger(env, "gamma", 2500, ref="gamma:110:0:svc:hk:25")  # bought back when the customer minted it
    with session_scope(env.sf) as s:
        s.add(GammaSpendORM(spend_id="c1", netuid=110, subnet_counter=0, service_hotkey="svc", hotkey="cus",
                            kind="customer", amount_raw=25 * G, total_raw=25 * G, block_number=9_576_000,
                            observed_at=NOW))
    _treasury_spend(env, "b1", 30, NOW - timedelta(days=1))
    _treasury_spend(env, "b0", 500, datetime(2026, 10, 1, tzinfo=UTC))  # before the counting-from date
    # While the quarter runs nothing is due: the $100 builds up, and falls due on 1 January.
    out = report.buyback(env.sf, now=NOW)
    assert (out["period"], out["revenue_usd"], out["to_buy_back_usd"], out["accruing_usd"], out["next_due"]) == (
        "quarter", "125.00", "0.00", "100.00", "2027-01-01")
    assert (out["bought_back_usd"], out["outstanding_usd"], out["commands"], out["tao_to_mint"]) == (
        "30.00", "0.00", [], None)
    # To settle everything up to today anyway: $100 less the $30 already bought back.
    assert (out["settle_now_usd"], out["settle_now_tao"]) == ("70.00", "0.1750")
    assert out["periods"] == [{"start": "2026-10-01", "end": "2026-12-31", "counted_from": "2026-11-01",
                               "complete": False, "revenue_usd": "125.00", "gamma_usd": "25.00",
                               "to_buy_back_usd": "100.00"}]
    public = report.build(env.sf, now=NOW)
    assert not [k for k in (*public["buybacks"], *public["revenue"]) if k.endswith("_cents")]
    assert "next_due_day" not in public["revenue"]
    # This quarter's payments aren't public yet; the buyback already made is (it is on chain).
    assert (public["buybacks"]["to_buy_back_usd"], public["buybacks"]["bought_back_usd"]) == ("0.00", "30.00")
    assert "All gamma ever spent" in public["buybacks"]["on_chain"]["scope"]
    # The quarter has ended: it is due, less what was bought back early.
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["revenue_usd"], out["to_buy_back_usd"], out["bought_back_usd"], out["outstanding_usd"]) == (
        "125.00", "100.00", "30.00", "70.00")
    assert (out["accruing_usd"], out["next_due"], out["settle_now_usd"]) == ("0.00", "2027-04-01", "70.00")
    assert out["paid_in_gamma_usd"] == "25.00" and out["tao_usd"] == 400.0 and out["tao_to_mint"] == "0.1750"
    # One command: the treasury wallet buys that much alpha (and keeps it).
    assert out["commands"] == [
        "btcli stake add --netuid 110 --amount 0.1750 --wallet-name <treasury wallet> --hotkey <hotkey to stake to>"]
    assert out["tao_to_buy"] == "0.1750"
    assert out["on_chain"]["spent_gamma"] == "555"  # every spend here, whenever
    # Gamma the owner spent here is gamma (bought back and burned), not a treasury purchase.
    assert [entry["gamma"] for entry in out["gamma_log"]] == ["30"] and out["log"] == []
    assert (out["gamma_by_owner_usd"], out["paid_in_gamma_usd"], out["gamma_usd"]) == ("30.00", "25.00", "55.00")
    assert (out["treasury_buyback_usd"], out["buyback_usd"]) == ("0.00", "55.00")
    assert [(q["start"], q["complete"]) for q in out["periods"]] == [("2027-01-01", False), ("2026-10-01", True)]
    staff = report.build(env.sf, admin=True, now=JANUARY)["buybacks"]
    assert (staff["to_buy_back_usd"], staff["outstanding_usd"], staff["accruing_usd"]) == ("100.00", "70.00", "0.00")
    public = report.build(env.sf, now=JANUARY)["buybacks"]
    assert (public["to_buy_back_usd"], public["outstanding_usd"], public["paid_in_gamma_usd"]) == (
        "100.00", "70.00", "25.00")
    # New revenue in the new quarter builds up beside what is due.
    ledger(env, "jan", 900, ref="stripe:cs_j", when=JANUARY - timedelta(days=1))
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["to_buy_back_usd"], out["outstanding_usd"], out["accruing_usd"], out["settle_now_usd"]) == (
        "100.00", "70.00", "9.00", "79.00")
    # Bought back in full: nothing outstanding, no commands.
    _treasury_spend(env, "b2", 80, JANUARY)
    out = report.buyback(env.sf, now=JANUARY)
    assert out["outstanding_usd"] == "0.00" and out["commands"] == [] and out["tao_to_mint"] is None
    assert out["settle_now_usd"] == "0.00" and out["settle_now_tao"] is None
    # By week the same money falls due after its week.
    report.update_settings(env.sf, {"period": "week"})
    out = report.buyback(env.sf, now=NOW + timedelta(days=7))
    assert (out["to_buy_back_usd"], out["next_due"]) == ("100.00", "2026-12-07")


WALLET = "5D53sX6AwAzXUB24G85Ch35hYr5rCpXjYFWpFTe4uzBb75sL"
OTHER = "5CwckYmAV3fET8V9KTKfqds6BnRGACAgofECQqdYfa2Q9rvp"


def test_the_treasury_wallet_is_a_setting_and_must_be_a_real_address(env):
    assert report.get_settings(env.sf)["treasury_wallet"] == ""
    status, _ = call("PUT", "/platform/admin/report/settings", {"treasury_wallet": "not-an-address"}, key="gk_admin")
    assert status == 400
    status, settings = call("PUT", "/platform/admin/report/settings", {"treasury_wallet": f"  {WALLET} "},
                            key="gk_admin")
    assert status == 200 and settings["treasury_wallet"] == WALLET
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury"]["wallet"] == WALLET
    report.update_settings(env.sf, {"treasury_wallet": ""})  # taken off again
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury"]["wallet"] is None


def test_buyback_is_the_treasury_wallets_purchases_plus_gamma(env):
    """The owner's rules: a treasury buyback is alpha the treasury wallet
    bought and keeps (checked against that wallet); gamma is bought back and
    burned; the buyback figure is the two together."""
    from greencompute_gateway.application import treasury

    ledger(env, "card", 60000, ref="stripe:cs_1", when=datetime(2026, 11, 3, tzinfo=UTC))
    ledger(env, "gamma", 2500, ref="gamma:110:0:svc:hk:25", when=datetime(2026, 11, 4, tzinfo=UTC))
    with session_scope(env.sf) as s:
        s.add(GammaSpendORM(spend_id="c1", netuid=110, subnet_counter=0, service_hotkey="svc", hotkey="cus",
                            kind="customer", amount_raw=25 * G, total_raw=25 * G, block_number=9_576_000,
                            observed_at=datetime(2026, 11, 4, tzinfo=UTC)))
    # No wallet set: nothing can be a treasury purchase, and staff can't enter one.
    status, body = call("POST", "/platform/admin/treasury-buybacks",
                        {"bought_on": "2026-11-10", "tao": 1, "usd": 400}, key="gk_admin")
    assert status == 400 and "treasury wallet" in body["error"]["message"]
    report.update_settings(env.sf, {"treasury_wallet": WALLET})
    # The watcher read two purchases; the same event read again is recorded once.
    args = dict(netuid=110, wallet=WALLET, hotkey=OTHER, tx_hash="0x" + "cd" * 32, tao_rao=G // 2,
                alpha_rao=20 * G, tao_usd=400.0, when=datetime(2026, 11, 20, 9, tzinfo=UTC))
    assert treasury.record_from_chain(env.sf, block=9_600_000, event_index=7, **args) is True
    assert treasury.record_from_chain(env.sf, block=9_600_000, event_index=7, **args) is False
    # One read while there was no TAO price: listed, counts for nothing until staff value it.
    assert treasury.record_from_chain(env.sf, block=9_600_100, event_index=2,
                                      **{**args, "tao_usd": None, "tx_hash": None}) is True
    # A purchase made before the watcher followed the wallet, entered by staff with its transaction.
    status, entered = call("POST", "/platform/admin/treasury-buybacks", {
        "bought_on": "2026-11-05", "tao": 0.25, "alpha": 9.5, "usd": 110.5, "tx_hash": "0x" + "ef" * 32,
        "note": "first one"}, key="gk_admin")
    assert status == 200 and (entered["source"], entered["tao"], entered["alpha"], entered["usd"]) == (
        "staff", "0.25", "9.5", "110.50")
    # One from before the counting-from date is not counted.
    call("POST", "/platform/admin/treasury-buybacks", {"bought_on": "2026-10-01", "tao": 5, "usd": 2000},
         key="gk_admin")

    out = report.buyback(env.sf, now=JANUARY)
    # Treasury: 0.5 TAO at $400 + $110.50 (the unvalued one counts for nothing). Gamma: the customer's $25.
    assert (out["treasury_buyback_usd"], out["treasury_buybacks"], out["gamma_usd"], out["buyback_usd"]) == (
        "310.50", 3, "25.00", "335.50")
    assert out["treasury"] == {"wallet": WALLET, "netuid": 110, "tao": "1.25", "alpha": "49.5", "unvalued": 1,
                               "holdings": None}
    # $600 of revenue not paid in gamma was ours to buy back; the treasury bought $310.50 of it.
    assert (out["to_buy_back_usd"], out["bought_back_usd"], out["outstanding_usd"]) == ("600.00", "310.50", "289.50")
    assert [(r["bought_on"], r["source"], r["tao"], r["usd"]) for r in out["log"]] == [
        ("2026-11-20", "chain", "0.5", None), ("2026-11-20", "chain", "0.5", "200.00"),
        ("2026-11-05", "staff", "0.25", "110.50")]
    assert out["log"][1]["tx_hash"] == "0x" + "cd" * 32 and out["log"][1]["block"] == 9_600_000
    assert out["on_chain"]["treasury_wallet"] == WALLET
    assert out["commands"][0].startswith("btcli stake add --netuid 110 --amount ")

    # The public page gets the same totals and the wallet, with no raw amounts or ids of its own.
    public = report.build(env.sf, now=JANUARY)["buybacks"]
    assert (public["buyback_usd"], public["treasury_buyback_usd"], public["gamma_usd"]) == (
        "335.50", "310.50", "25.00")
    assert public["treasury"]["wallet"] == WALLET and len(public["log"]) == 3
    assert not [k for row in public["log"] for k in row if k.endswith(("_cents", "_rao")) or k == "buyback_id"]

    # Staff value the purchase that had no price, and correct or remove what they entered.
    status, body = call("GET", "/platform/admin/report", key="gk_admin")
    listed = {row["buyback_id"]: row for row in body["treasury_buybacks"]}
    assert len(listed) == 4 and "chain:9600100:2" in listed  # every row, the early one included
    status, fixed = call("PATCH", "/platform/admin/treasury-buybacks/chain:9600100:2", {"usd": 199}, key="gk_admin")
    assert status == 200 and fixed["usd"] == "199.00"
    # What the chain said can't be rewritten or deleted.
    assert call("PATCH", "/platform/admin/treasury-buybacks/chain:9600100:2", {"tao": 9}, key="gk_admin")[0] == 400
    assert call("DELETE", "/platform/admin/treasury-buybacks/chain:9600100:2", key="gk_admin")[0] == 400
    status, fixed = call("PATCH", f"/platform/admin/treasury-buybacks/{entered['buyback_id']}",
                         {"usd": 100, "tao": 0.3}, key="gk_admin")
    assert status == 200 and (fixed["usd"], fixed["tao"]) == ("100.00", "0.3")
    assert report.buyback(env.sf, now=JANUARY)["treasury_buyback_usd"] == "499.00"
    assert call("DELETE", f"/platform/admin/treasury-buybacks/{entered['buyback_id']}", key="gk_admin")[0] == 200
    assert call("DELETE", f"/platform/admin/treasury-buybacks/{entered['buyback_id']}", key="gk_admin")[0] == 404
    assert report.buyback(env.sf, now=JANUARY)["treasury_buyback_usd"] == "399.00"
    for method, path in (("POST", "/platform/admin/treasury-buybacks"),
                         ("PATCH", "/platform/admin/treasury-buybacks/x"),
                         ("DELETE", "/platform/admin/treasury-buybacks/x")):
        assert call(method, path, {} if method != "DELETE" else None)[0] == 401
    # Another wallet set: the page only shows what can be checked against the wallet it names.
    report.update_settings(env.sf, {"treasury_wallet": OTHER})
    assert report.buyback(env.sf, now=JANUARY)["treasury_buyback_usd"] == "0.00"
    # Bad entries are refused.
    for bad in ({"bought_on": "soon", "tao": 1, "usd": 1}, {"bought_on": "2026-11-05", "tao": 0, "usd": 1},
                {"bought_on": "2026-11-05", "tao": 1}, {"bought_on": "2999-01-01", "tao": 1, "usd": 1}):
        assert call("POST", "/platform/admin/treasury-buybacks", bad, key="gk_admin")[0] == 400, bad


def test_alpha_that_comes_to_the_treasury_wallet_counts_bought_or_transferred_in(env):
    """The owner, 2 December 2026: a treasury buyback is alpha that comes to
    the treasury wallet, whether the wallet bought it with TAO or it was
    bought elsewhere and transferred in. The wallet moving its own alpha
    between hotkeys brings nothing in. Another wallet's purchase, and
    another subnet's alpha, are not ours."""
    from greencompute_gateway.infrastructure.deposit_watcher import _treasury_alpha_in

    HK2 = "5CszMVts9ueMUSKdAwLFSLT7u4oyxN7fUBpo8Z3ETw1ggMUV"
    SENDER = "5DpJzScXWjAeqmXENGBVymH5bUUQe6NPragB4Bx3D1x2HkFJ"

    def ev(event_id, x, attrs):
        return {"module_id": "SubtensorModule", "event_id": event_id, "extrinsic_idx": x, "attributes": tuple(attrs)}

    def added(x, coldkey=WALLET, netuid=110, tao=2 * G, alpha=90 * G, hotkey=OTHER):
        return ev("StakeAdded", x, (coldkey, hotkey, tao, alpha, netuid, 1_000))

    events = [
        added(3),                                                                      # 0: bought
        added(4, coldkey=OTHER),                                                       # 1: somebody else's
        added(5, netuid=51),                                                           # 2: another subnet
        # 3-5: transferred in from another wallet, as on 1 December 2026 (block 9628340)
        ev("StakeRemoved", 6, (SENDER, HK2, 121340483903, 5503295132163, 110, 0)),
        added(6, tao=121340483903, alpha=5503295132163, hotkey=HK2),
        ev("StakeTransferred", 6, (SENDER, WALLET, HK2, 110, 110, 121340483903)),
        # 6-8: the wallet moves its own alpha to another hotkey: nothing came in
        ev("StakeRemoved", 7, (WALLET, OTHER, G, 40 * G, 110, 0)),
        added(7, tao=G, alpha=40 * G, hotkey=HK2),
        ev("StakeMoved", 7, (WALLET, OTHER, 110, HK2, 110, G)),
        # 9-11: the wallet swaps another subnet's alpha into ours: bought
        ev("StakeRemoved", 8, (WALLET, OTHER, 3 * G, 7 * G, 51, 0)),
        added(8, tao=3 * G, alpha=130 * G),
        ev("StakeSwapped", 8, (WALLET, OTHER, 51, 110, 3 * G)),
        {**added(9), "extrinsic_idx": None},                                           # 12: not from an extrinsic
        added(10, alpha=0),                                                            # 13: nothing came in
        {"module_id": "Balances", "event_id": "Transfer", "extrinsic_idx": 3, "attributes": ("a", "b", 1)},
        # 15-16: the wallet sends its own alpha away to another wallet (and a broken event)
        ev("StakeTransferred", 11, (WALLET, SENDER, OTHER, 110, 110, G)),
        ev("StakeAdded", 12, ("only-two", "fields")),
    ]
    assert _treasury_alpha_in(events, WALLET, 110) == [
        (0, OTHER, 2 * G, 90 * G, 3, "bought", None),
        (4, HK2, 121340483903, 5503295132163, 6, "transferred", SENDER),
        (10, OTHER, 3 * G, 130 * G, 8, "bought", None),
    ]
    assert _treasury_alpha_in(events, WALLET, 51) == [(2, OTHER, 2 * G, 90 * G, 5, "bought", None)]
    # A transfer that changes the hotkey on the way has an event of its own, with named fields.
    moved = [
        ev("StakeRemoved", 25, (SENDER, HK2, 92131928, 3743800000, 110, 0)),
        added(25, tao=92131928, alpha=3743800000),
        {"module_id": "SubtensorModule", "event_id": "StakeAndHotkeyTransferred", "extrinsic_idx": 25, "attributes": {
            "origin_coldkey": SENDER, "destination_coldkey": WALLET, "origin_hotkey": HK2, "destination_hotkey": OTHER,
            "origin_netuid": 110, "destination_netuid": 110, "tao_amount": 92131928}},
        # ... and the wallet sending its own alpha away the same way brings nothing in.
        added(26, tao=G, alpha=40 * G, hotkey=HK2),
        {"module_id": "SubtensorModule", "event_id": "StakeAndHotkeyTransferred", "extrinsic_idx": 26, "attributes": {
            "origin_coldkey": WALLET, "destination_coldkey": WALLET, "origin_hotkey": OTHER, "destination_hotkey": HK2,
            "origin_netuid": 110, "destination_netuid": 110, "tao_amount": G}},
    ]
    assert _treasury_alpha_in(moved, WALLET, 110) == [(1, OTHER, 92131928, 3743800000, 25, "transferred", SENDER)]
    assert _treasury_alpha_in([], WALLET, 110) == []
    # The two purchases the treasury wallet made itself (8 June and 25 September 2026), as the chain gave them.
    june = [ev("StakeAdded", 23, (WALLET, OTHER, 37886000000, 4532179223395, 110, 19077409))]
    assert _treasury_alpha_in(june, WALLET, 110) == [(0, OTHER, 37886000000, 4532179223395, 23, "bought", None)]


def test_a_transfer_in_is_recorded_listed_and_counted_like_a_purchase(env):
    from greencompute_gateway.application import treasury

    report.update_settings(env.sf, {"treasury_wallet": WALLET})
    sender = "5DpJzScXWjAeqmXENGBVymH5bUUQe6NPragB4Bx3D1x2HkFJ"
    assert treasury.record_from_chain(
        env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=9_628_340, event_index=4, tx_hash="0x" + "56" * 32,
        tao_rao=121_340_483_903, alpha_rao=5_503_295_132_163, tao_usd=183.17,
        when=datetime(2026, 12, 1, 16, 55, tzinfo=UTC), kind="transferred", origin=sender) is True
    out = report.buyback(env.sf, now=JANUARY)
    # 121.340483903 TAO at $183.17.
    assert (out["treasury_buyback_usd"], out["treasury_buybacks"]) == ("22225.94", 1)
    assert [(r["kind"], r["origin"], r["tao"], r["alpha"]) for r in out["log"]] == [
        ("transferred", sender, "121.340483903", "5,503.295132163")]
    public = report.build(env.sf, now=JANUARY)["buybacks"]
    assert public["log"][0]["kind"] == "transferred" and public["buyback_usd"] == "22225.94"
    # Staff can enter one the watcher missed, either kind.
    status, row = call("POST", "/platform/admin/treasury-buybacks", {
        "bought_on": "2026-11-20", "tao": 2, "usd": 400, "kind": "transferred", "origin": sender}, key="gk_admin")
    assert status == 200 and (row["kind"], row["origin"]) == ("transferred", sender)
    status, row = call("POST", "/platform/admin/treasury-buybacks", {"bought_on": "2026-11-21", "tao": 1, "usd": 200},
                       key="gk_admin")
    assert status == 200 and (row["kind"], row["origin"]) == ("bought", None)
    assert call("POST", "/platform/admin/treasury-buybacks", {"bought_on": "2026-11-21", "tao": 1, "usd": 200,
                                                               "kind": "gift"}, key="gk_admin")[0] == 400


def test_what_came_in_before_the_reports_start_is_listed_but_not_counted(env):
    """The treasury wallet bought alpha on 8 June and 25 September 2026;
    the report counts from 1 November. Both are shown, with their
    transactions, apart from the period's figures."""
    from greencompute_gateway.application import treasury

    report.update_settings(env.sf, {"treasury_wallet": WALLET, "since": "2026-11-01"})
    for block, day, tao, alpha, price in (
        (8_363_404, datetime(2026, 6, 8, 17, 21, tzinfo=UTC), 37_886_000_000, 4_532_179_223_395, 213.87),
        (9_145_513, datetime(2026, 9, 25, 15, 5, tzinfo=UTC), 40_149_190_000, 2_736_151_001_172, 296.28),
        (9_628_340, datetime(2026, 12, 1, 16, 55, tzinfo=UTC), 121_340_483_903, 5_503_295_132_163, 183.17),
    ):
        treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=block, event_index=1,
                                   tx_hash=f"0x{block:064x}", tao_rao=tao, alpha_rao=alpha, tao_usd=price, when=day)
    out = report.build(env.sf, now=JANUARY)["buybacks"]
    # The period: the December entry alone.
    assert (out["treasury_buyback_usd"], out["treasury_buybacks"], out["buyback_usd"]) == ("22225.94", 1, "22225.94")
    assert [r["bought_on"] for r in out["log"]] == ["2026-12-01"]
    assert out["treasury"]["tao"] == "121.340483903"
    # Before it: listed, newest first, with what they add up to.
    earlier = out["earlier"]
    assert (earlier["before"], earlier["count"]) == ("2026-11-01", 2)
    # 37.886 x 213.87 = 8,102.68 and 40.14919 x 296.28 = 11,895.40
    assert (earlier["usd"], earlier["tao"]) == ("19998.08", "78.03519")
    assert [(r["bought_on"], r["usd"], r["kind"], r["block"]) for r in earlier["log"]] == [
        ("2026-09-25", "11895.40", "bought", 9_145_513), ("2026-06-08", "8102.68", "bought", 8_363_404)]
    # Counting from an earlier day brings them into the period.
    report.update_settings(env.sf, {"since": "2026-06-01"})
    out = report.build(env.sf, now=JANUARY)["buybacks"]
    assert (out["treasury_buybacks"], out["treasury_buyback_usd"]) == (3, "42224.02")
    assert out["earlier"] == {"before": "2026-06-01", "count": 0, "usd": "0.00", "tao": "0", "alpha": "0", "log": []}


def test_staff_record_a_past_block_from_the_chain_itself(env, monkeypatch):
    """What came in before the watcher followed the wallet is read from its
    block: nothing typed but the block's number and the TAO price that day."""
    from greencompute_gateway.application import treasury
    from greencompute_gateway.infrastructure import deposit_watcher

    sender = "5DpJzScXWjAeqmXENGBVymH5bUUQe6NPragB4Bx3D1x2HkFJ"
    asked = []

    def reader(block, wallet, netuid):
        asked.append((block, wallet, netuid))
        if block == 7:
            raise LookupError("no block 7")
        if block == 8:
            return {"when": datetime(2026, 11, 3, 9, 0, tzinfo=UTC), "entries": []}
        return {"when": datetime(2026, 12, 1, 16, 55, 12, tzinfo=UTC), "entries": [{
            "event_index": 31, "hotkey": OTHER, "tao_rao": 121_340_483_903, "alpha_rao": 5_503_295_132_163,
            "tx_hash": "0x" + "56" * 32, "kind": "transferred", "origin": sender}]}

    monkeypatch.setattr(deposit_watcher, "read_treasury_block", reader)
    body = {"block": 9_628_340, "tao_usd": 183.17}
    # No wallet yet: nothing to look for.
    assert call("POST", "/platform/admin/treasury-buybacks/from-chain", body, key="gk_admin")[0] == 400
    report.update_settings(env.sf, {"treasury_wallet": WALLET})
    assert call("POST", "/platform/admin/treasury-buybacks/from-chain", body)[0] in (401, 403)
    status, out = call("POST", "/platform/admin/treasury-buybacks/from-chain", body, key="gk_admin")
    assert status == 200 and asked == [(9_628_340, WALLET, 110)]
    assert (out["found"], out["recorded"], out["when"]) == (1, 1, "2026-12-01T16:55:12+00:00")
    assert out["entries"] == [{"buyback_id": "chain:9628340:31", "new": True, "kind": "transferred", "origin": sender,
                               "tao": "121.340483903", "alpha": "5,503.295132163", "tx_hash": "0x" + "56" * 32}]
    rows = treasury.purchases(env.sf, netuid=110, wallet=WALLET)
    assert [(r["buyback_id"], r["source"], r["kind"], r["origin"], r["bought_on"], r["usd"], r["hotkey"]) for r in rows] == [
        ("chain:9628340:31", "chain", "transferred", sender, "2026-12-01", "22225.94", OTHER)]
    # The same block again records nothing twice.
    status, out = call("POST", "/platform/admin/treasury-buybacks/from-chain", body, key="gk_admin")
    assert status == 200 and (out["found"], out["recorded"]) == (1, 0)
    assert len(treasury.purchases(env.sf, netuid=110, wallet=WALLET)) == 1
    # A block with nothing for the wallet; one that can't be read; bad input.
    status, out = call("POST", "/platform/admin/treasury-buybacks/from-chain", {"block": 8}, key="gk_admin")
    assert status == 200 and (out["found"], out["recorded"], out["entries"]) == (0, 0, [])
    assert call("POST", "/platform/admin/treasury-buybacks/from-chain", {"block": 7}, key="gk_admin")[0] == 400
    for bad in ({}, {"block": "soon"}, {"block": 0}, {"block": 9, "tao_usd": "cheap"}, {"block": 9, "tao_usd": -1}):
        assert call("POST", "/platform/admin/treasury-buybacks/from-chain", bad, key="gk_admin")[0] == 400, bad
    assert len(treasury.purchases(env.sf, netuid=110, wallet=WALLET)) == 1
    # Without a price the entry is kept without a value, and counts for nothing until staff give it one.
    monkeypatch.setattr(deposit_watcher, "read_treasury_block", lambda b, w, n: {
        "when": datetime(2026, 11, 20, tzinfo=UTC), "entries": [{
            "event_index": 2, "hotkey": OTHER, "tao_rao": 2 * G, "alpha_rao": 90 * G, "tx_hash": None,
            "kind": "bought", "origin": None}]})
    status, out = call("POST", "/platform/admin/treasury-buybacks/from-chain", {"block": 9_500_000}, key="gk_admin")
    assert status == 200 and out["recorded"] == 1
    money = report.build(env.sf, now=JANUARY)["buybacks"]
    assert (money["treasury_buybacks"], money["treasury_buyback_usd"], money["treasury"]["unvalued"]) == (2, "22225.94", 1)
    status, row = call("PATCH", "/platform/admin/treasury-buybacks/chain:9500000:2", {"usd": 400}, key="gk_admin")
    assert status == 200 and row["usd"] == "400.00"
    assert report.build(env.sf, now=JANUARY)["buybacks"]["treasury_buyback_usd"] == "22625.94"


def test_a_staff_entry_can_be_changed_to_a_transfer_and_back(env):
    report.update_settings(env.sf, {"treasury_wallet": WALLET})
    sender = "5DpJzScXWjAeqmXENGBVymH5bUUQe6NPragB4Bx3D1x2HkFJ"
    _, row = call("POST", "/platform/admin/treasury-buybacks", {"bought_on": "2026-11-20", "tao": 2, "usd": 400},
                  key="gk_admin")
    path = f"/platform/admin/treasury-buybacks/{row['buyback_id']}"
    status, row = call("PATCH", path, {"kind": "transferred", "origin": sender}, key="gk_admin")
    assert status == 200 and (row["kind"], row["origin"]) == ("transferred", sender)
    assert call("PATCH", path, {"origin": "not-an-address"}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"kind": "gift"}, key="gk_admin")[0] == 400
    # Bought by the wallet itself: it came from nowhere else.
    status, row = call("PATCH", path, {"kind": "bought"}, key="gk_admin")
    assert status == 200 and (row["kind"], row["origin"]) == ("bought", None)


def test_buyback_without_a_price_gives_no_amount(env, monkeypatch):
    def no_price(currency):
        raise RuntimeError("no endpoint")

    monkeypatch.setattr("greencompute_gateway.infrastructure.price_feed.get_price", no_price)
    ledger(env, "card", 6000, ref="stripe:cs_1")
    out = report.buyback(env.sf, now=JANUARY)
    assert out["outstanding_usd"] == "60.00" and out["tao_usd"] is None and out["commands"] == []
    assert out["settle_now_tao"] is None


def test_on_the_usage_basis_gamma_only_covers_its_own_accounts_usage(env):
    """A hotkey prepays $100 in gamma and uses nothing; a card customer uses
    $50. The $50 is still to buy back: prepaid gamma doesn't cancel what
    others' usage owes."""
    with session_scope(env.sf) as s:
        s.add(UserORM(user_id="gamma-payer", username="gp", email=None, display_name="gp", profile_metadata={},
                      balance_credits=0, created_at=NOW))
    ledger(env, "g", 10_000, ref="gamma:110:0:svc:hk:100", user="gamma-payer")
    ledger(env, "use", -5000, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr")
    report.update_settings(env.sf, {"revenue_basis": "usage"})
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["revenue_usd"], out["to_buy_back_usd"], out["paid_in_gamma_usd"]) == ("50.00", "50.00", "0.00")
    # Per period it isn't worked out on this basis: gamma covers usage across periods.
    assert out["periods"][-1]["to_buy_back_usd"] is None
    # Once the gamma payer uses $30 of it, that $30 is revenue already bought back.
    ledger(env, "use-g", -3000, kind="usage", reference="dep-b", description="GPU usage 1× GPU @ $0.70/hr",
           user="gamma-payer")
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["revenue_usd"], out["to_buy_back_usd"], out["paid_in_gamma_usd"]) == ("80.00", "50.00", "30.00")
    # In the quarter itself all of it is still building up; the gamma-funded part never falls due.
    out = report.buyback(env.sf, now=NOW)
    assert (out["to_buy_back_usd"], out["accruing_usd"], out["paid_in_gamma_usd"]) == ("0.00", "50.00", "30.00")
    # Usage in the next quarter that gamma paid for doesn't reduce what the last quarter owes.
    ledger(env, "use-g2", -2000, kind="usage", reference="dep-b", description="GPU usage 1× GPU @ $0.70/hr",
           user="gamma-payer", when=JANUARY - timedelta(days=2))
    ledger(env, "use-c2", -700, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
           when=JANUARY - timedelta(days=2))
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["revenue_usd"], out["to_buy_back_usd"], out["accruing_usd"], out["paid_in_gamma_usd"]) == (
        "107.00", "50.00", "7.00", "50.00")


def test_staff_debits_are_listed_not_netted(env):
    ledger(env, "paid", 1100, ref="usdt-eth:0x1:1")
    ledger(env, "back", -1100, kind="refund", description="Manual admin debit")
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["total_usd"] == "11.00"
    status, body = call("GET", "/platform/admin/report", key="gk_admin")
    assert status == 200
    assert [(a["kind"], a["usd"], a["user_id"]) for a in body["adjustments"]] == [("refund", "11.00", "cust")]


# --- statements ---------------------------------------------------------------------


def test_farmer_statement_and_payments(env):
    farmer = report.create_farmer(env.sf, name="Acme", terms={
        "revenue_share_pct": 50, "usd_per_gpu_hour": 0.10, "monthly_fee_usd": 20})
    other = report.create_farmer(env.sf, name="Nordic")
    report.assign_machine(env.sf, "node-a1", farmer_id=farmer["farmer_id"])
    report.assign_machine(env.sf, "node-b1", farmer_id=other["farmer_id"])
    for i in range(10):  # 10 GPU-hours, $4.00, on Acme's machine in November
        ledger(env, f"a{i}", -40, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
               when=NOW - timedelta(hours=i))
    ledger(env, "oct", -400, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
           when=datetime(2026, 10, 15, tzinfo=UTC))
    ledger(env, "b", -700, kind="usage", reference="dep-b", description="GPU usage 1× GPU @ $0.70/hr")
    st = report.statement(env.sf, farmer["farmer_id"], "2026-11")
    assert (st["gpu_hours"], st["revenue_usd"]) == ("10.0", "4.00")
    assert st["payout"] == {"revenue_share_usd": "2.00", "per_gpu_hour_usd": "1.00", "monthly_fee_usd": "20.00",
                            "total_usd": "23.00"}
    assert st["machines"] == [{"node_id": "node-a1", "label": "RTX 4090", "gpu_count": 8, "gpu_hours": "10.0",
                               "revenue_usd": "4.00"}]
    assert (st["paid_usd"], st["balance_usd"]) == ("0.00", "23.00")
    status, payment = call("POST", f"/platform/admin/farmers/{farmer['farmer_id']}/payments",
                           {"month": "2026-11", "amount_usd": 15, "reference": "0xpaid"}, key="gk_admin")
    assert status == 200 and payment["amount_usd"] == "15.00"
    status, st = call("GET", f"/platform/admin/farmers/{farmer['farmer_id']}/statement", key="gk_admin",
                      query=b"month=2026-11")
    assert status == 200 and (st["paid_usd"], st["balance_usd"]) == ("15.00", "8.00")
    assert "farmer_payments" not in report.build(env.sf, now=NOW)  # not public unless staff turn it on
    # Our own test accounts are left out of statements, as of the report.
    ledger(env, "ours", -900, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr",
           user="staff-test")
    assert report.statement(env.sf, farmer["farmer_id"], "2026-11")["revenue_usd"] == "13.00"
    report.update_settings(env.sf, {"excluded_user_ids": ["staff-test"]})
    assert report.statement(env.sf, farmer["farmer_id"], "2026-11")["revenue_usd"] == "4.00"
    assert report.build(env.sf, admin=True, now=NOW)["farmer_payments"]["total_usd"] == "15.00"
    # In public only once the public figures have passed the end of the statement month, as for revenue.
    report.update_settings(env.sf, {"show_farmer_payments": True})
    assert report.build(env.sf, now=NOW)["farmer_payments"] == {"total_usd": "0.00", "months": []}
    assert report.build(env.sf, now=JANUARY)["farmer_payments"] == {
        "total_usd": "15.00", "months": [{"month": "2026-11", "usd": "15.00"}]}
    # A statement month shows once the public figures have reached its last day: through the last
    # completed week, that is the Monday after the month's last Sunday... (30 Nov is a Monday: 7 Dec).
    assert report.build(env.sf, now=NOW + timedelta(days=10))["farmer_payments"]["months"] == []
    assert report.build(env.sf, now=NOW + timedelta(days=14))["farmer_payments"]["total_usd"] == "15.00"
    report.update_settings(env.sf, {"public_through": "period"})
    assert report.build(env.sf, now=NOW + timedelta(days=14))["farmer_payments"]["months"] == []
    report.update_settings(env.sf, {"public_through": "week"})
    assert report.statement(env.sf, farmer["farmer_id"], "2026-10")["revenue_usd"] == "4.00"
    assert call("DELETE", f"/platform/admin/farmer-payments/{payment['payment_id']}", key="gk_admin")[0] == 200
    assert call("DELETE", f"/platform/admin/farmer-payments/{payment['payment_id']}", key="gk_admin")[0] == 404
    assert call("GET", "/platform/admin/farmers/nope/statement", key="gk_admin", query=b"month=2026-11")[0] == 404
    assert call("GET", f"/platform/admin/farmers/{farmer['farmer_id']}/statement", key="gk_admin",
                query=b"month=2026-13")[0] == 400
    for bad in ({"month": "2026-11", "amount_usd": 0}, {"month": "Nov", "amount_usd": 5},
                {"month": "2026-11", "amount_usd": "5"}, {"month": "2026-11\n", "amount_usd": 5},
                {"month": "0000-01", "amount_usd": 5}, {"month": 202611, "amount_usd": 5}):
        assert call("POST", f"/platform/admin/farmers/{farmer['farmer_id']}/payments", bad, key="gk_admin")[0] == 400
    for month in (b"0000-01", b"9999-12", b"2026-1"):
        assert call("GET", f"/platform/admin/farmers/{farmer['farmer_id']}/statement", key="gk_admin",
                    query=b"month=" + month)[0] == 400


def test_a_charge_belongs_to_the_machine_that_ran_it(env):
    """A rental moved to another farmer's machine: each charge stays with the
    machine written on it, whatever the rental's node is today."""
    a = report.create_farmer(env.sf, name="Acme", terms={"revenue_share_pct": 50})
    b = report.create_farmer(env.sf, name="Nordic", terms={"revenue_share_pct": 50})
    report.assign_machine(env.sf, "node-a1", farmer_id=a["farmer_id"])
    report.assign_machine(env.sf, "node-b1", farmer_id=b["farmer_id"])
    with session_scope(env.sf) as s:
        for entry_id, node in (("on-a", "node-a1"), ("on-b", "node-b1")):
            s.add(LedgerEntryORM(entry_id=entry_id, user_id="cust", amount_cents=-400, balance_after=0, kind="usage",
                                 reference_id="dep-a", node_id=node, description="GPU usage 1× GPU @ $0.40/hr",
                                 created_at=NOW))
        s.get(DeploymentORM, "dep-a").node_id = None  # requeued, not placed again
    assert report.statement(env.sf, a["farmer_id"], "2026-11")["revenue_usd"] == "4.00"
    assert report.statement(env.sf, b["farmer_id"], "2026-11")["revenue_usd"] == "4.00"


def test_the_meter_writes_the_machine_on_the_charge(env):
    from greencompute_gateway.infrastructure.billing_repository import BillingRepository

    repo = BillingRepository.__new__(BillingRepository)
    repo.session_factory = env.sf
    with session_scope(env.sf) as s:
        s.get(UserORM, "cust").balance_credits = 500
    out = repo.debit_user_to_floor(user_id="cust", amount_cents=40, kind="usage", reference_id="dep-a",
                                   description="GPU usage 1× GPU @ $0.40/hr", node_id="node-b1")
    assert out == {"debited_cents": 40, "shortfall_cents": 0}
    with session_scope(env.sf) as s:
        row = s.scalar(select(LedgerEntryORM).where(LedgerEntryORM.kind == "usage"))
        assert (row.node_id, row.reference_id, row.amount_cents) == ("node-b1", "dep-a", -40)
    # Without one (inference, older callers) nothing changes.
    repo.debit_user_to_floor(user_id="cust", amount_cents=3, kind="inference", description="Inference m")
    with session_scope(env.sf) as s:
        assert s.scalar(select(LedgerEntryORM).where(LedgerEntryORM.kind == "inference")).node_id is None


def test_admin_report_has_everything_staff_need(env):
    farmer = report.create_farmer(env.sf, name="Acme")
    status, body = call("GET", "/platform/admin/report", key="gk_admin")
    assert status == 200
    assert body["settings"]["published"] is False and set(body["bases"]) == {"paid", "usage"}
    assert {m["node_id"] for m in body["machines"]} == {"node-a1", "node-a2", "node-b1", "node-old"}
    assert body["farmers"][0]["farmer_id"] == farmer["farmer_id"]
    assert body["report"]["gpus"]["by_farmer"][0]["farmer"] == "Unassigned"
    assert body["report"]["gpus"]["detail"] == "exact" and body["contracts"] == []
    # The previews are what each public page would give: the GPUs in bands with no names and no
    # money; the money with no GPUs, no days, completed periods only.
    preview, money = body["preview"], body["revenue_preview"]
    assert set(preview) == {"generated_at", "netuid", "published", "gpus", "revenue_published"}
    assert preview["gpus"]["detail"] == "bands" and "by_farmer" not in preview["gpus"]
    assert "gpus" not in money and "days" not in money["revenue"] and "days" in body["report"]["revenue"]
    assert "settle_now_usd" in body["report"]["buybacks"] and "settle_now_usd" not in money["buybacks"]
    assert money["contracts"] == [] and "contracts" not in body["report"]
    assert (preview["published"], money["published"]) == (False, False)
    assert body["settings"]["revenue_published"] is False
    assert (body["settings"]["public_through"], body["settings"]["show_contracts"]) == ("week", True)
    # The public spec lists the report and none of the staff routes.
    app.openapi_schema = None
    paths = app.openapi()["paths"]
    app.openapi_schema = None
    for path in ("/platform/report", "/platform/revenue"):
        assert path in paths and paths[path]["get"]["security"] == []
        # The public description gives the figures and says nothing of how they relate to exact counts.
        assert not [w for w in ("rounded", "exact", "band", "limit") if w in json.dumps(paths[path]).lower()]
    assert not [p for p in paths if p.startswith("/platform/admin/")]


# --- how much the public report says about GPUs --------------------------------------


def test_public_gpu_counts_are_bands_rounded_down_never_exact(env):
    a = report.create_farmer(env.sf, name="Acme Hosting")
    report.assign_machine(env.sf, "node-a1", farmer_id=a["farmer_id"])
    report.assign_machine(env.sf, "node-a2", farmer_id=a["farmer_id"])
    public = report.build(env.sf, now=NOW)
    gpus = public["gpus"]
    # 24 listed, 16 online, none under contract.
    assert (gpus["detail"], gpus["total"], gpus["on_demand"], gpus["online"], gpus["under_contract"]) == (
        "bands", "20+", "20+", "10+", None)
    # Each type: its memory, how many, how many online (16 RTX 4090 with 8 online; 8 RTX 5090, all online).
    assert gpus["models"] == 2 and gpus["by_model"] == [
        {"gpu_model": "rtx4090", "label": "RTX 4090", "vram_gb": 24, "gpus": "10+", "online": "5+",
         "under_contract": None},
        {"gpu_model": "rtx5090", "label": "RTX 5090", "vram_gb": 32, "gpus": "5+", "online": "5+",
         "under_contract": None}]
    # Providers by label: what each has, by type, and a share rounded down to 5% (53.3% and 46.7%).
    assert gpus["providers"] == [
        {"provider": "Farmer A", "gpus": "10+", "types": ["RTX 4090"],
         "by_model": [{"gpu_model": "rtx4090", "label": "RTX 4090", "gpus": "10+"}],
         "share_pct": 50, "share": "50%+"},
        {"provider": "Unassigned", "gpus": "5+", "types": ["RTX 5090"],
         "by_model": [{"gpu_model": "rtx5090", "label": "RTX 5090", "gpus": "5+"}],
         "share_pct": 45, "share": "45%+"}]
    assert gpus["provider_count"] == 1 and gpus["listed_within_days"] == 30
    # No exact count, machine count or name anywhere in what the public gets.
    text = json.dumps(public)
    for key in ("online_gpus", "machines", "total_gpus", "contract_gpus", "by_farmer", "usd_per_hour", "Acme",
                "_share"):
        assert key not in text, key
    assert not any(isinstance(v, int) and not isinstance(v, bool) for k, v in gpus.items()
                   if k not in ("listed_within_days", "provider_count", "models"))
    # Staff always see the exact counts.
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["gpus"] == 24
    # Providers can be left out altogether, in either detail.
    report.update_settings(env.sf, {"show_providers": False})
    hidden = report.build(env.sf, now=NOW)["gpus"]
    assert hidden["providers"] == [] and hidden["provider_count"] is None
    report.update_settings(env.sf, {"gpu_detail": "exact"})
    exact = report.build(env.sf, now=NOW)["gpus"]
    assert exact["by_farmer"] == [] and exact["gpus"] == 24
    staff = report.build(env.sf, admin=True, now=NOW)["gpus"]["by_farmer"]
    assert len(staff) == 2 and "_share" not in staff[0]
    report.update_settings(env.sf, {"show_providers": True})
    assert "_share" not in report.build(env.sf, now=NOW)["gpus"]["by_farmer"][0]


def test_bands_never_round_up(env):
    assert [report._band(n) for n in (0, 1, 4, 5, 9, 10, 19, 24, 99, 100, 149, 150, 999, 1000, 2300)] == [
        "0", "1+", "1+", "5+", "5+", "10+", "10+", "20+", "90+", "100+", "100+", "150+", "950+", "1,000+", "2,000+"]
    for n in range(1, 3000):
        floor = int(report._band(n).rstrip("+").replace(",", ""))
        assert 0 < floor <= n
    assert report._share_band(100.0, alone=False) == (100, "100%")
    assert report._share_band(42.0, alone=True) == (100, "100%")
    assert report._share_band(1.0, alone=False) == (0, "under 5%")
    assert report._share_band(98.9, alone=False) == (95, "95%+")
    assert report._share_band(0.0, alone=False) == (0, "0%")
    assert report._share_band(34.999, alone=False) == (30, "30%+")
    # Shares shown never exceed the real ones, so they never add up past 100%.
    for parts in ((1, 1, 1), (2, 1), (5, 3, 1, 1), (97, 2, 1), (1,) * 7):
        shown = [report._share_band(100 * p / sum(parts), alone=False)[0] for p in parts]
        assert sum(shown) <= 100 and all(w <= 100 * p / sum(parts) for w, p in zip(shown, parts)), (parts, shown)


def test_a_lone_provider_shows_all_of_the_capacity(env):
    gpus = report.build(env.sf, now=NOW)["gpus"]
    assert gpus["providers"] == [{
        "provider": "Unassigned", "gpus": "20+", "types": ["RTX 4090", "RTX 5090"],
        "by_model": [{"gpu_model": "rtx4090", "label": "RTX 4090", "gpus": "10+"},
                     {"gpu_model": "rtx5090", "label": "RTX 5090", "gpus": "5+"}],
        "share_pct": 100, "share": "100%"}]
    assert gpus["provider_count"] == 0


# --- contracts ----------------------------------------------------------------------


def test_a_contract_miners_gpus_are_capacity_like_the_audit_counts_them(env):
    # A provider with a miner hotkey and GPUs under contract: those GPUs are capacity.
    miner = report.create_farmer(env.sf, name="Bare metal", hotkey=WALLET,
                                 terms={"contract_gpus": {"rtx5090": 240}})
    # No hotkey (nothing on chain to check it against) or archived: not capacity.
    report.create_farmer(env.sf, name="No key", terms={"contract_gpus": {"rtx5090": 99}})
    gone = report.create_farmer(env.sf, name="Gone", hotkey=OTHER, terms={"contract_gpus": {"rtx4090": 99}})
    report.update_farmer(env.sf, gone["farmer_id"], {"archived": True})
    gpus = report.build(env.sf, admin=True, now=NOW)["gpus"]
    assert (gpus["gpus"], gpus["contract_gpus"], gpus["total_gpus"]) == (24, 240, 264)
    mine = next(f for f in gpus["by_farmer"] if f["farmer_id"] == miner["farmer_id"])
    assert (mine["gpus"], mine["contract_gpus"]) == (0, 240)
    public = report.build(env.sf, now=NOW)["gpus"]
    assert (public["total"], public["under_contract"]) == ("250+", "200+")
    # A customer contract the miner serves runs on those GPUs: the larger of the two, never the sum.
    served = report.create_contract(env.sf, {"name": "Served", "farmer_id": miner["farmer_id"], "gpu_model": "rtx5090",
                                             "gpu_count": 200, "monthly_usd": 1000, "starts_on": "2026-11-01"})
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 240
    report.update_contract(env.sf, served["contract_id"], {"gpu_count": 300})
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 300


def test_contracts_are_a_revenue_stream_and_capacity(env):
    farmer = report.create_farmer(env.sf, name="Acme", hotkey=WALLET)
    report.assign_machine(env.sf, "node-a1", farmer_id=farmer["farmer_id"])
    status, contract = call("POST", "/platform/admin/contracts", {
        "name": "  Lab   One ", "farmer_id": farmer["farmer_id"], "gpu_model": "RTX 5090", "gpu_count": 40,
        "monthly_usd": 14600, "starts_on": "2026-11-01", "notes": "bare metal",
    }, key="gk_admin")
    assert status == 200
    assert (contract["name"], contract["gpu_model"], contract["gpu_label"], contract["gpu_count"]) == (
        "Lab One", "rtx5090", "RTX 5090", 40)
    assert (contract["monthly_usd"], contract["active"], contract["archived"], contract["received_usd"]) == (
        "14600.00", True, False, "0.00")
    cid = contract["contract_id"]
    # A contract no miner holds is revenue only, not capacity.
    report.create_contract(env.sf, {"name": "H100 lab", "gpu_model": "h100", "gpu_count": 10, "monthly_usd": 7300,
                                    "starts_on": "2026-11-10"})
    # One that has ended, one not started, one archived: none of them is capacity.
    report.create_contract(env.sf, {"name": "Ended", "gpu_model": "rtx4090", "gpu_count": 99,
                                    "starts_on": "2026-01-01", "ends_on": "2026-11-23"})
    report.create_contract(env.sf, {"name": "Later", "gpu_model": "rtx4090", "gpu_count": 99,
                                    "starts_on": "2026-12-01"})
    gone = report.create_contract(env.sf, {"name": "Gone", "gpu_model": "rtx4090", "gpu_count": 99,
                                           "starts_on": "2026-11-01"})
    assert report.update_contract(env.sf, gone["contract_id"], {"archived": True})["active"] is False
    gpus = report.build(env.sf, admin=True, now=NOW)["gpus"]
    assert (gpus["gpus"], gpus["contract_gpus"], gpus["total_gpus"]) == (24, 40, 64)
    assert [(m["label"], m["gpus"], m["contract_gpus"], m["total_gpus"]) for m in gpus["by_model"]] == [
        ("RTX 4090", 16, 0, 16), ("RTX 5090", 8, 40, 48)]
    acme = gpus["by_farmer"][0]
    # Acme: 8 x 0.40 + 40 x 0.70 = $31.20 an hour of $40.00 (plus 8 x 0.40 + 8 x 0.70 unassigned).
    assert (acme["farmer"], acme["gpus"], acme["contract_gpus"], acme["usd_per_hour"], acme["share_pct"]) == (
        "Farmer A", 8, 40, "31.20", 78.0)
    public = report.build(env.sf, now=NOW)["gpus"]
    assert (public["total"], public["on_demand"], public["under_contract"]) == ("60+", "20+", "40+")
    assert [(m["label"], m["gpus"]) for m in public["by_model"]] == [("RTX 4090", "10+"), ("RTX 5090", "40+")]
    assert public["providers"][0] == {
        "provider": "Farmer A", "gpus": "40+", "types": ["RTX 4090", "RTX 5090"],
        "by_model": [{"gpu_model": "rtx4090", "label": "RTX 4090", "gpus": "5+"},
                     {"gpu_model": "rtx5090", "label": "RTX 5090", "gpus": "40+"}],
        "share_pct": 75, "share": "75%+"}
    # Each type says its memory and what is under contract.
    assert [(m["label"], m["vram_gb"], m["online"], m["under_contract"]) for m in public["by_model"]] == [
        ("RTX 4090", 24, "5+", None), ("RTX 5090", 32, "5+", "40+")]
    assert public["models"] == 2

    # Payments received are revenue on the day they arrived, on either basis, and are bought back.
    status, payment = call("POST", f"/platform/admin/contracts/{cid}/payments",
                           {"received_on": "2026-11-05", "amount_usd": 14600, "reference": "wire 881"},
                           key="gk_admin")
    assert status == 200 and (payment["amount_usd"], payment["received_on"]) == ("14600.00", "2026-11-05")
    report.record_contract_payment(env.sf, cid, received_on="2026-10-20", amount_usd=5000)   # before the start date
    ledger(env, "card", 2000, ref="stripe:cs_1", when=NOW - timedelta(days=1))
    ledger(env, "gamma", 700, ref="gamma:110:0:svc:hk:7", when=NOW - timedelta(days=3))
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert {m["method"]: m["usd"] for m in revenue["by_method"]} == {
        "gamma": "7.00", "contract": "14600.00", "card": "20.00", "crypto": "0.00"}
    quarter = revenue["periods"][0]
    assert (quarter["usd"], quarter["contract_usd"], quarter["to_buy_back_usd"]) == ("14627.00", "14600.00", "14620.00")
    out = report.buyback(env.sf, now=JANUARY)
    assert (out["revenue_usd"], out["to_buy_back_usd"], out["paid_in_gamma_usd"]) == ("14627.00", "14620.00", "7.00")
    report.update_settings(env.sf, {"revenue_basis": "usage"})
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["total_usd"] == "14600.00"
    report.update_settings(env.sf, {"revenue_basis": "paid"})
    # The public report, through the last completed week: the payment of the 5th and the gamma of the
    # 21st, not yesterday's card payment.
    public = report.build(env.sf, now=NOW)
    assert (public["revenue"]["total_usd"], public["revenue"]["contracts_usd"], public["revenue"]["normal_usd"]) == (
        "14607.00", "14600.00", "7.00")
    # The contracts are listed by their title, with their term, GPU type (no count) and what was received:
    # no notes, no reference, no value. The ended, not-yet-started and archived ones that brought in
    # nothing are left out or marked.
    names = [c.pop("name") for c in public["contracts"]]
    assert names[0] == "Lab One" and len(set(names)) == 2
    assert public["contracts"] == [
        {"label": "Contract A", "kind": "term", "term_months": None, "starts_on": "2026-11-01", "ends_on": None,
         "status": "active", "gpu_label": "RTX 5090", "received_usd": "14600.00", "bought_back_usd": "0.00",
         "remaining_buyback_usd": "14600.00"},
        {"label": "Contract B", "kind": "term", "term_months": None, "starts_on": "2026-11-10", "ends_on": None,
         "status": "active", "gpu_label": "H100", "received_usd": "0.00", "bought_back_usd": "0.00",
         "remaining_buyback_usd": "0.00"},
    ]
    # With titles switched off a contract goes by its label alone: no title anywhere in the public report.
    with pytest.raises(report.ReportError):
        report.update_settings(env.sf, {"show_contract_names": "yes"})
    report.update_settings(env.sf, {"show_contract_names": False})
    unnamed = report.build(env.sf, now=NOW)
    assert [c["label"] for c in unnamed["contracts"]] == ["Contract A", "Contract B"]
    assert not [c for c in unnamed["contracts"] if "name" in c]
    assert not [n for n in names if n in json.dumps(unnamed)]
    # Once it has ended, a contract that brought in money stays listed, as ended, under the same label.
    report.update_contract(env.sf, cid, {"ends_on": "2026-11-20"})
    listed = report.build(env.sf, now=NOW)["contracts"]
    assert [(c["label"], c["status"], c["received_usd"]) for c in listed] == [
        ("Contract A", "ended", "14600.00"), ("Contract B", "active", "0.00")]
    report.update_contract(env.sf, cid, {"ends_on": None})
    later = json.dumps(report.build(env.sf, now=JANUARY))
    assert '"contract_usd": "14600.00"' in later
    for private in ("Lab One", "wire 881", "bare metal", "monthly", "value_usd", "contract_id", "farmer_id"):
        assert private not in later, private
    # Even with exact GPU detail a contract never shows a count beside its money; with the list
    # switched off there is no list at all.
    report.update_settings(env.sf, {"gpu_detail": "exact"})
    assert all("gpus" not in c for c in report.build(env.sf, now=NOW)["contracts"])
    assert report.build(env.sf, now=NOW)["gpus"]["contract_gpus"] == 40  # the count is on the GPU page
    report.update_settings(env.sf, {"gpu_detail": "bands", "show_contracts": False})
    hidden = report.build(env.sf, now=NOW)
    assert "contracts" not in hidden and hidden["revenue"]["contracts_usd"] == "14600.00"
    report.update_settings(env.sf, {"show_contracts": True})
    # Staff's list: the contract with its payments, newest first, and what it has brought in.
    status, body = call("GET", "/platform/admin/report", key="gk_admin")
    mine = next(c for c in body["contracts"] if c["contract_id"] == cid)
    assert mine["received_usd"] == "19600.00"
    assert [p["received_on"] for p in mine["payments"]] == ["2026-11-05", "2026-10-20"]
    assert [c["name"] for c in body["contracts"]][-1] == "Gone"      # archived ones last
    # Taking a payment back out takes its revenue out.
    assert call("DELETE", f"/platform/admin/contract-payments/{payment['payment_id']}", key="gk_admin")[0] == 200
    assert call("DELETE", f"/platform/admin/contract-payments/{payment['payment_id']}", key="gk_admin")[0] == 404
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["total_usd"] == "27.00"


def test_a_budget_contract_is_worth_its_budget_and_is_over_once_it_is_used_up(env):
    farmer = report.create_farmer(env.sf, name="Acme", hotkey=WALLET)
    status, made = call("POST", "/platform/admin/contracts", {
        "name": "Prepaid GPU-hours", "farmer_id": farmer["farmer_id"], "gpu_model": "RTX 5090", "gpu_count": 8,
        "budget_usd": 10000, "used_usd": 2500, "starts_on": "2026-11-01"}, key="gk_admin")
    assert status == 200
    cid = made["contract_id"]
    # Worth its budget in all: no months, no monthly value.
    assert (made["kind"], made["budget_usd"], made["used_usd"], made["budget_left_usd"]) == (
        "budget", "10000.00", "2500.00", "7500.00")
    assert (made["value_usd"], made["term_months"], made["monthly_usd"], made["outstanding_usd"]) == (
        "10000.00", None, None, "10000.00")
    # A contract by term says so, and has no budget.
    term = report.create_contract(env.sf, {"name": "Monthly", "monthly_usd": 1000, "starts_on": "2026-11-01",
                                           "term_months": 2})
    assert (term["kind"], term["budget_usd"], term["used_usd"], term["budget_left_usd"], term["value_usd"]) == (
        "term", None, None, None, "2000.00")

    def staff():
        return {c["name"]: c for c in report.list_contracts(env.sf, today=NOW.date())}["Prepaid GPU-hours"]

    def public():
        return {c["name"]: c for c in report.build(env.sf, now=NOW)["contracts"]}

    # Its payments are revenue like any contract's; what is still to be bought back is its budget.
    report.record_contract_payment(env.sf, cid, received_on="2026-11-05", amount_usd=4000)
    row = staff()
    assert (row["received_usd"], row["outstanding_usd"], row["remaining_buyback_usd"], row["active"]) == (
        "4000.00", "6000.00", "10000.00", True)
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 8
    listed = public()
    assert (listed["Prepaid GPU-hours"]["kind"], listed["Prepaid GPU-hours"]["term_months"],
            listed["Prepaid GPU-hours"]["status"], listed["Prepaid GPU-hours"]["received_usd"],
            listed["Prepaid GPU-hours"]["remaining_buyback_usd"]) == ("budget", None, "active", "4000.00", "10000.00")
    assert listed["Monthly"]["kind"] == "term"
    # The public gets the kind, never the budget or what was used.
    assert not [k for k in listed["Prepaid GPU-hours"] if k in ("budget_usd", "used_usd", "budget_left_usd", "value_usd")]

    # What a budget contract can't have: more used than its budget, a monthly value, a term in months.
    for bad in ({"used_usd": 10000.01}, {"monthly_usd": 500}, {"term_months": 3}, {"budget_usd": 0},
                {"budget_usd": "10k"}, {"used_usd": -1}, {"used_usd": True}):
        assert call("PATCH", f"/platform/admin/contracts/{cid}", bad, key="gk_admin")[0] == 400, bad
    # And a contract by term has nothing "used".
    assert call("PATCH", f"/platform/admin/contracts/{term['contract_id']}", {"used_usd": 5}, key="gk_admin")[0] == 400
    assert call("POST", "/platform/admin/contracts", {"name": "Both", "starts_on": "2026-11-01", "budget_usd": 100,
                                                      "monthly_usd": 10}, key="gk_admin")[0] == 400
    assert staff()["used_usd"] == "2500.00"  # nothing above was kept

    # Used up: it is over, with no end date; its GPUs are no longer capacity; nothing more to buy back.
    report.update_contract(env.sf, cid, {"used_usd": 10000})
    row = staff()
    assert (row["active"], row["budget_left_usd"], row["ends_on"]) == (False, "0.00", None)
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 0
    closed = public()["Prepaid GPU-hours"]
    assert (closed["status"], closed["received_usd"], closed["remaining_buyback_usd"]) == ("ended", "4000.00", None)
    # A bigger budget opens it again.
    report.update_contract(env.sf, cid, {"budget_usd": 15000})
    row = staff()
    assert (row["active"], row["value_usd"], row["budget_left_usd"]) == (True, "15000.00", "5000.00")
    # Staff close it with a date: it is over from that very day (a term runs through its last day),
    # and once closed with budget left over it is worth what was used: the rest is never owed.
    report.update_contract(env.sf, cid, {"ends_on": "2026-11-25"})
    assert (staff()["active"], staff()["value_usd"], staff()["outstanding_usd"]) == (True, "15000.00", "11000.00")
    report.update_contract(env.sf, cid, {"ends_on": NOW.date().isoformat()})
    row = staff()
    assert (row["active"], row["term_months"], row["value_usd"], row["outstanding_usd"]) == (
        False, None, "10000.00", "6000.00")
    assert public()["Prepaid GPU-hours"]["status"] == "ended"
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 0
    # A budget of less than a cent is no budget.
    assert call("PATCH", f"/platform/admin/contracts/{cid}", {"budget_usd": 0.004}, key="gk_admin")[0] == 400

    # Made a contract by term: the budget, and what was used of it, are forgotten.
    back = report.update_contract(env.sf, cid, {"budget_usd": None, "monthly_usd": 2000, "term_months": 1})
    assert (back["kind"], back["budget_usd"], back["used_usd"], back["value_usd"], back["term_months"]) == (
        "term", None, None, "2000.00", 1)
    assert back["ends_on"] == "2026-11-30"  # its term, from its start
    # And a contract by term made a budget one: its term's last day is not kept as the day it was closed.
    assert term["ends_on"] == "2026-12-31"
    switched = report.update_contract(env.sf, term["contract_id"], {"monthly_usd": None, "budget_usd": 500})
    assert (switched["kind"], switched["value_usd"], switched["term_months"], switched["used_usd"],
            switched["ends_on"]) == ("budget", "500.00", None, "0.00", None)
    # Unless the same request gives the day it was closed.
    report.update_contract(env.sf, term["contract_id"], {"budget_usd": None, "monthly_usd": 1000, "term_months": 2})
    closed = report.update_contract(env.sf, term["contract_id"], {"monthly_usd": None, "budget_usd": 500,
                                                                  "ends_on": "2026-12-31"})
    assert (closed["kind"], closed["ends_on"]) == ("budget", "2026-12-31")
    # Back to a contract by term with no end said: open-ended, not ending on the day it was closed.
    reopened = report.update_contract(env.sf, term["contract_id"], {"budget_usd": None, "monthly_usd": 1000})
    assert (reopened["kind"], reopened["ends_on"], reopened["used_usd"]) == ("term", None, None)


def test_contracts_are_checked(env):
    good = {"name": "Lab", "starts_on": "2026-11-01"}
    for bad in ({"starts_on": "2026-11-01"}, {"name": "Lab"}, {**good, "starts_on": "soon"},
                {**good, "gpu_count": 4}, {**good, "gpu_model": "rtx5090", "gpu_count": -1},
                {**good, "gpu_count": 2.5, "gpu_model": "x"}, {**good, "monthly_usd": "12000"},
                {**good, "monthly_usd": -5}, {**good, "ends_on": "2026-10-31"}, {**good, "farmer_id": "nope"},
                {**good, "colour": "green"}, {**good, "starts_on": "1999-01-01"}):
        assert call("POST", "/platform/admin/contracts", bad, key="gk_admin")[0] == 400, bad
    status, contract = call("POST", "/platform/admin/contracts", good, key="gk_admin")
    assert status == 200 and (contract["gpu_model"], contract["gpu_count"], contract["monthly_usd"]) == ("", 0, None)
    cid = contract["contract_id"]
    assert call("POST", "/platform/admin/contracts", good, key="gk_admin")[0] == 400       # the name is taken
    other = report.create_contract(env.sf, {"name": "Other", "starts_on": "2026-11-01"})
    assert call("PATCH", f"/platform/admin/contracts/{other['contract_id']}", {"name": "Lab"}, key="gk_admin")[0] == 400
    assert call("PATCH", f"/platform/admin/contracts/{cid}", {"gpu_count": 8}, key="gk_admin")[0] == 400  # which GPU?
    status, changed = call("PATCH", f"/platform/admin/contracts/{cid}",
                           {"gpu_model": "RTX 4090", "gpu_count": 8, "monthly_usd": 2000.5, "ends_on": "2027-10-31"},
                           key="gk_admin")
    assert status == 200 and (changed["gpu_label"], changed["monthly_usd"], changed["ends_on"]) == (
        "RTX 4090", "2000.50", "2027-10-31")
    status, cleared = call("PATCH", f"/platform/admin/contracts/{cid}", {"monthly_usd": None, "ends_on": None,
                                                                         "farmer_id": None}, key="gk_admin")
    assert status == 200 and (cleared["monthly_usd"], cleared["ends_on"], cleared["gpu_count"]) == (None, None, 8)
    assert call("PATCH", f"/platform/admin/contracts/{cid}", {"ends_on": "2026-01-01"}, key="gk_admin")[0] == 400
    assert call("PATCH", "/platform/admin/contracts/nope", {"name": "x"}, key="gk_admin")[0] == 404
    tomorrow_and_more = (datetime.now(UTC) + timedelta(days=3)).date().isoformat()
    for bad in ({"received_on": "2026-11-05", "amount_usd": 0}, {"received_on": "2026-11-05", "amount_usd": "5"},
                {"amount_usd": 5}, {"received_on": "5 Nov", "amount_usd": 5},
                {"received_on": tomorrow_and_more, "amount_usd": 5}, {"received_on": "2026-11-05", "amount_usd": True}):
        assert call("POST", f"/platform/admin/contracts/{cid}/payments", bad, key="gk_admin")[0] == 400, bad
    assert call("POST", "/platform/admin/contracts/nope/payments", {"received_on": "2026-11-05", "amount_usd": 5},
                key="gk_admin")[0] == 404
    # A payment dated tomorrow (allowed, for time zones) counts from its day on, in totals and rows alike.
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).date().isoformat()
    report.record_contract_payment(env.sf, cid, received_on=tomorrow, amount_usd=7)
    today_report = report.build(env.sf, admin=True)["revenue"]
    assert today_report["total_usd"] == "0.00" and sum(float(q["usd"]) for q in today_report["periods"]) == 0
    assert report.build(env.sf, admin=True, now=datetime.now(UTC) + timedelta(days=1))["revenue"]["total_usd"] == "7.00"
    report.delete_contract_payment(env.sf, next(
        p["payment_id"] for c in report.list_contracts(env.sf) for p in c["payments"] if p["received_on"] == tomorrow))
    # An archived contract keeps the revenue it brought in.
    report.record_contract_payment(env.sf, cid, received_on="2026-11-05", amount_usd=100)
    report.update_contract(env.sf, cid, {"archived": True})
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["total_usd"] == "100.00"
    assert report.build(env.sf, admin=True, now=NOW)["gpus"]["contract_gpus"] == 0


# --- the two flows staff see: normal flow by currency, and contracts ------------------


def test_staff_see_the_normal_flow_by_currency_and_contracts_apart(env):
    """Normal flow: what came in through the website, each currency on its
    own, gamma among them but burned. Contracts: the sales team's direct
    deals. The public report keeps to the four streams."""
    with session_scope(env.sf) as s:
        s.add(CryptoInvoiceORM(invoice_id="inv1", user_id="cust", currency="usdc-base", amount_usd=20.0,
                               amount_crypto=20.0, bonus_pct=0.05, total_credits=2100, deposit_address="0xabc",
                               status="confirmed", created_at=NOW, expires_at=NOW))
    day = NOW - timedelta(days=2)
    ledger(env, "card", 2000, ref="stripe:cs_1", when=day)
    ledger(env, "usdc", 2100, ref="usdc-base:0xabc:1", reference="inv1", when=day)      # $20 + 5% bonus
    ledger(env, "usdt", 1500, ref="usdt-eth:0xdef:2", when=day)
    ledger(env, "tao", 4000, ref="tao:9131128:42", when=day)
    ledger(env, "manual", 5000, ref="manual:tao:0xdead", when=day)                      # staff confirmed a TAO tx
    ledger(env, "alpha", 1100, ref="alpha:9:4", when=day)                               # $10 + 10% alpha bonus
    ledger(env, "gamma", 700, ref="gamma:110:0:svc:hk:7", when=day)
    ledger(env, "odd", 300, ref="doge:1:1", when=day)                                   # a crypto we don't name
    ledger(env, "cb", -500, kind="chargeback", when=day)
    contract = report.create_contract(env.sf, {"name": "Lab", "starts_on": "2026-11-01", "term_months": 2})
    report.record_contract_payment(env.sf, contract["contract_id"], received_on="2026-11-10", amount_usd=9000)
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert [(c["currency"], c["label"], c["usd"]) for c in revenue["by_currency"]] == [
        ("card", "Card", "15.00"), ("usdc", "USDC", "20.00"), ("usdt", "USDT", "15.00"), ("tao", "TAO", "90.00"),
        ("alpha", "Alpha", "10.00"), ("gamma", "Gamma", "7.00"), ("other", "Other", "3.00")]
    assert (revenue["total_usd"], revenue["normal_usd"], revenue["contracts_usd"]) == ("9160.00", "160.00", "9000.00")
    # The four streams still add up: crypto is USDC + USDT + TAO + alpha + other.
    assert {m["method"]: m["usd"] for m in revenue["by_method"]} == {
        "gamma": "7.00", "contract": "9000.00", "card": "15.00", "crypto": "138.00"}
    quarter = revenue["periods"][0]
    assert {k: quarter[k] for k in ("usd", "normal_usd", "contract_usd", "card_usd", "usdc_usd", "usdt_usd", "tao_usd",
                                    "alpha_usd", "other_usd", "gamma_usd", "crypto_usd")} == {
        "usd": "9160.00", "normal_usd": "160.00", "contract_usd": "9000.00", "card_usd": "15.00", "usdc_usd": "20.00",
        "usdt_usd": "15.00", "tao_usd": "90.00", "alpha_usd": "10.00", "other_usd": "3.00", "gamma_usd": "7.00",
        "crypto_usd": "138.00"}
    assert quarter["to_buy_back_usd"] == "9153.00"        # everything but the gamma
    # On the usage basis the normal flow is the compute charged; contracts are the same.
    ledger(env, "use", -400, kind="usage", reference="dep-a", description="GPU usage 1× GPU @ $0.40/hr", when=day)
    report.update_settings(env.sf, {"revenue_basis": "usage"})
    usage = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert (usage["total_usd"], usage["normal_usd"], usage["contracts_usd"]) == ("9004.00", "4.00", "9000.00")
    report.update_settings(env.sf, {"revenue_basis": "paid"})
    # The public report shows the same two flows and the same split, through the last completed week
    # (the payments were on Sunday the 22nd), and never single days.
    public = report.build(env.sf, now=NOW)["revenue"]
    assert (public["through"], public["total_usd"], public["normal_usd"], public["contracts_usd"]) == (
        "2026-11-22", "9160.00", "160.00", "9000.00")
    assert public["by_currency"] == revenue["by_currency"] and "days" not in public
    row = public["periods"][0]
    assert (row["complete"], row["normal_usd"], row["usdt_usd"], row["tao_usd"], row["gamma_usd"]) == (
        False, "160.00", "15.00", "90.00", "7.00")
    # A week earlier none of it had happened yet as far as the public could see.
    earlier = report.build(env.sf, now=NOW - timedelta(days=3))["revenue"]
    assert (earlier["through"], earlier["normal_usd"], earlier["contracts_usd"]) == ("2026-11-15", "0.00", "9000.00")


def test_contract_terms_one_month_two_months_a_quarter(env):
    """What the sales team sells: a term in whole months from a start date."""
    status, one = call("POST", "/platform/admin/contracts", {
        "name": "One month", "starts_on": "2026-11-01", "term_months": 1, "monthly_usd": 3000,
        "gpu_model": "rtx5090", "gpu_count": 8}, key="gk_admin")
    assert status == 200
    assert (one["ends_on"], one["term_months"], one["value_usd"], one["outstanding_usd"]) == (
        "2026-11-30", 1, "3000.00", "3000.00")
    two = report.create_contract(env.sf, {"name": "Two months", "starts_on": "2026-11-15", "term_months": 2,
                                          "monthly_usd": 1000})
    assert (two["ends_on"], two["term_months"], two["value_usd"]) == ("2027-01-14", 2, "2000.00")
    quarter = report.create_contract(env.sf, {"name": "A quarter", "starts_on": "2026-12-01", "term_months": 3})
    assert (quarter["ends_on"], quarter["term_months"], quarter["value_usd"], quarter["outstanding_usd"]) == (
        "2027-02-28", 3, None, None)                      # no monthly value: no contract value
    year = report.create_contract(env.sf, {"name": "A year", "starts_on": "2026-01-31", "term_months": 12,
                                           "monthly_usd": 100})
    assert (year["ends_on"], year["term_months"], year["value_usd"]) == ("2027-01-30", 12, "1200.00")
    # A month that is shorter than the start day: 31 January + 1 month ends in February.
    short = report.create_contract(env.sf, {"name": "From the 31st", "starts_on": "2027-01-31", "term_months": 1})
    assert (short["ends_on"], short["term_months"]) == ("2027-02-27", 1)
    # Dates given by hand: a whole number of months is recognised, anything else has no term.
    by_hand = report.create_contract(env.sf, {"name": "By hand", "starts_on": "2026-11-01", "ends_on": "2027-01-31",
                                              "monthly_usd": 500})
    assert (by_hand["term_months"], by_hand["value_usd"]) == (3, "1500.00")
    odd = report.create_contract(env.sf, {"name": "Odd", "starts_on": "2026-11-01", "ends_on": "2026-11-20",
                                          "monthly_usd": 500})
    assert (odd["term_months"], odd["value_usd"], odd["outstanding_usd"]) == (None, None, None)
    open_ended = report.create_contract(env.sf, {"name": "Open", "starts_on": "2026-11-01", "monthly_usd": 500})
    assert (open_ended["ends_on"], open_ended["term_months"], open_ended["value_usd"]) == (None, None, None)
    # What is received comes off what is outstanding, never below zero.
    cid = one["contract_id"]
    report.record_contract_payment(env.sf, cid, received_on="2026-11-02", amount_usd=1200)
    assert report.list_contracts(env.sf)[-1]["name"] and next(
        c for c in report.list_contracts(env.sf) if c["contract_id"] == cid)["outstanding_usd"] == "1800.00"
    report.record_contract_payment(env.sf, cid, received_on="2026-11-20", amount_usd=2500)
    assert next(c for c in report.list_contracts(env.sf) if c["contract_id"] == cid)["outstanding_usd"] == "0.00"
    # Editing: a longer term moves the end date; a new start date with a term moves both.
    status, longer = call("PATCH", f"/platform/admin/contracts/{cid}", {"term_months": 3}, key="gk_admin")
    assert status == 200 and (longer["ends_on"], longer["value_usd"], longer["outstanding_usd"]) == (
        "2027-01-31", "9000.00", "5300.00")
    status, moved = call("PATCH", f"/platform/admin/contracts/{cid}", {"starts_on": "2026-12-10", "term_months": 1},
                         key="gk_admin")
    assert status == 200 and (moved["starts_on"], moved["ends_on"], moved["term_months"]) == (
        "2026-12-10", "2027-01-09", 1)
    status, opened = call("PATCH", f"/platform/admin/contracts/{cid}", {"ends_on": None}, key="gk_admin")
    assert status == 200 and (opened["ends_on"], opened["term_months"], opened["value_usd"]) == (None, None, None)
    for bad in ({"term_months": 0}, {"term_months": 121}, {"term_months": 1.5}, {"term_months": "3"},
                {"term_months": True}, {"term_months": 2, "ends_on": "2027-01-31"}):
        assert call("PATCH", f"/platform/admin/contracts/{cid}", bad, key="gk_admin")[0] == 400, bad
        assert call("POST", "/platform/admin/contracts", {"name": "Bad", "starts_on": "2026-11-01", **bad},
                    key="gk_admin")[0] == 400, bad


def test_a_recorded_contract_payment_can_be_corrected(env):
    contract = report.create_contract(env.sf, {"name": "Lab", "starts_on": "2026-11-01", "term_months": 1})
    cid = contract["contract_id"]
    payment = report.record_contract_payment(env.sf, cid, received_on="2026-11-05", amount_usd=100, reference="A")
    pid = payment["payment_id"]
    status, fixed = call("PATCH", f"/platform/admin/contract-payments/{pid}",
                         {"amount_usd": 150.5, "received_on": "2026-11-06", "reference": "INV-7", "note": "typo"},
                         key="gk_admin")
    assert status == 200 and fixed == {"payment_id": pid, "contract_id": cid, "received_on": "2026-11-06",
                                       "amount_usd": "150.50", "reference": "INV-7", "note": "typo"}
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["contracts_usd"] == "150.50"
    # One field at a time keeps the others.
    status, kept = call("PATCH", f"/platform/admin/contract-payments/{pid}", {"note": ""}, key="gk_admin")
    assert status == 200 and (kept["amount_usd"], kept["reference"], kept["note"]) == ("150.50", "INV-7", "")
    future = (datetime.now(UTC) + timedelta(days=3)).date().isoformat()
    for bad in ({"amount_usd": 0}, {"amount_usd": "5"}, {"received_on": "5 Nov"}, {"received_on": future},
                {"colour": "green"}, {"received_on": None}):
        assert call("PATCH", f"/platform/admin/contract-payments/{pid}", bad, key="gk_admin")[0] == 400, bad
    assert call("PATCH", "/platform/admin/contract-payments/nope", {"note": "x"}, key="gk_admin")[0] == 404
    assert report.build(env.sf, admin=True, now=NOW)["revenue"]["contracts_usd"] == "150.50"


def test_a_contract_can_be_deleted_with_its_payments_and_its_buybacks_stay(env):
    """A contract entered as a test goes for good: its payments and their
    revenue with it. A buyback made from it is a real purchase: it stays,
    with no contract. The other contracts are untouched."""
    from greencompute_gateway.application import treasury

    report.update_settings(env.sf, {"treasury_wallet": WALLET, "since": ""})
    keep = report.create_contract(env.sf, {"name": "Real", "monthly_usd": 1000, "starts_on": "2026-10-01",
                                           "term_months": 3})
    gone = report.create_contract(env.sf, {"name": "Test", "budget_usd": 500, "starts_on": "2026-10-01"})
    report.record_contract_payment(env.sf, keep["contract_id"], received_on="2026-10-02", amount_usd=1000)
    for day, amount in (("2026-10-03", 200), ("2026-11-03", 50.5)):
        report.record_contract_payment(env.sf, gone["contract_id"], received_on=day, amount_usd=amount)
    for block, day, cid in ((9_145_513, 5, gone["contract_id"]), (9_300_000, 20, keep["contract_id"])):
        treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=block, event_index=1,
                                   tx_hash=f"0x{block:064x}", tao_rao=10 * G, alpha_rao=1000 * G, tao_usd=300.0,
                                   when=datetime(2026, 10, day, tzinfo=UTC))
        assert call("PATCH", f"/platform/admin/treasury-buybacks/chain:{block}:1", {"contract_id": cid},
                    key="gk_admin")[0] == 200
    before = report.build(env.sf, now=NOW)
    assert before["revenue"]["contracts_usd"] == "1250.50"
    assert [c["name"] for c in before["contracts"]] == ["Real", "Test"]
    bought = before["buybacks"]["treasury_buyback_usd"]

    status, out = call("DELETE", f"/platform/admin/contracts/{gone['contract_id']}", key="gk_admin")
    assert status == 200 and out == {"deleted": True, "contract_id": gone["contract_id"], "name": "Test",
                                     "payments_deleted": 2, "payments_usd": "250.50", "buybacks_unlinked": 1}
    # Read straight after, with no wait for the cache: the contract and its revenue are gone.
    after = report.build(env.sf, now=NOW)
    assert after["revenue"]["contracts_usd"] == "1000.00"
    assert [c["name"] for c in after["contracts"]] == ["Real"]
    assert [c["name"] for c in report.list_contracts(env.sf)] == ["Real"]
    # The buyback is still counted, with no contract; the other one keeps its own.
    assert after["buybacks"]["treasury_buyback_usd"] == bought
    assert [(r["bought_on"], r["contract"]) for r in after["buybacks"]["log"]] == [
        ("2026-10-20", "Real"), ("2026-10-05", None)]
    rows = {r["block"]: r["contract_id"] for r in treasury.purchases(env.sf, netuid=110, wallet=WALLET)}
    assert rows == {9_145_513: None, 9_300_000: keep["contract_id"]}
    kept = report.list_contracts(env.sf)[0]
    assert (kept["received_usd"], len(kept["payments"]), kept["bought_back_usd"]) == ("1000.00", 1, "3000.00")
    # Its payments are gone with it, not left behind for a later contract to pick up.
    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import ContractPaymentORM
    from sqlalchemy import select

    with session_scope(env.sf) as session:
        assert [p.contract_id for p in session.scalars(select(ContractPaymentORM)).all()] == [keep["contract_id"]]
    # Its title is free again, and a second delete finds nothing.
    assert call("DELETE", f"/platform/admin/contracts/{gone['contract_id']}", key="gk_admin")[0] == 404
    assert call("DELETE", "/platform/admin/contracts/nope", key="gk_admin")[0] == 404
    again = report.create_contract(env.sf, {"name": "Test", "starts_on": "2026-12-01"})
    assert (again["received_usd"], again["payments"], again["bought_back_usd"]) == ("0.00", [], "0.00")
    # An archived contract can be deleted too.
    report.update_contract(env.sf, again["contract_id"], {"archived": True})
    assert call("DELETE", f"/platform/admin/contracts/{again['contract_id']}", key="gk_admin")[0] == 200
    assert [c["name"] for c in report.list_contracts(env.sf)] == ["Real"]


def test_the_public_report_gives_usd_totals_only(env, monkeypatch):
    """As shipped the public report says what came in, in US dollars, and not
    what it was paid in; staff see the split, and can switch it on for all."""
    monkeypatch.setitem(report.DEFAULT_SETTINGS, "show_currencies", False)
    assert report.get_settings(env.sf)["show_currencies"] is False
    day = NOW - timedelta(days=3)
    ledger(env, "card", 2000, ref="stripe:cs_1", when=day)
    ledger(env, "tao", 4000, ref="tao:9131128:42", when=day)
    ledger(env, "gamma", 700, ref="gamma:110:0:svc:hk:7", when=day)
    contract = report.create_contract(env.sf, {"name": "Lab", "starts_on": "2026-11-01", "term_months": 2})
    report.record_contract_payment(env.sf, contract["contract_id"], received_on="2026-11-10", amount_usd=9000)
    public = report.build(env.sf, now=NOW)
    revenue = public["revenue"]
    assert (revenue["total_usd"], revenue["normal_usd"], revenue["contracts_usd"]) == ("9067.00", "67.00", "9000.00")
    # Revenue has two kinds: on-demand (the name the page uses for what came through the website) and contracts.
    assert revenue["on_demand_usd"] == "67.00" and revenue["periods"][0]["on_demand_usd"] == "67.00"
    for key in ("by_method", "by_currency", "paid_in_usd"):
        assert key not in revenue, key
    assert set(revenue["periods"][0]) == {"start", "end", "counted_from", "complete", "usd", "normal_usd",
                                          "on_demand_usd", "contract_usd", "to_buy_back_usd"}
    assert (revenue["periods"][0]["usd"], revenue["periods"][0]["to_buy_back_usd"]) == ("9067.00", "9060.00")
    text = json.dumps(revenue)
    assert not [w for w in ("card", "crypto", "usdc", "usdt", "tao_", "alpha", "gamma") if w in text.lower()]
    assert "US dollars" in revenue["basis_text"]
    # The buyback sums still say what customers bought back themselves by paying in gamma.
    assert public["buybacks"]["paid_in_gamma_usd"] == "7.00"
    # Staff see every currency whatever the setting.
    staff = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert {c["currency"]: c["usd"] for c in staff["by_currency"]}["tao"] == "40.00" and "by_method" in staff
    # Switched on, the public report has the split too.
    report.update_settings(env.sf, {"show_currencies": True})
    shown = report.build(env.sf, now=NOW)["revenue"]
    assert {c["currency"]: c["usd"] for c in shown["by_currency"]}["tao"] == "40.00"
    assert shown["periods"][0]["gamma_usd"] == "7.00"
    with pytest.raises(report.ReportError):
        report.update_settings(env.sf, {"show_currencies": "yes"})


# --- the owner's rules of 2 December 2026: totals, receipts, cost, contracts, holdings ------------


def test_with_no_start_day_the_figures_are_totals_of_all_time(env):
    """The revenue page shows total revenue and total buyback, not "since a
    day": an empty `since` counts everything, and the periods start with
    the first day anything came in."""
    from greencompute_gateway.application import treasury

    ledger(env, "old", 5_000, ref="stripe:cs_1", when=datetime(2026, 6, 1, 10, tzinfo=UTC))
    ledger(env, "new", 700, ref="stripe:cs_2", when=datetime(2026, 11, 5, 10, tzinfo=UTC))
    report.update_settings(env.sf, {"treasury_wallet": WALLET})
    treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=8_363_404, event_index=1,
                               tx_hash="0x" + "cf" * 32, tao_rao=37_886_000_000, alpha_rao=4_532_179_223_395,
                               tao_usd=213.87, when=datetime(2026, 6, 8, 17, 21, tzinfo=UTC))
    # Counting from 1 November: the June payment and the June buyback are outside.
    out = report.build(env.sf, admin=True, now=NOW)
    assert (out["since"], out["revenue"]["total_usd"], out["buybacks"]["treasury_buyback_usd"]) == (
        "2026-11-01", "7.00", "0.00")
    assert out["buybacks"]["earlier"]["count"] == 1
    # All time.
    assert report.update_settings(env.sf, {"since": ""})["since"] == ""
    out = report.build(env.sf, admin=True, now=NOW)
    assert (out["since"], out["revenue"]["total_usd"], out["buybacks"]["treasury_buyback_usd"]) == (
        None, "57.00", "8102.68")
    assert out["buybacks"]["earlier"]["count"] == 0 and [r["bought_on"] for r in out["buybacks"]["log"]] == ["2026-06-08"]
    # Quarters from the first payment's on, none counted part-way.
    assert [(r["start"], r["usd"], r["counted_from"]) for r in out["revenue"]["periods"]] == [
        ("2026-10-01", "7.00", None), ("2026-07-01", "0.00", None), ("2026-04-01", "50.00", None)]
    assert report.buyback(env.sf, now=NOW)["since"] is None
    public = report.build(env.sf, now=NOW)
    assert public["since"] is None and public["revenue"]["total_usd"] == "57.00"
    # A day again, through the API; nonsense is refused.
    status, _ = call("PUT", "/platform/admin/report/settings", {"since": "soon"}, key="gk_admin")
    assert status == 400
    status, body = call("PUT", "/platform/admin/report/settings", {"since": None}, key="gk_admin")
    assert status == 200 and body["since"] == ""
    # Nothing at all yet: the period in progress, at zero.
    report.update_settings(env.sf, {"excluded_user_ids": ["cust"]})
    assert [(r["start"], r["usd"]) for r in report.build(env.sf, admin=True, now=NOW)["revenue"]["periods"]] == [
        ("2026-10-01", "0.00")]


def test_crypto_revenue_is_what_arrived_on_chain_at_its_value_then(env):
    """Revenue in crypto is read from the billing wallets: each payment for
    what it was worth when it arrived, once, whatever the account was
    credited and whenever."""
    from greencompute_gateway.application import revenue_receipts as receipts
    from greencompute_persistence.orm import CryptoDepositORM

    june = datetime(2026, 6, 3, 11, 50, tzinfo=UTC)
    tx = "0x" + "a1" * 32
    # The ledger: a TAO payment first credited to the wrong account and moved (two top-ups and an
    # adjustment for one payment), one staff credited by hand a week late at another price, one from
    # before anything was logged, a card payment, and a credit with no payment behind it.
    ledger(env, "wrong", 212_300, ref="tao:8325762:522:reversed-misattrib", when=june, user="staff-test")
    ledger(env, "undo", -212_300, kind="adjustment", when=june, user="staff-test")
    ledger(env, "right", 212_300, ref="tao:8325762:522", when=june)
    ledger(env, "byhand", 121_000, ref=f"manual:tao:{tx}", when=datetime(2026, 6, 16, 14, tzinfo=UTC))
    ledger(env, "early", 500, ref="usdt-eth:0x" + "7f" * 32 + ":3", when=datetime(2026, 5, 29, 15, tzinfo=UTC))
    ledger(env, "card", 1_000, ref="stripe:cs_live_1", when=june)
    ledger(env, "gift", 50_000, when=june)
    report.update_settings(env.sf, {"since": ""})

    def total():
        r = report.build(env.sf, admin=True, now=NOW)["revenue"]
        return r["total_usd"], {c["currency"]: c["usd"] for c in r["by_currency"] if c["usd"] != "0.00"}

    # Before anything is read from the chain: the ledger, with the moved credit counted once.
    assert total() == ("3348.00", {"card": "10.00", "usdt": "5.00", "tao": "3333.00"})

    status, out = call("POST", "/platform/admin/revenue-receipts", {"receipts": [
        # 8.586325 TAO at $247.10 that hour = $2,121.68 (the account was credited $2,123).
        {"receipt_id": "tao:8325762:522", "currency": "tao", "tx_hash": "0x" + "b2" * 32, "counterparty": OTHER,
         "wallet": WALLET, "amount_raw": 8_586_325_000, "decimals": 9, "block_number": 8_325_762,
         "received_at": "2026-06-03T11:50:00+00:00", "usd_price": 247.10},
        # Arrived on 9 June worth $1,300.00; credited by hand on the 16th as $1,210.
        {"receipt_id": "tao:8371000:17", "currency": "tao", "tx_hash": tx.upper().replace("0X", "0x"), "wallet": WALLET,
         "amount_raw": 5_000_000_000, "decimals": 9, "received_at": "2026-06-09T08:00:00Z", "usd_price": 260.0},
        # A payment nobody was credited for.
        {"receipt_id": "usdc-base:0x" + "c3" * 32 + ":9", "currency": "usdc-base", "tx_hash": "0x" + "c3" * 32,
         "wallet": "0xEa64", "amount_raw": 11_000_000, "decimals": 6, "received_at": "2026-05-28T19:18:00+00:00",
         "usd_price": 1.0},
        # A refund sent back out, and our own test transfer (not revenue).
        {"receipt_id": "refund:tao:8600000:4", "currency": "tao", "wallet": WALLET, "amount_raw": -2_000_000_000,
         "decimals": 9, "received_at": "2026-07-08T18:00:00+00:00", "usd_price": 250.0},
        {"receipt_id": "usdt-base:0x" + "d4" * 32 + ":1", "currency": "usdt-base", "wallet": "0xEa64",
         "amount_raw": 1_000_000, "decimals": 6, "received_at": "2026-05-22T20:52:00+00:00", "usd_price": 1.0,
         "excluded": True, "note": "our own test"},
        # No price could be had: listed, counts for nothing.
        {"receipt_id": "alpha:9000000:1", "currency": "alpha", "wallet": WALLET, "amount_raw": 5_000_000_000,
         "decimals": 9, "received_at": "2026-09-01T00:00:00+00:00"},
    ]}, key="gk_admin")
    assert status == 200 and out == {"given": 6, "added": 6, "replaced": 0, "unchanged": 0}
    # TAO: 2,121.68 + 1,300.00 - 500.00 refunded. USDC: the uncredited $11. USDT: the early one, still
    # from the ledger (no receipt for it). Card as before.
    assert total() == ("2947.68", {"card": "10.00", "usdc": "11.00", "usdt": "5.00", "tao": "2921.68"})
    # On the day it arrived, not the day it was credited.
    days = {r["start"]: r["usd"] for r in report.build(env.sf, admin=True, now=NOW)["revenue"]["periods"]}
    assert days == {"2026-10-01": "0.00", "2026-07-01": "-500.00", "2026-04-01": "3447.68"}

    # The watcher's own log counts too, at the price it read as the payment arrived: once, whether the
    # ledger credited it or not, and not a second time when the chain was read back as well.
    with session_scope(env.sf) as s:
        s.add(CryptoDepositORM(deposit_ref="alpha:9277544:296", currency="alpha", tx_hash="0x" + "e5" * 32, sender=OTHER,
                               deposit_address=WALLET, amount_raw=20_000_000_000, decimals=9, block_number=9_277_544,
                               usd_price=5.0, status="credited", user_id="cust", credited_cents=11_000,
                               observed_at=datetime(2026, 10, 13, 23, 15, tzinfo=UTC)))
        s.add(CryptoDepositORM(deposit_ref="tao:9400000:5", currency="tao", tx_hash="0x" + "f6" * 32, sender=OTHER,
                               deposit_address=WALLET, amount_raw=1_000_000_000, decimals=9, block_number=9_400_000,
                               usd_price=200.0, status="unmatched", observed_at=datetime(2026, 11, 1, tzinfo=UTC)))
        s.add(CryptoDepositORM(deposit_ref="tao:9400001:5", currency="tao", tx_hash="0x" + "07" * 32, sender=OTHER,
                               deposit_address=WALLET, amount_raw=10, decimals=9, block_number=9_400_001,
                               usd_price=200.0, status="ignored", observed_at=datetime(2026, 11, 1, tzinfo=UTC)))
        s.add(CryptoDepositORM(deposit_ref="tao:8325762:522", currency="tao", tx_hash="0x" + "b2" * 32, sender=OTHER,
                               deposit_address=WALLET, amount_raw=8_586_325_000, decimals=9, block_number=8_325_762,
                               usd_price=999.0, status="credited", user_id="cust",
                               observed_at=datetime(2026, 6, 3, 11, 50, tzinfo=UTC)))
        s.add(CryptoDepositORM(deposit_ref="gamma:110:0:x", currency="gamma", tx_hash=None, sender=OTHER,
                               deposit_address=OTHER, amount_raw=1_000_000_000, decimals=9, block_number=9_600_000,
                               usd_price=1.0, status="credited", user_id="cust",
                               observed_at=datetime(2026, 11, 20, tzinfo=UTC)))
    ledger(env, "alpha-credit", 11_000, ref="alpha:9277544:296", when=datetime(2026, 10, 13, 23, 15, tzinfo=UTC))
    report._forget_cache()
    # + 20 alpha at $5 = $100 (credited $110 with its bonus), + 1 TAO at $200 nobody claimed yet.
    assert total() == ("3247.68", {"card": "10.00", "usdc": "11.00", "usdt": "5.00", "tao": "3121.68", "alpha": "100.00"})
    # An account left out of the report takes its payments with it.
    report.update_settings(env.sf, {"excluded_user_ids": ["cust"]})
    assert total()[1].get("alpha") is None
    report.update_settings(env.sf, {"excluded_user_ids": []})

    # Staff see the receipts and can say one is not revenue, or correct its price.
    status, listed = call("GET", "/platform/admin/revenue-receipts", key="gk_admin")
    assert status == 200 and (listed["count"], listed["counted"], listed["usd"]) == (6, 4, "2932.68")
    assert listed["receipts"][0]["receipt_id"] == "alpha:9000000:1" and listed["receipts"][0]["usd"] is None
    status, row = call("PATCH", "/platform/admin/revenue-receipts/alpha:9000000:1", {"usd_price": 4.0}, key="gk_admin")
    assert status == 200 and row["usd"] == "20.00"
    status, row = call("PATCH", "/platform/admin/revenue-receipts/tao:8371000:17", {"excluded": True, "note": "ours"},
                       key="gk_admin")
    assert status == 200 and row["excluded"] is True
    # The hand credit of that payment does not come back through the ledger: the payment is known.
    assert total()[1]["tao"] == "1821.68" and total()[1]["alpha"] == "120.00"
    # Given again, nothing changes; with replace, it does.
    again = {"receipts": [{"receipt_id": "tao:8371000:17", "currency": "tao", "wallet": WALLET, "tx_hash": tx,
                           "amount_raw": 5_000_000_000, "decimals": 9, "received_at": "2026-06-09T08:00:00Z",
                           "usd_price": 100.0}]}
    assert call("POST", "/platform/admin/revenue-receipts", again, key="gk_admin")[1]["unchanged"] == 1
    assert call("POST", "/platform/admin/revenue-receipts", {**again, "replace": True}, key="gk_admin")[1]["replaced"] == 1
    # What staff said of it stays (it is still not revenue, with its note) until they say otherwise.
    status, listed = call("GET", "/platform/admin/revenue-receipts", key="gk_admin")
    kept = next(r for r in listed["receipts"] if r["receipt_id"] == "tao:8371000:17")
    assert (kept["excluded"], kept["note"], kept["usd"]) == (True, "ours", "500.00")
    assert total()[1]["tao"] == "1821.68"
    assert call("PATCH", "/platform/admin/revenue-receipts/tao:8371000:17", {"excluded": False}, key="gk_admin")[0] == 200
    assert total()[1]["tao"] == "2321.68"
    # Only staff, and only well-formed receipts.
    assert call("GET", "/platform/admin/revenue-receipts", key="gk_user")[0] in (401, 403)
    assert call("POST", "/platform/admin/revenue-receipts", again)[0] in (401, 403)
    assert call("PATCH", "/platform/admin/revenue-receipts/nope", {"excluded": True}, key="gk_admin")[0] == 404
    assert call("PATCH", "/platform/admin/revenue-receipts/alpha:9000000:1", {"amount_raw": 1}, key="gk_admin")[0] == 400
    for bad in ({}, {"receipts": []}, {"receipts": [{"receipt_id": "x"}]},
                {"receipts": [{**again["receipts"][0], "amount_raw": 0}]},
                {"receipts": [{**again["receipts"][0], "received_at": "2999-01-01T00:00:00Z"}]},
                {"receipts": [{**again["receipts"][0], "usd_price": -1}]},
                # Not a transaction hash; an amount beyond what can be kept; one id twice, in another case.
                {"receipts": [{**again["receipts"][0], "tx_hash": "0x"}]},
                {"receipts": [{**again["receipts"][0], "receipt_id": "big", "amount_raw": 10**19, "decimals": 18}]},
                {"receipts": [again["receipts"][0], {**again["receipts"][0], "receipt_id": "TAO:8371000:17"}]},
                {"receipts": [again["receipts"][0], again["receipts"][0]]}):
        assert call("POST", "/platform/admin/revenue-receipts", bad, key="gk_admin")[0] == 400, bad
    assert receipts.base_currency("usdc-base") == "usdc" and receipts.base_currency("doge") == "other"
    # The same payment given again with its id in another case is the one already there.
    upper = {"receipts": [{**again["receipts"][0], "receipt_id": "TAO:8371000:17"}]}
    assert call("POST", "/platform/admin/revenue-receipts", upper, key="gk_admin")[1] == {
        "given": 1, "added": 0, "replaced": 0, "unchanged": 1}


def test_every_crypto_payment_counts_once_and_none_counts_for_nothing(env):
    """The corners of counting crypto where it arrived: a payment logged
    with no price, two transfers in one transaction, an excluded account's
    payment read back from the chain, and a top-up nothing else knows."""
    from greencompute_persistence.orm import CryptoDepositORM

    report.update_settings(env.sf, {"since": ""})
    day = datetime(2026, 10, 20, 12, tzinfo=UTC)

    def crypto():
        r = report.build(env.sf, admin=True, now=NOW)["revenue"]
        return {c["currency"]: c["usd"] for c in r["by_currency"] if c["usd"] != "0.00"}

    def deposit(ref, currency, tx, raw, decimals, price, user="cust", status="credited"):
        with session_scope(env.sf) as s:
            s.add(CryptoDepositORM(deposit_ref=ref, currency=currency, tx_hash=tx, sender=OTHER, deposit_address=WALLET,
                                   amount_raw=raw, decimals=decimals, block_number=9_300_000, usd_price=price,
                                   status=status, user_id=user, observed_at=day))
        report._forget_cache()

    # Credited while no price could be read: the log can't value it, so the ledger's $200 credit counts.
    ledger(env, "noprice", 20_000, ref="tao:9500000:3", when=day)
    deposit("tao:9500000:3", "tao", "0x" + "11" * 32, 1 * G, 9, None)
    assert crypto() == {"tao": "200.00"}

    # Two transfers in one transaction, both logged and both credited: $100 and $50, not one of them.
    batch = "0x" + "22" * 32
    for index, cents in ((5, 10_000), (7, 5_000)):
        ledger(env, f"batch{index}", cents, ref=f"usdc-base:{batch}:{index}", when=day)
        deposit(f"usdc-base:{batch}:{index}", "usdc-base", batch, cents * 10_000, 6, 1.0)
    assert crypto() == {"tao": "200.00", "usdc": "150.00"}
    # A third top-up of that transaction that the log never saw still counts, from the ledger.
    ledger(env, "batch9", 2_500, ref=f"usdc-base:{batch}:9", when=day)
    assert crypto() == {"tao": "200.00", "usdc": "175.00"}

    # An excluded account's payment stays out when the same payment is read back from the chain
    # (a receipt doesn't say whose it was): by the log's account, and by the ledger's.
    theirs = "0x" + "33" * 32
    ledger(env, "team", 30_000, ref=f"usdt-eth:{theirs}:4", when=day, user="team")
    deposit(f"usdt-eth:{theirs}:4", "usdt-eth", theirs, 300_000_000, 6, 1.0, user="team")
    byhand = "0x" + "44" * 32
    ledger(env, "team2", 7_000, ref=f"manual:tao:{byhand}", when=day, user="team")
    report.update_settings(env.sf, {"excluded_user_ids": ["team"]})
    assert crypto() == {"tao": "200.00", "usdc": "175.00"}
    status, _ = call("POST", "/platform/admin/revenue-receipts", {"receipts": [
        {"receipt_id": f"chain:usdt-eth:{theirs}:4", "currency": "usdt-eth", "tx_hash": theirs, "wallet": "0xEa64",
         "amount_raw": 300_000_000, "decimals": 6, "received_at": "2026-10-20T12:00:00Z", "usd_price": 1.0},
        {"receipt_id": "chain:tao:9300000:8", "currency": "tao", "tx_hash": byhand, "wallet": WALLET,
         "amount_raw": 300_000_000, "decimals": 9, "received_at": "2026-10-20T12:00:00Z", "usd_price": 230.0},
    ]}, key="gk_admin")
    assert status == 200 and crypto() == {"tao": "200.00", "usdc": "175.00"}
    # Counted again when the account is: once each, at what arrived (0.3 TAO at $230 = $69, not the $70 credit).
    report.update_settings(env.sf, {"excluded_user_ids": []})
    assert crypto() == {"tao": "269.00", "usdc": "175.00", "usdt": "300.00"}


def test_the_gamma_figure_counts_gamma_up_to_now_on_the_public_page_too(env):
    """Public revenue stops at the last completed week; gamma is burned on
    chain as it is spent, so the gamma figure (and the buyback it is part
    of) counts it up to now, as the treasury's buybacks are."""
    report.update_settings(env.sf, {"since": "", "published": True, "revenue_published": True})
    # NOW is in a week in progress: one gamma payment in a completed week, one this week.
    monday = NOW - timedelta(days=NOW.weekday())
    ledger(env, "g-old", 500, ref="gamma:110:1:a", when=monday - timedelta(days=3))
    ledger(env, "g-new", 22, ref="gamma:110:2:b", when=monday + timedelta(hours=1))
    ledger(env, "card", 1_000, ref="stripe:cs_1", when=monday - timedelta(days=3))
    public, staff = report.build(env.sf, now=NOW), report.build(env.sf, admin=True, now=NOW)
    # Revenue: through last week only. Gamma and the buyback: all of it.
    assert (public["revenue"]["total_usd"], staff["revenue"]["total_usd"]) == ("15.00", "15.22")
    assert (public["buybacks"]["gamma_usd"], public["buybacks"]["buyback_usd"]) == ("5.22", "5.22")
    assert (staff["buybacks"]["gamma_usd"], staff["buybacks"]["buyback_usd"]) == ("5.22", "5.22")
    # What is due is still worked out within the revenue counted.
    assert public["buybacks"]["paid_in_gamma_usd"] == "5.00"


def test_all_time_lists_every_period_so_the_rows_add_up(env):
    """By week, the page lists half a year when it counts from a day; as
    totals of all time it lists every week, so the rows add up."""
    ledger(env, "old", 5_000, ref="stripe:cs_old", when=datetime(2026, 3, 3, 12, tzinfo=UTC))
    ledger(env, "new", 700, ref="stripe:cs_new", when=datetime(2026, 11, 3, 12, tzinfo=UTC))
    report.update_settings(env.sf, {"since": "", "period": "week"})
    revenue = report.build(env.sf, admin=True, now=NOW)["revenue"]
    assert revenue["total_usd"] == "57.00"
    assert sum(float(p["usd"]) for p in revenue["periods"]) == 57.0 and len(revenue["periods"]) > 26
    assert report.build(env.sf, admin=True, now=NOW)["buybacks"]["earlier"]["before"] is None


def test_a_transfer_in_counts_for_what_its_purchase_cost(env):
    """Alpha bought elsewhere on 6 November and sent to the treasury wallet
    on 1 December: the buyback is the 6 November purchase, for the TAO and
    the dollars it cost then, not what the alpha was worth on arrival."""
    from greencompute_gateway.application import treasury

    report.update_settings(env.sf, {"treasury_wallet": WALLET, "since": ""})
    sender = "5DpJzScXWjAeqmXENGBVymH5bUUQe6NPragB4Bx3D1x2HkFJ"
    treasury.record_from_chain(
        env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=9_628_340, event_index=162, tx_hash="0x" + "56" * 32,
        tao_rao=121_340_483_903, alpha_rao=5_503_295_132_163, tao_usd=183.17,
        when=datetime(2026, 12, 1, 16, 55, tzinfo=UTC), kind="transferred", origin=sender)
    treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=9_145_513, event_index=262,
                               tx_hash="0x" + "e0" * 32, tao_rao=40_149_190_000, alpha_rao=2_736_151_001_172,
                               tao_usd=296.28, when=datetime(2026, 9, 25, 15, 5, tzinfo=UTC))
    path = "/platform/admin/treasury-buybacks/chain:9628340:162"
    buys = ["0x" + "d8" * 32, "0x" + "6E" * 32]
    status, row = call("PATCH", path, {"purchased_on": "2026-11-06", "cost_tao": 145.989657, "usd": 33032.07,
                                       "purchase_tx": buys}, key="gk_admin")
    assert status == 200
    assert (row["bought_on"], row["received_on"], row["tao"], row["tao_on_arrival"], row["usd"], row["alpha"]) == (
        "2026-11-06", "2026-12-01", "145.989657", "121.340483903", "33032.07", "5,503.295132163")
    assert row["purchase_tx"] == ["0x" + "d8" * 32, "0x" + "6e" * 32] and row["tx_hash"] == "0x" + "56" * 32
    out = report.build(env.sf, now=JANUARY)["buybacks"]
    # The total is the cost of each buyback when it was made: 33,032.07 + 40.14919 TAO x $296.28.
    assert (out["treasury_buyback_usd"], out["treasury"]["tao"]) == ("44927.47", "186.138847")
    assert [(r["bought_on"], r["received_on"], r["kind"], r["tao"], r["usd"], r["purchase_tx"]) for r in out["log"]] == [
        ("2026-11-06", "2026-12-01", "transferred", "145.989657", "33032.07", ["0x" + "d8" * 32, "0x" + "6e" * 32]),
        ("2026-09-25", None, "bought", "40.14919", "11895.40", [])]
    # It belongs to the day it was bought: counting from 10 November leaves it with the earlier ones.
    report.update_settings(env.sf, {"since": "2026-11-10"})
    out = report.build(env.sf, now=JANUARY)["buybacks"]
    assert (out["treasury_buybacks"], out["earlier"]["count"], out["earlier"]["usd"]) == (0, 2, "44927.47")
    report.update_settings(env.sf, {"since": ""})
    # A purchase can't come after the transfer; hashes must be hashes; a bought row has no purchase behind it.
    assert call("PATCH", path, {"purchased_on": "2026-12-02"}, key="gk_admin")[0] == 400
    # Nor from before the chain existed (it would fall out of every total).
    assert call("PATCH", path, {"purchased_on": "1999-01-01"}, key="gk_admin")[0] == 400
    # The cost and its worth in dollars are given together, so the row never shows one day's TAO at another's value.
    assert call("PATCH", path, {"cost_tao": 150}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"cost_tao": None}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"purchase_tx": "0x12"}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"purchase_tx": ["0x" + "aa" * 32] * 5}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"cost_tao": 0}, key="gk_admin")[0] == 400
    assert call("PATCH", path, {"tao": 5}, key="gk_admin")[0] == 400               # the chain said that one
    assert call("PATCH", "/platform/admin/treasury-buybacks/chain:9145513:262", {"cost_tao": 1}, key="gk_admin")[0] == 400
    # Taken off again, it counts on arrival for what the chain valued it at.
    status, row = call("PATCH", path, {"purchased_on": None, "cost_tao": None, "purchase_tx": "", "usd": 22225.94},
                       key="gk_admin")
    assert status == 200 and (row["bought_on"], row["received_on"], row["tao"], row["tao_on_arrival"], row["purchase_tx"]) == (
        "2026-12-01", None, "121.340483903", None, [])


def test_contracts_are_ongoing_or_closed_with_what_was_bought_back_from_them(env):
    """For each contract: what it paid, what was bought back from it and,
    while it is ongoing, what is still to be bought back (its value over
    the term less what was bought back)."""
    from greencompute_gateway.application import treasury

    report.update_settings(env.sf, {"treasury_wallet": WALLET, "since": ""})
    # A year at $5,000 a month, six payments in; one that ran three months and closed; one with no end.
    ongoing = report.create_contract(env.sf, {"name": "Subnet nine", "gpu_model": "rtx5090", "gpu_count": 16,
                                              "monthly_usd": 5000, "starts_on": "2026-06-01", "ends_on": "2027-05-31"})
    closed = report.create_contract(env.sf, {"name": "Lab", "gpu_model": "h100", "gpu_count": 8, "monthly_usd": 2000,
                                             "starts_on": "2026-03-01", "ends_on": "2026-05-31"})
    rolling = report.create_contract(env.sf, {"name": "Rolling", "gpu_model": "rtx4090", "gpu_count": 4,
                                              "monthly_usd": 1000, "starts_on": "2026-10-01"})
    for month in (6, 7, 8, 9, 10, 11):
        report.record_contract_payment(env.sf, ongoing["contract_id"], received_on=f"2026-{month:02d}-02", amount_usd=5000)
    for month in (3, 4, 5):
        report.record_contract_payment(env.sf, closed["contract_id"], received_on=f"2026-{month:02d}-02", amount_usd=2000)
    report.record_contract_payment(env.sf, rolling["contract_id"], received_on="2026-10-02", amount_usd=1000)
    report.record_contract_payment(env.sf, rolling["contract_id"], received_on="2026-11-02", amount_usd=1000)
    for block, day, tao, price in ((8_363_404, datetime(2026, 6, 8, tzinfo=UTC), 40 * G, 200.0),
                                   (9_145_513, datetime(2026, 9, 25, tzinfo=UTC), 40 * G, 300.0),
                                   (9_300_000, datetime(2026, 10, 20, tzinfo=UTC), 5 * G, 300.0)):
        treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=block, event_index=1,
                                   tx_hash=f"0x{block:064x}", tao_rao=tao, alpha_rao=1000 * G, tao_usd=price, when=day)
    # Staff say which contract each buyback was made from: on rows read from the chain too.
    for block in (8_363_404, 9_145_513):
        status, row = call("PATCH", f"/platform/admin/treasury-buybacks/chain:{block}:1",
                           {"contract_id": ongoing["contract_id"]}, key="gk_admin")
        assert status == 200 and row["contract_id"] == ongoing["contract_id"]
    assert call("PATCH", "/platform/admin/treasury-buybacks/chain:9300000:1", {"contract_id": "nope"}, key="gk_admin")[0] == 400
    status, row = call("POST", "/platform/admin/treasury-buybacks", {"bought_on": "2026-05-20", "tao": 10, "usd": 2500,
                                                                     "contract_id": closed["contract_id"]}, key="gk_admin")
    assert status == 200 and row["contract_id"] == closed["contract_id"]

    public = report.build(env.sf, now=NOW)
    assert [(c["label"], c["status"], c["received_usd"], c["bought_back_usd"], c["remaining_buyback_usd"])
            for c in public["contracts"]] == [
        # $60,000 over the year, $20,000 bought back: $40,000 still to come.
        ("Contract A", "active", "30000.00", "20000.00", "40000.00"),
        # Closed: paid $6,000, $2,500 bought back; nothing more to come.
        ("Contract B", "ended", "6000.00", "2500.00", None),
        # No end, so no value: what it has paid so far, none of it bought back yet.
        ("Contract C", "active", "2000.00", "0.00", "2000.00"),
    ]
    assert not [c for c in public["contracts"] if "value_usd" in c or "gpu_count" in c or "notes" in c]
    # Each contract goes by its title, and each buyback says which contract it was made from by that title.
    assert [c["name"] for c in public["contracts"]] == ["Subnet nine", "Lab", "Rolling"]
    assert [(r["bought_on"], r["contract"]) for r in public["buybacks"]["log"]] == [
        ("2026-10-20", None), ("2026-09-25", "Subnet nine"), ("2026-06-08", "Subnet nine"), ("2026-05-20", "Lab")]
    # With titles switched off: labels in the list and beside the buybacks, no title anywhere.
    report.update_settings(env.sf, {"show_contract_names": False})
    unnamed = report.build(env.sf, now=NOW)
    assert not [c for c in unnamed["contracts"] if "name" in c]
    assert [(r["bought_on"], r["contract"]) for r in unnamed["buybacks"]["log"]] == [
        ("2026-10-20", None), ("2026-09-25", "Contract A"), ("2026-06-08", "Contract A"), ("2026-05-20", "Contract B")]
    assert "Subnet nine" not in json.dumps(unnamed) and "Rolling" not in json.dumps(unnamed)
    report.update_settings(env.sf, {"show_contract_names": True})
    # Staff see the same on each contract.
    staff = {c["name"]: c for c in report.list_contracts(env.sf, today=NOW.date())}
    assert (staff["Subnet nine"]["bought_back_usd"], staff["Subnet nine"]["remaining_buyback_usd"]) == ("20000.00", "40000.00")
    assert (staff["Lab"]["bought_back_usd"], staff["Rolling"]["remaining_buyback_usd"]) == ("2500.00", "2000.00")
    # Counting from a day, a contract's buybacks are counted from that day too, as its payments are.
    report.update_settings(env.sf, {"since": "2026-09-01"})
    dated = report.build(env.sf, now=NOW)
    assert [(c["label"], c["received_usd"], c["bought_back_usd"]) for c in dated["contracts"]] == [
        ("Contract A", "15000.00", "12000.00"), ("Contract C", "2000.00", "0.00")]
    assert dated["buybacks"]["treasury_buyback_usd"] == "13500.00"
    report.update_settings(env.sf, {"since": ""})
    # With the list of contracts off, no buyback names a contract either.
    report.update_settings(env.sf, {"show_contracts": False})
    hidden = report.build(env.sf, now=NOW)
    assert "contracts" not in hidden and {r["contract"] for r in hidden["buybacks"]["log"]} == {None}
    assert {r["contract"] for r in report.build(env.sf, admin=True, now=NOW)["buybacks"]["log"]} == {
        None, "Subnet nine", "Lab"}
    report.update_settings(env.sf, {"show_contracts": True})
    # Taken off a contract again.
    status, row = call("PATCH", "/platform/admin/treasury-buybacks/chain:8363404:1", {"contract_id": None}, key="gk_admin")
    assert status == 200 and row["contract_id"] is None
    assert report.build(env.sf, now=NOW)["contracts"][0]["bought_back_usd"] == "12000.00"
    # Buybacks of a wallet that is no longer the treasury's don't count for a contract, as they don't anywhere.
    report.update_settings(env.sf, {"treasury_wallet": OTHER})
    assert report.build(env.sf, now=NOW)["contracts"][0]["bought_back_usd"] == "0.00"


def test_the_treasury_wallets_holdings_are_shown_beside_the_buybacks(env, monkeypatch):
    """What the wallet holds now (alpha, TAO, and their worth now) is read
    from the chain every few minutes. It is never the buyback figure: that
    is what each buyback cost when it was made."""
    from fractions import Fraction

    from greencompute_gateway.application import treasury
    from greencompute_gateway.infrastructure import deposit_watcher

    monkeypatch.setattr(deposit_watcher, "_holdings_failed_at", None)
    report.update_settings(env.sf, {"treasury_wallet": WALLET, "since": ""})
    treasury.record_from_chain(env.sf, netuid=110, wallet=WALLET, hotkey=OTHER, block=9_145_513, event_index=1,
                               tx_hash="0x" + "e0" * 32, tao_rao=40 * G, alpha_rao=2_736 * G, tao_usd=300.0,
                               when=datetime(2026, 9, 25, tzinfo=UTC))
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury"]["holdings"] is None
    assert treasury.holdings_due(env.sf, WALLET) is True and treasury.holdings_due(env.sf, None) is False

    # The chain: two stakes, each a share of its hotkey's pool, and 8.79 free TAO.
    hk2 = "5CszMVts9ueMUSKdAwLFSLT7u4oyxN7fUBpo8Z3ETw1ggMUV"
    state = {
        ("SubtensorModule", "StakingHotkeys", (WALLET,)): [OTHER, hk2],
        ("SubtensorModule", "AlphaV2", (OTHER, WALLET, 110)): {"mantissa": 25, "exponent": 10},       # 2.5e11 shares
        ("SubtensorModule", "TotalHotkeySharesV2", (OTHER, 110)): {"mantissa": 1, "exponent": 12},     # of 1e12
        ("SubtensorModule", "TotalHotkeyAlpha", (OTHER, 110)): 32_000 * G,                              # -> 8,000 alpha
        ("SubtensorModule", "AlphaV2", (hk2, WALLET, 110)): {"mantissa": 5, "exponent": 11},            # all of it
        ("SubtensorModule", "TotalHotkeySharesV2", (hk2, 110)): {"mantissa": 5, "exponent": 11},
        ("SubtensorModule", "TotalHotkeyAlpha", (hk2, 110)): 5_500 * G,                                 # -> 5,500 alpha
        ("System", "Account", (WALLET,)): {"nonce": 2, "data": {"free": 8_790_000_000}},
    }

    class Chain:
        def get_chain_head(self):
            return "0xhead"

        def get_block_number(self, _hash):
            return 9_635_800

        def query(self, module, name, params, block_hash=None):
            assert block_hash == "0xhead"
            return types.SimpleNamespace(value=state.get((module, name, tuple(params))))

    assert deposit_watcher.read_treasury_holdings(Chain(), WALLET, 110) == {
        "alpha_rao": 13_500 * G, "tao_rao": 8_790_000_000, "block": 9_635_800}
    assert deposit_watcher._decimal({"mantissa": 383464890365525232807, "exponent": -8}) == Fraction(
        383464890365525232807, 10**8)
    # Kept with the prices of the moment: alpha at $4.60 and TAO at $200, so 0.023 TAO an alpha.
    prices = {"tao": 200.0, "alpha": 4.6}
    assert deposit_watcher._refresh_treasury_holdings(Chain(), env.sf, WALLET, 110, prices.get) is True
    held = report.build(env.sf, now=NOW)["buybacks"]["treasury"]["holdings"]
    # 13,500 alpha x 0.023 = 310.5 TAO; with the 8.79 TAO, 319.29 TAO at $200.
    assert (held["alpha"], held["alpha_in_tao"], held["tao"], held["usd"], held["block"]) == (
        "13,500", "310.5", "8.79", "63858.00", 9_635_800)
    # The alpha alone: 310.5 TAO at $200.
    assert held["alpha_usd"] == "62100.00"
    # The buyback is still what it cost: 40 TAO at $300.
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury_buyback_usd"] == "12000.00"
    # Fresh, so not read again; a failing read is swallowed; with no price there is no worth.
    assert treasury.holdings_due(env.sf, WALLET) is False

    class Broken(Chain):
        def query(self, *a, **k):
            raise RuntimeError("socket closed")

    monkeypatch.setattr(treasury, "HOLDINGS_MAX_AGE_SECONDS", 0)
    assert deposit_watcher._refresh_treasury_holdings(Broken(), env.sf, WALLET, 110, prices.get) is False
    assert deposit_watcher._refresh_treasury_holdings(Chain(), env.sf, WALLET, 110, lambda c: None) is True
    held = report.build(env.sf, now=NOW)["buybacks"]["treasury"]["holdings"]
    assert (held["alpha"], held["alpha_in_tao"], held["usd"]) == ("13,500", None, None)
    # After a read that failed, the next ticks leave the chain alone for ten minutes.
    monkeypatch.setattr(treasury, "HOLDINGS_MAX_AGE_SECONDS", 600)
    monkeypatch.setattr(treasury, "holdings_due", lambda *a, **k: True)
    assert deposit_watcher._refresh_treasury_holdings(Broken(), env.sf, WALLET, 110, prices.get) is False

    class Untouched(Chain):
        def get_chain_head(self):
            raise AssertionError("read again too soon")

    assert deposit_watcher._refresh_treasury_holdings(Untouched(), env.sf, WALLET, 110, prices.get) is True
    monkeypatch.setattr(deposit_watcher, "_holdings_failed_at", time.monotonic() - 601)
    assert deposit_watcher._refresh_treasury_holdings(Chain(), env.sf, WALLET, 110, prices.get) is True
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury"]["holdings"]["usd"] == "63858.00"
    monkeypatch.undo()
    # Another wallet's holdings are never shown for this one.
    report.update_settings(env.sf, {"treasury_wallet": OTHER})
    assert report.build(env.sf, now=NOW)["buybacks"]["treasury"]["holdings"] is None
