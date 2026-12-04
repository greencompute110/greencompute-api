"""The network report (application/network_report.py) over HTTP.

Public, two pages kept apart, each 404 until staff publish it. CORS *.
- GET /platform/report: the network report (the network's GPUs and who
  supplies them; no money).
- GET /platform/revenue: revenue per period and buybacks (no GPU counts).

Staff (admin key), kept out of the public spec:
- GET  /platform/admin/report: the report with exact counts, farmers' names
  and the period in progress, a preview of what each public page gets,
  every machine, the farmers, the contracts, staff debits and the
  settings, published or not.
- POST /platform/admin/contracts, PATCH and DELETE /platform/admin/contracts/{id}
- POST /platform/admin/contracts/{id}/payments,
  PATCH and DELETE /platform/admin/contract-payments/{id}
- PUT  /platform/admin/report/settings
- POST /platform/admin/farmers, PATCH /platform/admin/farmers/{id}
- PUT  /platform/admin/machines/{node_id}: whose machine it is / hide it
- GET  /platform/admin/buyback: what is owed and the commands for it
- GET, POST /platform/admin/revenue-receipts, PATCH …/{id}: the payments
  read back from the chain at the billing wallets (what crypto revenue is)
- POST /platform/admin/treasury-buybacks/from-chain: record what came to
  the treasury wallet in one block, read from the chain;
- POST /platform/admin/treasury-buybacks, PATCH and DELETE
  /platform/admin/treasury-buybacks/{id}: a treasury purchase staff enter
- GET  /platform/admin/farmers/{id}/statement?month=YYYY-MM
- POST /platform/admin/farmers/{id}/payments, DELETE /platform/admin/farmer-payments/{id}

Some of these staff records are also the evidence the validator's capacity
audit checks each miner's on-chain commitment against (services/validator/
.../infrastructure/capacity_evidence.py): whose a machine is and whether it
is hidden, a farmer's miner hotkey and `terms.contract_gpus`, the active
contracts that name GPUs, and the setting `listed_within_days`. Contract
GPUs are entered by staff from the signed contract; nothing measures them.
Each epoch's signed, on-chain-anchored audit report carries the evidence
per miner (GET https://validator.green-compute.com/validator/v1/capacity-audit),
so a change shows in the next epoch's report.
"""
from __future__ import annotations

from fastapi import APIRouter, Header, Query
from fastapi.responses import JSONResponse

from greencompute_gateway.application import network_report as report
from greencompute_gateway.application import revenue_receipts, treasury
from greencompute_gateway.transport.errors import coded

router = APIRouter()


def _sf():
    from greencompute_gateway.transport import security

    return security.credential_store.session_factory


def _admin(authorization, x_api_key):
    from greencompute_gateway.transport import security

    return security.require_api_key(authorization, x_api_key, admin_required=True)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (report.ReportError, treasury.TreasuryError, revenue_receipts.ReceiptError) as exc:
        raise coded(400, "invalid_request", str(exc)) from exc


def _found(value, what: str):
    if value is None or value is False:
        raise coded(404, "not_found", f"no such {what}")
    return value


_PUBLIC_HEADERS = {"Access-Control-Allow-Origin": "*", "Cache-Control": "public, max-age=60"}


@router.get("/platform/report", tags=["report"], summary="Network report: the network's GPUs")
def network_report() -> JSONResponse:
    """Subnet 110's GPUs: what the network has, on demand and under
    contract, by type and by provider (under anonymous labels, with each
    one's share of capacity). Once providers' miner hotkeys have written
    their capacity on chain, `on_chain` gives per miner what it committed
    (`od` on demand, `ct` under contract), what the validator verified of
    it and its verdict, from the signed audit report whose SHA256
    (`report_sha256`) is on chain. Revenue and buybacks are a report of
    their own: `GET /platform/revenue`. Refreshed every minute.

    On demand: machines that reported their GPU inventory within the report's
    listed period (`listed_within_days`); under contract: GPUs staff recorded
    from running contracts (declared, not measured). A provider's `share` is
    its part of the network's capacity valued at list price, not its weight.
    To check `on_chain`: fetch
    https://validator.green-compute.com/validator/v1/audit/reports/{epoch_id};
    its SHA256 is `report_sha256`, the first field of Commitments.CommitmentOf
    (netuid 110, `validator_hotkey`) as of the anchoring block. Each miner's
    evidence and the weights that follow (`capacity_audit.incentive`) are in
    GET /validator/v1/capacity-audit; greencompute-audit recomputes them.
    Committing hotkeys not linked to a provider are counted in `unlinked`
    and appear in the full audit."""
    value = report.public_report(_sf())
    if value is None:
        raise coded(404, "not_found", "the network report isn't published yet")
    return JSONResponse(value, headers=_PUBLIC_HEADERS)


@router.get("/platform/revenue", tags=["report"], summary="Revenue and buybacks")
def revenue_and_buybacks() -> JSONResponse:
    """Subnet 110's revenue in US dollars per period (`period`: quarter by
    default), of two kinds: on-demand, through the website
    (`on_demand_usd`), and contracts agreed directly (`contracts`: a label,
    the title staff gave it (`name`) while titles are public, kind, term,
    GPU type, what was received and bought back; never a GPU count). Figures run through
    `revenue.through` (the end of the last completed week unless
    `revenue.public_through` says otherwise). Then the buyback
    (`buyback_usd`), which is two things together: the treasury buyback,
    SN110 alpha the treasury wallet bought (`treasury.wallet`, to check it
    against on chain), and gamma, which is bought back and burned. The
    network's GPUs are a report of their own: `GET /platform/report`.
    Refreshed every minute.

    Contract revenue is the payments staff recorded as received, the
    platform's own record. The treasury buyback and gamma can be checked on
    chain: `buybacks.on_chain.how_to_check` says what to read (SN110 alpha
    arriving at the treasury wallet, and SubtensorModule.GammaSpent at the
    service hotkeys), and GET /gamma/spent lists the gamma spends."""
    value = report.public_revenue(_sf())
    if value is None:
        raise coded(404, "not_found", "revenue and buybacks aren't published yet")
    return JSONResponse(value, headers=_PUBLIC_HEADERS)


@router.get("/platform/admin/report", include_in_schema=False)
def admin_report(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    sf = _sf()
    settings = report.get_settings(sf)
    public = report.build(sf)
    return {
        "settings": settings,
        "report": report.build(sf, admin=True),   # up to now, with names
        # Exactly what each public page gives once published.
        "preview": report.capacity_part(public, settings),           # GET /platform/report
        "revenue_preview": report.revenue_part(public, settings),    # GET /platform/revenue
        "machines": report.machines(sf),
        "farmers": report.list_farmers(sf),
        "contracts": report.list_contracts(sf),
        # Every purchase of the treasury wallet, with its id, for staff to correct.
        "treasury_buybacks": [
            {k: v for k, v in row.items() if k not in ("usd_cents", "tao_rao", "alpha_rao")}
            for row in treasury.purchases(sf, netuid=report.g.netuid(),
                                          wallet=treasury.canonical_wallet(settings.get("treasury_wallet")))],
        "adjustments": report.adjustments(sf),
        "bases": report.BASES,
    }


@router.put("/platform/admin/report/settings", include_in_schema=False)
def admin_report_settings(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return _call(report.update_settings, _sf(), payload)


@router.post("/platform/admin/farmers", include_in_schema=False)
def admin_create_farmer(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return _call(report.create_farmer, _sf(), name=payload.get("name"), public_label=payload.get("public_label"),
                 terms=payload.get("terms"), notes=payload.get("notes"), hotkey=payload.get("hotkey"))


@router.patch("/platform/admin/farmers/{farmer_id}", include_in_schema=False)
def admin_update_farmer(
    farmer_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return _found(_call(report.update_farmer, _sf(), farmer_id, payload), "farmer")


@router.put("/platform/admin/machines/{node_id}", include_in_schema=False)
def admin_assign_machine(
    node_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """{"farmer_id": "<id>" | null, "hidden": true | false}; either may be left out."""
    _admin(authorization, x_api_key)
    kwargs = {}
    if "farmer_id" in payload:
        kwargs["farmer_id"] = payload["farmer_id"] or None
    if "hidden" in payload:
        kwargs["hidden"] = payload["hidden"]
    return _found(_call(report.assign_machine, _sf(), node_id, **kwargs), "machine")


@router.get("/platform/admin/buyback", include_in_schema=False)
def admin_buyback(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return report.buyback(_sf())


@router.get("/platform/admin/farmers/{farmer_id}/statement", include_in_schema=False)
def admin_farmer_statement(
    farmer_id: str,
    month: str = Query(..., description="YYYY-MM"),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return _found(_call(report.statement, _sf(), farmer_id, month), "farmer")


@router.post("/platform/admin/farmers/{farmer_id}/payments", include_in_schema=False)
def admin_record_farmer_payment(
    farmer_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    api_key = _admin(authorization, x_api_key)
    return _found(_call(
        report.record_payment, _sf(), farmer_id, month=payload.get("month"), amount_usd=payload.get("amount_usd"),
        reference=payload.get("reference"), note=payload.get("note"), paid_at=payload.get("paid_at"),
        created_by=getattr(api_key, "key_id", None),
    ), "farmer")


@router.delete("/platform/admin/farmer-payments/{payment_id}", include_in_schema=False)
def admin_delete_farmer_payment(
    payment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    _found(report.delete_payment(_sf(), payment_id), "payment")
    return {"deleted": True, "payment_id": payment_id}


@router.post("/platform/admin/contracts", include_in_schema=False)
def admin_create_contract(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """{"name", "starts_on", "farmer_id"?, "gpu_model"?, "gpu_count"?,
    "monthly_usd"?, "term_months"? or "ends_on"?, "notes"?}: a contract agreed
    directly, e.g. for one month, two months or a quarter.
    Or a budget contract, {"budget_usd", "used_usd"?} in place of
    "monthly_usd" and "term_months": worth that sum in all, used up in
    GPU-hours, with no months."""
    _admin(authorization, x_api_key)
    return _call(report.create_contract, _sf(), payload)


@router.patch("/platform/admin/contracts/{contract_id}", include_in_schema=False)
def admin_update_contract(
    contract_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    return _found(_call(report.update_contract, _sf(), contract_id, payload), "contract")


@router.delete("/platform/admin/contracts/{contract_id}", include_in_schema=False)
def admin_delete_contract(
    contract_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Remove a contract for good, with the payments recorded on it. The
    buybacks made from it stay, with no contract. Answers what went:
    {"payments_deleted", "payments_usd", "buybacks_unlinked"}."""
    _admin(authorization, x_api_key)
    return _found(report.delete_contract(_sf(), contract_id), "contract")


@router.post("/platform/admin/contracts/{contract_id}/payments", include_in_schema=False)
def admin_record_contract_payment(
    contract_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """{"received_on": "YYYY-MM-DD", "amount_usd": 12000, "reference"?, "note"?}:
    money received on the contract; it is revenue on that day."""
    api_key = _admin(authorization, x_api_key)
    return _found(_call(
        report.record_contract_payment, _sf(), contract_id, received_on=payload.get("received_on"),
        amount_usd=payload.get("amount_usd"), reference=payload.get("reference"), note=payload.get("note"),
        created_by=getattr(api_key, "key_id", None),
    ), "contract")


@router.patch("/platform/admin/contract-payments/{payment_id}", include_in_schema=False)
def admin_update_contract_payment(
    payment_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Any of {"received_on", "amount_usd", "reference", "note"}: correct a
    recorded payment."""
    _admin(authorization, x_api_key)
    return _found(_call(report.update_contract_payment, _sf(), payment_id, payload), "payment")


@router.delete("/platform/admin/contract-payments/{payment_id}", include_in_schema=False)
def admin_delete_contract_payment(
    payment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    _found(report.delete_contract_payment(_sf(), payment_id), "payment")
    return {"deleted": True, "payment_id": payment_id}


@router.post("/platform/admin/treasury-buybacks", include_in_schema=False)
def admin_record_treasury_buyback(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """A purchase by the treasury wallet that the watcher didn't read (made
    before the wallet was set): {"bought_on": "YYYY-MM-DD", "tao": n,
    "usd": n, "alpha": n?, "tx_hash": "0x…"?, "note": "…"?}."""
    key = _admin(authorization, x_api_key)
    sf = _sf()
    wallet = treasury.canonical_wallet(report.get_settings(sf).get("treasury_wallet"))
    out = _call(treasury.record_by_staff, sf, payload, netuid=report.g.netuid(), wallet=wallet,
                by=getattr(key, "user_id", None))
    report._forget_cache()
    return out


@router.get("/platform/admin/revenue-receipts", include_in_schema=False)
def admin_revenue_receipts(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """The payments read back from the chain at the billing wallets, with
    what each was worth when it arrived."""
    _admin(authorization, x_api_key)
    return revenue_receipts.list_receipts(_sf())


@router.post("/platform/admin/revenue-receipts", include_in_schema=False)
def admin_import_revenue_receipts(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Record payments read back from the chain: {"receipts": [...],
    "replace": false}. It changes what the revenue report counts and
    credits nobody."""
    _admin(authorization, x_api_key)
    out = _call(revenue_receipts.import_receipts, _sf(), (payload or {}).get("receipts"),
                replace=bool((payload or {}).get("replace")))
    report._forget_cache()
    return out


@router.patch("/platform/admin/revenue-receipts/{receipt_id:path}", include_in_schema=False)
def admin_update_revenue_receipt(
    receipt_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    out = _found(_call(revenue_receipts.update_receipt, _sf(), receipt_id, payload), "receipt")
    report._forget_cache()
    return out


@router.post("/platform/admin/treasury-buybacks/from-chain", include_in_schema=False)
def admin_read_treasury_block(
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Record what came to the treasury wallet in one block, read from the
    chain: {"block": n, "tao_usd": the price of TAO that day?}. For what
    happened before the watcher followed the wallet."""
    _admin(authorization, x_api_key)
    sf = _sf()
    wallet = treasury.canonical_wallet(report.get_settings(sf).get("treasury_wallet"))
    out = _call(treasury.record_block, sf, netuid=report.g.netuid(), wallet=wallet,
                block=(payload or {}).get("block"), tao_usd=(payload or {}).get("tao_usd"))
    report._forget_cache()
    return out


@router.patch("/platform/admin/treasury-buybacks/{buyback_id}", include_in_schema=False)
def admin_update_treasury_buyback(
    buyback_id: str,
    payload: dict,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    out = _found(_call(treasury.update, _sf(), buyback_id, payload), "treasury buyback")
    report._forget_cache()
    return out


@router.delete("/platform/admin/treasury-buybacks/{buyback_id}", include_in_schema=False)
def admin_delete_treasury_buyback(
    buyback_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _admin(authorization, x_api_key)
    _found(_call(treasury.delete, _sf(), buyback_id), "treasury buyback")
    report._forget_cache()
    return {"deleted": True}
