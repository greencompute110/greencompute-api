"""Treasury buybacks: SN110 alpha that the subnet's treasury wallet buys with
TAO and keeps.

The rules:
- the treasury wallet is public, on the revenue page, and it is what a
  treasury buyback is checked against: every purchase is an add-stake by
  that wallet on our subnet, visible on chain;
- a treasury buyback is a buyback, not a burn. Only gamma is bought back
  AND burned (minting gamma burns the alpha it buys);
- the buyback figure is the two together: treasury buyback + gamma.

What counts: alpha that comes to the treasury wallet on our subnet, however
it comes:
- "bought": the wallet stakes TAO for it (an add-stake, or a swap in from
  another subnet's alpha);
- "transferred": it was bought elsewhere and sent to the wallet
  (transfer_stake from another wallet).
What does not: the wallet moving its own alpha between hotkeys.

Where the entries come from:
- the deposit watcher reads every block's events anyway; a StakeAdded for
  the treasury wallet on our subnet, in an extrinsic in which the wallet's
  own alpha on our subnet did not leave a position, is recorded with its
  TAO value at the price of that moment (`record_from_chain`). For alpha
  transferred in, the TAO value is the one the chain gives for it at that
  block;
- what came in before the watcher followed the wallet is entered by staff
  with its transaction (`record_by_staff`).
Sales are not taken off: the wallet may sell alpha for other reasons (to pay
farmers in USD), and a buyback already made stays made.

A buyback counts for what it cost when it was made, never for what the
alpha is worth now. For alpha transferred in, that is the purchase behind
it: once staff have traced it on chain they give the day it was bought, the
TAO it cost and its transactions (`purchased_on`, `cost_tao`,
`purchase_tx`), and the entry counts on that day for that cost. Until then
it counts on the day it arrived for what it was worth then.

What the wallet holds now (its alpha on our subnet, its TAO and what both
are worth) is read from the chain by the deposit watcher every few minutes
and kept in key-value state (`save_holdings`, `holdings`): shown beside
the buybacks, never added to them.

The wallet is a setting of the report (network_report settings
`treasury_wallet`). The gateway stores only its address, never a key.
What the watcher records (source "chain") are on-chain events for that
coldkey, each with its block and transaction; entries staff add are marked
source "staff".
"""
from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from uuid import uuid4

import json

from sqlalchemy import select

from greencompute_persistence import session_scope
from greencompute_persistence.orm import ContractORM, KeyValueStateORM, TreasuryBuybackORM

log = logging.getLogger(__name__)

RAO = 10**9


class TreasuryError(ValueError):
    """A change that can't be made as asked; the message says why."""


def canonical_wallet(address) -> str | None:
    """The address as the chain writes it, or None when it isn't a
    Bittensor address."""
    from greencompute_gateway.infrastructure.wallet_signatures import InvalidAddress, normalize_address

    text = str(address or "").strip()
    if not text:
        return None
    try:
        return normalize_address("bittensor", text)
    except InvalidAddress:
        return None


def _amount(raw: int) -> str:
    """A 9-decimal amount as text, without trailing zeros: 37.5."""
    whole, part = divmod(abs(int(raw)), RAO)
    text = f"{whole:,}" + (f".{part:09d}".rstrip("0") if part else "")
    return ("-" if raw < 0 else "") + text


def _day_of(row: TreasuryBuybackORM) -> date:
    """The day the buyback was made: the purchase behind a transfer in when
    it is known, else the day the alpha came to the wallet."""
    return row.purchased_on or row.bought_on


def _cost_rao(row: TreasuryBuybackORM) -> int:
    """The TAO it cost: the purchase's when it is known, else the TAO the
    chain gave for it as it came to the wallet."""
    return row.cost_tao_rao if row.cost_tao_rao is not None else row.tao_rao


def _out(row: TreasuryBuybackORM) -> dict:
    traced = row.purchased_on is not None or row.cost_tao_rao is not None
    return {
        "buyback_id": row.buyback_id,
        "source": row.source,
        "kind": row.kind or "bought",
        "origin": row.origin,
        "bought_on": _day_of(row).isoformat(),
        # For a transfer in whose purchase is known: the day it came to the wallet.
        "received_on": row.bought_on.isoformat() if row.purchased_on else None,
        "wallet": row.wallet,
        "hotkey": row.hotkey,
        "block": row.block_number,
        "tx_hash": row.tx_hash,
        # The purchase's transactions, to check its cost by.
        "purchase_tx": [h for h in (row.purchase_tx or "").split(",") if h],
        "tao": _amount(_cost_rao(row)),
        # What the chain valued it at as it came to the wallet, when the cost is the purchase's.
        "tao_on_arrival": _amount(row.tao_rao) if traced else None,
        "alpha": _amount(row.alpha_rao),
        "usd": None if row.usd_cents is None else f"{row.usd_cents / 100:.2f}",
        "contract_id": row.contract_id,
        "note": row.note or "",
    }


KINDS = ("bought", "transferred")


def _origin(value) -> str | None:
    """The wallet a transfer came from: optional, but an address if given."""
    if value in (None, ""):
        return None
    wallet = canonical_wallet(value)
    if wallet is None:
        raise TreasuryError("origin must be a Bittensor address")
    return wallet


def record_from_chain(session_factory, *, netuid: int, wallet: str, hotkey: str | None, block: int,
                      event_index: int, tx_hash: str | None, tao_rao: int, alpha_rao: int,
                      tao_usd: float | None, when: datetime | None = None, kind: str = "bought",
                      origin: str | None = None) -> bool:
    """A purchase the watcher read. True when it is new; a block read twice
    records it once. With no TAO price it is kept without a value."""
    buyback_id = f"chain:{int(block)}:{int(event_index)}"
    when = when or datetime.now(UTC)
    with session_scope(session_factory) as session:
        if session.get(TreasuryBuybackORM, buyback_id) is not None:
            return False
        session.add(TreasuryBuybackORM(
            buyback_id=buyback_id, netuid=netuid, wallet=wallet, hotkey=hotkey, source="chain",
            kind=kind if kind in KINDS else "bought", origin=origin if kind == "transferred" else None,
            bought_on=when.astimezone(UTC).date(), block_number=int(block), tx_hash=tx_hash,
            tao_rao=int(tao_rao), alpha_rao=int(alpha_rao),
            usd_cents=round(tao_rao / RAO * tao_usd * 100) if tao_usd else None,
            created_at=when,
        ))
    log.info("treasury: wallet %s took in %s alpha (%s, worth %s TAO) at block %d (%s)", wallet,
             _amount(alpha_rao), kind, _amount(tao_rao), block, tx_hash)
    return True


def record_block(session_factory, *, netuid: int, wallet: str | None, block, tao_usd=None, reader=None) -> dict:
    """Record what came to the treasury wallet in one block, read from the
    chain itself: for what happened before the watcher followed the wallet.
    Nothing is typed in but the block's number and, for its value, the price
    of TAO that day (`tao_usd`; without it the entry has no value until
    staff give it one). A block recorded before is not recorded again."""
    if not wallet:
        raise TreasuryError("set the treasury wallet first")
    try:
        block = int(block)
    except (TypeError, ValueError):
        raise TreasuryError("block must be a block number") from None
    if block <= 0:
        raise TreasuryError("block must be a block number")
    if tao_usd is not None:
        try:
            tao_usd = float(tao_usd)
        except (TypeError, ValueError):
            raise TreasuryError("tao_usd must be a number") from None
        if not 0 < tao_usd < 1_000_000:
            raise TreasuryError("tao_usd must be the price of one TAO in US dollars")
    if reader is None:
        from greencompute_gateway.infrastructure.deposit_watcher import read_treasury_block as reader
    try:
        read = reader(block, wallet, netuid)
    except LookupError as exc:
        raise TreasuryError(f"block {block} could not be read: {exc}") from None
    recorded = []
    for e in read["entries"]:
        new = record_from_chain(
            session_factory, netuid=netuid, wallet=wallet, hotkey=e["hotkey"], block=block,
            event_index=e["event_index"], tx_hash=e["tx_hash"], tao_rao=e["tao_rao"], alpha_rao=e["alpha_rao"],
            tao_usd=tao_usd, when=read["when"], kind=e["kind"], origin=e["origin"])
        recorded.append({"buyback_id": f"chain:{block}:{e['event_index']}", "new": new, "kind": e["kind"],
                         "origin": e["origin"], "tao": _amount(e["tao_rao"]), "alpha": _amount(e["alpha_rao"]),
                         "tx_hash": e["tx_hash"]})
    return {"block": block, "when": read["when"].isoformat(), "found": len(recorded),
            "recorded": sum(1 for r in recorded if r["new"]), "entries": recorded}


# No buyback is older than the chain it was made on.
EARLIEST_DAY = date(2021, 1, 1)


def _day(value, field: str) -> date:
    try:
        day = date.fromisoformat(str(value))
    except ValueError:
        raise TreasuryError(f"{field} must be a date, YYYY-MM-DD") from None
    if day < EARLIEST_DAY:
        raise TreasuryError(f"{field} can't be before {EARLIEST_DAY.isoformat()}")
    return day


def _rao(value, field: str, *, required: bool) -> int:
    if value in (None, ""):
        if required:
            raise TreasuryError(f"{field} is needed")
        return 0
    try:
        amount = float(value)
    except (TypeError, ValueError):
        raise TreasuryError(f"{field} must be a number") from None
    if not 0 <= amount <= 1e12 or (required and amount <= 0):
        raise TreasuryError(f"{field} must be more than 0")
    return round(amount * RAO)


def _cents(value) -> int:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        raise TreasuryError("usd must be a number") from None
    if not 0 < amount <= 1e10:
        raise TreasuryError("usd must be more than 0")
    return round(amount * 100)


def _text(value, field: str, limit: int) -> str | None:
    text = str(value or "").strip()
    if len(text) > limit:
        raise TreasuryError(f"{field} is too long (at most {limit} characters)")
    return text or None


def record_by_staff(session_factory, values: dict, *, netuid: int, wallet: str | None, by: str | None = None,
                    today: date | None = None) -> dict:
    """A purchase staff enter: the day, the TAO spent, what it was worth in
    USD, and the transaction to check it by. Needs the treasury wallet to be
    set, so every row says whose purchase it is."""
    if not wallet:
        raise TreasuryError("set the treasury wallet first")
    bought_on = _day(values.get("bought_on"), "bought_on")
    if bought_on > (today or datetime.now(UTC).date()):
        raise TreasuryError("bought_on can't be in the future")
    kind = values.get("kind") or "bought"
    if kind not in KINDS:
        raise TreasuryError(f"kind must be one of {list(KINDS)}")
    row = TreasuryBuybackORM(
        buyback_id=f"staff:{uuid4().hex}", netuid=netuid, wallet=wallet, hotkey=None, source="staff",
        kind=kind, origin=_origin(values.get("origin")) if kind == "transferred" else None,
        bought_on=bought_on, block_number=None, tx_hash=_text(values.get("tx_hash"), "tx_hash", 128),
        tao_rao=_rao(values.get("tao"), "tao", required=True), alpha_rao=_rao(values.get("alpha"), "alpha", required=False),
        usd_cents=_cents(values.get("usd")), note=_text(values.get("note"), "note", 500), created_by=by,
        created_at=datetime.now(UTC),
    )
    with session_scope(session_factory) as session:
        row.contract_id = _contract(session, values.get("contract_id"))
        session.add(row)
        session.flush()
        return _out(row)


def _contract(session, value) -> str | None:
    """The contract a buyback was made from: optional, but a real one if given."""
    if value in (None, ""):
        return None
    if not isinstance(value, str) or session.get(ContractORM, value) is None:
        raise TreasuryError("no such contract")
    return value


def _purchase_tx(value) -> str | None:
    """The purchase's transactions: one hash or a few, as a list or
    comma-separated text."""
    items = value if isinstance(value, list) else str(value or "").replace(" ", ",").split(",")
    hashes = [str(h).strip() for h in items if str(h).strip()]
    for h in hashes:
        if not (h.startswith("0x") and len(h) == 66 and all(c in "0123456789abcdefABCDEF" for c in h[2:])):
            raise TreasuryError("purchase_tx must be transaction hashes (0x and 64 hex characters)")
    if len(hashes) > 4:
        raise TreasuryError("purchase_tx takes at most 4 transactions")
    return ",".join(h.lower() for h in hashes) or None


def update(session_factory, buyback_id: str, changes: dict) -> dict | None:
    """Staff correct a purchase. One read from the chain keeps its amounts
    and its transaction (the chain said them): its USD value, its note and
    the contract it was made from can change. For alpha transferred in,
    from the chain or not, staff can give the purchase behind it."""
    with session_scope(session_factory) as session:
        row = session.get(TreasuryBuybackORM, buyback_id)
        if row is None:
            return None
        allowed = (("usd", "note", "contract_id") if row.source == "chain"
                   else ("bought_on", "tao", "alpha", "usd", "tx_hash", "note", "kind", "origin", "contract_id"))
        kind = changes.get("kind", row.kind) if row.source != "chain" else row.kind
        if kind == "transferred":
            allowed += ("purchased_on", "cost_tao", "purchase_tx")
        for key in changes or {}:
            if key not in allowed:
                raise TreasuryError(f"{key} can't be changed here; choose from {list(allowed)}")
        if "cost_tao" in changes and "usd" not in changes:
            # The cost and its worth go together: a buyback counts for the
            # dollars of the TAO it shows.
            raise TreasuryError("give usd with cost_tao: what that TAO was worth on the day it was bought")
        if "bought_on" in changes:
            row.bought_on = _day(changes["bought_on"], "bought_on")
        if "tao" in changes:
            row.tao_rao = _rao(changes["tao"], "tao", required=True)
        if "alpha" in changes:
            row.alpha_rao = _rao(changes["alpha"], "alpha", required=False)
        if "usd" in changes:
            row.usd_cents = _cents(changes["usd"])
        if "tx_hash" in changes:
            row.tx_hash = _text(changes["tx_hash"], "tx_hash", 128)
        if "note" in changes:
            row.note = _text(changes["note"], "note", 500)
        if "kind" in changes:
            if changes["kind"] not in KINDS:
                raise TreasuryError(f"kind must be one of {list(KINDS)}")
            row.kind = changes["kind"]
        if "origin" in changes:
            row.origin = _origin(changes["origin"])
        if "contract_id" in changes:
            row.contract_id = _contract(session, changes["contract_id"])
        if "purchased_on" in changes:
            row.purchased_on = None if changes["purchased_on"] in (None, "") else _day(changes["purchased_on"],
                                                                                       "purchased_on")
        if "cost_tao" in changes:
            row.cost_tao_rao = (None if changes["cost_tao"] in (None, "")
                                else _rao(changes["cost_tao"], "cost_tao", required=True))
        if "purchase_tx" in changes:
            row.purchase_tx = _purchase_tx(changes["purchase_tx"])
        if row.kind != "transferred":
            row.origin = row.purchased_on = row.cost_tao_rao = row.purchase_tx = None
        if row.purchased_on is not None and row.purchased_on > row.bought_on:
            raise TreasuryError("purchased_on can't be after the day the alpha came to the wallet")
        session.flush()
        return _out(row)


def delete(session_factory, buyback_id: str) -> bool:
    """Only what staff entered can be removed: a purchase read from the
    chain happened."""
    with session_scope(session_factory) as session:
        row = session.get(TreasuryBuybackORM, buyback_id)
        if row is None:
            return False
        if row.source != "staff":
            raise TreasuryError("a purchase read from the chain can't be deleted")
        session.delete(row)
    return True


def purchases(session_factory, *, netuid: int, wallet: str | None, since: date | None = None) -> list[dict]:
    """The treasury wallet's buybacks, newest first, each on the day it was
    made and for what it cost. Rows of another wallet (one staff replaced)
    are left out: the page only shows what can be checked against the
    wallet it names."""
    if not wallet:
        return []
    with session_scope(session_factory) as session:
        rows = session.scalars(select(TreasuryBuybackORM).where(
            TreasuryBuybackORM.netuid == netuid, TreasuryBuybackORM.wallet == wallet)).all()
        rows = [r for r in rows if since is None or _day_of(r) >= since]
        rows.sort(key=lambda r: (_day_of(r), r.block_number or 0, r.created_at), reverse=True)
        return [{**_out(r), "usd_cents": r.usd_cents, "tao_rao": _cost_rao(r), "alpha_rao": r.alpha_rao} for r in rows]


def bought_by_contract(session, *, netuid: int, wallet: str | None, since: date | None = None) -> dict[str, int]:
    """Cents of treasury buyback made from each contract (staff say which),
    counted as the buybacks themselves are: this wallet's, on our subnet,
    each on the day it was bought and from `since` on."""
    out: dict[str, int] = {}
    if not wallet:
        return out
    for row in session.scalars(select(TreasuryBuybackORM).where(
            TreasuryBuybackORM.contract_id.is_not(None), TreasuryBuybackORM.netuid == netuid,
            TreasuryBuybackORM.wallet == wallet)).all():
        if since is None or _day_of(row) >= since:
            out[row.contract_id] = out.get(row.contract_id, 0) + int(row.usd_cents or 0)
    return out


def totals(rows: list[dict]) -> dict:
    """What the purchases add up to. One without a value counts for nothing
    until staff give it one."""
    return {
        "cents": sum(r["usd_cents"] or 0 for r in rows),
        "count": len(rows),
        "unvalued": sum(1 for r in rows if r["usd_cents"] is None),
        "tao": _amount(sum(r["tao_rao"] for r in rows)),
        "alpha": _amount(sum(r["alpha_rao"] for r in rows)),
    }


# --- what the wallet holds now ------------------------------------------------------

HOLDINGS_KEY = "treasury:holdings"
# Read again once what is kept is this old.
HOLDINGS_MAX_AGE_SECONDS = 600


def save_holdings(session_factory, *, wallet: str, netuid: int, alpha_rao: int, tao_rao: int,
                  alpha_in_tao: float | None, tao_usd: float | None, block: int | None,
                  now: datetime | None = None) -> dict:
    """Keep what the watcher read: the wallet's alpha on our subnet (across
    the hotkeys it is staked to), its free TAO, and the two prices of that
    moment, so the page can say what they are worth."""
    now = now or datetime.now(UTC)
    data = {"wallet": wallet, "netuid": int(netuid), "alpha_rao": int(alpha_rao), "tao_rao": int(tao_rao),
            "alpha_in_tao": alpha_in_tao, "tao_usd": tao_usd, "block": block, "read_at": now.isoformat(timespec="seconds")}
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, HOLDINGS_KEY) or KeyValueStateORM(key=HOLDINGS_KEY)
        row.value = json.dumps(data)
        row.updated_at = now
        session.add(row)
    return data


def _stored_holdings(session_factory) -> dict | None:
    with session_scope(session_factory) as session:
        row = session.get(KeyValueStateORM, HOLDINGS_KEY)
        if row is None or not row.value:
            return None
        try:
            data = json.loads(row.value)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None


def holdings_due(session_factory, wallet: str | None, *, now: datetime | None = None) -> bool:
    """Whether the watcher should read the wallet's holdings again."""
    if not wallet:
        return False
    data = _stored_holdings(session_factory)
    if not data or data.get("wallet") != wallet:
        return True
    try:
        age = ((now or datetime.now(UTC)) - datetime.fromisoformat(data["read_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return True
    return age >= HOLDINGS_MAX_AGE_SECONDS


def holdings(session_factory, *, wallet: str | None, netuid: int) -> dict | None:
    """What the treasury wallet holds now, written out: its alpha on our
    subnet, its TAO, and what they are worth at the prices read with them.
    None until the watcher has read it for this wallet."""
    data = _stored_holdings(session_factory)
    if not wallet or not data or data.get("wallet") != wallet or data.get("netuid") != netuid:
        return None
    alpha_rao, tao_rao = int(data.get("alpha_rao") or 0), int(data.get("tao_rao") or 0)
    ratio, tao_usd = data.get("alpha_in_tao"), data.get("tao_usd")
    alpha_tao_rao = round(alpha_rao * ratio) if ratio else None
    usd_cents = alpha_usd_cents = None
    if tao_usd and alpha_tao_rao is not None:
        usd_cents = round((alpha_tao_rao + tao_rao) / RAO * tao_usd * 100)
        alpha_usd_cents = round(alpha_tao_rao / RAO * tao_usd * 100)
    return {
        "alpha": _amount(alpha_rao),
        # The alpha's worth in TAO at the pool's price, and the wallet's own TAO.
        "alpha_in_tao": _amount(alpha_tao_rao) if alpha_tao_rao is not None else None,
        "tao": _amount(tao_rao),
        # The alpha alone in US dollars (what the page shows beside its
        # worth in TAO), and the alpha with the wallet's own TAO.
        "alpha_usd": None if alpha_usd_cents is None else f"{alpha_usd_cents / 100:.2f}",
        "usd": None if usd_cents is None else f"{usd_cents / 100:.2f}",
        "as_of": data.get("read_at"),
        "block": data.get("block"),
    }
