"""Treasury buybacks: SN110 alpha that the subnet's treasury wallet buys with
TAO and keeps.

The owner's rules (1 December 2026):
- the treasury wallet is public, on the revenue page, and it is what a
  treasury buyback is checked against: every purchase is an add-stake by
  that wallet on our subnet, visible on chain;
- a treasury buyback is a buyback, not a burn. Only gamma is bought back
  AND burned (minting gamma burns the alpha it buys);
- the buyback figure is the two together: treasury buyback + gamma.

Where the purchases come from:
- the deposit watcher reads every block's events anyway; a StakeAdded by
  the treasury wallet on our subnet, in an extrinsic that only added stake
  (no stake removed, moved, transferred or swapped in it, which would be
  alpha changing hands and not TAO buying it), is recorded as a purchase
  worth its TAO at the price of that moment (`record_from_chain`);
- purchases made before the watcher followed the wallet are entered by
  staff with their transaction (`record_by_staff`).
Sales are not taken off: the wallet may sell alpha for other reasons (to pay
farmers in USD), and a buyback already made stays made.

The wallet is a setting of the report (network_report settings
`treasury_wallet`). Nobody at Green Compute holds its key.
"""
from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from uuid import uuid4

from sqlalchemy import select

from greencompute_persistence import session_scope
from greencompute_persistence.orm import TreasuryBuybackORM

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


def _out(row: TreasuryBuybackORM) -> dict:
    return {
        "buyback_id": row.buyback_id,
        "source": row.source,
        "bought_on": row.bought_on.isoformat(),
        "wallet": row.wallet,
        "hotkey": row.hotkey,
        "block": row.block_number,
        "tx_hash": row.tx_hash,
        "tao": _amount(row.tao_rao),
        "alpha": _amount(row.alpha_rao),
        "usd": None if row.usd_cents is None else f"{row.usd_cents / 100:.2f}",
        "note": row.note or "",
    }


def record_from_chain(session_factory, *, netuid: int, wallet: str, hotkey: str | None, block: int,
                      event_index: int, tx_hash: str | None, tao_rao: int, alpha_rao: int,
                      tao_usd: float | None, when: datetime | None = None) -> bool:
    """A purchase the watcher read. True when it is new; a block read twice
    records it once. With no TAO price it is kept without a value."""
    buyback_id = f"chain:{int(block)}:{int(event_index)}"
    when = when or datetime.now(UTC)
    with session_scope(session_factory) as session:
        if session.get(TreasuryBuybackORM, buyback_id) is not None:
            return False
        session.add(TreasuryBuybackORM(
            buyback_id=buyback_id, netuid=netuid, wallet=wallet, hotkey=hotkey, source="chain",
            bought_on=when.astimezone(UTC).date(), block_number=int(block), tx_hash=tx_hash,
            tao_rao=int(tao_rao), alpha_rao=int(alpha_rao),
            usd_cents=round(tao_rao / RAO * tao_usd * 100) if tao_usd else None,
            created_at=when,
        ))
    log.info("treasury: wallet %s bought %s alpha for %s TAO at block %d (%s)", wallet, _amount(alpha_rao),
             _amount(tao_rao), block, tx_hash)
    return True


def _day(value, field: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise TreasuryError(f"{field} must be a date, YYYY-MM-DD") from None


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
    row = TreasuryBuybackORM(
        buyback_id=f"staff:{uuid4().hex}", netuid=netuid, wallet=wallet, hotkey=None, source="staff",
        bought_on=bought_on, block_number=None, tx_hash=_text(values.get("tx_hash"), "tx_hash", 128),
        tao_rao=_rao(values.get("tao"), "tao", required=True), alpha_rao=_rao(values.get("alpha"), "alpha", required=False),
        usd_cents=_cents(values.get("usd")), note=_text(values.get("note"), "note", 500), created_by=by,
        created_at=datetime.now(UTC),
    )
    with session_scope(session_factory) as session:
        session.add(row)
        session.flush()
        return _out(row)


def update(session_factory, buyback_id: str, changes: dict) -> dict | None:
    """Staff correct a purchase. One read from the chain keeps its amounts
    and its transaction (the chain said them); only its USD value and note
    change."""
    with session_scope(session_factory) as session:
        row = session.get(TreasuryBuybackORM, buyback_id)
        if row is None:
            return None
        allowed = ("usd", "note") if row.source == "chain" else ("bought_on", "tao", "alpha", "usd", "tx_hash", "note")
        for key in changes or {}:
            if key not in allowed:
                raise TreasuryError(f"{key} can't be changed here; choose from {list(allowed)}")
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
    """The treasury wallet's purchases, newest first. Rows of another wallet
    (one staff replaced) are left out: the page only shows what can be
    checked against the wallet it names."""
    if not wallet:
        return []
    with session_scope(session_factory) as session:
        query = select(TreasuryBuybackORM).where(TreasuryBuybackORM.netuid == netuid,
                                                 TreasuryBuybackORM.wallet == wallet)
        if since is not None:
            query = query.where(TreasuryBuybackORM.bought_on >= since)
        rows = session.scalars(query.order_by(
            TreasuryBuybackORM.bought_on.desc(), TreasuryBuybackORM.block_number.desc().nulls_last(),
            TreasuryBuybackORM.created_at.desc())).all()
        return [{**_out(r), "usd_cents": r.usd_cents, "tao_rao": r.tao_rao, "alpha_rao": r.alpha_rao} for r in rows]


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
