"""Payments that arrived on chain at our billing wallets, each valued in US
dollars at the price of the moment it arrived: what the revenue report's
crypto figures are read from, so anyone can check them against the wallets.

The owner's rule (2 December 2026): revenue is what reached the billing
wallets, in the dollars it was worth when it did. Not what an account was
credited (a credit can carry a bonus, be made by hand days later at another
price, or be moved from one account to another), and never what the coins
are worth now.

Three sources, in this order, each payment counted once:
1. `revenue_receipts`: what was read back from the chain for the time
   before the deposit watcher kept a log, anything the log missed, and
   refunds sent back out (negative). Staff can mark a row as not revenue
   (our own test transfer, money moved between our wallets);
2. `crypto_deposits`: the watcher's own log of every transfer it sees
   arrive, credited or still unmatched, at the price it read then;
3. the ledger: a crypto top-up that neither of the two knows (credited
   before either existed and never traced). Counted for what was credited,
   less the payment bonus.
A ledger top-up is the same payment as a receipt when its deposit_ref is
the receipt's id or carries the receipt's transaction hash
("manual:tao:0x…", an invoice staff confirmed against a transaction). One
transaction can carry several transfers: each receipt stands for one
top-up, so a second top-up of the same transaction still counts unless a
second receipt is known for it.

A payment whose worth is not known (no price could be read when it
arrived) is not "known" here: the ledger's credit for it counts instead,
so nothing that was paid counts for nothing.

Gamma is not here: it never reaches a wallet (it is burned as it is spent)
and is counted from the ledger, as card payments are.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime

from sqlalchemy import select

from greencompute_persistence import session_scope
from greencompute_persistence.orm import CryptoDepositORM, LedgerEntryORM, RevenueReceiptORM

# What a deposit-log row must be to count: money that arrived. Not dust
# ("ignored") and not a payment from a sanctioned wallet ("blocked").
COUNTED_DEPOSITS = ("credited", "unmatched")
BASE_CURRENCIES = ("usdc", "usdt", "tao", "alpha")
SOURCES = ("chain", "watcher", "staff")
# A transaction hash, on Bittensor and on the EVM chains alike.
TX_HASH = re.compile(r"0x[0-9a-f]{64}")
# What fits the database's 64-bit columns.
BIGINT = 2**63 - 1


class ReceiptError(ValueError):
    pass


def base_currency(currency: str) -> str:
    """ "usdc-base" → usdc; anything we don't name → other."""
    base = (currency or "").split("-", 1)[0].lower()
    return base if base in BASE_CURRENCIES else "other"


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _worth(amount_raw: int, decimals: int, usd_price: float | None) -> int | None:
    return None if not usd_price else round(amount_raw / 10**decimals * usd_price * 100)


def _tx(value) -> str:
    """A transaction hash in lower case; "" for anything that isn't one."""
    text = str(value or "").strip().lower()
    return text if TX_HASH.fullmatch(text) else ""


class Known:
    """Which ledger top-ups are payments already counted where they arrived.
    Each receipt stands for one top-up: by its id, or by its transaction
    hash, once."""

    def __init__(self) -> None:
        self._ids: dict[str, str] = {}   # id -> its transaction hash ("" for none)
        self._left: dict[str, int] = {}  # transaction hash -> top-ups it still stands for

    def add(self, receipt_id: str, tx: str) -> None:
        self._ids[receipt_id.lower()] = tx
        if tx:
            self._left[tx] = self._left.get(tx, 0) + 1

    def has(self, receipt_id: str) -> bool:
        return receipt_id.lower() in self._ids

    def take(self, deposit_ref: str) -> bool:
        """Whether this ledger top-up is one of the receipts; if so it uses
        that receipt up."""
        ref = (deposit_ref or "").lower()
        if ref in self._ids:
            tx = self._ids[ref]
        else:
            found = TX_HASH.search(ref)
            tx = found.group(0) if found else ""
            if not tx or self._left.get(tx, 0) <= 0:
                return False
        if tx and self._left.get(tx, 0) > 0:
            self._left[tx] -= 1
        return True


def collect(session, excluded: list[str] | None = None):
    """Every payment that arrived on chain, once: ([(when, base currency,
    cents, user_id)], Known). `Known` tells the caller which ledger top-ups
    are already here. A payment of an excluded account is left out, whether
    the row itself names the account or only the ledger does."""
    skip = set(excluded or [])
    theirs: list[str] = []
    if skip:
        # What the excluded accounts were credited for: a payment read back
        # from the chain doesn't say whose it was, their top-ups do.
        theirs = [ref.lower() for ref in session.scalars(select(LedgerEntryORM.deposit_ref).where(
            LedgerEntryORM.user_id.in_(skip), LedgerEntryORM.kind == "topup",
            LedgerEntryORM.deposit_ref.is_not(None))).all()]

    def left_out(user_id, receipt_id: str, tx: str) -> bool:
        if user_id and user_id in skip:
            return True
        rid = receipt_id.lower()
        return any(ref == rid or (tx and tx in ref) for ref in theirs)

    deposits = session.scalars(select(CryptoDepositORM).where(CryptoDepositORM.currency != "gamma")).all()
    # Whose each logged transfer was, for a receipt of the same transfer that doesn't say.
    whose: dict = {}
    for d in deposits:
        if d.user_id:
            whose[d.deposit_ref.lower()] = d.user_id
            if _tx(d.tx_hash):
                whose[(_tx(d.tx_hash), int(d.amount_raw))] = d.user_id

    out, known = [], Known()
    transfers: set[tuple[str, int]] = set()  # (transaction, amount) of each receipt
    for r in session.scalars(select(RevenueReceiptORM)).all():
        tx = _tx(r.tx_hash)
        if r.usd_cents is None and not r.excluded:
            continue  # no worth known: the ledger's credit for it counts instead
        known.add(r.receipt_id, tx)
        if tx:
            transfers.add((tx, int(r.amount_raw)))
        user = r.user_id or whose.get(r.receipt_id.lower()) or whose.get((tx, int(r.amount_raw)))
        if r.excluded or left_out(user, r.receipt_id, tx):
            continue
        out.append((_aware(r.received_at), base_currency(r.currency), int(r.usd_cents), user))
    for d in deposits:
        tx = _tx(d.tx_hash)
        if known.has(d.deposit_ref) or (tx and (tx, int(d.amount_raw)) in transfers):
            continue  # the same transfer, already read back from the chain
        cents = _worth(d.amount_raw, d.decimals, d.usd_price)
        if d.status in COUNTED_DEPOSITS and cents is None:
            continue  # credited while no price could be read: the ledger's credit counts
        known.add(d.deposit_ref, tx)
        if d.status not in COUNTED_DEPOSITS or left_out(d.user_id, d.deposit_ref, tx):
            continue
        out.append((_aware(d.observed_at), base_currency(d.currency), cents, d.user_id))
    return out, known


# --- staff ---------------------------------------------------------------------------


def _out(r: RevenueReceiptORM) -> dict:
    return {
        "receipt_id": r.receipt_id, "currency": r.currency, "tx_hash": r.tx_hash, "counterparty": r.counterparty,
        "wallet": r.wallet, "amount": f"{r.amount_raw / 10**r.decimals:.9f}".rstrip("0").rstrip("."),
        "block": r.block_number, "received_at": _aware(r.received_at).isoformat(timespec="seconds"),
        "usd_price": r.usd_price, "usd": None if r.usd_cents is None else f"{r.usd_cents / 100:.2f}",
        "source": r.source, "excluded": bool(r.excluded), "note": r.note or "",
    }


def list_receipts(session_factory) -> dict:
    """What was read back from the chain, newest first, with its totals."""
    with session_scope(session_factory) as session:
        rows = session.scalars(select(RevenueReceiptORM).order_by(RevenueReceiptORM.received_at.desc())).all()
        counted = [r for r in rows if not r.excluded and r.usd_cents is not None]
        return {
            "receipts": [_out(r) for r in rows],
            "count": len(rows),
            "counted": len(counted),
            "usd": f"{sum(r.usd_cents for r in counted) / 100:.2f}",
        }


def _field(item: dict, key: str, kind, *, required: bool = True):
    value = item.get(key)
    if value in (None, ""):
        if required:
            raise ReceiptError(f"{key} is needed")
        return None
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ReceiptError(f"{key} is not a valid {kind.__name__}") from None


def import_receipts(session_factory, items, *, replace: bool = False) -> dict:
    """Record payments read back from the chain. Each: {receipt_id,
    currency, wallet, amount_raw, decimals, received_at, usd_price?,
    tx_hash?, counterparty?, block_number?, excluded?, note?}; a refund sent
    out has a negative amount_raw. One already recorded is left as it is,
    unless `replace`. Nothing here credits anybody."""
    if not isinstance(items, list) or not items:
        raise ReceiptError("receipts must be a list")
    if len(items) > 500:
        raise ReceiptError("at most 500 receipts at a time")
    rows = []
    for item in items:
        if not isinstance(item, dict):
            raise ReceiptError("each receipt must be an object")
        receipt_id = _field(item, "receipt_id", str).strip()
        if not receipt_id or len(receipt_id) > 300:
            raise ReceiptError("receipt_id is needed, at most 300 characters")
        try:
            received_at = _aware(datetime.fromisoformat(str(item.get("received_at")).replace("Z", "+00:00")))
        except ValueError:
            raise ReceiptError(f"{receipt_id}: received_at must be a time, like 2026-06-03T11:50:00+00:00") from None
        if received_at > datetime.now(UTC):
            raise ReceiptError(f"{receipt_id}: received_at is in the future")
        amount_raw, decimals = _field(item, "amount_raw", int), _field(item, "decimals", int)
        if amount_raw == 0 or abs(amount_raw) > BIGINT or not 0 <= decimals <= 18:
            raise ReceiptError(f"{receipt_id}: amount_raw can't be 0 (or beyond 64 bits), and decimals is 0 to 18")
        usd_price = _field(item, "usd_price", float, required=False)
        if usd_price is not None and not 0 < usd_price < 10_000_000:
            raise ReceiptError(f"{receipt_id}: usd_price must be the price of one token in US dollars")
        tx_hash = _field(item, "tx_hash", str, required=False)
        if tx_hash is not None and not _tx(tx_hash):
            raise ReceiptError(f"{receipt_id}: tx_hash must be a transaction hash (0x and 64 hex characters)")
        usd_cents = _worth(amount_raw, decimals, usd_price)
        if usd_cents is not None and abs(usd_cents) > BIGINT:
            raise ReceiptError(f"{receipt_id}: that amount at that price is beyond what can be kept")
        # What the chain says, and what staff say of it (kept on a replace
        # unless given again).
        rows.append((dict(
            receipt_id=receipt_id, currency=_field(item, "currency", str).lower()[:32],
            tx_hash=_tx(tx_hash) or None,
            counterparty=_field(item, "counterparty", str, required=False),
            wallet=_field(item, "wallet", str), amount_raw=amount_raw, decimals=decimals,
            block_number=_field(item, "block_number", int, required=False), received_at=received_at,
            usd_price=usd_price, usd_cents=usd_cents,
            source=item.get("source") if item.get("source") in SOURCES else "chain",
        ), {key: value for key, value in (
            ("user_id", _field(item, "user_id", str, required=False)),
            ("excluded", bool(item.get("excluded"))),
            ("note", _field(item, "note", str, required=False)),
        ) if key in item}))
    if len({facts["receipt_id"].lower() for facts, _ in rows}) != len(rows):
        raise ReceiptError("the same receipt_id is given twice")
    added = replaced = 0
    with session_scope(session_factory) as session:
        # Ids are told apart whatever their case: "0xAB…" and "0xab…" are one payment.
        have = {r.receipt_id.lower(): r for r in session.scalars(select(RevenueReceiptORM)).all()}
        for facts, said in rows:
            existing = have.get(facts["receipt_id"].lower())
            if existing is None:
                session.add(RevenueReceiptORM(created_at=datetime.now(UTC), **{"excluded": False, **facts, **said}))
                added += 1
            elif replace:
                for key, value in {**facts, **said}.items():
                    if key != "receipt_id":
                        setattr(existing, key, value)
                replaced += 1
    return {"given": len(rows), "added": added, "replaced": replaced, "unchanged": len(rows) - added - replaced}


def update_receipt(session_factory, receipt_id: str, changes: dict) -> dict | None:
    """Staff: whether a receipt is revenue, its note, or its price."""
    with session_scope(session_factory) as session:
        row = session.get(RevenueReceiptORM, receipt_id)
        if row is None:
            return None
        for key in changes or {}:
            if key not in ("excluded", "note", "usd_price"):
                raise ReceiptError(f"{key} can't be changed; choose from ['excluded', 'note', 'usd_price']")
        if "excluded" in changes:
            if not isinstance(changes["excluded"], bool):
                raise ReceiptError("excluded must be true or false")
            row.excluded = changes["excluded"]
        if "note" in changes:
            row.note = str(changes["note"] or "").strip()[:500] or None
        if "usd_price" in changes:
            try:
                price = float(changes["usd_price"])
            except (TypeError, ValueError):
                raise ReceiptError("usd_price must be a number") from None
            if not 0 < price < 10_000_000:
                raise ReceiptError("usd_price must be the price of one token in US dollars")
            cents = _worth(row.amount_raw, row.decimals, price)
            if abs(cents) > BIGINT:
                raise ReceiptError("that amount at that price is beyond what can be kept")
            row.usd_price, row.usd_cents = price, cents
        session.flush()
        return _out(row)
