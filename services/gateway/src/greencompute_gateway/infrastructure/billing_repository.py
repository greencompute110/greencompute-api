from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import and_, case, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from greencompute_persistence import create_db_engine, create_session_factory, init_database, session_scope
from greencompute_persistence.account_events import add_event, payment_event
from greencompute_persistence.db import needs_bootstrap
from greencompute_persistence.orm import (
    APIKeyORM,
    CryptoDepositORM,
    CryptoInvoiceORM,
    InferenceBalanceHoldORM,
    InferenceDemandStatsORM,
    LedgerEntryORM,
    MinerPayoutAccrualORM,
    SanctionedAddressORM,
    StripeSessionORM,
    UserORM,
    VerifiedWalletORM,
)
from greencompute_protocol import CryptoInvoice, LedgerEntry, StripeSession


class InsufficientBalanceError(Exception):
    pass


class WalletLinkedElsewhere(Exception):
    """The wallet is already verified by a different account."""


class TooManyWallets(Exception):
    pass


class WalletIsTheSignIn(Exception):
    """Unlinking it would leave a wallet account with no way to sign in."""


class WalletUnderSanctions(Exception):
    """Screening named this wallet: unlinking it would lift its account's block."""


class CallerShutOut(Exception):
    """The request's key was revoked, or its wallet shut out, while it ran."""


class ApprovalNeeded(Exception):
    """Turning on another wallet's sign-in needs a signature from a wallet
    that already signs in to the account."""


MAX_WALLETS_PER_USER = 10


class BillingRepository:
    def __init__(self, database_url: str | None = None, bootstrap: bool | None = None) -> None:
        self.engine = create_db_engine(database_url)
        self.session_factory = create_session_factory(self.engine)
        if needs_bootstrap(str(self.engine.url), bootstrap):
            init_database(self.engine)

    # --- Balance operations (atomic with SELECT FOR UPDATE) ---

    def get_balance(self, user_id: str) -> int:
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id)
            return row.balance_credits if row else 0

    def credit_user(
        self,
        user_id: str,
        amount_cents: int,
        kind: str,
        reference_id: str | None = None,
        description: str = "",
    ) -> LedgerEntry:
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id, with_for_update=True)
            if row is None:
                raise KeyError(f"user {user_id} not found")
            row.balance_credits += amount_cents
            # Populate created_at explicitly — the ORM's default=utcnow fires
            # at flush time, but we return the pydantic LedgerEntry before the
            # session commits, so reading it before then would be None.
            entry = LedgerEntryORM(
                entry_id=str(uuid4()),
                user_id=user_id,
                amount_cents=amount_cents,
                balance_after=row.balance_credits,
                kind=kind,
                reference_id=reference_id,
                description=description,
                created_at=datetime.now(UTC),
            )
            session.add(entry)
            if kind == "topup" and amount_cents > 0:
                # Staff adding credit by hand (a payment matched by hand, a
                # goodwill credit): the customer's code hears of it too.
                add_event(session, payment_event(
                    user_id, cents=amount_cents, balance_after=row.balance_credits, method="manual",
                ))
            return self._to_ledger_entry(entry)

    def debit_user(
        self,
        user_id: str,
        amount_cents: int,
        kind: str,
        reference_id: str | None = None,
        description: str = "",
        allow_negative: bool = False,
    ) -> LedgerEntry:
        """Debit `amount_cents` from a user's balance in one SELECT..FOR UPDATE
        transaction.

        By default this is STRICT: if the balance can't cover the debit it
        raises InsufficientBalanceError and debits nothing — usage/inference
        debits must never silently overdraw. Set ``allow_negative=True`` ONLY
        for trusted admin claw-back/debit, where pushing the balance negative
        is the intended behavior (e.g. clawing back funds the user already
        spent). balance_credits is a signed BigInteger so negatives are
        representable.
        """
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id, with_for_update=True)
            if row is None:
                raise KeyError(f"user {user_id} not found")
            if not allow_negative and row.balance_credits < amount_cents:
                raise InsufficientBalanceError(
                    f"balance {row.balance_credits} < requested {amount_cents}"
                )
            row.balance_credits -= amount_cents
            entry = LedgerEntryORM(
                entry_id=str(uuid4()),
                user_id=user_id,
                amount_cents=-amount_cents,
                balance_after=row.balance_credits,
                kind=kind,
                reference_id=reference_id,
                description=description,
                created_at=datetime.now(UTC),
            )
            session.add(entry)
            return self._to_ledger_entry(entry)

    def debit_user_to_floor(
        self,
        user_id: str,
        amount_cents: int,
        kind: str = "usage",
        reference_id: str | None = None,
        description: str = "",
        node_id: str | None = None,
    ) -> dict:
        """Debit up to `amount_cents`, draining the balance toward zero but
        never below it, in ONE SELECT..FOR UPDATE transaction. `node_id`: the
        machine a rental charge is for, kept on the ledger row.

        Unlike ``debit_user`` this NEVER raises InsufficientBalanceError and
        NEVER drives the balance negative — it takes ``min(amount_cents,
        max(0, balance))`` and writes a single ledger row for exactly the
        amount taken (no row when nothing is taken). This closes the
        "all-or-nothing debit gives free compute when the user can't cover the
        full amount" hole on the metering/inference paths.

        Returns a dict ``{"debited_cents": int, "shortfall_cents": int}`` where
        ``shortfall_cents = amount_cents - debited_cents`` (>= 0). The caller
        decides what to do with the shortfall (carry it back, increment a
        metric, etc.).
        """
        amount_cents = max(0, int(amount_cents))
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id, with_for_update=True)
            if row is None:
                raise KeyError(f"user {user_id} not found")
            available = max(0, row.balance_credits)
            take = min(amount_cents, available)
            if take > 0:
                row.balance_credits -= take
                entry = LedgerEntryORM(
                    entry_id=str(uuid4()),
                    user_id=user_id,
                    amount_cents=-take,
                    balance_after=row.balance_credits,
                    kind=kind,
                    reference_id=reference_id,
                    node_id=node_id,
                    description=description,
                    created_at=datetime.now(UTC),
                )
                session.add(entry)
            return {
                "debited_cents": int(take),
                "shortfall_cents": int(amount_cents - take),
            }

    # --- In-flight inference authorization holds (concurrent-spend gate) ---

    def reserve_inference_hold(
        self,
        user_id: str,
        amount_cents: int,
        reference_id: str,
        ttl_seconds: int = 300,
    ) -> bool:
        """Atomically reserve ``amount_cents`` against the user's *available*
        balance for one in-flight request, returning True on success.

        Available = ``balance_credits - SUM(this user's other non-expired
        holds)``. The user row is locked SELECT..FOR UPDATE for the whole
        check-and-insert so two concurrent requests can't both observe the same
        availability and over-commit — this is what stops a near-zero balance
        from fanning out into many "free" concurrent completions.

        Idempotent per ``reference_id`` (= request_id): re-reserving the same id
        updates its amount/TTL in place rather than double-counting. Returns
        False (no hold written) when the available balance can't cover it.
        """
        amount_cents = max(0, int(amount_cents))
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=max(1, int(ttl_seconds)))
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id, with_for_update=True)
            if row is None:
                return False
            # Opportunistic cleanup of this user's expired holds keeps the table
            # bounded without a separate sweep job (correctness doesn't depend on
            # it — the SUM below already ignores expired rows).
            for stale in session.scalars(
                select(InferenceBalanceHoldORM).where(
                    InferenceBalanceHoldORM.user_id == user_id,
                    InferenceBalanceHoldORM.expires_at <= now,
                )
            ).all():
                session.delete(stale)
            active = session.scalar(
                select(func.coalesce(func.sum(InferenceBalanceHoldORM.amount_cents), 0)).where(
                    InferenceBalanceHoldORM.user_id == user_id,
                    InferenceBalanceHoldORM.expires_at > now,
                    InferenceBalanceHoldORM.reference_id != reference_id,
                )
            ) or 0
            available = int(row.balance_credits) - int(active)
            if available < amount_cents:
                return False
            existing = session.get(InferenceBalanceHoldORM, reference_id)
            if existing is None:
                session.add(
                    InferenceBalanceHoldORM(
                        reference_id=reference_id,
                        user_id=user_id,
                        amount_cents=amount_cents,
                        created_at=now,
                        expires_at=expires_at,
                    )
                )
            else:
                existing.amount_cents = amount_cents
                existing.expires_at = expires_at
            return True

    def release_inference_hold(self, reference_id: str) -> None:
        """Release a hold once its request settles (idempotent no-op if absent)."""
        with session_scope(self.session_factory) as session:
            row = session.get(InferenceBalanceHoldORM, reference_id)
            if row is not None:
                session.delete(row)

    def active_hold_cents(self, user_id: str) -> int:
        """Sum of the user's currently-active (non-expired) holds. For tests/ops."""
        now = datetime.now(UTC)
        with session_scope(self.session_factory) as session:
            total = session.scalar(
                select(func.coalesce(func.sum(InferenceBalanceHoldORM.amount_cents), 0)).where(
                    InferenceBalanceHoldORM.user_id == user_id,
                    InferenceBalanceHoldORM.expires_at > now,
                )
            )
            return int(total or 0)

    def list_ledger(self, user_id: str, limit: int = 50, offset: int = 0) -> list[LedgerEntry]:
        with session_scope(self.session_factory) as session:
            stmt = (
                select(LedgerEntryORM)
                .where(LedgerEntryORM.user_id == user_id)
                .order_by(LedgerEntryORM.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            rows = session.scalars(stmt).all()
            return [self._to_ledger_entry(r) for r in rows]

    # --- Spending summaries and statements (application/statements.py) ---

    #: Per-minute charges: summed per deployment and per day, never listed.
    METERED_KINDS = ("usage", "storage", "inference")

    @staticmethod
    def _utc_day(session):
        """The UTC calendar day of a ledger row, as 'YYYY-MM-DD' text."""
        col = LedgerEntryORM.created_at
        if session.get_bind().dialect.name == "postgresql":
            return func.to_char(func.timezone("UTC", col), "YYYY-MM-DD")
        return func.strftime("%Y-%m-%d", col)

    def spending_rows(self, user_id: str, since: datetime, until: datetime) -> dict:
        """Everything a statement or summary needs for [since, until), from
        one grouped scan (an account renting a dozen GPUs writes ~4,700
        per-minute rows a day):

        - `metered`: (reference_id, kind, day, description, cents, rows,
          first_at, last_at) for the per-minute kinds, one group per distinct
          description so each group's rate is exact. Shared-model requests
          (one row and one reference each) are grouped per day only;
        - `entries`: the other rows (top-ups, refunds, adjustments) one by one;
        - `opening_cents` / `closing_cents`: the account's real balance at
          `since` and `until`: today's balance less everything after."""
        with session_scope(self.session_factory) as session:
            day = self._utc_day(session)
            is_inference = LedgerEntryORM.kind == "inference"
            ref = case((is_inference, None), else_=LedgerEntryORM.reference_id)
            desc = case((is_inference, ""), else_=LedgerEntryORM.description)
            base = (LedgerEntryORM.user_id == user_id, LedgerEntryORM.created_at >= since,
                    LedgerEntryORM.created_at < until)
            metered = session.execute(
                select(ref, LedgerEntryORM.kind, day, desc,
                       func.sum(LedgerEntryORM.amount_cents), func.count(),
                       func.min(LedgerEntryORM.created_at), func.max(LedgerEntryORM.created_at))
                .where(*base, LedgerEntryORM.kind.in_(self.METERED_KINDS))
                .group_by(ref, LedgerEntryORM.kind, day, desc)
            ).all()
            entries = session.scalars(
                select(LedgerEntryORM)
                .where(*base, LedgerEntryORM.kind.not_in(self.METERED_KINDS))
                .order_by(LedgerEntryORM.created_at.asc(), LedgerEntryORM.entry_id.asc())
            ).all()
            user = session.get(UserORM, user_id)
            balance_now = int(user.balance_credits) if user is not None else 0

            def total(*conditions):
                return int(session.scalar(
                    select(func.coalesce(func.sum(LedgerEntryORM.amount_cents), 0))
                    .where(LedgerEntryORM.user_id == user_id, *conditions)
                ) or 0)

            closing = balance_now - total(LedgerEntryORM.created_at >= until)
            opening = closing - total(LedgerEntryORM.created_at >= since, LedgerEntryORM.created_at < until)
            return {
                "metered": [
                    (rf, k, str(d), ds or "", int(c or 0), int(n), first, last)
                    for rf, k, d, ds, c, n, first, last in metered
                ],
                "entries": [self._to_ledger_entry(row) for row in entries],
                "opening_cents": opening,
                "closing_cents": closing,
            }

    # --- Miner revenue record ---

    def accrue_miner_payout(
        self,
        *,
        hotkey: str,
        deployment_id: str,
        workload_id: str,
        request_id: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cents_earned: int,
    ) -> None:
        """One row per billed inference request: which miner hotkey served it
        and what it billed. A record for the admin revenue views only: nothing
        is paid from it and the validator does not read it; weights follow the
        capacity audit (services/validator, capacity_audit.incentive).
        Idempotent via the request_id unique constraint, so a gateway retry is
        not recorded twice."""
        with session_scope(self.session_factory) as session:
            session.add(MinerPayoutAccrualORM(
                accrual_id=str(uuid4()),
                hotkey=hotkey,
                deployment_id=deployment_id,
                workload_id=workload_id,
                request_id=request_id,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cents_earned=cents_earned,
                created_at=datetime.now(UTC),
            ))

    # --- Miner revenue aggregation (Phase 2J) ---

    def aggregate_miner_revenue(self, window_hours: int = 168) -> list[dict]:
        """Return [{hotkey, requests, cents_earned, ...}] aggregated over the
        last `window_hours`. Used by the admin /flux dashboard."""
        from datetime import timedelta

        from sqlalchemy import func

        cutoff = datetime.now(UTC) - timedelta(hours=max(1, min(window_hours, 24 * 60)))
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(
                    MinerPayoutAccrualORM.hotkey,
                    func.count(MinerPayoutAccrualORM.accrual_id).label("requests"),
                    func.coalesce(func.sum(MinerPayoutAccrualORM.cents_earned), 0).label("cents_earned"),
                    func.coalesce(func.sum(MinerPayoutAccrualORM.prompt_tokens), 0).label("prompt_tokens"),
                    func.coalesce(func.sum(MinerPayoutAccrualORM.completion_tokens), 0).label("completion_tokens"),
                )
                .where(MinerPayoutAccrualORM.created_at >= cutoff)
                .group_by(MinerPayoutAccrualORM.hotkey)
                .order_by(func.sum(MinerPayoutAccrualORM.cents_earned).desc())
            ).all()
            return [
                {
                    "hotkey": r.hotkey,
                    "requests": int(r.requests),
                    "cents_earned": int(r.cents_earned),
                    "prompt_tokens": int(r.prompt_tokens),
                    "completion_tokens": int(r.completion_tokens),
                }
                for r in rows
            ]

    # --- Inference demand stats (Phase 2I) ---

    def record_demand_tick(
        self,
        *,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        now: datetime | None = None,
    ) -> None:
        """Bump the current-minute bucket for `model_id`. Upsert — race-safe
        via session_scope's transaction. Granularity is per-minute, which
        caps table growth at ~1440 rows/model/day."""
        ts = (now or datetime.now(UTC)).replace(second=0, microsecond=0)
        lat = int(max(0.0, latency_ms))
        with session_scope(self.session_factory) as session:
            row = session.get(InferenceDemandStatsORM, (model_id, ts))
            if row is None:
                session.add(InferenceDemandStatsORM(
                    model_id=model_id,
                    window_start=ts,
                    invocations=1,
                    prompt_tokens_sum=prompt_tokens,
                    completion_tokens_sum=completion_tokens,
                    latency_ms_sum=lat,
                    updated_at=ts,
                ))
            else:
                row.invocations += 1
                row.prompt_tokens_sum += prompt_tokens
                row.completion_tokens_sum += completion_tokens
                row.latency_ms_sum += lat
                row.updated_at = datetime.now(UTC)
                session.add(row)

    # --- Crypto invoices ---

    def create_crypto_invoice(
        self, invoice: CryptoInvoice, amount_units: int | None = None
    ) -> CryptoInvoice:
        """Insert an invoice. With `amount_units`, raises IntegrityError when
        another pending invoice at the same address already asks for exactly
        that amount; the caller picks another amount and retries."""
        with session_scope(self.session_factory) as session:
            row = CryptoInvoiceORM(
                invoice_id=invoice.invoice_id,
                user_id=invoice.user_id,
                currency=invoice.currency,
                amount_crypto=invoice.amount_crypto,
                amount_units=amount_units,
                amount_usd=invoice.amount_usd,
                bonus_pct=invoice.bonus_pct,
                total_credits=invoice.total_credits,
                deposit_address=invoice.deposit_address,
                status=invoice.status,
                expires_at=invoice.expires_at,
                created_at=invoice.created_at,
            )
            session.add(row)
        return invoice

    def get_crypto_invoice(self, invoice_id: str) -> CryptoInvoice | None:
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            return self._to_crypto_invoice(row) if row else None

    def confirm_crypto_invoice(self, invoice_id: str, tx_hash: str) -> CryptoInvoice | None:
        from datetime import UTC, datetime

        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            if row is None:
                return None
            row.status = "confirmed"
            row.tx_hash = tx_hash
            row.confirmed_at = datetime.now(UTC)
            session.add(row)
            return self._to_crypto_invoice(row)

    def confirm_and_credit_invoice(
        self,
        invoice_id: str,
        tx_hash: str,
        description: str,
        deposit_ref: str | None = None,
        allow_expired: bool = False,
        credit_cents: int | None = None,
    ) -> dict | None:
        """Atomically confirm an invoice and credit the owning user.

        Runs inside a single session so partial failures (e.g. a ledger
        insert blowing up after we've flipped the invoice to `confirmed`)
        roll back everything.

        Two layers of idempotency:
          1. Per-INVOICE: an existing topup ledger row for this invoice_id
             makes a retry a no-op (covers re-runs of the same invoice).
          2. Per-ON-CHAIN-TRANSFER: `deposit_ref` (currency:tx_hash:log_index
             for EVM, chain:block:event_index for TAO, or manual:... for
             admin confirms) is the GLOBAL idempotency key. If any topup
             ledger row already carries this deposit_ref, the transfer has
             already credited *some* invoice and we refuse to credit again —
             this is what stops "create N same-amount invoices, send ONE tx,
             get credited N times". The ledger column is UNIQUE, so even a
             concurrent racing replica that slips past the SELECT loses at
             COMMIT (IntegrityError → treated as already-confirmed).

        Returns:
          - None if the invoice doesn't exist
          - {"refused": True, "status": ...} if the invoice is rejected/expired
          - {"already_confirmed": True, ...} if invoice or transfer already processed
          - {"credited": True, ...} on a fresh confirm+credit
        """
        with session_scope(self.session_factory) as session:
            inv = session.get(CryptoInvoiceORM, invoice_id, with_for_update=True)
            if inv is None:
                return None

            # Terminal-state guard: this is the single charge-money primitive,
            # so it must refuse rejected/expired invoices itself — the reject
            # endpoint's "never credited" promise can't depend on every caller
            # checking status first. (The watcher's pending-only scan protects
            # the auto path; this protects the admin confirm and any future
            # caller.) An admin who genuinely needs to credit a late-but-real
            # payment re-opens the invoice first, rather than this silently
            # overriding the terminal state.
            # A user's review request is that re-opening: resolving it may
            # credit an invoice that expired before the payment was matched.
            if inv.status == "rejected" or (inv.status == "expired" and not allow_expired):
                return {
                    "refused": True,
                    "invoice_id": invoice_id,
                    "status": inv.status,
                }

            # Layer 1 — per-invoice idempotency (retry of same invoice).
            existing = session.scalar(
                select(LedgerEntryORM).where(
                    LedgerEntryORM.reference_id == invoice_id,
                    LedgerEntryORM.kind == "topup",
                )
            )
            if existing is not None:
                if inv.status != "confirmed":
                    inv.status = "confirmed"
                    if tx_hash and not inv.tx_hash:
                        inv.tx_hash = tx_hash
                    if inv.confirmed_at is None:
                        inv.confirmed_at = datetime.now(UTC)
                return {"already_confirmed": True, "invoice_id": invoice_id}

            # Layer 2 — per-transfer idempotency. If this on-chain transfer
            # has already credited ANY invoice, do not credit a second one.
            if deposit_ref:
                already = session.scalar(
                    select(LedgerEntryORM).where(
                        LedgerEntryORM.kind == "topup",
                        LedgerEntryORM.deposit_ref == deposit_ref,
                    )
                )
                if already is not None:
                    return {
                        "already_confirmed": True,
                        "invoice_id": invoice_id,
                        "duplicate_deposit": True,
                        "credited_invoice_id": already.reference_id,
                    }

            user = session.get(UserORM, inv.user_id, with_for_update=True)
            if user is None:
                raise KeyError(f"user {inv.user_id} not found for invoice {invoice_id}")

            # What arrived may be worth more than the invoice (an overpayment)
            # or be valued at a later price (a late payment).
            credited = inv.total_credits if credit_cents is None else credit_cents
            # 1. flip invoice
            inv.status = "confirmed"
            inv.tx_hash = tx_hash
            inv.confirmed_at = datetime.now(UTC)
            # 2. credit user
            user.balance_credits += credited
            # 3. ledger entry (explicit created_at — see credit_user comment)
            session.add(
                LedgerEntryORM(
                    entry_id=str(uuid4()),
                    user_id=inv.user_id,
                    amount_cents=credited,
                    balance_after=user.balance_credits,
                    kind="topup",
                    reference_id=invoice_id,
                    deposit_ref=deposit_ref or None,
                    description=description,
                    created_at=datetime.now(UTC),
                )
            )
            # Force the INSERT now so a UNIQUE(deposit_ref) violation from a
            # concurrent replica surfaces here, inside our try, rather than
            # at commit. The loser treats it as already-confirmed.
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return {
                    "already_confirmed": True,
                    "invoice_id": invoice_id,
                    "duplicate_deposit": True,
                }
            add_event(session, payment_event(
                inv.user_id, cents=credited, balance_after=user.balance_credits, method="crypto",
                currency=inv.currency, tx_hash=tx_hash, invoice_id=invoice_id, matched_by="invoice",
            ))
            return {
                "credited": True,
                "invoice_id": invoice_id,
                "total_credits": credited,
                "balance_after": user.balance_credits,
            }

    def expire_stale_pending_invoices(self, grace_seconds: int) -> int:
        """Bulk-mark pending invoices whose pay-by deadline passed more than
        `grace_seconds` ago as `expired`.

        The grace window beyond `expires_at` is deliberate: it covers
        on-chain confirmation lag + watcher catch-up so we NEVER expire an
        invoice the watcher is about to credit. The caller runs this AFTER
        the per-tick credit scan, and the WHERE clause only touches rows
        still `pending`, so an invoice credited earlier in the same tick is
        already `confirmed` and won't be expired. Returns the count expired.
        """
        from datetime import timedelta

        cutoff = datetime.now(UTC) - timedelta(seconds=max(0, grace_seconds))
        with session_scope(self.session_factory) as session:
            result = session.execute(
                update(CryptoInvoiceORM)
                .where(
                    CryptoInvoiceORM.status == "pending",
                    CryptoInvoiceORM.expires_at < cutoff,
                )
                .values(status="expired")
            )
            return result.rowcount or 0

    def reject_crypto_invoice(
        self, invoice_id: str, *, reason: str | None = None, note: str | None = None
    ) -> CryptoInvoice | None:
        """Admin action: mark invoice as rejected and never credit it, with
        why (see domain/payment_decisions.py).

        Idempotent — rejecting a rejected invoice is a no-op and keeps the
        first reason. Rejecting a confirmed invoice returns None (can't undo a
        credited invoice here; use admin debit if you need to claw back funds).
        """
        with session_scope(self.session_factory) as session:
            # Locked like confirm_and_credit_invoice, so a reject racing the
            # watcher can't turn a just-credited invoice into "rejected".
            row = session.get(CryptoInvoiceORM, invoice_id, with_for_update=True)
            if row is None:
                return None
            if row.status == "confirmed":
                return None
            if row.status != "rejected":
                row.status = "rejected"
                if row.review_status == "open":
                    # The rejection email answers the review too.
                    row.review_status = "dismissed"
                if reason:
                    row.decision_reason, row.decision_note = reason, note
                    row.decided_at = datetime.now(UTC)
            session.add(row)
            return self._to_crypto_invoice(row)

    def report_invoice_tx_hash(
        self,
        invoice_id: str,
        user_id: str,
        tx_hash: str,
    ) -> CryptoInvoice | None:
        """User-side: attach the tx hash they sent. Does NOT credit the
        user — admin still has to verify and confirm. The hash is stored on
        the invoice so the admin UI can surface it as a starting point.
        Ownership is enforced: only the invoice's own user can report a tx.
        """
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            if row is None:
                return None
            if row.user_id != user_id:
                return None  # caller doesn't own this invoice
            if row.status == "confirmed":
                return self._to_crypto_invoice(row)  # already settled, no-op
            row.tx_hash = tx_hash
            session.add(row)
            return self._to_crypto_invoice(row)

    def request_invoice_review(
        self, invoice_id: str, user_id: str, tx_hash: str, note: str | None = None
    ) -> dict | None:
        """User-side: ask for a payment against this invoice to be checked by
        hand, giving its transaction hash. Only the invoice's owner can, and
        only while it is pending or expired. Returns None if the invoice isn't
        theirs, {"refused": status} if it is confirmed or rejected."""
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            if row is None or row.user_id != user_id:
                return None
            if row.status not in ("pending", "expired"):
                return {"refused": True, "invoice_id": invoice_id, "status": row.status}
            row.tx_hash = tx_hash
            row.review_status = "open"
            row.review_note = (note or "").strip()[:1000] or None
            row.review_requested_at = datetime.now(UTC)
            # A new review: what we decided about the last one no longer holds.
            row.decision_reason = row.decision_note = row.decided_at = None
            return {
                "invoice_id": invoice_id,
                "status": row.status,
                "tx_hash": tx_hash,
                "review_status": "open",
            }

    def open_review_for_tx(self, user_id: str, tx_hash: str) -> str | None:
        """The invoice this user already has an open review on for this
        transaction, if any: one transaction is reviewed once."""
        tx = (tx_hash or "").strip().lower()
        if not tx:
            return None
        with session_scope(self.session_factory) as session:
            return session.scalar(
                select(CryptoInvoiceORM.invoice_id).where(
                    CryptoInvoiceORM.user_id == user_id,
                    CryptoInvoiceORM.review_status == "open",
                    func.lower(CryptoInvoiceORM.tx_hash) == tx,
                ).limit(1)
            )

    def invoice_outcomes(self, user_id: str) -> dict[str, dict]:
        """Per invoice of this user that has something to explain: its review
        status, staff decision, and the deposit credited for it (amount, how it
        was matched). Feeds describe_invoice for the invoice list."""
        with session_scope(self.session_factory) as session:
            invoices = session.execute(
                select(
                    CryptoInvoiceORM.invoice_id, CryptoInvoiceORM.review_status,
                    CryptoInvoiceORM.decision_reason, CryptoInvoiceORM.decision_note,
                    CryptoInvoiceORM.tx_hash, CryptoInvoiceORM.status,
                ).where(CryptoInvoiceORM.user_id == user_id)
            ).all()
            out = {
                inv_id: {"review_status": review, "decision_reason": reason, "decision_note": note}
                for inv_id, review, reason, note, _tx, _status in invoices
            }
            deposits = session.scalars(
                select(CryptoDepositORM).where(
                    CryptoDepositORM.user_id == user_id, CryptoDepositORM.status == "credited"
                )
            ).all()
            by_invoice = {d.invoice_id: d for d in deposits if d.invoice_id}
            by_tx = {(d.tx_hash or "").lower(): d for d in deposits if d.tx_hash}
            for inv_id, _review, _reason, _note, tx, status in invoices:
                if status != "confirmed":
                    continue
                dep = by_invoice.get(inv_id) or by_tx.get((tx or "").lower())
                if dep is not None:
                    out[inv_id]["received"] = {
                        "amount": dep.amount_raw / (10 ** dep.decimals),
                        "currency": dep.currency,
                        "matched_by": dep.matched_by,
                        "credited_cents": dep.credited_cents,
                    }
            return out

    def get_invoice_review(self, invoice_id: str) -> dict | None:
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            if row is None:
                return None
            return {
                "invoice_id": row.invoice_id,
                "user_id": row.user_id,
                "currency": row.currency,
                "amount_crypto": float(row.amount_crypto),
                "amount_units": row.amount_units,
                "amount_usd": float(row.amount_usd),
                "bonus_pct": float(row.bonus_pct or 0.0),
                "total_credits": row.total_credits,
                "status": row.status,
                "tx_hash": row.tx_hash,
                "review_status": row.review_status,
                "decision_reason": row.decision_reason,
                "decision_note": row.decision_note,
            }

    def set_review_status(
        self,
        invoice_id: str,
        review_status: str,
        *,
        paid_tx: str | None = None,
        reason: str | None = None,
        note: str | None = None,
    ) -> None:
        """Close a review, with why when it was dismissed. With `paid_tx`,
        also mark the invoice confirmed: its payment has been credited
        (possibly at a different amount)."""
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoInvoiceORM, invoice_id)
            if row is None:
                return
            row.review_status = review_status
            if reason:
                row.decision_reason, row.decision_note = reason, note
                row.decided_at = datetime.now(UTC)
            elif review_status == "resolved":  # credited: no reason to explain
                row.decision_reason = row.decision_note = None
            if paid_tx is not None and row.status != "confirmed":
                row.status = "confirmed"
                row.tx_hash = paid_tx or row.tx_hash
                row.confirmed_at = datetime.now(UTC)

    def list_open_reviews(self, limit: int = 200) -> list[dict]:
        """Admin: open review requests, oldest first, each with the account and
        any logged deposit carrying the reported transaction hash."""
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(CryptoInvoiceORM, UserORM)
                .join(UserORM, UserORM.user_id == CryptoInvoiceORM.user_id)
                .where(CryptoInvoiceORM.review_status == "open")
                .order_by(CryptoInvoiceORM.review_requested_at.asc())
                .limit(limit)
            ).all()
            out = []
            for inv, user in rows:
                deposits = []
                if inv.tx_hash:
                    deposits = [
                        self._deposit_dict(d)
                        for d in session.scalars(
                            select(CryptoDepositORM).where(
                                func.lower(CryptoDepositORM.tx_hash) == inv.tx_hash.strip().lower()
                            )
                        ).all()
                    ]
                out.append({
                    "invoice_id": inv.invoice_id,
                    "user_id": inv.user_id,
                    "username": user.username,
                    "email": user.email,
                    "currency": inv.currency,
                    "amount_crypto": inv.amount_crypto,
                    "amount_usd": inv.amount_usd,
                    "total_credits": inv.total_credits,
                    "status": inv.status,
                    "tx_hash": inv.tx_hash,
                    "review_note": inv.review_note,
                    "review_requested_at": inv.review_requested_at.isoformat() if inv.review_requested_at else None,
                    "created_at": inv.created_at.isoformat() if inv.created_at else None,
                    "deposits": deposits,
                })
            return out

    def list_crypto_invoices(self, user_id: str) -> list[CryptoInvoice]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(CryptoInvoiceORM)
                .where(CryptoInvoiceORM.user_id == user_id)
                .order_by(CryptoInvoiceORM.created_at.desc())
            ).all()
            return [self._to_crypto_invoice(r) for r in rows]

    def list_all_crypto_invoices_for_admin(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Admin view — list every invoice joined with the user row so the
        admin knows *who* this deposit is for without a second round-trip.
        Returns plain dicts (not the CryptoInvoice model) because we want
        the user email/username alongside each row.
        """
        with session_scope(self.session_factory) as session:
            stmt = (
                select(CryptoInvoiceORM, UserORM)
                .join(UserORM, UserORM.user_id == CryptoInvoiceORM.user_id)
                .order_by(CryptoInvoiceORM.created_at.desc())
                .limit(limit)
            )
            if status:
                stmt = stmt.where(CryptoInvoiceORM.status == status)
            out: list[dict] = []
            for inv, user in session.execute(stmt).all():
                out.append({
                    "invoice_id": inv.invoice_id,
                    "user_id": inv.user_id,
                    "username": user.username,
                    "email": user.email,
                    "display_name": user.display_name,
                    "currency": inv.currency,
                    "amount_crypto": inv.amount_crypto,
                    "amount_usd": inv.amount_usd,
                    "bonus_pct": inv.bonus_pct,
                    "total_credits": inv.total_credits,
                    "deposit_address": inv.deposit_address,
                    "status": inv.status,
                    "tx_hash": inv.tx_hash,
                    "created_at": inv.created_at.isoformat() if inv.created_at else None,
                    "expires_at": inv.expires_at.isoformat() if inv.expires_at else None,
                    "confirmed_at": inv.confirmed_at.isoformat() if inv.confirmed_at else None,
                })
            return out

    # --- Stripe sessions ---

    def pending_invoices(self, currency: str, deposit_address: str) -> list[dict]:
        """Open invoices for this currency at this address, oldest first."""
        return self._invoices_where(currency, deposit_address, CryptoInvoiceORM.status == "pending")

    def _invoices_where(self, currency: str, deposit_address: str, condition) -> list[dict]:
        addr = (deposit_address or "").strip().lower()
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(CryptoInvoiceORM)
                .where(CryptoInvoiceORM.currency == currency, condition)
                .order_by(CryptoInvoiceORM.created_at.asc())
            ).all()
            return [
                {
                    "invoice_id": r.invoice_id,
                    "user_id": r.user_id,
                    "currency": r.currency,
                    "amount_crypto": float(r.amount_crypto),
                    "amount_units": r.amount_units,
                    "amount_usd": float(r.amount_usd),
                    "bonus_pct": float(r.bonus_pct or 0.0),
                }
                for r in rows
                # Compared case-insensitively: EVM addresses arrive lowercase
                # from logs but may be configured checksummed.
                if (r.deposit_address or "").strip().lower() == addr
            ]

    def reserved_invoice_units(
        self, currency: str, deposit_address: str, expired_since: datetime
    ) -> set[int]:
        """Exact amounts a new invoice must not reuse: those of open invoices,
        and of invoices that expired after `expired_since`, whose late payment
        is still matched to them by amount."""
        with session_scope(self.session_factory) as session:
            return set(
                session.scalars(
                    select(CryptoInvoiceORM.amount_units).where(
                        CryptoInvoiceORM.currency == currency,
                        CryptoInvoiceORM.deposit_address == deposit_address,
                        CryptoInvoiceORM.amount_units.is_not(None),
                        (CryptoInvoiceORM.status == "pending")
                        | (
                            (CryptoInvoiceORM.status == "expired")
                            & (CryptoInvoiceORM.expires_at >= expired_since)
                        ),
                    )
                ).all()
            )

    def recently_expired_invoices(
        self, currency: str, deposit_address: str, expired_since: datetime
    ) -> list[dict]:
        """Expired invoices for this currency and address whose expiry is after
        `expired_since`, oldest first, shaped like pending_invoices()."""
        return self._invoices_where(
            currency, deposit_address,
            (CryptoInvoiceORM.status == "expired") & (CryptoInvoiceORM.expires_at >= expired_since),
        )

    def count_pending_invoices(self, user_id: str) -> int:
        with session_scope(self.session_factory) as session:
            return session.scalar(
                select(func.count()).select_from(CryptoInvoiceORM).where(
                    CryptoInvoiceORM.user_id == user_id,
                    CryptoInvoiceORM.status == "pending",
                )
            ) or 0

    # --- On-chain deposits ---

    def record_deposit(self, deposit: dict) -> str:
        """Log a transfer seen at a deposit address, once. Returns the row's
        status: "unmatched" for a new row, or whatever an earlier tick left."""
        with session_scope(self.session_factory) as session:
            existing = session.get(CryptoDepositORM, deposit["deposit_ref"])
            if existing is not None:
                if existing.usd_price is None and deposit.get("usd_price") and existing.status == "unmatched":
                    # First seen while no price was available: value it at
                    # (close to) arrival, not whenever it is claimed.
                    existing.usd_price = deposit["usd_price"]
                return existing.status
            session.add(CryptoDepositORM(status="unmatched", observed_at=datetime.now(UTC), **deposit))
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return session.get(CryptoDepositORM, deposit["deposit_ref"]).status
            return "unmatched"

    def get_deposit(self, deposit_ref: str) -> dict | None:
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoDepositORM, deposit_ref)
            return self._deposit_dict(row) if row else None

    def mark_deposit(self, deposit_ref: str, **fields) -> None:
        """Record how a deposit was resolved (status, matched_by, user, …)."""
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoDepositORM, deposit_ref)
            if row is None:
                return
            for key, value in fields.items():
                setattr(row, key, value)
            if fields.get("status") == "credited" and row.credited_at is None:
                row.credited_at = datetime.now(UTC)

    def earlier_credit(self, deposit_ref: str, currency: str, tx_hash: str | None) -> dict | None:
        """The ledger entry that already credited this transfer, if any: one
        with its deposit_ref (e.g. paid an invoice before this deposit log
        existed), or an admin confirm of its transaction (deposit_ref
        "manual:<currency>:<tx_hash>")."""
        with session_scope(self.session_factory) as session:
            row = session.scalar(select(LedgerEntryORM).where(LedgerEntryORM.deposit_ref == deposit_ref))
            by = "invoice"
            if row is None:
                row, by = self._manual_credit_row(session, currency, tx_hash), "admin_invoice"
            if row is None:
                return None
            return {"user_id": row.user_id, "amount_cents": row.amount_cents, "invoice_id": row.reference_id,
                    "matched_by": by}

    @staticmethod
    def _manual_credit_row(session, currency: str, tx_hash: str | None):
        # Any currency: the user may have paid in a different token than the
        # invoice they were credited for.
        if not tx_hash:
            return None
        # A customer types the hash: escape LIKE's wildcards and escape
        # character so "%" can't match every manual credit.
        tx = tx_hash.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return session.scalar(
            select(LedgerEntryORM).where(
                func.lower(LedgerEntryORM.deposit_ref).like(f"manual:%:{tx}", escape="\\")
            )
        )

    def tx_credit_owner(self, tx_hash: str | None) -> str | None:
        """Whose balance a transfer in this transaction was credited to, by
        any path (watcher, wallet, staff), as their username; None if nobody's."""
        tx = (tx_hash or "").strip().lower()
        if not tx:
            return None
        with session_scope(self.session_factory) as session:
            logged = session.execute(
                select(CryptoDepositORM.deposit_ref, CryptoDepositORM.status, CryptoDepositORM.user_id).where(
                    func.lower(CryptoDepositORM.tx_hash) == tx
                )
            ).all()
            # The ledger first: it is written with the credit itself, while a
            # deposit row is marked credited (and given its user) afterwards.
            refs = [ref for ref, _status, _user in logged]
            entry = session.scalar(
                select(LedgerEntryORM).where(LedgerEntryORM.deposit_ref.in_(refs)).limit(1)
            ) if refs else None
            entry = entry or self._manual_credit_row(session, "", tx)
            user_id = entry.user_id if entry is not None else None
            if user_id is None:
                credited = [user for _ref, status, user in logged if status == "credited"]
                if not credited:
                    return None
                user_id = next((u for u in credited if u), None)
                if user_id is None:
                    return "another account"
            user = session.get(UserORM, user_id)
            return (user.username if user is not None else None) or user_id

    def ignore_deposit(self, deposit_ref: str) -> dict | None:
        """Admin: an unmatched transfer that is nobody's top-up (our own
        transfer, a refund, dust). It stops being alerted and offered for
        assignment. None if it isn't logged; {"refused": status} unless
        it is unmatched."""
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoDepositORM, deposit_ref, with_for_update=True)
            if row is None:
                return None
            if row.status != "unmatched":
                return {"refused": True, "status": row.status}
            row.status, row.matched_by = "ignored", "admin_ignored"
            return self._deposit_dict(row)

    def tx_blocked(self, tx_hash: str | None) -> bool:
        """Was a transfer in this transaction blocked by sanctions screening?
        Staff confirming an invoice against it would credit it anyway."""
        tx = (tx_hash or "").strip().lower()
        if not tx:
            return False
        with session_scope(self.session_factory) as session:
            return session.scalar(
                select(CryptoDepositORM.deposit_ref).where(
                    func.lower(CryptoDepositORM.tx_hash) == tx, CryptoDepositORM.status == "blocked",
                ).limit(1)
            ) is not None

    def block_deposit(self, deposit_ref: str, source: str) -> bool:
        """Mark a logged, uncredited deposit as blocked by sanctions screening
        (`source`: the list or oracle that named its sender). False when it
        was credited meanwhile."""
        with session_scope(self.session_factory) as session:
            row = session.get(CryptoDepositORM, deposit_ref, with_for_update=True)
            if row is None or row.status == "credited":
                return False
            row.status, row.matched_by = "blocked", f"sanctions:{source}"[:32]
            return True

    def tx_credited_to(self, user_id: str, tx_hash: str | None) -> bool:
        """Has a transfer in this transaction been credited to this user: by
        the watcher, a wallet link or an admin?"""
        if not (tx_hash or "").strip():
            return False
        with session_scope(self.session_factory) as session:
            dep = session.scalar(
                select(CryptoDepositORM.deposit_ref).where(
                    func.lower(CryptoDepositORM.tx_hash) == tx_hash.strip().lower(),
                    CryptoDepositORM.status == "credited",
                    CryptoDepositORM.user_id == user_id,
                ).limit(1)
            )
            if dep is not None:
                return True
            manual = self._manual_credit_row(session, "", tx_hash)
            return manual is not None and manual.user_id == user_id

    def mark_deposits_by_tx(self, currency: str | None, tx_hash: str, **fields) -> int:
        """After an admin confirm: mark the logged transfer(s) of this
        transaction credited, so linking the wallet can't claim them again.
        `currency` None matches any currency."""
        with session_scope(self.session_factory) as session:
            q = select(CryptoDepositORM).where(
                func.lower(CryptoDepositORM.tx_hash) == (tx_hash or "").strip().lower(),
                # A transfer screening blocked stays blocked, whatever else
                # was credited against the same transaction.
                CryptoDepositORM.status != "blocked",
            )
            if currency:
                q = q.where(CryptoDepositORM.currency == currency)
            rows = session.scalars(q).all()
            for row in rows:
                for key, value in fields.items():
                    setattr(row, key, value)
                row.credited_at = row.credited_at or datetime.now(UTC)
            return len(rows)

    def credit_deposit(
        self,
        deposit_ref: str,
        user_id: str,
        amount_cents: int,
        description: str,
        matched_by: str,
    ) -> dict | None:
        """Credit a logged deposit straight to a user (verified wallet, wallet
        link or admin). At most once per deposit: the ledger's UNIQUE
        deposit_ref is shared with the invoice path, so a transfer that already
        paid an invoice can never be credited again here.

        Returns None if the deposit isn't logged, {"already_credited": True}
        if it was credited before, {"blocked": True} if its sender is on a
        sanctions list (never credited, by any path), else {"credited": True, ...}."""
        with session_scope(self.session_factory) as session:
            dep = session.get(CryptoDepositORM, deposit_ref, with_for_update=True)
            if dep is None:
                return None
            if dep.status == "credited":
                return {"already_credited": True, "deposit_ref": deposit_ref}
            if dep.status == "blocked":
                return {"blocked": True, "deposit_ref": deposit_ref}
            if dep.status == "stray":  # another subnet's alpha: our price can't value it
                return {"stray": True, "deposit_ref": deposit_ref}
            earlier = session.scalar(
                select(LedgerEntryORM).where(LedgerEntryORM.deposit_ref == deposit_ref)
            ) or self._manual_credit_row(session, dep.currency, dep.tx_hash)
            if earlier is not None:
                dep.status = "credited"
                dep.user_id = earlier.user_id
                dep.credited_cents = earlier.amount_cents
                dep.credited_at = dep.credited_at or earlier.created_at
                return {"already_credited": True, "deposit_ref": deposit_ref}
            user = session.get(UserORM, user_id, with_for_update=True)
            if user is None:
                raise KeyError(f"user {user_id} not found")
            user.balance_credits += amount_cents
            session.add(
                LedgerEntryORM(
                    entry_id=str(uuid4()),
                    user_id=user_id,
                    amount_cents=amount_cents,
                    balance_after=user.balance_credits,
                    kind="topup",
                    deposit_ref=deposit_ref,
                    description=description,
                    created_at=datetime.now(UTC),
                )
            )
            dep.status = "credited"
            dep.matched_by = matched_by
            dep.user_id = user_id
            dep.credited_cents = amount_cents
            dep.credited_at = datetime.now(UTC)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return {"already_credited": True, "deposit_ref": deposit_ref}
            add_event(session, payment_event(
                user_id, cents=amount_cents, balance_after=user.balance_credits, method="crypto",
                currency=dep.currency, tx_hash=dep.tx_hash, sender=dep.sender, matched_by=matched_by,
            ))
            return {
                "credited": True,
                "deposit_ref": deposit_ref,
                "amount_cents": amount_cents,
                "balance_after": user.balance_credits,
            }

    def unmatched_deposits_from(
        self, sender: str, currencies: tuple[str, ...], since: datetime
    ) -> list[dict]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(CryptoDepositORM)
                .where(
                    CryptoDepositORM.sender == sender,
                    CryptoDepositORM.currency.in_(currencies),
                    # Staff marking a payment "not a top-up" must not stop
                    # its sender from proving it was theirs.
                    or_(
                        CryptoDepositORM.status == "unmatched",
                        and_(CryptoDepositORM.status == "ignored", CryptoDepositORM.matched_by == "admin_ignored"),
                    ),
                    CryptoDepositORM.observed_at >= since,
                )
                .order_by(CryptoDepositORM.observed_at.asc())
            ).all()
            return [self._deposit_dict(r) for r in rows]

    def list_user_deposits(self, user_id: str, limit: int = 50) -> list[dict]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(CryptoDepositORM)
                .where(CryptoDepositORM.user_id == user_id, CryptoDepositORM.status == "credited")
                .order_by(CryptoDepositORM.observed_at.desc())
                .limit(limit)
            ).all()
            return [self._deposit_dict(r) for r in rows]

    def list_deposits_for_admin(self, status: str | None = None, limit: int = 200) -> list[dict]:
        with session_scope(self.session_factory) as session:
            q = select(CryptoDepositORM).order_by(CryptoDepositORM.observed_at.desc()).limit(limit)
            if status:
                q = q.where(CryptoDepositORM.status == status)
            return [self._deposit_dict(r) for r in session.scalars(q).all()]

    # --- Verified wallets ---

    def add_verified_wallet(self, user_id: str, chain: str, address: str) -> tuple[dict, bool]:
        """Link a wallet to a user. Returns (wallet, created). Raises
        WalletLinkedElsewhere if another account owns it."""
        with session_scope(self.session_factory) as session:
            existing = session.scalar(
                select(VerifiedWalletORM).where(
                    VerifiedWalletORM.chain == chain, VerifiedWalletORM.address == address
                )
            )
            if existing is not None:
                if existing.user_id != user_id:
                    raise WalletLinkedElsewhere(address)
                return self._wallet_dict(existing), False
            count = session.scalar(
                select(func.count()).select_from(VerifiedWalletORM).where(
                    VerifiedWalletORM.user_id == user_id
                )
            ) or 0
            if count >= MAX_WALLETS_PER_USER:
                raise TooManyWallets(user_id)
            row = VerifiedWalletORM(
                wallet_id=str(uuid4()),
                user_id=user_id,
                chain=chain,
                address=address,
                created_at=datetime.now(UTC),
            )
            session.add(row)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                raise WalletLinkedElsewhere(address)
            return self._wallet_dict(row), True

    def list_verified_wallets(self, user_id: str) -> list[dict]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(VerifiedWalletORM)
                .where(VerifiedWalletORM.user_id == user_id)
                .order_by(VerifiedWalletORM.created_at.asc())
            ).all()
            return [self._wallet_dict(r) for r in rows]

    def unlink_wallet(self, user_id: str, wallet_id: str) -> dict | None:
        """Unlink a verified wallet and revoke the API keys its sign-ins
        issued, in one transaction with the account row locked, so two
        unlinks at once can't both pass the checks. None if it isn't this
        account's. Raises WalletUnderSanctions for a wallet screening named
        (the account's block stays until staff lift it) and WalletIsTheSignIn
        for a wallet account's only wallet when it has no confirmed email."""
        with session_scope(self.session_factory) as session:
            user = session.get(UserORM, user_id, with_for_update=True)
            wallets = session.scalars(select(VerifiedWalletORM).where(VerifiedWalletORM.user_id == user_id)).all()
            wallet = next((w for w in wallets if w.wallet_id == wallet_id), None)
            if wallet is None:
                return None
            listed = session.scalar(
                select(SanctionedAddressORM.source).where(
                    SanctionedAddressORM.chain == wallet.chain, SanctionedAddressORM.address == wallet.address,
                ).limit(1)
            )
            if wallet.sanctions_hit or listed:
                raise WalletUnderSanctions(wallet_id)
            # Payments-only wallets don't sign in: what must stay is one way in.
            other_ways_in = [w for w in wallets if w.wallet_id != wallet_id and w.sign_in]
            no_email = user is not None and user.signup_method == "wallet" and user.email_verified_at is None
            if no_email and wallet.sign_in and not other_ways_in:
                raise WalletIsTheSignIn(wallet_id)
            revoked = self._revoke_wallet_keys(session, user_id, wallet.chain, wallet.address)
            session.delete(wallet)
            return {"deleted": True, "wallet_id": wallet_id, "revoked_key_ids": revoked}

    @staticmethod
    def caller_still_in(session, user_id: str, key_id: str | None) -> bool:
        """Inside a transaction holding the account's row lock: does the
        caller's key still exist, and if a wallet's sign-in issued it, does
        that wallet still sign in to this account? A request authenticated just
        before its wallet was shut out must not act after the shut-out."""
        if not key_id:
            return True
        key = session.get(APIKeyORM, key_id)
        if key is None or key.user_id != user_id:
            return False
        tag = (key.issued_by_wallet or "").removesuffix("#web").removesuffix("#btauth")
        if not tag:
            return True
        chain, _, address = tag.partition(":")
        return bool(session.scalar(select(VerifiedWalletORM.sign_in).where(
            VerifiedWalletORM.user_id == user_id, VerifiedWalletORM.chain == chain,
            VerifiedWalletORM.address == address)))

    def set_wallet_sign_in(
        self, user_id: str, wallet_id: str, enabled: bool, *, approved_by: str | None = None,
        caller_key_id: str | None = None,
    ) -> dict | None:
        """Turn signing in with this wallet on or off. Off revokes the keys its
        sign-ins issued, over the API and on the website. On, when the account
        already has wallets that sign in, needs `approved_by`: the tag of one
        of them, whose signature approved it (checked again here, under the
        account's lock). None if it isn't this account's; WalletIsTheSignIn
        for a wallet account's only way in; ApprovalNeeded without approval.
        `changed` says whether it was turned on or off just now."""
        from greencompute_gateway.infrastructure.wallet_signatures import wallet_tag

        with session_scope(self.session_factory) as session:
            user = session.get(UserORM, user_id, with_for_update=True)
            if enabled and not self.caller_still_in(session, user_id, caller_key_id):
                raise CallerShutOut(caller_key_id)
            wallets = session.scalars(select(VerifiedWalletORM).where(VerifiedWalletORM.user_id == user_id)).all()
            wallet = next((w for w in wallets if w.wallet_id == wallet_id), None)
            if wallet is None:
                return None
            others = [w for w in wallets if w.wallet_id != wallet_id and w.sign_in]
            revoked: list[str] = []
            changed = bool(wallet.sign_in) != enabled
            if enabled and changed and others:
                if approved_by not in {wallet_tag(w.chain, w.address) for w in others}:
                    raise ApprovalNeeded(wallet_id)
            if not enabled and wallet.sign_in:
                no_email = user is not None and user.signup_method == "wallet" and user.email_verified_at is None
                if no_email and not others:
                    raise WalletIsTheSignIn(wallet_id)
                revoked = self._revoke_wallet_keys(session, user_id, wallet.chain, wallet.address)
            wallet.sign_in = enabled
            return {**self._wallet_dict(wallet), "revoked_key_ids": revoked, "changed": changed}

    @staticmethod
    def _revoke_wallet_keys(session, user_id: str, chain: str, address: str) -> list[str]:
        """Delete the account's keys this wallet's sign-ins issued, over the
        API and for website sessions, and keys made with them."""
        from greencompute_gateway.infrastructure.wallet_signatures import wallet_tags

        ids = list(session.scalars(select(APIKeyORM.key_id).where(
            APIKeyORM.user_id == user_id, APIKeyORM.issued_by_wallet.in_(wallet_tags(chain, address)))).all())
        if ids:
            session.execute(delete(APIKeyORM).where(APIKeyORM.key_id.in_(ids)))
        return ids

    def delete_verified_wallet(self, user_id: str, wallet_id: str) -> bool:
        with session_scope(self.session_factory) as session:
            row = session.get(VerifiedWalletORM, wallet_id)
            if row is None or row.user_id != user_id:
                return False
            session.delete(row)
            return True

    def wallet_owner(self, chain: str, address: str) -> str | None:
        with session_scope(self.session_factory) as session:
            return session.scalar(
                select(VerifiedWalletORM.user_id).where(
                    VerifiedWalletORM.chain == chain, VerifiedWalletORM.address == address
                )
            )

    def find_user_id(self, identifier: str) -> str | None:
        """A user's id from their id, username or email (case-insensitive);
        None when nothing or more than one account matches."""
        ident = (identifier or "").strip()
        if not ident:
            return None
        with session_scope(self.session_factory) as session:
            if session.get(UserORM, ident) is not None:
                return ident
            ids = session.scalars(
                select(UserORM.user_id).where(
                    (func.lower(UserORM.username) == ident.lower())
                    | (func.lower(UserORM.email) == ident.lower())
                )
            ).all()
            return ids[0] if len(ids) == 1 else None

    def get_username(self, user_id: str) -> str | None:
        with session_scope(self.session_factory) as session:
            row = session.get(UserORM, user_id)
            return row.username if row else None

    def create_stripe_session(self, ss: StripeSession) -> StripeSession:
        with session_scope(self.session_factory) as session:
            row = StripeSessionORM(
                session_id=ss.session_id,
                user_id=ss.user_id,
                stripe_session_id=ss.stripe_session_id,
                # Usually NULL at create time (Stripe assigns the PaymentIntent
                # after the customer pays); populated from the session's
                # payment_intent when the checkout completes.
                payment_intent_id=ss.payment_intent_id,
                amount_usd=ss.amount_usd,
                amount_cents=ss.amount_cents,
                status=ss.status,
                created_at=ss.created_at,
            )
            session.add(row)
        return ss

    def set_stripe_payment_intent(
        self, stripe_session_id: str, payment_intent_id: str
    ) -> None:
        """Record the Stripe PaymentIntent id on a checkout session.

        Called when the checkout completes and we learn the payment_intent (it
        doesn't exist at session-create time). This is the join key that lets a
        later `charge.refunded` / `charge.dispute.created` webhook (which carry
        the payment_intent, NOT the checkout session id) map back to the
        originating top-up. Idempotent: only writes when currently NULL/blank so
        a re-delivered completion event can't clobber an existing value with a
        mismatched one.
        """
        pi = (payment_intent_id or "").strip()
        if not pi:
            return
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(StripeSessionORM)
                .where(StripeSessionORM.stripe_session_id == stripe_session_id)
                .with_for_update()
            )
            if row is None:
                return
            if not row.payment_intent_id:
                row.payment_intent_id = pi
                session.add(row)

    def get_stripe_session_by_payment_intent(
        self, payment_intent_id: str
    ) -> StripeSession | None:
        """Resolve the originating top-up session from a Stripe payment_intent.

        Used by the refund/dispute webhook to map a reversal back to the credit.
        Returns None when no session carries this payment_intent (historical
        sessions predate the column and stay NULL) — the caller then logs +
        skips for manual reconcile rather than guessing.
        """
        pi = (payment_intent_id or "").strip()
        if not pi:
            return None
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(StripeSessionORM)
                .where(StripeSessionORM.payment_intent_id == pi)
                .order_by(StripeSessionORM.created_at.asc())
            )
            return self._to_stripe_session(row) if row else None

    def get_stripe_session_by_stripe_id(self, stripe_session_id: str) -> StripeSession | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(StripeSessionORM).where(StripeSessionORM.stripe_session_id == stripe_session_id)
            )
            return self._to_stripe_session(row) if row else None

    def list_pending_stripe_sessions(self, limit: int = 500) -> list[StripeSession]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(StripeSessionORM)
                .where(StripeSessionORM.status == "pending")
                .order_by(StripeSessionORM.created_at.asc())
                .limit(limit)
            ).all()
            return [self._to_stripe_session(r) for r in rows]

    def complete_stripe_session(self, stripe_session_id: str) -> StripeSession | None:
        from datetime import UTC, datetime

        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(StripeSessionORM).where(StripeSessionORM.stripe_session_id == stripe_session_id)
            )
            if row is None:
                return None
            row.status = "paid"
            row.completed_at = datetime.now(UTC)
            session.add(row)
            return self._to_stripe_session(row)

    def complete_and_credit_stripe_session(self, stripe_session_id: str) -> dict | None:
        """Atomically flip a Stripe session to `paid` AND credit the owning
        user, in a SINGLE SELECT..FOR UPDATE transaction.

        This replaces the old non-atomic read-modify-write that spread the
        status check, the status flip, and the credit across three separate
        sessions — two concurrent webhook deliveries (Stripe retry, or a
        webhook racing the reconcile job) could BOTH pass the status check
        before either committed and double-credit.

        Two layers of idempotency:
          1. The row lock + in-lock status re-check: a concurrent caller blocks
             on the FOR UPDATE and then sees status=='paid'.
          2. A UNIQUE `deposit_ref='stripe:{stripe_session_id}'` on the credit
             ledger row — even a replica that somehow slips past the row lock
             loses at flush (IntegrityError -> already credited).

        Returns:
          - None if the session doesn't exist
          - {"already_credited": True, ...} if it was already paid/credited
          - {"credited": True, "session_id", "amount_cents", "balance_after"}
            on a fresh credit

        Does NOT swallow a missing user (KeyError) — let it propagate so a
        genuinely-broken session 500s and Stripe retries, rather than silently
        dropping a payment.
        """
        with session_scope(self.session_factory) as session:
            ss = session.scalar(
                select(StripeSessionORM)
                .where(StripeSessionORM.stripe_session_id == stripe_session_id)
                .with_for_update()
            )
            if ss is None:
                return None
            # In-lock re-check — a concurrent caller that blocked on the lock
            # sees the already-paid state here.
            if ss.status == "paid":
                return {"already_credited": True, "session_id": ss.session_id}

            user = session.get(UserORM, ss.user_id, with_for_update=True)
            if user is None:
                raise KeyError(f"user {ss.user_id} not found for stripe session {ss.session_id}")

            ss.status = "paid"
            ss.completed_at = datetime.now(UTC)
            user.balance_credits += ss.amount_cents
            session.add(
                LedgerEntryORM(
                    entry_id=str(uuid4()),
                    user_id=ss.user_id,
                    amount_cents=ss.amount_cents,
                    balance_after=user.balance_credits,
                    kind="topup",
                    reference_id=ss.session_id,
                    deposit_ref=f"stripe:{ss.stripe_session_id}",
                    description=f"Stripe payment ${ss.amount_usd:.2f}",
                    created_at=datetime.now(UTC),
                )
            )
            # Force the INSERT now so a UNIQUE(deposit_ref) violation from a
            # concurrent replica surfaces here, inside our try.
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return {
                    "already_credited": True,
                    "session_id": ss.session_id,
                    "duplicate": True,
                }
            add_event(session, payment_event(
                ss.user_id, cents=ss.amount_cents, balance_after=user.balance_credits, method="card",
            ))
            return {
                "credited": True,
                "session_id": ss.session_id,
                "amount_cents": ss.amount_cents,
                "balance_after": user.balance_credits,
            }

    def reverse_stripe_topup(
        self,
        *,
        user_id: str,
        amount_cents: int,
        event_id: str,
        reference_id: str | None = None,
        description: str = "",
        kind: str = "chargeback",
    ) -> dict:
        """Idempotently DEBIT a user for a Stripe refund or dispute, reversing a
        prior top-up.

        Books a single ledger row of ``kind`` (default ``'chargeback'``) for
        ``amount_cents`` against ``user_id``, in ONE SELECT..FOR UPDATE
        transaction, using ``deposit_ref = 'stripe-refund:{event_id}'`` as the
        idempotency key. Because Stripe retries the SAME ``event_id`` on a
        redelivery, the existing UNIQUE ``uq_ledger_deposit_ref`` guard ensures
        a given refund/dispute event reverses AT MOST ONCE, ever.

        ``allow_negative`` semantics: a refund/chargeback is an
        admin-style claw-back of money the user may have already SPENT, so the
        balance MAY go negative to represent the debt — this method NEVER raises
        InsufficientBalanceError.

        Returns:
          - ``{"reversed": True, "user_id", "amount_cents", "deposit_ref"}`` on
            a fresh reversal,
          - ``{"already_reversed": True, "deposit_ref", "duplicate": True}`` if
            this exact event was already booked (UNIQUE deposit_ref collision —
            re-delivered webhook),

        Does NOT swallow a missing user (KeyError) — let it propagate so a
        genuinely-broken event 500s and Stripe retries.
        """
        amount_cents = int(amount_cents)
        deposit_ref = f"stripe-refund:{event_id}"
        with session_scope(self.session_factory) as session:
            # Fast-path idempotency check inside the txn. The UNIQUE index is the
            # authoritative guard (covers a concurrent racer at flush), but a
            # pre-check avoids needlessly locking the user row on a redelivery.
            existing = session.scalar(
                select(LedgerEntryORM.entry_id).where(
                    LedgerEntryORM.deposit_ref == deposit_ref
                )
            )
            if existing is not None:
                return {
                    "already_reversed": True,
                    "deposit_ref": deposit_ref,
                    "duplicate": True,
                }
            user = session.get(UserORM, user_id, with_for_update=True)
            if user is None:
                raise KeyError(f"user {user_id} not found for stripe reversal {event_id}")
            # Admin claw-back semantics: allow the balance to go negative.
            user.balance_credits -= amount_cents
            session.add(
                LedgerEntryORM(
                    entry_id=str(uuid4()),
                    user_id=user_id,
                    amount_cents=-amount_cents,
                    balance_after=user.balance_credits,
                    kind=kind,
                    reference_id=reference_id,
                    deposit_ref=deposit_ref,
                    description=description,
                    created_at=datetime.now(UTC),
                )
            )
            # Force the INSERT so a UNIQUE(deposit_ref) collision from a
            # concurrent redelivery surfaces here, inside our try, and reverses
            # the balance change we just applied.
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return {
                    "already_reversed": True,
                    "deposit_ref": deposit_ref,
                    "duplicate": True,
                }
            return {
                "reversed": True,
                "user_id": user_id,
                "amount_cents": amount_cents,
                "deposit_ref": deposit_ref,
            }

    # --- Mappers ---

    @staticmethod
    def _to_ledger_entry(row: LedgerEntryORM) -> LedgerEntry:
        return LedgerEntry(
            entry_id=row.entry_id,
            user_id=row.user_id,
            amount_cents=row.amount_cents,
            balance_after=row.balance_after,
            kind=row.kind,
            reference_id=row.reference_id,
            description=row.description or "",
            created_at=row.created_at,
        )

    @staticmethod
    def _to_crypto_invoice(row: CryptoInvoiceORM) -> CryptoInvoice:
        return CryptoInvoice(
            invoice_id=row.invoice_id,
            user_id=row.user_id,
            currency=row.currency,
            amount_crypto=row.amount_crypto,
            amount_usd=row.amount_usd,
            bonus_pct=row.bonus_pct,
            total_credits=row.total_credits,
            deposit_address=row.deposit_address,
            status=row.status,
            tx_hash=row.tx_hash,
            expires_at=row.expires_at,
            confirmed_at=row.confirmed_at,
            created_at=row.created_at,
        )

    @staticmethod
    def _deposit_dict(row: CryptoDepositORM) -> dict:
        return {
            "deposit_ref": row.deposit_ref,
            "currency": row.currency,
            "tx_hash": row.tx_hash,
            "sender": row.sender,
            "deposit_address": row.deposit_address,
            "amount": row.amount_raw / (10 ** row.decimals),
            "amount_raw": row.amount_raw,
            "decimals": row.decimals,
            "block_number": row.block_number,
            "usd_price": row.usd_price,
            "status": row.status,
            "matched_by": row.matched_by,
            "invoice_id": row.invoice_id,
            "user_id": row.user_id,
            "credited_cents": row.credited_cents,
            "observed_at": row.observed_at.isoformat() if row.observed_at else None,
            "credited_at": row.credited_at.isoformat() if row.credited_at else None,
        }

    @staticmethod
    def _wallet_dict(row: VerifiedWalletORM) -> dict:
        return {
            "wallet_id": row.wallet_id,
            "chain": row.chain,
            "address": row.address,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "sign_in": bool(row.sign_in),
        }

    @staticmethod
    def _to_stripe_session(row: StripeSessionORM) -> StripeSession:
        return StripeSession(
            session_id=row.session_id,
            user_id=row.user_id,
            stripe_session_id=row.stripe_session_id,
            payment_intent_id=row.payment_intent_id,
            amount_usd=row.amount_usd,
            amount_cents=row.amount_cents,
            status=row.status,
            created_at=row.created_at,
            completed_at=row.completed_at,
        )
