from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from greencompute_persistence.account_events import add_event, deployment_event
from greencompute_persistence import create_db_engine, create_session_factory, init_database, session_scope
from greencompute_persistence.db import needs_bootstrap
from greencompute_persistence.orm import (
    BuildORM,
    CapacityHistoryORM,
    CapacityORM,
    DeploymentEventORM,
    DeploymentORM,
    GpuReservationORM,
    HeartbeatORM,
    InvocationRecordORM,
    LeaseAssignmentORM,
    LeaseHistoryORM,
    MinerORM,
    MinerWhitelistORM,
    NodeInventoryORM,
    PlacementORM,
    ServerORM,
    UsageRecordORM,
    WorkloadORM,
    WorkloadShareORM,
)
from greencompute_protocol import (
    CapacityHistoryRecord,
    CapacityUpdate,
    DeploymentRecord,
    DeploymentState,
    DeploymentStatusUpdate,
    Heartbeat,
    InvocationRecord,
    LeaseAssignment,
    LeaseHistoryRecord,
    MinerRegistration,
    NodeCapability,
    PlacementRecord,
    ServerRecord,
    UsageRecord,
    WorkloadSpec,
)


logger = logging.getLogger(__name__)


def _aware(value: datetime | None) -> datetime | None:
    """SQLite hands back naive datetimes for UTC columns."""
    return value if value is None or value.tzinfo else value.replace(tzinfo=UTC)


def _later(current: datetime | None, at: datetime) -> datetime:
    """A spell's metered_until moved to `at`, never back."""
    current = _aware(current)
    return at if current is None or _aware(at) > current else current


def _open_spell(row, at: datetime) -> None:
    """Start the deployment row's READY spell at `at` (see DeploymentORM)."""
    row.billable_since = at
    row.metered_until = at
    row.metered_silent = False
    row.spell_billed_seconds = 0.0
    row.spell_billed_mcents = 0


def _serialize_port_mappings(pm: dict[int, int]) -> dict[str, int]:
    # JSON object keys must be strings; store {container_port_str: host_port_int}.
    return {str(k): int(v) for k, v in (pm or {}).items()}


def _deserialize_port_mappings(raw: object) -> dict[int, int]:
    if not isinstance(raw, dict):
        return {}
    out: dict[int, int] = {}
    for k, v in raw.items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def _deleted_snapshot(row, workload: WorkloadSpec, node_gpu_model: str | None, now: datetime) -> dict:
    """The last deployment_events entry of a deployment deleted with its
    workload: who owned it, what it ran on, what it cost and when, so the
    history still answers a billing question after the row is gone.
    `state` is "deleted" so a timeline read by state ends here;
    `last_state` is what the row said before."""
    def iso(value):
        return value.isoformat() if value is not None else None

    reqs = workload.requirements
    allowed = list(reqs.supported_gpu_models or []) if reqs else []
    return {
        "event": "deleted_with_workload",
        "state": "deleted",
        "observed_at": now.isoformat(),
        "deployment_id": row.deployment_id,
        "name": row.name,
        "last_state": row.state,
        "owner_user_id": row.owner_user_id,
        "workload_owner_user_id": workload.owner_user_id,
        "created_by_key_id": row.created_by_key_id,
        "workload_id": workload.workload_id,
        "workload_name": workload.display_name or workload.name,
        "workload_kind": getattr(workload.kind, "value", str(workload.kind)),
        # The card it actually ran on (its node), else what it allowed.
        "gpu_model": node_gpu_model or (allowed[0] if allowed else None),
        "allowed_gpu_models": allowed,
        "gpu_count": reqs.gpu_count if reqs else None,
        "requested_instances": row.requested_instances,
        "hotkey": row.hotkey,
        "node_id": row.node_id,
        "hourly_rate_cents": row.hourly_rate_cents,
        "deployment_fee_usd": row.deployment_fee_usd,
        "fee_acknowledged": row.fee_acknowledged,
        "metering_remainder_mcents": row.metering_remainder_mcents,
        "max_runtime_minutes": row.max_runtime_minutes,
        "save_on_exhaustion": row.save_on_exhaustion,
        "created_at": iso(row.created_at),
        "ready_at": iso(row.ready_at),
        "billable_since": iso(row.billable_since),
        "suspended_at": iso(row.suspended_at),
        "updated_at": iso(row.updated_at),
        "last_error": (row.last_error or "")[:2000] or None,
    }


class ControlPlaneRepository:
    def __init__(self, database_url: str | None = None, bootstrap: bool | None = None) -> None:
        self.engine = create_db_engine(database_url)
        self.session_factory = create_session_factory(self.engine)
        if needs_bootstrap(str(self.engine.url), bootstrap):
            init_database(self.engine)
        # node_id -> ((available, total), when its last history row was written)
        self._last_history: dict[str, tuple[tuple[int, int], datetime]] = {}

    def upsert_miner(self, registration: MinerRegistration) -> MinerRegistration:
        with session_scope(self.session_factory) as session:
            existing = session.get(MinerORM, registration.hotkey)
            row = existing or MinerORM(hotkey=registration.hotkey)
            if existing is not None:
                # A known miner's payout or address changing is rare and worth a
                # line: it is what a takeover of the registration looks like.
                for field in ("payout_address", "api_base_url", "validator_url"):
                    before, after = getattr(existing, field), getattr(registration, field)
                    if before != after:
                        print(f"[MINER CHANGED] hotkey={registration.hotkey} {field}: {before!r} -> {after!r}",
                              flush=True)
            row.payout_address = registration.payout_address
            row.api_base_url = registration.api_base_url
            row.validator_url = registration.validator_url
            row.auth_secret = registration.auth_secret
            # Draining is an admin decision (set_miner_drained): a miner's own
            # re-registration, which always says drained=false, must not undo it.
            if existing is None:
                row.drained = registration.drained
            row.supported_workload_kinds = [item.value for item in registration.supported_workload_kinds]
            session.add(row)
        return registration

    def get_miner(self, hotkey: str) -> MinerRegistration | None:
        with session_scope(self.session_factory) as session:
            row = session.get(MinerORM, hotkey)
            return self._to_registration(row) if row else None

    def list_miners(self) -> list[MinerRegistration]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(MinerORM)).all()
            return [self._to_registration(row) for row in rows]

    def is_hotkey_whitelisted(self, hotkey: str) -> bool:
        with session_scope(self.session_factory) as session:
            return session.get(MinerWhitelistORM, hotkey) is not None

    def set_miner_drained(self, hotkey: str, drained: bool) -> MinerRegistration | None:
        with session_scope(self.session_factory) as session:
            row = session.get(MinerORM, hotkey)
            if row is None:
                return None
            row.drained = drained
            session.add(row)
            session.flush()
            session.refresh(row)
            return self._to_registration(row)

    def upsert_heartbeat(self, heartbeat: Heartbeat) -> Heartbeat:
        with session_scope(self.session_factory) as session:
            row = session.get(HeartbeatORM, heartbeat.hotkey) or HeartbeatORM(hotkey=heartbeat.hotkey)
            row.healthy = heartbeat.healthy
            row.active_deployments = heartbeat.active_deployments
            row.active_leases = heartbeat.active_leases
            row.observed_at = heartbeat.observed_at
            session.add(row)
        return heartbeat

    def get_heartbeat(self, hotkey: str) -> Heartbeat | None:
        with session_scope(self.session_factory) as session:
            row = session.get(HeartbeatORM, hotkey)
            return self._to_heartbeat(row) if row else None

    def list_heartbeats(self) -> list[Heartbeat]:
        with session_scope(self.session_factory) as session:
            return [self._to_heartbeat(row) for row in session.scalars(select(HeartbeatORM)).all()]

    def upsert_capacity(self, update: CapacityUpdate) -> CapacityUpdate:
        from greencompute_control_plane.config import settings as _cp_settings

        with session_scope(self.session_factory) as session:
            row = session.get(CapacityORM, update.hotkey) or CapacityORM(hotkey=update.hotkey)
            # A node_id belongs to the hotkey that last reported it. Another
            # hotkey may take it over only once that owner has been silent
            # past node_inventory_timeout_seconds (a machine moved to a new
            # hotkey); until then its report of that node is left out, so one
            # miner can't take or overwrite another's machine in node_inventory.
            owner_fresh_after = datetime.now(UTC) - timedelta(
                seconds=_cp_settings.node_inventory_timeout_seconds
            )
            accepted = []
            for node in update.nodes:
                held = session.get(NodeInventoryORM, node.node_id)
                if (
                    held is not None
                    and held.hotkey != update.hotkey
                    and held.observed_at is not None
                    and _aware(held.observed_at) > owner_fresh_after
                ):
                    logger.warning(
                        "capacity report from %s for node %s ignored: node is held by %s",
                        update.hotkey, node.node_id, held.hotkey,
                    )
                    continue
                accepted.append(node)
            normalized_nodes = [self._normalize_node(update.hotkey, node, update.observed_at) for node in accepted]

            # Merge by node_id with the existing nodes array. Supports the
            # "single hotkey, multiple physical boxes" deployment pattern
            # where each box's heartbeat carries only its own nodes — without
            # this merge, the latest heartbeat would silently overwrite the
            # others' entries (capacities row's primary key is just `hotkey`).
            #
            # Stale entries (older than `node_inventory_timeout_seconds`) are
            # dropped here so a dead box's row doesn't linger forever.
            existing = row.nodes or []
            incoming_ids = {n.node_id for n in normalized_nodes}
            stale_cutoff = update.observed_at - timedelta(
                seconds=_cp_settings.node_inventory_timeout_seconds
            )
            preserved: list[dict[str, Any]] = []
            for prev in existing:
                if not isinstance(prev, dict):
                    continue
                if prev.get("node_id") in incoming_ids:
                    # Will be replaced by the fresh entry below
                    continue
                obs_str = prev.get("observed_at")
                obs_dt: datetime | None = None
                if isinstance(obs_str, str):
                    try:
                        obs_dt = datetime.fromisoformat(obs_str.replace("Z", "+00:00"))
                    except ValueError:
                        obs_dt = None
                if obs_dt is not None and obs_dt < stale_cutoff:
                    continue
                preserved.append(prev)
            preserved.extend(node.model_dump(mode="json") for node in normalized_nodes)
            row.nodes = preserved
            row.observed_at = update.observed_at
            session.add(row)
            miner = session.get(MinerORM, update.hotkey)
            for node in normalized_nodes:
                server_id = node.server_id or f"{update.hotkey}-server"
                server = session.get(ServerORM, server_id) or ServerORM(server_id=server_id)
                server.hotkey = update.hotkey
                server.hostname = node.hostname
                server.api_base_url = miner.api_base_url if miner is not None else None
                server.validator_url = miner.validator_url if miner is not None else None
                server.observed_at = update.observed_at
                session.add(server)

                inventory = session.get(NodeInventoryORM, node.node_id) or NodeInventoryORM(node_id=node.node_id)
                inventory.hotkey = update.hotkey
                inventory.server_id = server_id
                inventory.payload = node.model_dump(mode="json")
                inventory.observed_at = update.observed_at
                session.add(inventory)

                if not self._history_due(node.node_id, node.available_gpus, node.gpu_count, update.observed_at):
                    continue
                session.add(
                    CapacityHistoryORM(
                        history_id=CapacityHistoryRecord(
                            hotkey=update.hotkey,
                            server_id=server_id,
                            node_id=node.node_id,
                            available_gpus=node.available_gpus,
                            total_gpus=node.gpu_count,
                            observed_at=update.observed_at,
                        ).history_id,
                        hotkey=update.hotkey,
                        server_id=server_id,
                        node_id=node.node_id,
                        available_gpus=node.available_gpus,
                        total_gpus=node.gpu_count,
                        observed_at=update.observed_at,
                    )
                )
        return update

    # A capacity history row is written when a node's GPU counts change, or
    # every HISTORY_INTERVAL otherwise, not on every capacity post.
    HISTORY_INTERVAL = timedelta(minutes=10)

    def _history_due(self, node_id: str, available: int, total: int, observed_at: datetime) -> bool:
        last = self._last_history.get(node_id)
        if last is not None and last[0] == (available, total) and observed_at - last[1] < self.HISTORY_INTERVAL:
            return False
        self._last_history[node_id] = ((available, total), observed_at)
        return True

    def prune_capacity_history(self, older_than: datetime, batch: int = 50_000) -> int:
        """Delete up to `batch` history rows older than `older_than`; called
        repeatedly from the worker loop so a large backlog drains gradually."""
        with session_scope(self.session_factory) as session:
            ids = session.scalars(
                select(CapacityHistoryORM.history_id).where(CapacityHistoryORM.observed_at < older_than).limit(batch)
            ).all()
            if ids:
                session.execute(delete(CapacityHistoryORM).where(CapacityHistoryORM.history_id.in_(ids)))
            return len(ids)

    def get_capacity(self, hotkey: str) -> CapacityUpdate | None:
        with session_scope(self.session_factory) as session:
            row = session.get(CapacityORM, hotkey)
            return self._to_capacity(row) if row else None

    def list_capacities(self) -> list[CapacityUpdate]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(CapacityORM)).all()
            return [self._to_capacity(row) for row in rows]

    def adjust_node_capacity(self, hotkey: str, node_id: str, delta_gpus: int) -> CapacityUpdate | None:
        """Move one node's available_gpus by `delta_gpus` after a placement or
        release. Only that node's count changes: no timestamp is touched, so a
        machine that stopped reporting stays stale even while work lands on
        another machine of the same hotkey."""

        def _adjusted(entry: dict[str, Any]) -> dict[str, Any]:
            entry = dict(entry)
            gpu_count = int(entry.get("gpu_count") or 0)
            ceiling = min(gpu_count, 16) if gpu_count > 0 else 16
            available = int(entry.get("available_gpus") or 0) + delta_gpus
            entry["available_gpus"] = max(0, min(ceiling, available))
            return entry

        with session_scope(self.session_factory) as session:
            row = session.get(CapacityORM, hotkey)
            if row is None:
                return None
            nodes = [
                _adjusted(n) if n.get("node_id") == node_id else dict(n)
                for n in (row.nodes or [])
                if isinstance(n, dict)
            ]
            row.nodes = nodes
            session.add(row)
            inventory = session.get(NodeInventoryORM, node_id)
            if inventory is not None and inventory.hotkey == hotkey and isinstance(inventory.payload, dict):
                inventory.payload = _adjusted(inventory.payload)
                session.add(inventory)
            session.flush()
            return self._to_capacity(row)

    # --- GPU reservations ---
    #
    # The scheduler's authoritative hold on a block of GPUs. SEPARATE from the
    # miner-reported CapacityORM.available_gpus so a stale/clobbering heartbeat
    # can never erase the decrement. Effective availability is derived on read.

    def reserve_gpus(
        self,
        deployment_id: str,
        hotkey: str,
        node_id: str,
        gpu_count: int,
        *,
        capacity_gpus: int | None = None,
    ) -> bool:
        """Record an active GPU reservation for a deployment (idempotent).

        One active reservation per deployment (UNIQUE deployment_id). If a row
        already exists for this deployment it is re-activated and re-sized in
        place (covers a resume re-acquiring its hold). Returns True if a hold is
        now active for the deployment. Never raises on a benign race — a
        concurrent insert that loses the UNIQUE race is treated as success.

        When ``capacity_gpus`` is given, the node's already-active reservations
        (excluding this deployment) are summed inside the SAME transaction and
        the reservation is REFUSED (returns False) if it would push the node
        over its physical GPU count — a capacity-checked reserve that, together
        with the caller's placement lock, prevents double-booking a node.
        """
        try:
            with session_scope(self.session_factory) as session:
                if capacity_gpus is not None:
                    already = session.scalar(
                        select(func.coalesce(func.sum(GpuReservationORM.gpu_count), 0)).where(
                            GpuReservationORM.status == "active",
                            GpuReservationORM.node_id == node_id,
                            GpuReservationORM.deployment_id != deployment_id,
                        )
                    ) or 0
                    if int(already) + int(gpu_count) > int(capacity_gpus):
                        return False
                row = session.scalar(
                    select(GpuReservationORM).where(GpuReservationORM.deployment_id == deployment_id)
                )
                if row is None:
                    row = GpuReservationORM(
                        reservation_id=f"resv:{deployment_id}",
                        deployment_id=deployment_id,
                    )
                row.hotkey = hotkey
                row.node_id = node_id
                row.gpu_count = int(gpu_count)
                row.status = "active"
                row.released_at = None
                if row.created_at is None:
                    row.created_at = datetime.now(UTC)
                session.add(row)
        except IntegrityError:
            # A concurrent caller inserted the same deployment_id row first —
            # the hold exists either way, so this is success, not an error.
            return True
        return True

    def release_gpu_reservation(self, deployment_id: str) -> bool:
        """Mark a deployment's active reservation released (idempotent).

        Sets status='released' + released_at rather than deleting the row, so
        the ledger keeps an audit trail. Returns True if a row was flipped
        (False if there was no active reservation to release).
        """
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(GpuReservationORM).where(
                    GpuReservationORM.deployment_id == deployment_id,
                    GpuReservationORM.status == "active",
                )
            )
            if row is None:
                return False
            row.status = "released"
            row.released_at = datetime.now(UTC)
            session.add(row)
            return True

    def release_orphaned_reservations(self) -> int:
        """Release any active reservation whose deployment no longer exists or
        has reached a terminal state. Backstop for code paths that destroy or
        terminate a deployment without releasing its hold (e.g. a crash between
        the two), so leaked holds can't permanently shrink schedulable capacity.
        Returns the number of reservations released."""
        terminal = {DeploymentState.TERMINATED.value, DeploymentState.FAILED.value}
        released = 0
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(GpuReservationORM).where(GpuReservationORM.status == "active")
            ).all()
            for row in rows:
                dep = session.get(DeploymentORM, row.deployment_id)
                if dep is None or dep.state in terminal:
                    row.status = "released"
                    row.released_at = datetime.now(UTC)
                    session.add(row)
                    released += 1
        return released

    def get_active_reservation(self, deployment_id: str) -> dict[str, Any] | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(GpuReservationORM).where(
                    GpuReservationORM.deployment_id == deployment_id,
                    GpuReservationORM.status == "active",
                )
            )
            if row is None:
                return None
            return {
                "deployment_id": row.deployment_id,
                "hotkey": row.hotkey,
                "node_id": row.node_id,
                "gpu_count": row.gpu_count,
                "status": row.status,
            }

    def reserved_gpus_by_node(self) -> dict[str, int]:
        """Sum of active reservation gpu_count grouped by node_id.

        This is the floor the scheduler trusts: the miner heartbeat may update
        reported availability, but committed reservations are reconstructed on
        every read from this table and subtracted from physical capacity.
        """
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(
                    GpuReservationORM.node_id,
                    func.coalesce(func.sum(GpuReservationORM.gpu_count), 0),
                )
                .where(GpuReservationORM.status == "active")
                .group_by(GpuReservationORM.node_id)
            ).all()
            return {node_id: int(total or 0) for node_id, total in rows}

    def reserved_gpus_for_node(self, node_id: str) -> int:
        with session_scope(self.session_factory) as session:
            total = session.scalar(
                select(func.coalesce(func.sum(GpuReservationORM.gpu_count), 0)).where(
                    GpuReservationORM.status == "active",
                    GpuReservationORM.node_id == node_id,
                )
            )
            return int(total or 0)

    def upsert_workload(self, workload: WorkloadSpec) -> WorkloadSpec:
        with session_scope(self.session_factory) as session:
            row = session.get(WorkloadORM, workload.workload_id) or WorkloadORM(workload_id=workload.workload_id)
            row.owner_user_id = workload.owner_user_id
            row.name = workload.name
            row.image = workload.image
            row.display_name = workload.display_name
            row.readme = workload.readme
            row.logo_uri = workload.logo_uri
            row.tags = workload.tags
            row.workload_alias = workload.workload_alias
            row.ingress_host = workload.ingress_host
            row.kind = workload.kind.value
            row.security_tier = workload.security_tier.value
            row.pricing_class = workload.pricing_class
            row.requirements = workload.requirements.model_dump(mode="json")
            row.runtime = workload.runtime.model_dump(mode="json")
            row.lifecycle = workload.lifecycle.model_dump(mode="json")
            row.public = workload.public
            row.metadata_json = workload.metadata
            row.created_at = workload.created_at
            session.add(row)
        return workload

    def get_workload(self, workload_id: str) -> WorkloadSpec | None:
        with session_scope(self.session_factory) as session:
            row = session.get(WorkloadORM, workload_id)
            return self._to_workload(row) if row else None

    def get_workloads(self, workload_ids: set[str] | list[str]) -> dict[str, WorkloadSpec]:
        """Several workloads by id in one query; ids not found are left out."""
        ids = {i for i in workload_ids if i}
        if not ids:
            return {}
        with session_scope(self.session_factory) as session:
            stmt = select(WorkloadORM).where(WorkloadORM.workload_id.in_(ids))
            rows = session.scalars(stmt).all()
            return {row.workload_id: self._to_workload(row) for row in rows}

    def find_workload_by_name(self, name: str) -> WorkloadSpec | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(select(WorkloadORM).where(WorkloadORM.name == name))
            return self._to_workload(row) if row else None

    def list_workloads_by_name(self, name: str, owner_user_id: str | None = None) -> list[WorkloadSpec]:
        """Every workload with this name (of one owner, when given), oldest
        first: names aren't unique (models deployed from the dashboard are
        named after their HF id)."""
        with session_scope(self.session_factory) as session:
            stmt = select(WorkloadORM).where(WorkloadORM.name == name)
            if owner_user_id is not None:
                stmt = stmt.where(WorkloadORM.owner_user_id == owner_user_id)
            rows = session.scalars(stmt.order_by(WorkloadORM.created_at)).all()
            return [self._to_workload(row) for row in rows]

    def find_workload_by_alias(self, alias: str) -> WorkloadSpec | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(select(WorkloadORM).where(WorkloadORM.workload_alias == alias))
            return self._to_workload(row) if row else None

    def find_workload_by_ingress_host(self, ingress_host: str) -> WorkloadSpec | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(select(WorkloadORM).where(WorkloadORM.ingress_host == ingress_host))
            return self._to_workload(row) if row else None

    def list_workloads(self) -> list[WorkloadSpec]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(WorkloadORM)).all()
            return [self._to_workload(row) for row in rows]

    def delete_workload(self, workload_id: str) -> WorkloadSpec | None:
        """Delete a workload and its deployment rows, KEEPING the history:
        usage_records and invocation records (the evidence behind a
        customer's charges), lease_history and deployment_events (what
        happened, when, on which machine), plus a last `deleted` event that
        holds the deployment row itself, so usage records and charges can still
        be traced to their deployment. None of these tables has a foreign key
        to deployments.
        Live deployments should be stopped first (GatewayService does)."""
        gpu_by_node = {n.node_id: n.gpu_model for n in self.list_nodes()}
        with session_scope(self.session_factory) as session:
            row = session.get(WorkloadORM, workload_id)
            if row is None:
                return None
            workload = self._to_workload(row)
            deployments = session.scalars(select(DeploymentORM).where(DeploymentORM.workload_id == workload_id)).all()
            now = datetime.now(UTC)
            for dep in deployments:
                dep_id = dep.deployment_id
                for la in session.scalars(select(LeaseAssignmentORM).where(LeaseAssignmentORM.deployment_id == dep_id)).all():
                    session.delete(la)
                for p in session.scalars(select(PlacementORM).where(PlacementORM.deployment_id == dep_id)).all():
                    session.delete(p)
                # Release the deployment's GPU reservation(s). Without this the
                # active hold survives the deployment row that owned it, so the
                # GPUs are subtracted from schedulable capacity forever (no
                # release path can fire once the deployment is gone).
                for resv in session.scalars(select(GpuReservationORM).where(GpuReservationORM.deployment_id == dep_id)).all():
                    session.delete(resv)
                session.add(DeploymentEventORM(
                    deployment_id=dep_id,
                    payload=_deleted_snapshot(dep, workload, gpu_by_node.get(dep.node_id), now),
                    observed_at=now,
                ))
                session.delete(dep)
            for share in session.scalars(select(WorkloadShareORM).where(WorkloadShareORM.workload_id == workload_id)).all():
                session.delete(share)
            session.delete(row)
            return workload

    def create_deployment(self, deployment: DeploymentRecord) -> DeploymentRecord:
        with session_scope(self.session_factory) as session:
            row = DeploymentORM(
                deployment_id=deployment.deployment_id,
                workload_id=deployment.workload_id,
                name=deployment.name,
                owner_user_id=deployment.owner_user_id,
                hotkey=deployment.hotkey,
                node_id=deployment.node_id,
                state=deployment.state.value,
                requested_instances=deployment.requested_instances,
                ready_instances=deployment.ready_instances,
                endpoint=deployment.endpoint,
                ssh_private_key=deployment.ssh_private_key,
                port_mappings=_serialize_port_mappings(deployment.port_mappings),
                ssh_host_keys=list(deployment.ssh_host_keys) or None,
                hourly_rate_cents=deployment.hourly_rate_cents,
                save_on_exhaustion=deployment.save_on_exhaustion,
                resume_on_topup=deployment.resume_on_topup,
                suspended_reason=deployment.suspended_reason,
                ready_at=deployment.ready_at,
                created_by_key_id=deployment.created_by_key_id,
                max_runtime_minutes=deployment.max_runtime_minutes,
                suspended_at=deployment.suspended_at,
                deployment_fee_usd=deployment.deployment_fee_usd,
                fee_acknowledged=deployment.fee_acknowledged,
                warmup_state=deployment.warmup_state,
                last_error=deployment.last_error,
                failure_class=deployment.failure_class,
                last_retry_reason=deployment.last_retry_reason,
                retry_count=deployment.retry_count,
                retry_exhausted=deployment.retry_exhausted,
                health_check_failures=deployment.health_check_failures,
                created_at=deployment.created_at,
                updated_at=deployment.updated_at,
            )
            session.add(row)
        return deployment

    def get_deployment(self, deployment_id: str) -> DeploymentRecord | None:
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id)
            return self._to_deployment(row) if row else None

    def get_deployments(self, deployment_ids: list[str]) -> dict[str, DeploymentRecord]:
        """Several deployments in one query, by id (missing ones left out)."""
        if not deployment_ids:
            return {}
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(DeploymentORM).where(DeploymentORM.deployment_id.in_(deployment_ids))).all()
            return {row.deployment_id: self._to_deployment(row) for row in rows}

    def update_deployment(self, deployment: DeploymentRecord, *, open_spell_at: datetime | None = None) -> DeploymentRecord:
        """Save the deployment. `open_spell_at`: it has just become READY, so
        its READY spell (billable_since, set_billable_since) starts then, in
        the same transaction as the state, so no meter tick sees it READY
        with the previous spell's clock."""
        with session_scope(self.session_factory) as session:
            # Locked: two saves at once must not both see the old state and
            # both record the change.
            row = session.get(DeploymentORM, deployment.deployment_id, with_for_update=True)
            previous_state = row.state if row is not None else None
            if row is None:
                row = DeploymentORM(deployment_id=deployment.deployment_id, workload_id=deployment.workload_id)
            row.owner_user_id = deployment.owner_user_id
            row.hotkey = deployment.hotkey
            row.name = deployment.name
            row.node_id = deployment.node_id
            row.state = deployment.state.value
            row.requested_instances = deployment.requested_instances
            row.ready_instances = deployment.ready_instances
            row.endpoint = deployment.endpoint
            row.ssh_private_key = deployment.ssh_private_key
            row.port_mappings = _serialize_port_mappings(deployment.port_mappings)
            row.ssh_host_keys = list(deployment.ssh_host_keys) or None
            row.hourly_rate_cents = deployment.hourly_rate_cents
            row.save_on_exhaustion = deployment.save_on_exhaustion
            row.resume_on_topup = deployment.resume_on_topup
            row.suspended_reason = deployment.suspended_reason
            row.ready_at = deployment.ready_at
            row.created_by_key_id = deployment.created_by_key_id
            row.max_runtime_minutes = deployment.max_runtime_minutes
            row.suspended_at = deployment.suspended_at
            row.deployment_fee_usd = deployment.deployment_fee_usd
            row.fee_acknowledged = deployment.fee_acknowledged
            row.warmup_state = deployment.warmup_state
            row.last_error = deployment.last_error
            row.failure_class = deployment.failure_class
            row.last_retry_reason = deployment.last_retry_reason
            row.retry_count = deployment.retry_count
            row.retry_exhausted = deployment.retry_exhausted
            row.health_check_failures = deployment.health_check_failures
            row.created_at = deployment.created_at
            row.updated_at = deployment.updated_at
            # Only on the change to READY, judged on the locked row: two READY
            # reports at once must not both open a spell (the second would
            # drop the first's ticks and charge a minute twice).
            if open_spell_at is not None and previous_state != "ready":
                _open_spell(row, open_spell_at)
            session.add(row)
            # Same transaction: the event exists exactly when the change does.
            add_event(session, deployment_event(row, previous_state))
        return deployment

    def list_deployments(self) -> list[DeploymentRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(DeploymentORM)).all()
            return [self._to_deployment(row) for row in rows]

    def list_deployments_page(
        self,
        *,
        owner_user_id: str | None,
        states: set[str] | None = None,
        limit: int = 100,
        after: tuple[datetime, str] | None = None,
    ) -> list[DeploymentRecord]:
        """At most `limit` deployments, newest first (created_at, then
        deployment_id, both descending), in `states` when given, owned by
        `owner_user_id` (None: everyone's, for admins), strictly after the
        (created_at, deployment_id) of the last row of the previous page. Keyset
        paging: rows created meanwhile sort before the cursor, so a walk
        through the pages sees every older row exactly once."""
        stmt = select(DeploymentORM)
        if owner_user_id is not None:
            stmt = stmt.where(DeploymentORM.owner_user_id == owner_user_id)
        if states:
            stmt = stmt.where(DeploymentORM.state.in_(sorted(states)))
        if after is not None:
            created, deployment_id = after
            stmt = stmt.where(or_(
                DeploymentORM.created_at < created,
                and_(DeploymentORM.created_at == created, DeploymentORM.deployment_id < deployment_id),
            ))
        stmt = stmt.order_by(DeploymentORM.created_at.desc(), DeploymentORM.deployment_id.desc()).limit(limit)
        with session_scope(self.session_factory) as session:
            return [self._to_deployment(row) for row in session.scalars(stmt).all()]

    def list_ready_deployments(self, workload_id: str) -> list[DeploymentRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(DeploymentORM).where(
                    DeploymentORM.workload_id == workload_id,
                    DeploymentORM.state == DeploymentState.READY.value,
                )
            ).all()
            return [self._to_deployment(row) for row in rows]

    def list_deployments_for_workload(self, workload_id: str) -> list[DeploymentRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(DeploymentORM).where(DeploymentORM.workload_id == workload_id)).all()
            return [self._to_deployment(row) for row in rows]

    def list_deployments_by_state(self, state: DeploymentState) -> list[DeploymentRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(DeploymentORM).where(DeploymentORM.state == state.value)
            ).all()
            return [self._to_deployment(row) for row in rows]

    def accrue_metering(
        self,
        deployment_id: str,
        *,
        add_mcents: int,
        billed_seconds: float = 0.0,
        at: datetime | None = None,
    ) -> tuple[int, int]:
        """Accumulate per-minute fractional-cent usage on the deployment row.

        Returns (whole_cents_to_debit, new_remainder_mcents). Only the
        whole-cent portion gets debited from the user; the remainder stays
        on the row for the next cycle so hourly totals converge exactly.
        `billed_seconds` (what `add_mcents` pays for) and `add_mcents` are
        added to the READY spell, accounted up to `at` (metered_until, which
        never moves back: a tick whose `now` was taken before the spell began
        leaves it at the start), for the settlement when it stops
        (settle_metering_spell).

        Atomic — a single SELECT FOR UPDATE / UPDATE inside one session so
        two concurrent metering cycles (shouldn't happen, but) can't both
        read and double-debit. A row that is no longer READY (stopped, and so
        settled, since the meter listed it) accrues nothing: (0, remainder).
        Returns (0, 0) if the deployment is missing.
        """
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is None:
                return 0, 0
            if row.state != DeploymentState.READY.value:
                return 0, row.metering_remainder_mcents or 0
            total = (row.metering_remainder_mcents or 0) + add_mcents
            whole_cents = total // 1000
            remainder = total - whole_cents * 1000
            row.metering_remainder_mcents = remainder
            row.spell_billed_seconds = (row.spell_billed_seconds or 0.0) + max(0.0, billed_seconds)
            row.spell_billed_mcents = (row.spell_billed_mcents or 0) + add_mcents
            row.metered_until = _later(row.metered_until, at or datetime.now(UTC))
            row.metered_silent = False
            session.add(row)
            return whole_cents, remainder

    def accrue_storage(self, deployment_id: str, *, add_mcents: int) -> int:
        """Accumulate per-minute SAVED-pod storage charge (millicents) on the
        deployment's storage_remainder_mcents accumulator; return the whole
        cents to debit. Mirrors accrue_metering — the sub-cent remainder is
        carried so the $1/day total converges exactly. No return-path is needed
        (storage debits go negative, so they never partially fail). Returns 0 if
        the deployment is missing."""
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is None:
                return 0
            total = (row.storage_remainder_mcents or 0) + add_mcents
            whole_cents = total // 1000
            row.storage_remainder_mcents = total - whole_cents * 1000
            session.add(row)
            return whole_cents

    def return_metering_mcents(self, deployment_id: str, *, mcents: int) -> int:
        """Carry undebited millicents back onto the deployment's accumulator.

        accrue_metering subtracts whole-cents from the remainder eagerly (and
        commits). If the matching user debit only partially succeeds (balance
        drained to its floor), the undebited whole-cents would otherwise be
        lost — pure free compute. This adds them back so that, after a top-up
        and resume, billing remains exact. Atomic SELECT FOR UPDATE += so a
        concurrent metering cycle can't clobber the accumulator. Returns the
        new remainder (or 0 if the deployment is missing).
        """
        if mcents <= 0:
            with session_scope(self.session_factory) as session:
                row = session.get(DeploymentORM, deployment_id)
                return (row.metering_remainder_mcents or 0) if row is not None else 0
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is None:
                return 0
            row.metering_remainder_mcents = (row.metering_remainder_mcents or 0) + mcents
            session.add(row)
            return row.metering_remainder_mcents

    def get_billable_since(self, deployment_id: str) -> datetime | None:
        """The time the hourly meter may charge from (see DeploymentORM.billable_since)."""
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id)
            if row is None or row.billable_since is None:
                return None
            since = row.billable_since
            return since if since.tzinfo else since.replace(tzinfo=UTC)

    def set_billable_since(self, deployment_id: str, at: datetime) -> None:
        """Start a READY spell at `at`: the meter charges from then, and the
        settlement when it stops (settle_metering_spell) counts from then."""
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is not None:
                _open_spell(row, at)
                session.add(row)

    def skip_metering(self, deployment_id: str, at: datetime) -> None:
        """A meter tick that charged nothing because the machine was silent:
        the spell is accounted up to `at` anyway, and marked silent, so the
        settlement never charges the silent time either, nor the time after
        this tick (the machine may come back and the rental stop before the
        next tick sees it). Opens a spell on a READY row that has none (one
        running since before spells existed)."""
        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is None or row.state != DeploymentState.READY.value:
                return
            if row.metered_until is None:
                row.spell_billed_seconds = 0.0
                row.spell_billed_mcents = 0
            row.metered_until = _later(row.metered_until, at)
            row.metered_silent = True
            session.add(row)

    def settle_metering_spell(
        self,
        deployment_id: str,
        *,
        ended_at: datetime,
        mcents_per_hour: int,
        charge_tail: bool,
        max_tail_seconds: float,
    ) -> dict | None:
        """Close the deployment's READY spell, once: what is still owed for it
        when it stops, by the rule "every started minute it was READY".

        The meter charged `spell_billed_seconds` of it (`spell_billed_mcents`).
        Add the seconds since its last tick (`metered_until` to `ended_at`, at
        most `max_tail_seconds`; none when `charge_tail` is False, the machine
        being silent, or when that tick was skipped as silent) and round up to
        started minutes: the
        spell owes those minutes at `mcents_per_hour`, less what the meter
        charged, plus the remainder carried on the row, rounded up to a whole
        cent. Counting from the rule rather than adding up the tail keeps the
        meter's per-tick rounding out of it.

        Under the row lock, and the spell is closed in the same transaction
        (metered_until NULL), so a repeated stop, a re-report or the reaper
        and the user stopping it together settle it exactly once. Returns
        None when there is no open spell, else {"cents": whole cents to
        debit, "billed_seconds": the spell's seconds, "minutes": started
        minutes, "extra_mcents": what the settlement added}. The cents are
        taken off the row's remainder here; the caller debits them and
        carries back any it couldn't (return_metering_mcents)."""
        import math

        with session_scope(self.session_factory) as session:
            row = session.get(DeploymentORM, deployment_id, with_for_update=True)
            if row is None or row.metered_until is None:
                return None
            metered_until, ended = _aware(row.metered_until), _aware(ended_at)
            tail = 0.0
            # Not after a silent tick: up to the next tick, it was silent.
            if charge_tail and not row.metered_silent:
                tail = min(max(0.0, (ended - metered_until).total_seconds()), max(0.0, max_tail_seconds))
            seconds = (row.spell_billed_seconds or 0.0) + tail
            # A millisecond of float noise (60.0004 s of monotonic deltas)
            # doesn't start another minute.
            minutes = math.ceil((seconds - 0.001) / 60) if seconds > 0.001 else 0
            owed = math.ceil(max(0, mcents_per_hour) * minutes / 60 - 1e-6) if minutes else 0
            extra_mcents = max(0, owed - (row.spell_billed_mcents or 0))
            total = (row.metering_remainder_mcents or 0) + extra_mcents
            cents = -(-total // 1000) if total > 0 else 0
            row.metering_remainder_mcents = 0 if total > 0 else total
            row.metered_until = None
            row.metered_silent = None
            row.spell_billed_seconds = None
            row.spell_billed_mcents = None
            session.add(row)
            return {"cents": int(cents), "billed_seconds": seconds, "minutes": minutes,
                    "extra_mcents": int(extra_mcents)}

    def list_unsettled_spells(self) -> list[tuple[str, datetime | None]]:
        """Deployments no longer READY whose READY spell was never settled (a
        path that stopped one without the settlement, or a crash in
        between): their ids, with when each row last changed."""
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(DeploymentORM.deployment_id, DeploymentORM.updated_at).where(
                    DeploymentORM.metered_until.is_not(None),
                    DeploymentORM.state != DeploymentState.READY.value,
                )
            ).all()
            return [(deployment_id, _aware(updated_at)) for deployment_id, updated_at in rows]

    def metering_pending(self, owner_user_id: str) -> list[dict]:
        """The owner's deployments with usage accrued but not yet debited:
        an open READY spell (accounted up to `metered_until`) or a carried
        remainder, on deployments that can still be charged (not ended), with
        what the meter's rate needs. One query on the indexed owner column."""
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(
                    DeploymentORM.deployment_id, DeploymentORM.state, DeploymentORM.owner_user_id,
                    DeploymentORM.workload_id, DeploymentORM.hotkey, DeploymentORM.node_id,
                    DeploymentORM.hourly_rate_cents, DeploymentORM.ready_instances, DeploymentORM.metered_until,
                    DeploymentORM.metered_silent, DeploymentORM.metering_remainder_mcents,
                ).where(
                    DeploymentORM.owner_user_id == owner_user_id,
                    DeploymentORM.state.not_in([DeploymentState.TERMINATED.value, DeploymentState.FAILED.value]),
                    or_(DeploymentORM.metered_until.is_not(None), DeploymentORM.metering_remainder_mcents != 0),
                )
            ).all()
            return [
                {
                    "deployment_id": r.deployment_id,
                    "state": r.state,
                    "owner_user_id": r.owner_user_id,
                    "workload_id": r.workload_id,
                    "hotkey": r.hotkey,
                    "node_id": r.node_id,
                    "hourly_rate_cents": r.hourly_rate_cents,
                    "ready_instances": r.ready_instances,
                    "metered_until": _aware(r.metered_until),
                    "metered_silent": bool(r.metered_silent),
                    "remainder_mcents": r.metering_remainder_mcents or 0,
                }
                for r in rows
            ]

    def heartbeats_seen(self, hotkeys: set[str]) -> dict[str, datetime | None]:
        """When each of these machines last reported (its heartbeat), in one
        query; hotkeys never heard from are left out."""
        if not hotkeys:
            return {}
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(HeartbeatORM.hotkey, HeartbeatORM.observed_at).where(HeartbeatORM.hotkey.in_(hotkeys))
            ).all()
            return {hotkey: _aware(seen) for hotkey, seen in rows}

    def nodes_seen(self, node_ids: set[str]) -> dict[str, datetime | None]:
        """When each of these nodes' inventory was last reported, in one
        query, without loading the inventories; unknown nodes are left out."""
        if not node_ids:
            return {}
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(NodeInventoryORM.node_id, NodeInventoryORM.observed_at).where(
                    NodeInventoryORM.node_id.in_(node_ids))
            ).all()
            return {node_id: _aware(seen) for node_id, seen in rows}

    def save_assignment(self, assignment: LeaseAssignment) -> LeaseAssignment:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(LeaseAssignmentORM).where(LeaseAssignmentORM.deployment_id == assignment.deployment_id)
            ) or LeaseAssignmentORM(assignment_id=assignment.assignment_id, deployment_id=assignment.deployment_id)
            row.workload_id = assignment.workload_id
            row.hotkey = assignment.hotkey
            row.node_id = assignment.node_id
            row.assigned_at = assignment.assigned_at
            row.expires_at = assignment.expires_at
            row.status = assignment.status
            session.add(row)
            session.add(
                LeaseHistoryORM(
                    event_id=LeaseHistoryRecord(
                        deployment_id=assignment.deployment_id,
                        workload_id=assignment.workload_id,
                        hotkey=assignment.hotkey,
                        node_id=assignment.node_id,
                        status=assignment.status,
                        observed_at=assignment.assigned_at,
                    ).event_id,
                    deployment_id=assignment.deployment_id,
                    workload_id=assignment.workload_id,
                    hotkey=assignment.hotkey,
                    node_id=assignment.node_id,
                    status=assignment.status,
                    reason=None,
                    observed_at=assignment.assigned_at,
                )
            )
            server_id = self._resolve_server_id(session, assignment.hotkey, assignment.node_id)
            session.add(
                PlacementORM(
                    placement_id=PlacementRecord(
                        deployment_id=assignment.deployment_id,
                        workload_id=assignment.workload_id,
                        hotkey=assignment.hotkey,
                        server_id=server_id,
                        node_id=assignment.node_id,
                        status=assignment.status,
                    ).placement_id,
                    deployment_id=assignment.deployment_id,
                    workload_id=assignment.workload_id,
                    hotkey=assignment.hotkey,
                    server_id=server_id,
                    node_id=assignment.node_id,
                    status=assignment.status,
                    reason=None,
                    created_at=assignment.assigned_at,
                    updated_at=assignment.assigned_at,
                )
            )
        return assignment

    def list_assignments(self, hotkey: str | None = None, statuses: list[str] | None = None) -> list[LeaseAssignment]:
        with session_scope(self.session_factory) as session:
            # Left-join the deployment so each lease carries its distributed-rank
            # role (deployments.multi_node). The miner learns what work to run
            # ONLY from its leases, so without this the node-agent never knows a
            # deployment is one rank of a distributed replica and silently starts
            # it as an ordinary single-node runtime.
            stmt = select(LeaseAssignmentORM, DeploymentORM.multi_node, DeploymentORM.name).join(
                DeploymentORM,
                DeploymentORM.deployment_id == LeaseAssignmentORM.deployment_id,
                isouter=True,
            )
            if hotkey:
                stmt = stmt.where(LeaseAssignmentORM.hotkey == hotkey)
            if statuses:
                stmt = stmt.where(LeaseAssignmentORM.status.in_(statuses))
            return [
                self._to_assignment(row, multi_node=multi_node, deployment_name=name)
                for row, multi_node, name in session.execute(stmt).all()
            ]

    def update_assignment_status(self, deployment_id: str, status: str, reason: str | None = None) -> LeaseAssignment | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(select(LeaseAssignmentORM).where(LeaseAssignmentORM.deployment_id == deployment_id))
            if row is None:
                return None
            row.status = status
            session.add(row)
            placement = session.scalar(
                select(PlacementORM)
                .where(PlacementORM.deployment_id == deployment_id)
                .order_by(PlacementORM.created_at.desc())
            )
            if placement is not None:
                placement.status = status
                placement.reason = reason
                placement.updated_at = datetime.now(UTC)
                session.add(placement)
            observed_at = datetime.now(UTC)
            session.add(
                LeaseHistoryORM(
                    event_id=LeaseHistoryRecord(
                        deployment_id=row.deployment_id,
                        workload_id=row.workload_id,
                        hotkey=row.hotkey,
                        node_id=row.node_id,
                        status=status,
                        reason=reason,
                        observed_at=observed_at,
                    ).event_id,
                    deployment_id=row.deployment_id,
                    workload_id=row.workload_id,
                    hotkey=row.hotkey,
                    node_id=row.node_id,
                    status=status,
                    reason=reason,
                    observed_at=observed_at,
                )
            )
            session.flush()
            session.refresh(row)
            return self._to_assignment(row)

    def update_placement_status(
        self,
        deployment_id: str,
        status: str,
        *,
        reason: str | None = None,
        increment_failure: bool = False,
        cooldown_until: datetime | None = None,
    ) -> PlacementRecord | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(PlacementORM)
                .where(PlacementORM.deployment_id == deployment_id)
                .order_by(PlacementORM.created_at.desc())
            )
            if row is None:
                return None
            row.status = status
            row.reason = reason
            if increment_failure:
                row.failure_count += 1
            if cooldown_until is not None:
                row.cooldown_until = cooldown_until
            row.updated_at = datetime.now(UTC)
            session.add(row)
            session.flush()
            session.refresh(row)
            return PlacementRecord(
                placement_id=row.placement_id,
                deployment_id=row.deployment_id,
                workload_id=row.workload_id,
                hotkey=row.hotkey,
                server_id=row.server_id,
                node_id=row.node_id,
                status=row.status,
                reason=row.reason,
                failure_count=row.failure_count,
                cooldown_until=row.cooldown_until,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )

    def add_usage_record(self, record: UsageRecord) -> UsageRecord:
        with session_scope(self.session_factory) as session:
            row = UsageRecordORM(
                deployment_id=record.deployment_id,
                workload_id=record.workload_id,
                hotkey=record.hotkey,
                request_count=record.request_count,
                streamed_request_count=record.streamed_request_count,
                stream_chunk_count=record.stream_chunk_count,
                compute_seconds=record.compute_seconds,
                latency_ms_p95=record.latency_ms_p95,
                occupancy_seconds=record.occupancy_seconds,
                measured_at=record.measured_at,
            )
            session.add(row)
        return record

    def add_invocation_record(self, record: InvocationRecord) -> InvocationRecord:
        with session_scope(self.session_factory) as session:
            row = InvocationRecordORM(
                invocation_id=record.invocation_id,
                request_id=record.request_id,
                deployment_id=record.deployment_id,
                workload_id=record.workload_id,
                hotkey=record.hotkey,
                model=record.model,
                api_key_id=record.api_key_id,
                routed_host=record.routed_host,
                resolution_basis=record.resolution_basis,
                routing_reason=record.routing_reason,
                stream=record.stream,
                status=record.status,
                error_class=record.error_class,
                latency_ms=record.latency_ms,
                message_count=record.message_count,
                created_at=record.created_at,
            )
            session.add(row)
        return record

    def list_usage_records(self) -> list[UsageRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(UsageRecordORM)).all()
            return [self._to_usage_record(row) for row in rows]

    def get_invocation_record(self, invocation_id: str) -> InvocationRecord | None:
        with session_scope(self.session_factory) as session:
            row = session.get(InvocationRecordORM, invocation_id)
            return self._to_invocation_record(row) if row is not None else None

    def list_invocation_records(self, limit: int | None = None) -> list[InvocationRecord]:
        with session_scope(self.session_factory) as session:
            stmt = select(InvocationRecordORM).order_by(InvocationRecordORM.created_at.desc())
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [self._to_invocation_record(row) for row in rows]

    def last_invocation_at(self, deployment_id: str) -> datetime | None:
        """Return the timestamp of the most recent invocation for a deployment,
        or None if the deployment has never been invoked. Used by the idle-kill
        loop to decide whether a private-endpoint inference deployment should
        be auto-suspended."""
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(InvocationRecordORM)
                .where(InvocationRecordORM.deployment_id == deployment_id)
                .order_by(InvocationRecordORM.created_at.desc())
                .limit(1)
            )
            return row.created_at if row is not None else None

    def add_deployment_event(self, event: DeploymentStatusUpdate) -> DeploymentStatusUpdate:
        with session_scope(self.session_factory) as session:
            row = DeploymentEventORM(
                deployment_id=event.deployment_id,
                payload=event.model_dump(mode="json"),
                observed_at=event.observed_at,
            )
            session.add(row)
        return event

    def list_deployment_events(self, deployment_id: str | None = None, *, limit: int = 500) -> list[dict]:
        """One deployment's events in order (all of them), or the newest
        `limit` across all deployments, oldest first. Ties on observed_at
        (or a node clock ahead of ours) fall back to insertion order."""
        with session_scope(self.session_factory) as session:
            stmt = select(DeploymentEventORM)
            if deployment_id:
                stmt = stmt.where(DeploymentEventORM.deployment_id == deployment_id).order_by(
                    DeploymentEventORM.observed_at.asc(), DeploymentEventORM.id.asc()
                )
                return [row.payload for row in session.scalars(stmt).all()]
            stmt = stmt.order_by(DeploymentEventORM.id.desc()).limit(limit)
            return [row.payload for row in reversed(session.scalars(stmt).all())]

    def list_servers(self) -> list[ServerRecord]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(ServerORM).order_by(ServerORM.observed_at.desc(), ServerORM.server_id.asc())).all()
            return [
                ServerRecord(
                    server_id=row.server_id,
                    hotkey=row.hotkey,
                    hostname=row.hostname,
                    api_base_url=row.api_base_url,
                    validator_url=row.validator_url,
                    observed_at=row.observed_at,
                )
                for row in rows
            ]

    def get_server_by_hotkey(self, hotkey: str) -> ServerRecord | None:
        """Return the most recently observed server for a given miner hotkey."""
        with session_scope(self.session_factory) as session:
            row = session.scalars(
                select(ServerORM)
                .where(ServerORM.hotkey == hotkey)
                .order_by(ServerORM.observed_at.desc())
                .limit(1)
            ).first()
            if row is None:
                return None
            return ServerRecord(
                server_id=row.server_id,
                hotkey=row.hotkey,
                hostname=row.hostname,
                api_base_url=row.api_base_url,
                validator_url=row.validator_url,
                observed_at=row.observed_at,
            )

    def node_api_base_url(self, node_id: str) -> str | None:
        """The agent API address a node reported with its capacity (None for
        nodes that don't send it yet)."""
        with session_scope(self.session_factory) as session:
            row = session.get(NodeInventoryORM, node_id)
            value = (row.payload or {}).get("api_base_url") if row is not None else None
            return value if isinstance(value, str) and value else None

    def list_nodes(self) -> list[NodeCapability]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(NodeInventoryORM).order_by(NodeInventoryORM.observed_at.desc())).all()
            return [NodeCapability(**row.payload) for row in rows]

    def list_builds(self) -> list[dict]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(BuildORM).order_by(BuildORM.created_at.desc())).all()
            return [
                {
                    "build_id": row.build_id,
                    "image": row.image,
                    "status": row.status,
                    "artifact_uri": row.artifact_uri,
                    "artifact_digest": row.artifact_digest,
                }
                for row in rows
            ]

    def list_capacity_history(self, limit: int | None = None) -> list[CapacityHistoryRecord]:
        with session_scope(self.session_factory) as session:
            stmt = select(CapacityHistoryORM).order_by(CapacityHistoryORM.observed_at.desc())
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [
                CapacityHistoryRecord(
                    history_id=row.history_id,
                    hotkey=row.hotkey,
                    server_id=row.server_id,
                    node_id=row.node_id,
                    available_gpus=row.available_gpus,
                    total_gpus=row.total_gpus,
                    observed_at=row.observed_at,
                )
                for row in rows
            ]

    def list_placements(self, limit: int | None = None) -> list[PlacementRecord]:
        with session_scope(self.session_factory) as session:
            stmt = select(PlacementORM).order_by(PlacementORM.updated_at.desc(), PlacementORM.created_at.desc())
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [
                PlacementRecord(
                    placement_id=row.placement_id,
                    deployment_id=row.deployment_id,
                    workload_id=row.workload_id,
                    hotkey=row.hotkey,
                    server_id=row.server_id,
                    node_id=row.node_id,
                    status=row.status,
                    reason=row.reason,
                    failure_count=row.failure_count,
                    cooldown_until=row.cooldown_until,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                )
                for row in rows
            ]

    def list_lease_history(self, limit: int | None = None) -> list[LeaseHistoryRecord]:
        with session_scope(self.session_factory) as session:
            stmt = select(LeaseHistoryORM).order_by(LeaseHistoryORM.observed_at.desc())
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [
                LeaseHistoryRecord(
                    event_id=row.event_id,
                    deployment_id=row.deployment_id,
                    workload_id=row.workload_id,
                    hotkey=row.hotkey,
                    node_id=row.node_id,
                    status=row.status,
                    reason=row.reason,
                    observed_at=row.observed_at,
                )
                for row in rows
            ]

    @staticmethod
    def _to_registration(row: MinerORM) -> MinerRegistration:
        return MinerRegistration(
            hotkey=row.hotkey,
            payout_address=row.payout_address,
            api_base_url=row.api_base_url,
            validator_url=row.validator_url,
            drained=row.drained,
            auth_secret=row.auth_secret,
            supported_workload_kinds=row.supported_workload_kinds,
        )

    @staticmethod
    def _to_heartbeat(row: HeartbeatORM) -> Heartbeat:
        return Heartbeat(
            hotkey=row.hotkey,
            healthy=row.healthy,
            active_deployments=row.active_deployments,
            active_leases=row.active_leases,
            observed_at=row.observed_at,
        )

    @staticmethod
    def _to_capacity(row: CapacityORM) -> CapacityUpdate:
        return CapacityUpdate(hotkey=row.hotkey, nodes=row.nodes, observed_at=row.observed_at)

    @staticmethod
    def _to_workload(row: WorkloadORM) -> WorkloadSpec:
        return WorkloadSpec(
            workload_id=row.workload_id,
            owner_user_id=row.owner_user_id,
            name=row.name,
            image=row.image,
            display_name=row.display_name,
            readme=row.readme,
            logo_uri=row.logo_uri,
            tags=row.tags or [],
            workload_alias=row.workload_alias,
            ingress_host=row.ingress_host,
            kind=row.kind,
            security_tier=row.security_tier,
            pricing_class=row.pricing_class,
            requirements=row.requirements,
            runtime=row.runtime,
            lifecycle=row.lifecycle or {},
            public=row.public,
            metadata=row.metadata_json or {},
            created_at=row.created_at,
        )

    @staticmethod
    def _to_deployment(row: DeploymentORM) -> DeploymentRecord:
        return DeploymentRecord(
            deployment_id=row.deployment_id,
            workload_id=row.workload_id,
            owner_user_id=row.owner_user_id,
            hotkey=row.hotkey,
            node_id=row.node_id,
            name=row.name,
            state=row.state,
            requested_instances=row.requested_instances,
            ready_instances=row.ready_instances,
            endpoint=row.endpoint,
            ssh_private_key=row.ssh_private_key,
            port_mappings=_deserialize_port_mappings(row.port_mappings),
            ssh_host_keys=row.ssh_host_keys or [],  # DeploymentRecord checks each one
            hourly_rate_cents=row.hourly_rate_cents if row.hourly_rate_cents is not None else 10,
            save_on_exhaustion=row.save_on_exhaustion if row.save_on_exhaustion is not None else True,
            resume_on_topup=bool(row.resume_on_topup),
            suspended_reason=row.suspended_reason,
            ready_at=row.ready_at,
            created_by_key_id=row.created_by_key_id,
            max_runtime_minutes=row.max_runtime_minutes,
            suspended_at=row.suspended_at,
            deployment_fee_usd=row.deployment_fee_usd,
            fee_acknowledged=row.fee_acknowledged,
            warmup_state=row.warmup_state,
            last_error=row.last_error,
            failure_class=row.failure_class,
            last_retry_reason=row.last_retry_reason,
            retry_count=row.retry_count,
            retry_exhausted=row.retry_exhausted,
            health_check_failures=row.health_check_failures,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _to_assignment(
        row: LeaseAssignmentORM, *, multi_node: dict | None = None, deployment_name: str | None = None
    ) -> LeaseAssignment:
        return LeaseAssignment(
            assignment_id=row.assignment_id,
            deployment_id=row.deployment_id,
            workload_id=row.workload_id,
            hotkey=row.hotkey,
            node_id=row.node_id,
            assigned_at=row.assigned_at,
            expires_at=row.expires_at,
            status=row.status,
            multi_node=multi_node if isinstance(multi_node, dict) else None,
            deployment_name=deployment_name,
        )

    @staticmethod
    def _to_usage_record(row: UsageRecordORM) -> UsageRecord:
        return UsageRecord(
            deployment_id=row.deployment_id,
            workload_id=row.workload_id,
            hotkey=row.hotkey,
            request_count=row.request_count,
            streamed_request_count=row.streamed_request_count,
            stream_chunk_count=row.stream_chunk_count,
            compute_seconds=row.compute_seconds,
            latency_ms_p95=row.latency_ms_p95,
            occupancy_seconds=row.occupancy_seconds,
            measured_at=row.measured_at,
        )

    @staticmethod
    def _to_invocation_record(row: InvocationRecordORM) -> InvocationRecord:
        return InvocationRecord(
            invocation_id=row.invocation_id,
            request_id=row.request_id,
            deployment_id=row.deployment_id,
            workload_id=row.workload_id,
            hotkey=row.hotkey,
            model=row.model,
            api_key_id=row.api_key_id,
            routed_host=row.routed_host,
            resolution_basis=row.resolution_basis,
            routing_reason=row.routing_reason,
            stream=row.stream,
            status=row.status,
            error_class=row.error_class,
            latency_ms=row.latency_ms,
            message_count=row.message_count,
            created_at=row.created_at,
        )

    @staticmethod
    def _normalize_node(hotkey: str, node: NodeCapability, observed_at: datetime) -> NodeCapability:
        server_id = node.server_id or f"{hotkey}-server"
        hostname = node.hostname or f"{server_id}.greencompute.local"
        return node.model_copy(
            update={"hotkey": hotkey, "server_id": server_id, "hostname": hostname, "observed_at": observed_at}
        )

    @staticmethod
    def _resolve_server_id(session: Session, hotkey: str, node_id: str) -> str | None:
        inventory = session.get(NodeInventoryORM, node_id)
        if inventory is not None:
            return inventory.server_id
        server = session.scalar(select(ServerORM).where(ServerORM.hotkey == hotkey))
        return server.server_id if server is not None else None
