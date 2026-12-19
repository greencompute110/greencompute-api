from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any
from collections import Counter
from datetime import UTC, datetime, timedelta

from greencompute_persistence import SubjectBus, WorkflowEventRepository, create_subject_bus, get_metrics_store
from greencompute_persistence.runtime import load_runtime_settings
from greencompute_protocol import (
    CapacityUpdate,
    DeploymentCreateRequest,
    DeploymentRecord,
    DeploymentState,
    DeploymentStatusUpdate,
    DeploymentUpdateRequest,
    Heartbeat,
    InvocationRecord,
    LeaseAssignment,
    MinerRegistration,
    NodeCapability,
    UsageRecord,
    WorkloadKind,
    WorkloadSpec,
)
from greencompute_control_plane.config import settings
from greencompute_control_plane.domain import metering
from greencompute_control_plane.domain.metering import UsageAggregator
from greencompute_control_plane.domain.scheduler import PlacementPolicy, effective_available_gpus, normalize_gpu_model
from greencompute_control_plane.domain.state import transition_state
from greencompute_control_plane.infrastructure.repository import ControlPlaneRepository

logger = logging.getLogger(__name__)
#: Serialize counting health failures (and the FAILED + replace that can
#: follow) per workload in this process; the gateway is the only process that
#: counts them. Per workload, so one model's failure (whose ops webhook can
#: take seconds) never holds up another's.
_HEALTH_FAILURE_LOCKS: dict[str, threading.Lock] = {}
_HEALTH_FAILURE_LOCKS_GUARD = threading.Lock()


def _health_failure_lock(workload_id: str) -> threading.Lock:
    with _HEALTH_FAILURE_LOCKS_GUARD:
        return _HEALTH_FAILURE_LOCKS.setdefault(workload_id, threading.Lock())


def _monotonic() -> float:
    return time.monotonic()


class _NoRoomYet(Exception):
    """No GPU free for a replacement yet: the worker tries again shortly."""


class CannotResumeInPlace(ValueError):
    """resume_deployment can't restart this deployment where it was: its
    placement is gone, its machine is no longer registered, or the machine has
    no room for its GPUs now. A ValueError like the others (the route's 409),
    told apart so a fleet can replace such a member instead of waiting on it."""


class MachineGone(CannotResumeInPlace):
    """Its placement is gone, or its machine is no longer registered: it can
    never restart where it was."""


class MachineFull(CannotResumeInPlace):
    """Its machine reports no room for its GPUs now. Often stale (the paused
    pod's own GPUs still counted until the machine stops it; a silent
    machine's last report never changes), so it may pass."""

# What a customer whose rental found no GPU should do next: the waitlist (a
# capacity alert) or the team, never a count of what is free.
NO_CAPACITY_NEXT_STEP = (
    "No GPU it fits on came free. Join the waitlist (on the rentals page, or POST "
    "/platform/capacity-alerts) to hear the moment one does, or write to support@green-compute.com "
    "for more capacity"
)


def _public_rental_families() -> list[str]:
    """GPU families customers may rent (GREENCOMPUTE_PUBLIC_RENTAL_GPU_FAMILIES):
    internal machines of other families stay out of every public answer."""
    return [
        f.strip().lower()
        for f in os.getenv("GREENCOMPUTE_PUBLIC_RENTAL_GPU_FAMILIES", "4090,5090").split(",")
        if f.strip()
    ]


class ControlPlaneService:
    def __init__(
        self,
        repository: ControlPlaneRepository | None = None,
        workflow_repository: WorkflowEventRepository | None = None,
        bus: SubjectBus | None = None,
    ) -> None:
        self.repository = repository or ControlPlaneRepository()
        self.workflow_repository = workflow_repository or WorkflowEventRepository(
            engine=self.repository.engine,
            session_factory=self.repository.session_factory,
        )
        runtime_settings = load_runtime_settings("greencompute-control-plane")
        self.runtime_settings = runtime_settings
        self.bus = bus or create_subject_bus(
            engine=self.workflow_repository.engine,
            session_factory=self.workflow_repository.session_factory,
            workflow_repository=self.workflow_repository,
            nats_url=runtime_settings.nats_url,
            transport=runtime_settings.bus_transport,
        )
        self.placement_policy = PlacementPolicy()
        # Serializes the read-reserved → choose-node → write-reservation section
        # of _assign_lease. The worker loop (event-loop thread) and the admin
        # /events/process route (threadpool) both schedule in this one process,
        # so without this two deployments could pass the same capacity snapshot
        # and double-book a node's GPUs. (Multi-replica would additionally need
        # a DB advisory lock; the capacity re-check in reserve_gpus is the
        # cross-process backstop.)
        self._placement_lock = threading.Lock()
        # Since when this side has been hearing machines: its first check with
        # a machine reporting, or the first one after a time when none did.
        # A machine's silence counts from here at the earliest, because before
        # it the silence may have been this side's own.
        self._hearing_since: datetime | None = None
        self._heard_none = False
        self.usage_aggregator = UsageAggregator()
        self.metrics = get_metrics_store("greencompute-control-plane")
        # deployment id -> when its last health failure was counted (monotonic),
        # for the spread-over-a-window rule (record_deployment_health_failure).
        # In memory: the gateway, one process, is the only one counting.
        self._health_counted_at: dict[str, float] = {}
        self._recovery_state: dict[str, object | None] = {
            "last_recovery_at": None,
            "last_recovery_error": None,
            "requeued_deliveries": 0,
            "resumed_subjects": {},
        }

    def register_miner(self, registration: MinerRegistration) -> MinerRegistration:
        return self.repository.upsert_miner(registration)

    def drain_miner(self, hotkey: str) -> MinerRegistration:
        miner = self.repository.set_miner_drained(hotkey, True)
        if miner is None:
            raise KeyError(f"miner not found: {hotkey}")
        self.metrics.increment("miner.drained")
        return miner

    def undrain_miner(self, hotkey: str) -> MinerRegistration:
        miner = self.repository.set_miner_drained(hotkey, False)
        if miner is None:
            raise KeyError(f"miner not found: {hotkey}")
        self.metrics.increment("miner.undrained")
        return miner

    @staticmethod
    def _not_ahead(observed_at: datetime | None) -> datetime | None:
        """A report's observed_at, never later than now. The miner sets it, and
        a report dated ahead would keep its machine looking alive (placed on,
        billed) long after it went silent. Naive times are taken as UTC."""
        if observed_at is None:
            return None
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=UTC)
        now = datetime.now(UTC)
        return now if observed_at > now else observed_at

    def record_heartbeat(self, heartbeat: Heartbeat) -> Heartbeat:
        observed_at = self._not_ahead(heartbeat.observed_at)
        if observed_at is not None and observed_at != heartbeat.observed_at:
            heartbeat = heartbeat.model_copy(update={"observed_at": observed_at})
        return self.repository.upsert_heartbeat(heartbeat)

    def update_capacity(self, update: CapacityUpdate) -> CapacityUpdate:
        """A miner's report of its machines. It is the only way a machine
        enters node_inventory, the on-demand evidence the validator's capacity
        audit reads (services/validator/src/greencompute_validator/
        infrastructure/capacity_evidence.py: listed_machines, load_evidence).

        Checked before it gets here: the request is signed by the miner hotkey
        (sr25519 over the body, nonce and timestamp; shared-secret signing is
        off by default) and, when whitelist_enabled, the hotkey is whitelisted.
        Checked here and in the repository: counts fit the protocol schema
        (gpu_count 1-16), VRAM is corrected to the known value for the model,
        a report dated ahead of now is stamped now, and a node_id another
        hotkey reported within node_inventory_timeout_seconds is left out.

        Not checked here: gpu_count and gpu_model are what the node agent
        sends from its settings (GREENCOMPUTE_GPU_COUNT /
        GREENCOMPUTE_GPU_MODEL); in its capacity report the agent uses
        nvidia-smi only to leave out GPUs busy with other processes. The
        validator's nonce-bearing inference canaries check that a miner's
        machines serve; they do not count GPUs. The per-epoch result is public
        at GET /validator/v1/capacity-audit and is recomputed by
        greencompute-audit."""
        observed_at = self._not_ahead(update.observed_at)
        if observed_at is not None and observed_at != update.observed_at:
            update = update.model_copy(update={"observed_at": observed_at})
        # Miners occasionally report the wrong VRAM because the operator set
        # GREENCOMPUTE_VRAM_GB_PER_GPU to a stale value on the miner host
        # (common case: a 5090 box keeps the old 24GB env from when it was a
        # 4090). Correct the VRAM server-side against the known-good table
        # in protocol so the UI never shows misleading numbers.
        from greencompute_protocol import canonical_vram_gb
        corrected = []
        for node in update.nodes:
            canonical = canonical_vram_gb(node.gpu_model, node.vram_gb_per_gpu)
            if canonical is not None and canonical != node.vram_gb_per_gpu:
                corrected.append(node.model_copy(update={"vram_gb_per_gpu": canonical}))
            else:
                corrected.append(node)
        update = update.model_copy(update={"nodes": corrected})
        return self.repository.upsert_capacity(update)

    def list_servers(self):
        return self.repository.list_servers()

    def get_server_by_hotkey(self, hotkey: str):
        return self.repository.get_server_by_hotkey(hotkey)

    def list_nodes(self):
        return self.repository.list_nodes()

    def prune_capacity_history(self, now: datetime | None = None) -> int:
        """Drop capacity history older than GREENCOMPUTE_CAPACITY_HISTORY_DAYS
        (default 7), one batch per call."""
        days = int(os.environ.get("GREENCOMPUTE_CAPACITY_HISTORY_DAYS") or 7)
        return self.repository.prune_capacity_history((now or datetime.now(UTC)) - timedelta(days=days))

    def list_capacity_history(self, limit: int | None = None):
        return self.repository.list_capacity_history(limit=limit)

    def list_placements(self, limit: int | None = None):
        return self.repository.list_placements(limit=limit)

    def list_lease_history(self, limit: int | None = None):
        return self.repository.list_lease_history(limit=limit)

    def upsert_workload(self, workload: WorkloadSpec) -> WorkloadSpec:
        return self.repository.upsert_workload(workload)

    def list_workloads(self) -> list[WorkloadSpec]:
        return self.repository.list_workloads()

    def find_workload_by_name(self, name: str) -> WorkloadSpec | None:
        return self.repository.find_workload_by_name(name)

    def find_workload_by_alias(self, alias: str) -> WorkloadSpec | None:
        return self.repository.find_workload_by_alias(alias)

    def find_workload_by_ingress_host(self, ingress_host: str) -> WorkloadSpec | None:
        return self.repository.find_workload_by_ingress_host(ingress_host)

    def create_deployment(self, request: DeploymentCreateRequest | dict) -> DeploymentRecord:
        owner_user_id = request.get("owner_user_id") if isinstance(request, dict) else None
        created_by_key_id = request.get("created_by_key_id") if isinstance(request, dict) else None
        # A replacement is never quoted above what its predecessor was charged.
        rate_cap = request.get("max_hourly_rate_cents") if isinstance(request, dict) else None
        payload = request if isinstance(request, DeploymentCreateRequest) else DeploymentCreateRequest(**request)
        workload = self.repository.get_workload(payload.workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {payload.workload_id}")
        deployment = DeploymentRecord(
            workload_id=payload.workload_id,
            name=payload.name,
            owner_user_id=owner_user_id,
            requested_instances=payload.requested_instances,
            save_on_exhaustion=payload.save_on_exhaustion,
            resume_on_topup=payload.resume_on_topup,
            max_runtime_minutes=payload.max_runtime_minutes,
            created_by_key_id=created_by_key_id,
            deployment_fee_usd=self._estimate_deployment_fee(workload, payload.requested_instances),
            fee_acknowledged=payload.accept_fee,
            hourly_rate_cents=self._quoted_hourly_rate_cents(workload, self.online_gpu_models()),
        )
        if rate_cap:
            deployment.hourly_rate_cents = min(deployment.hourly_rate_cents, rate_cap)
        self.repository.create_deployment(deployment)
        self.bus.publish(
            "deployment.requested",
            {
                "deployment_id": deployment.deployment_id,
                "workload_id": deployment.workload_id,
                "requested_instances": deployment.requested_instances,
            },
        )
        self.metrics.increment("deployment.requested")
        return deployment

    def _schedulable_nodes(
        self, deployment_id: str | None = None,
    ) -> tuple[list[NodeCapability], int, dict[str, list[str]]]:
        """The nodes the scheduler would consider right now: (nodes, how many
        are registered in all, why each of the others was skipped).

        One filter for placement AND for every "how many GPUs are free"
        answer (the public pool, `available_gpus` in pricing, the create-time
        check), so what we advertise can't drift from what can be placed: drained,
        unhealthy, stale and cooling-down nodes and committed reservations are
        left out of both.

        `deployment_id` scopes the cooldown check to that deployment's own
        failed placements. A deployment not created yet has none, so None
        skips the check.
        """
        all_nodes = self.repository.list_nodes()
        # One read each, not one per node: the public pool and the price list
        # run this on every request.
        miners = {m.hotkey: m for m in self.repository.list_miners()}
        heartbeats = {h.hotkey: h for h in self.repository.list_heartbeats()}
        servers = {srv.server_id: srv for srv in self.repository.list_servers()}
        nodes = []
        cooldown_only_nodes = []
        skip_reasons: dict[str, list[str]] = {}
        now_ts = datetime.now(UTC)
        for node in all_nodes:
            reasons: list[str] = []
            miner = miners.get(node.hotkey)
            if miner is not None and miner.drained:
                reasons.append("drained")
            heartbeat = heartbeats.get(node.hotkey)
            if heartbeat and not heartbeat.healthy:
                reasons.append("unhealthy")
            # Stale heartbeat — mirrors the age threshold `process_unhealthy_miners`
            # uses to kick deployments off a miner. If we don't also filter here,
            # the scheduler re-picks the same stale miner → requeued → re-picked
            # in a tight infinite loop.
            if heartbeat is not None:
                hb_ts = heartbeat.observed_at
                if hb_ts is not None:
                    if hb_ts.tzinfo is None:
                        hb_ts = hb_ts.replace(tzinfo=UTC)
                    if (now_ts - hb_ts).total_seconds() > settings.miner_heartbeat_timeout_seconds:
                        reasons.append("heartbeat_stale")
            else:
                reasons.append("heartbeat_missing")
            if self._is_node_stale(node):
                reasons.append("stale")
            server = servers.get(node.server_id) if node.server_id else None
            if server is not None and self._is_server_stale(server.observed_at, now=now_ts):
                reasons.append("server_stale")
            if deployment_id is not None and self._is_node_in_cooldown(node.node_id, deployment_id=deployment_id):
                reasons.append("cooldown")
            if reasons:
                skip_reasons[node.node_id] = reasons
                if reasons == ["cooldown"]:
                    cooldown_only_nodes.append(node)
                continue
            nodes.append(node)
        if not nodes and cooldown_only_nodes:
            logger.info(
                "all eligible nodes in cooldown for deployment %s, bypassing cooldown "
                "(cooldown only useful with multiple nodes)",
                deployment_id,
            )
            nodes = cooldown_only_nodes
        return nodes, len(all_nodes), skip_reasons

    def schedulable_capacity(self) -> list[tuple[NodeCapability, int]]:
        """Each node a new deployment could land on, with the GPUs the
        scheduler could hand out there this instant: the heartbeat's count
        capped by physical GPUs minus committed reservations, exactly as
        placement computes it."""
        return self._capacity_snapshot()[2]

    def _capacity_snapshot(
        self,
    ) -> tuple[list[NodeCapability], dict[str, int], list[tuple[NodeCapability, int]]]:
        nodes, _, _ = self._schedulable_nodes()
        reserved = self.repository.reserved_gpus_by_node()
        return nodes, reserved, [(node, max(0, effective_available_gpus(node, reserved))) for node in nodes]

    @staticmethod
    def _by_model(capacity: list[tuple[NodeCapability, int]]) -> dict[str, dict[str, int]]:
        """Per normalised GPU model: `available_gpus`, free in all,
        `max_gpus_per_deployment`, the most free together on one machine,
        which is what a multi-GPU rental actually needs, and `total_gpus`, the
        live fleet those come from (what "almost fully rented" is a share of).
        Internal: the public sees only domain.availability's state of these."""
        out: dict[str, dict[str, int]] = {}
        for node, free in capacity:
            entry = out.setdefault(
                normalize_gpu_model(node.gpu_model),
                {"available_gpus": 0, "max_gpus_per_deployment": 0, "total_gpus": 0},
            )
            entry["available_gpus"] += free
            entry["max_gpus_per_deployment"] = max(entry["max_gpus_per_deployment"], free)
            entry["total_gpus"] += node.gpu_count
        return out

    def capacity_by_model(self) -> dict[str, dict[str, int]]:
        """The numbers behind the public pool's and the price list's
        availability states (see domain.availability)."""
        return self._by_model(self.schedulable_capacity())

    def placement_preview(self, workload: WorkloadSpec) -> tuple[bool, dict[str, dict[str, int]]]:
        """Would the scheduler place `workload` if it were created this
        instant, and what is free per model, from ONE snapshot? The same
        ranking placement runs (GPU model, `gpu_count` free on one node, VRAM,
        CPU, memory) over the same nodes, net of reservations. Lets the gateway
        refuse a create at once, with numbers that match the refusal, instead
        of accepting it and failing it after ten retries. Two creates racing
        for the last GPU can both pass this; placement then takes one and
        retries the other, as before."""
        nodes, reserved, capacity = self._capacity_snapshot()
        can_place = bool(nodes) and bool(
            self.placement_policy.rank_nodes(workload, nodes, reserved_by_node=reserved)
        )
        return can_place, self._by_model(capacity)

    def online_gpu_models(self) -> list[str]:
        """Normalised GPU models (`rtx4090`) with at least one node the
        scheduler would use, within the public rental families: what
        `/platform/nodes/supported` lists, what a create may ask for, and what
        an unconstrained deployment is quoted on. A model that is online but
        has 0 free is "busy" (503); one that isn't online is "never" (400).
        The same node filter as every other answer here, so a drained or
        unhealthy miner is offline, not "rented, try again in a minute"."""
        families = _public_rental_families()
        nodes, _, _ = self._schedulable_nodes()
        live = {normalize_gpu_model(n.gpu_model) for n in nodes}
        return sorted(m for m in live if m and (not families or any(f in m for f in families)))

    def max_gpus_per_machine(self, gpu_models: list[str] | None = None) -> int | None:
        """The most GPUs any one registered machine of the public rental
        families has (of `gpu_models`, when any of those is registered): a
        rental or model runs on one machine, so it can never have more.
        Every registered machine counts, online or not, so a machine that is
        down for a while doesn't lower it. None when none is registered."""
        families = _public_rental_families()
        public = [
            n for n in self.repository.list_nodes()
            if (m := normalize_gpu_model(n.gpu_model)) and (not families or any(f in m for f in families))
        ]
        wanted = {normalize_gpu_model(m) for m in gpu_models or [] if m}
        matching = [n for n in public if normalize_gpu_model(n.gpu_model) in wanted]
        return max((n.gpu_count for n in matching or public), default=None)

    def _assign_lease(self, workload: WorkloadSpec, deployment_id: str) -> LeaseAssignment | None:
        nodes, total_nodes, skip_reasons = self._schedulable_nodes(deployment_id)
        if not nodes:
            logger.warning(
                "no eligible nodes for deployment %s (workload=%s kind=%s gpu=%d vram=%d): "
                "total_registered=%d skipped=%s",
                deployment_id,
                workload.workload_id,
                workload.kind.value,
                workload.requirements.gpu_count,
                workload.requirements.min_vram_gb_per_gpu,
                total_nodes,
                skip_reasons or "none registered",
            )
        else:
            logger.info(
                "scheduling deployment %s: %d eligible nodes out of %d total",
                deployment_id, len(nodes), total_nodes,
            )
        # Derive effective availability from the reservation ledger so
        # the miner heartbeat can't clobber the scheduler's committed holds. The
        # reservation sum (per node) is subtracted from physical capacity inside
        # the placement policy; the miner-reported available_gpus is only a
        # ceiling. reserved_by_node is read once here and passed through.
        # Derive effective availability from the reservation ledger and
        # commit the hold atomically. The read of reserved_gpus_by_node, the
        # placement decision, and the reserve_gpus write must not interleave with
        # another scheduling pass for the same node, or two deployments can pass
        # the same capacity snapshot and double-book the node's GPUs.
        with self._placement_lock:
            reserved_by_node = self.repository.reserved_gpus_by_node()
            assignment = self.placement_policy.assign_lease(
                workload, deployment_id, nodes, reserved_by_node=reserved_by_node
            )
            if assignment is None:
                logger.warning(
                    "scheduler returned no match for deployment %s among %d eligible nodes "
                    "(workload kind=%s gpu=%d vram=%d cpu=%d mem=%d)",
                    deployment_id, len(nodes), workload.kind.value,
                    workload.requirements.gpu_count,
                    workload.requirements.min_vram_gb_per_gpu,
                    workload.requirements.cpu_cores,
                    workload.requirements.memory_gb,
                )
                return None
            # The authoritative hold is a gpu_reservations row, NOT a mutation of
            # CapacityORM.available_gpus (which the next heartbeat would
            # overwrite). Record it at assign time, capacity-checked against the
            # chosen node's physical GPU count; it is released on
            # terminate/requeue/expire/suspend.
            chosen = next((n for n in nodes if n.node_id == assignment.node_id), None)
            capacity_gpus = chosen.gpu_count if chosen is not None else None
            reserved_ok = self.repository.reserve_gpus(
                deployment_id,
                assignment.hotkey,
                assignment.node_id,
                workload.requirements.gpu_count,
                capacity_gpus=capacity_gpus,
            )
            if not reserved_ok:
                logger.warning(
                    "reservation refused for deployment %s on node %s "
                    "(would exceed %s physical GPUs) — will retry next pass",
                    deployment_id, assignment.node_id, capacity_gpus,
                )
                return None
            self.repository.adjust_node_capacity(
                assignment.hotkey,
                assignment.node_id,
                -workload.requirements.gpu_count,
            )
        assignment.expires_at = datetime.now(UTC) + timedelta(seconds=settings.default_lease_ttl_seconds)
        return assignment

    def reclaim_orphaned_reservations(self) -> int:
        """Release GPU reservations whose deployment is gone or terminal. Run on
        the worker's ~60s cadence so any leaked hold self-corrects rather than
        permanently shrinking schedulable capacity."""
        released = self.repository.release_orphaned_reservations()
        if released:
            logger.info("reclaimed %d orphaned GPU reservation(s)", released)
            self.metrics.increment("scheduler.reservations.reclaimed", released)
        return released

    def list_leases(self, hotkey: str) -> list[LeaseAssignment]:
        # 'Suspended' leases are returned alongside the active ones so
        # the node-agent's reconcile keeps the lease VISIBLE and does NOT treat
        # it as a fleet-wide orphan to destroy (orphan teardown keys on lease
        # ABSENCE). The lease stays present but flagged 'suspended', which the
        # node-agent uses to docker-stop (not rm) the pod, preserving its
        # filesystem/volume/SSH for a one-click resume.
        return self.repository.list_assignments(
            hotkey, statuses=["assigned", "activating", "active", "suspended"]
        )

    def list_deployments(self) -> list[DeploymentRecord]:
        return self.repository.list_deployments()

    def update_deployment(self, deployment_id: str, request: DeploymentUpdateRequest) -> DeploymentRecord:
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        workload = self.repository.get_workload(deployment.workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {deployment.workload_id}")
        if request.requested_instances is not None:
            deployment.requested_instances = request.requested_instances
            deployment.deployment_fee_usd = self._estimate_deployment_fee(workload, deployment.requested_instances)
        if request.fee_acknowledged is not None:
            deployment.fee_acknowledged = request.fee_acknowledged
        if request.resume_on_topup is not None:
            deployment.resume_on_topup = request.resume_on_topup
        if request.name is not None:
            # "" clears it. A running pod keeps the name it started with; the
            # pod's next start (resume after a stop, or a move) uses the new one.
            deployment.name = request.name or None
        deployment.updated_at = datetime.now(UTC)
        return self.repository.update_deployment(deployment)

    def update_deployment_status(self, update: DeploymentStatusUpdate) -> DeploymentRecord:
        deployment = self.repository.get_deployment(update.deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {update.deployment_id}")
        if update.error:
            # The machine's text may quote the command it ran (`docker run -e
            # VAR=value …`): no secret or env value is stored or sent on.
            update = update.model_copy(update={"error": self._mask_workload_values(deployment, update.error)})
        # Terminal states (TERMINATED/FAILED) are absorbing. A miner that posts
        # a stale forward report (READY/STARTING/…) for a deployment the
        # control-plane already terminated/failed (orphan cleanup, scheduler
        # give-up, the give-up firing twice) is a benign race — swallow
        # it and return the existing row rather than mutating state, re-firing
        # bus events, or 500ing the miner. This covers BOTH an equal terminal
        # re-report (FAILED→FAILED) and an illegal forward jump out of a
        # terminal state (TERMINATED→READY). Genuinely illegal transitions FROM
        # a live (non-terminal) state still raise InvalidDeploymentTransition,
        # which the route surfaces as 409.
        if deployment.state in {DeploymentState.TERMINATED, DeploymentState.FAILED}:
            if update.state != deployment.state:
                logger.info(
                    "Ignoring late %s report for %s already in terminal state %s",
                    update.state.value,
                    deployment.deployment_id,
                    deployment.state.value,
                )
            return deployment
        # transition_state no-ops on equal (so a live-state re-report still
        # applies endpoint/ready_instances/port-mapping updates below) and
        # raises on a disallowed live→X transition.
        became_ready = update.state == DeploymentState.READY and deployment.state != DeploymentState.READY
        # Leaving READY ends a spell the settlement charges (as it was: its
        # rate, instances and machine, before this update changes them).
        left_ready = deployment.state == DeploymentState.READY and update.state != DeploymentState.READY
        was_ready = deployment.model_copy() if left_ready else None
        deployment.state = transition_state(deployment.state, update.state)
        deployment.ready_instances = update.ready_instances if update.state == DeploymentState.READY else 0
        deployment.endpoint = update.endpoint or deployment.endpoint
        if update.ssh_private_key:
            deployment.ssh_private_key = update.ssh_private_key
        if update.port_mappings is not None:
            deployment.port_mappings = update.port_mappings
        # Sent with a pod's ready report; None (other reports, older
        # machines) keeps the keys of the container that is still running.
        if update.ssh_host_keys is not None:
            deployment.ssh_host_keys = update.ssh_host_keys
        # A machine re-reporting SUSPENDED (it stopped the container the meter
        # told it to) carries no text: keep the reason the customer was given.
        if not (update.state == DeploymentState.SUSPENDED and update.error is None and deployment.last_error):
            deployment.last_error = update.error
        deployment.failure_class = self._classify_deployment_failure(update.error, update.state, deployment.failure_class)
        if update.state == DeploymentState.READY:
            deployment.health_check_failures = 0
            deployment.retry_exhausted = False
            deployment.warmup_state = "ready"
            if deployment.ready_at is None:
                deployment.ready_at = datetime.now(UTC)
        elif update.state in {DeploymentState.PULLING, DeploymentState.STARTING}:
            deployment.warmup_state = "warming"
        elif update.state in {DeploymentState.FAILED, DeploymentState.TERMINATED}:
            deployment.warmup_state = "stopped"
        deployment.updated_at = update.observed_at
        # Credit-exhaustion lifecycle: stamp the suspend clock the first time a
        # pod enters SUSPENDED (drives storage accrual + the delete reaper), and
        # clear it when the pod returns to a live state (resume) so the clock
        # doesn't carry over. A re-report of SUSPENDED never resets the clock.
        if update.state == DeploymentState.SUSPENDED:
            if deployment.suspended_at is None:
                deployment.suspended_at = update.observed_at
            # Why, for code (auto-resume acts on "balance"); a re-report without
            # a reason keeps the one already stamped.
            if update.suspended_reason:
                deployment.suspended_reason = update.suspended_reason
        elif update.state in {
            DeploymentState.PULLING,
            DeploymentState.STARTING,
            DeploymentState.READY,
        }:
            deployment.suspended_at = None
            deployment.suspended_reason = None
        self.repository.add_deployment_event(update)
        assignment_status = {
            DeploymentState.PULLING: "activating",
            DeploymentState.STARTING: "activating",
            DeploymentState.READY: "active",
            # A SUSPENDED deployment flips its lease to the new
            # 'suspended' value so the node-agent (which reads lease.status)
            # docker-stops the pod. list_leases STILL returns 'suspended' leases
            # so reconcile does NOT treat them as fleet-wide orphans and destroy
            # the container — this is what makes suspend pod-safe + resumable.
            DeploymentState.SUSPENDED: "suspended",
            DeploymentState.FAILED: "failed",
            DeploymentState.TERMINATED: "terminated",
        }.get(update.state)
        if assignment_status is not None:
            self.repository.update_assignment_status(update.deployment_id, assignment_status, reason=update.error)
        # A deployment that leaves the running pool releases
        # its authoritative GPU hold so the freed GPUs become schedulable for
        # paying workloads. SUSPENDED frees them (resume re-acquires); terminal
        # states free them permanently. This is the ONLY place a suspend frees a
        # reservation, and it fires strictly when the state-write happens — it
        # never retroactively releases anything not transitioning here.
        if update.state in {
            DeploymentState.SUSPENDED,
            DeploymentState.FAILED,
            DeploymentState.TERMINATED,
        }:
            self.repository.release_gpu_reservation(update.deployment_id)
        # Becoming READY starts the spell the hourly meter charges, in the
        # same transaction: not for time spent starting, nor (after a resume)
        # for the time it was paused.
        saved = self.repository.update_deployment(
            deployment, open_spell_at=datetime.now(UTC) if became_ready else None,
        )
        if was_ready is not None:
            # After the save: a meter tick from now on sees it isn't READY and
            # accrues nothing, so the settlement is the spell's last charge.
            self.settle_ready_spell(was_ready)
        subject = {
            DeploymentState.READY: "deployment.ready",
            DeploymentState.SUSPENDED: "deployment.suspended",
            DeploymentState.FAILED: "deployment.failed",
            DeploymentState.TERMINATED: "deployment.terminated",
        }.get(update.state, "deployment.status.updated")
        self.bus.publish(
            subject,
            {
                "deployment_id": saved.deployment_id,
                "state": saved.state.value,
                "hotkey": saved.hotkey,
                "endpoint": saved.endpoint,
                "error": saved.last_error,
            },
        )
        self.metrics.increment(f"deployment.state.{saved.state.value}")
        self._dispatch_ops_notification(saved, update.state)
        return saved

    def _mask_workload_values(self, deployment: DeploymentRecord, text: str) -> str:
        """`text` without the values the deployment's workload hands its
        machine (its secrets, env values, HF token) or any `-e VAR=value`."""
        from greencompute_persistence.user_secrets import mask_values, workload_values

        values: list[str] = []
        try:
            workload = self.repository.get_workload(deployment.workload_id)
            if workload is not None:
                values = workload_values(workload, self.repository.session_factory)
        except Exception:  # noqa: BLE001 - the -e patterns are still masked
            logger.warning("could not load workload %s to mask its values", deployment.workload_id, exc_info=True)
        return mask_values(text, values) or text

    def _dispatch_ops_notification(
        self, deployment: DeploymentRecord, state: DeploymentState
    ) -> None:
        """Fire ops webhook for big rentals coming online + deployment failures.

        Lives in control-plane (rather than gateway) because that's where the
        state-transition truth lives. Wrapped in try/except so a webhook hiccup
        can never block the state transition.
        """
        try:
            from greencompute_gateway.infrastructure.notifications import (
                notify_big_rental,
                notify_deployment_failure,
            )
        except ImportError:
            # Gateway module isn't on the path in some test setups — skip.
            return
        try:
            if state == DeploymentState.READY:
                workload = self.repository.get_workload(deployment.workload_id)
                gpu_count = (
                    workload.requirements.gpu_count if workload is not None else 0
                ) * max(deployment.ready_instances or deployment.requested_instances, 1)
                notify_big_rental(
                    deployment_id=deployment.deployment_id,
                    hotkey=deployment.hotkey,
                    gpu_count=gpu_count,
                    endpoint=deployment.endpoint,
                )
            elif state == DeploymentState.FAILED:
                notify_deployment_failure(
                    deployment_id=deployment.deployment_id,
                    hotkey=deployment.hotkey,
                    error=deployment.last_error,
                )
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "ops notification failed for %s", deployment.deployment_id
            )

    @staticmethod
    def _estimate_deployment_fee(workload: WorkloadSpec, requested_instances: int) -> float:
        # There is no deployment fee. This used to return `0.1 * gpu_count * 3`
        # -- three hours at the retired flat $0.10/hr -- and the result was shown
        # on every deployment as `deployment_fee_usd: 0.3` while nothing ever
        # debited it. An agent reading the API budgets from that number, so a
        # phantom charge is a real bug. Kept as a method (returning 0) so the
        # field stays in the schema for existing clients.
        del workload, requested_instances
        return 0.0

    @staticmethod
    def _quoted_hourly_rate_cents(workload: WorkloadSpec, live_models: list[str] | None = None) -> int:
        """Per-GPU-hour rate to show from the moment a deployment is created.

        Placement is asynchronous, so the exact card isn't known yet. Previously
        the record carried the model default of 10 cents until placement locked
        the real rate (40 for a 4090), so the creation response said $0.10/hr and
        the bill said $0.40/hr. Quote the most this deployment can cost instead:

          * one allowed GPU model  -> exactly its rate (the common case);
          * several allowed models -> the highest of them;
          * no constraint          -> the highest rate among GPUs a live node has.

        Placement still overwrites this with the exact rate of the card granted,
        which can only be equal or lower. It matches the balance pre-check in
        the gateway, so the quote and the 402 threshold agree.
        """
        from greencompute_protocol import GPU_RATE_CENTS_PER_HOUR, rate_for_gpu

        allowed = workload.requirements.supported_gpu_models or []
        if allowed:
            return max(rate_for_gpu(m) for m in allowed)
        # Unconstrained: the priciest card that can actually be placed now,
        # not the priciest in the table (that quoted a 5090 nobody could get).
        if live_models:
            return max(rate_for_gpu(m) for m in live_models)
        return max(GPU_RATE_CENTS_PER_HOUR.values())

    def list_ready_deployments(self, workload_id: str) -> list[DeploymentRecord]:
        routable: list[DeploymentRecord] = []
        for deployment in self.repository.list_ready_deployments(workload_id):
            if deployment.node_id is None:
                continue
            node = self._find_node(deployment.node_id)
            if node is None or self._is_node_stale(node):
                continue
            heartbeat = self.repository.get_heartbeat(deployment.hotkey or "")
            if heartbeat is not None and not heartbeat.healthy:
                continue
            routable.append(deployment)
        return sorted(routable, key=lambda item: item.updated_at, reverse=True)

    def servable_workload_ids(self) -> set[str]:
        """Workloads with a deployment list_ready_deployments would route to
        (READY, on a node that reports, whose miner isn't unhealthy): the
        same filter, with three queries for all of them, not two per
        deployment."""
        nodes = {node.node_id: node for node in self.repository.list_nodes()}
        unhealthy = {hb.hotkey for hb in self.repository.list_heartbeats() if not hb.healthy}
        servable: set[str] = set()
        for deployment in self.repository.list_deployments_by_state(DeploymentState.READY):
            node = nodes.get(deployment.node_id) if deployment.node_id else None
            if node is None or self._is_node_stale(node) or (deployment.hotkey or "") in unhealthy:
                continue
            servable.add(deployment.workload_id)
        return servable

    def resolve_ready_deployment(self, workload_id: str) -> DeploymentRecord | None:
        ready = self.list_ready_deployments(workload_id)
        return ready[0] if ready else None

    def record_deployment_health_failure(self, deployment_id: str, error: str) -> DeploymentRecord:
        found = self.repository.get_deployment(deployment_id)
        if found is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        # One at a time per model: two requests failing together must not
        # both take it to FAILED and each replace it (two replicas of a
        # private model, both billed by the hour).
        with _health_failure_lock(found.workload_id):
            deployment = self.repository.get_deployment(deployment_id)
            if deployment is None:
                raise KeyError(f"deployment not found: {deployment_id}")
            was_ready = deployment.state == DeploymentState.READY
            if not self._counts_now(deployment):
                # Within the window of the failure counted last: the same
                # moment's trouble, however many requests saw it.
                self.metrics.increment("deployment.health.failed_within_window")
                return deployment
            deployment.health_check_failures += 1
            deployment.last_error = error
            deployment.failure_class = "health_check_failure"
            deployment.updated_at = datetime.now(UTC)
            if deployment.health_check_failures >= settings.deployment_health_failure_threshold:
                self.repository.update_deployment(deployment)
                failed = self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment_id,
                        state=DeploymentState.FAILED,
                        error=error,
                        observed_at=deployment.updated_at,
                    )
                )
                self._health_counted_at.pop(deployment_id, None)
                if was_ready and failed.state == DeploymentState.FAILED:
                    # It failed its health checks, whatever the error's words
                    # (update_deployment_status classifies by text).
                    failed.failure_class = "health_check_failure"
                    failed = self.repository.update_deployment(failed)
                    self._request_replacement(failed)
                return failed
            self.metrics.increment("deployment.health.failed")
            return self.repository.update_deployment(deployment)

    def _counts_now(self, deployment: DeploymentRecord) -> bool:
        """Whether a health failure now counts toward FAILED, and if so
        stamp it. At most one counts per window / (threshold - 1) seconds,
        so the threshold's failures span the whole window."""
        counted_at = getattr(self, "_health_counted_at", None)
        if counted_at is None:
            counted_at = self._health_counted_at = {}
        threshold = settings.deployment_health_failure_threshold
        window = settings.deployment_health_failure_window_seconds
        interval = window / (threshold - 1) if threshold > 1 else 0.0
        now = _monotonic()
        last = counted_at.get(deployment.deployment_id)
        if last is None and deployment.health_check_failures > 0 and interval:
            # Counted before this process started: when isn't known, so the
            # streak starts over from here.
            deployment.health_check_failures = 0
        elif last is not None and deployment.health_check_failures > 0 and now - last < interval:
            return False
        counted_at[deployment.deployment_id] = now
        return True

    _LIVE_STATES = frozenset({
        DeploymentState.PENDING, DeploymentState.SCHEDULED, DeploymentState.PULLING, DeploymentState.STARTING,
        DeploymentState.READY, DeploymentState.DRAINING,
    })

    def _request_replacement(self, failed: DeploymentRecord) -> None:
        """Ask the control-plane worker to replace a private model that just
        FAILED its health checks. Only the cheap checks run here, in the
        request that failed it; the real ones (and the new deployment) run
        off it (replace_failed_private_model), and nothing here may fail the
        caller's request."""
        try:
            if settings.private_model_auto_replace_per_hour <= 0 or failed.ready_at is None or not failed.owner_user_id:
                return
            workload = self.repository.get_workload(failed.workload_id)
            if workload is None or not self.is_private_model(failed, workload):
                return
            self.bus.publish("deployment.replacement_requested", {
                "deployment_id": failed.deployment_id, "workload_id": failed.workload_id,
            })
        except Exception:  # noqa: BLE001 - a missed replacement leaves it failed, as before
            logger.exception("couldn't ask for a replacement of %s", failed.deployment_id)

    #: Tries at placing a replacement before telling its owner there is no
    #: room: the failed container's GPU is only reported free once its machine
    #: has removed it, a reconcile or two later.
    _REPLACE_ATTEMPTS = 5

    def _process_replacement_request(self, event) -> DeploymentRecord | None:
        deployment_id = str(event.payload.get("deployment_id"))
        try:
            result = self.replace_failed_private_model(
                deployment_id, final_attempt=event.attempts >= self._REPLACE_ATTEMPTS)
        except _NoRoomYet:
            self.bus.mark_failed(event.delivery_id, "no GPU free for the replacement yet", retryable=True,
                                 retry_after_seconds=30.0)
            return None
        self.bus.mark_completed(event.delivery_id)
        return result

    def _note_replacement_given_up(self, event, exc: BaseException) -> None:
        """Its owner reads last_error: say the automatic restart was given up."""
        try:
            failed = self.repository.get_deployment(str(event.payload.get("deployment_id")))
            if failed is not None and failed.state == DeploymentState.FAILED:
                self._note_not_replaced(failed, f"making its replacement failed {event.attempts} times")
        except Exception:  # noqa: BLE001
            logger.exception("couldn't note the given-up replacement of %s", event.payload)

    def replace_failed_private_model(self, deployment_id: str, *, final_attempt: bool = True) -> DeploymentRecord | None:
        """Redeploy a customer's own model that was serving and then FAILED
        its health checks (its model server crashed, its machine went away),
        instead of leaving it failed until its owner notices and redeploys.
        Run by the control-plane worker. A new deployment of the same
        workload goes through normal placement: a fresh container, on the
        same machine or another, with the model's address, name and id
        unchanged. Shared catalog models are Flux's.

        Only when a deploy by its owner would be allowed now, checked for the
        account (the key that started it may be gone): not blocked, an hour
        of it in credit, under the account's limits (rentals at once, spend
        per 24 hours, a new account's), and a GPU it fits on free. And not
        when: the model never served (a start problem would only fail
        again); it failed this way more than private_model_auto_replace_per_hour
        times in the last hour (it keeps crashing: its owner should look);
        another of its deployments is live (no second replica, billed twice);
        its runtime cap is used up (the replacement gets what is left of it).
        Whenever it isn't replaced for a reason its owner can act on,
        `last_error` says why. Returns the failed deployment, or None."""
        failed = self.repository.get_deployment(deployment_id)
        limit = settings.private_model_auto_replace_per_hour
        if failed is None or failed.state != DeploymentState.FAILED:
            return None
        if limit <= 0 or failed.ready_at is None or not failed.owner_user_id:
            return None
        workload = self.repository.get_workload(failed.workload_id)
        if workload is None or not self.is_private_model(failed, workload):
            return None
        with _health_failure_lock(failed.workload_id):
            return self._replace_locked(failed, workload, limit, final_attempt)

    def _replace_locked(
        self, failed: DeploymentRecord, workload: WorkloadSpec, limit: int, final_attempt: bool,
    ) -> DeploymentRecord | None:
        now = datetime.now(UTC)
        siblings = self.repository.list_deployments_for_workload(workload.workload_id)
        if any(d.deployment_id != failed.deployment_id and d.state in self._LIVE_STATES for d in siblings):
            return None
        recent = [
            d for d in siblings
            if d.state == DeploymentState.FAILED and d.failure_class == "health_check_failure" and d.ready_at
            and (now - self._ensure_utc(d.updated_at)) <= timedelta(hours=1)
        ]
        if len(recent) > limit:
            return self._note_not_replaced(failed, f"it failed {len(recent)} times in the last hour")
        remaining_minutes = None
        if failed.max_runtime_minutes:
            ran_minutes = (now - self._ensure_utc(failed.ready_at)).total_seconds() / 60
            remaining_minutes = int(failed.max_runtime_minutes - ran_minutes)
            if remaining_minutes < 1:
                return None  # its runtime cap is used up: it would have stopped now anyway
        hourly_cents = (failed.hourly_rate_cents or 10) * ((workload.requirements.gpu_count if workload else 1) or 1)
        owner = failed.owner_user_id
        try:
            from greencompute_gateway.application.sanctions import account_blocked
            from greencompute_persistence import session_scope
            from greencompute_persistence.key_limits import NEW_ACCOUNT, account_room
            from greencompute_persistence.orm import UserORM

            if account_blocked(self.repository.session_factory, owner):
                return self._note_not_replaced(failed, "the account can't start rentals")
            with session_scope(self.repository.session_factory) as session:
                user = session.get(UserORM, owner)
                balance = user.balance_credits if user is not None else 0
            why, source, _numbers = account_room(self.repository.session_factory, owner)
            can_place, _capacity = self.placement_preview(workload)
        except Exception:  # noqa: BLE001 - can't check: leave it failed, as before
            logger.exception("auto-replace of %s: couldn't check the owner's account", failed.deployment_id)
            return self._note_not_replaced(failed, "its account couldn't be checked")
        if balance < hourly_cents:
            return self._note_not_replaced(failed, "the balance doesn't cover an hour of it")
        if why == "active":
            limit_name = "a new account's" if source == NEW_ACCOUNT else "the account's"
            return self._note_not_replaced(failed, f"{limit_name} limit on rentals at once is reached")
        if why == "spend":
            limit_name = "a new account's" if source == NEW_ACCOUNT else "the account's"
            return self._note_not_replaced(failed, f"{limit_name} spend limit for 24 hours is reached")
        if not can_place:
            if not final_attempt:
                raise _NoRoomYet()
            return self._note_not_replaced(failed, "no GPU it fits on is free right now")
        replacement = self.create_deployment({
            "workload_id": failed.workload_id,
            "name": failed.name,
            "requested_instances": failed.requested_instances,
            "save_on_exhaustion": failed.save_on_exhaustion,
            "resume_on_topup": failed.resume_on_topup,
            "max_runtime_minutes": remaining_minutes,
            "owner_user_id": failed.owner_user_id,
            "created_by_key_id": failed.created_by_key_id,
            # Never dearer than what its owner was paying (placement only lowers it).
            "max_hourly_rate_cents": failed.hourly_rate_cents,
        })
        failed.last_error = (
            f"{failed.last_error or 'failed its health checks'}. "
            f"Restarted automatically as deployment {replacement.deployment_id}."
        )
        self.metrics.increment("deployment.private_model.auto_replaced")
        logger.warning("private model %s failed its health checks; replaced %s with %s",
                       workload.workload_id, failed.deployment_id, replacement.deployment_id)
        self.bus.publish("deployment.replaced", {
            "deployment_id": failed.deployment_id,
            "replacement_deployment_id": replacement.deployment_id,
            "workload_id": failed.workload_id,
        })
        return self.repository.update_deployment(failed)

    def _note_not_replaced(self, failed: DeploymentRecord, why: str) -> DeploymentRecord:
        logger.info("private model deployment %s not replaced: %s", failed.deployment_id, why)
        failed.last_error = f"{failed.last_error or 'failed its health checks'}. Not restarted automatically: {why}."
        self.metrics.increment("deployment.private_model.not_replaced")
        return self.repository.update_deployment(failed)

    def clear_deployment_health_failures(self, deployment_id: str) -> DeploymentRecord:
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        getattr(self, "_health_counted_at", {}).pop(deployment_id, None)  # a success ends the streak
        if deployment.health_check_failures == 0 and deployment.last_error is None:
            return deployment
        deployment.health_check_failures = 0
        deployment.last_error = None
        deployment.updated_at = datetime.now(UTC)
        self.metrics.increment("deployment.health.recovered")
        return self.repository.update_deployment(deployment)

    def record_usage(self, record: UsageRecord) -> UsageRecord:
        self.bus.publish(
            "usage.recorded",
            record.model_dump(mode="json"),
        )
        self.metrics.increment("usage.queued")
        return record

    def recovery_status(self) -> dict[str, object | None]:
        return dict(self._recovery_state)

    def recover_inflight_events(
        self, stale_after_seconds: float | None = None
    ) -> dict[str, object | None]:
        """Requeue deliveries stuck in 'processing'. The default (aggressive)
        threshold is tuned for STARTUP, where nothing can legitimately be
        in-flight. Periodic callers on a live worker MUST pass a threshold
        comfortably above the slowest legitimate handler, or they'll requeue
        (and double-run) an event that's merely slow."""
        # Every subject the worker handles: a replacement left 'processing' by
        # a crash or restart is retried, never lost.
        subjects = ["deployment.requested", "usage.recorded", "invocation.recorded",
                    "deployment.replacement_requested"]
        if stale_after_seconds is None:
            stale_after_seconds = max(self.runtime_settings.worker_poll_interval_seconds * 4, 2.0)
        requeued = self.bus.requeue_stale_processing(
            "control-plane-worker",
            subjects,
            stale_after_seconds=stale_after_seconds,
        )
        resumed_subjects: dict[str, int] = {}
        for delivery in requeued:
            resumed_subjects[delivery.subject] = resumed_subjects.get(delivery.subject, 0) + 1
        self._recovery_state = {
            "last_recovery_at": datetime.now(UTC),
            "last_recovery_error": None,
            "requeued_deliveries": len(requeued),
            "resumed_subjects": resumed_subjects,
        }
        return self.recovery_status()

    def usage_summary(self) -> dict[str, dict[str, float]]:
        return self.usage_aggregator.aggregate(self.repository.list_usage_records())

    @staticmethod
    def _ensure_utc(timestamp: datetime) -> datetime:
        if timestamp.tzinfo is None:
            return timestamp.replace(tzinfo=UTC)
        return timestamp

    def miner_health_report(self, now: datetime | None = None) -> list[dict[str, Any]]:
        observed_at = now or datetime.now(UTC)
        reports: list[dict[str, Any]] = []
        for miner in self.repository.list_miners():
            heartbeat = self.repository.get_heartbeat(miner.hotkey)
            capacities = self.repository.get_capacity(miner.hotkey)
            reason = "healthy"
            status = "healthy"
            stale_seconds: int | None = None
            if heartbeat is None:
                status = "unhealthy"
                reason = "missing heartbeat"
            else:
                heartbeat_observed_at = self._ensure_utc(heartbeat.observed_at)
                stale_seconds = int((observed_at - heartbeat_observed_at).total_seconds())
                if not heartbeat.healthy:
                    status = "unhealthy"
                    reason = "miner reported unhealthy"
                elif stale_seconds > settings.miner_heartbeat_timeout_seconds:
                    status = "unhealthy"
                    reason = f"heartbeat stale by {stale_seconds} seconds"
            reports.append(
                {
                    "hotkey": miner.hotkey,
                    "drained": miner.drained,
                    "status": status,
                    "reason": reason,
                    "last_heartbeat_at": self._ensure_utc(heartbeat.observed_at) if heartbeat is not None else None,
                    "stale_seconds": stale_seconds,
                    "active_leases": heartbeat.active_leases if heartbeat is not None else 0,
                    "active_deployments": heartbeat.active_deployments if heartbeat is not None else 0,
                    "node_count": len(capacities.nodes) if capacities is not None else 0,
                }
            )
        return sorted(reports, key=lambda item: (item["status"], item["hotkey"]))

    def reassignment_history(self) -> list[dict[str, Any]]:
        return [
            event.model_dump(mode="json")
            for event in self.workflow_repository.list_events(subjects=["deployment.reassigned"])
        ]

    def miner_drift_report(self, now: datetime | None = None) -> dict[str, list[dict[str, Any]]]:
        observed_at = now or datetime.now(UTC)
        miners = self.miner_health_report(now=observed_at)
        stale_nodes: list[dict[str, Any]] = []
        stale_servers: list[dict[str, Any]] = []
        for node in self.repository.list_nodes():
            if self._is_node_stale(node, now=observed_at):
                stale_nodes.append(
                    {
                        "hotkey": node.hotkey,
                        "node_id": node.node_id,
                        "server_id": node.server_id,
                        "reason": "node inventory stale",
                    }
                )
        for server in self.repository.list_servers():
            if self._is_server_stale(server.observed_at, now=observed_at):
                stale_servers.append(
                    {
                        "server_id": server.server_id,
                        "hotkey": server.hotkey,
                        "hostname": server.hostname,
                        "reason": "server inventory stale",
                    }
                )
        return {
            "miners": [item for item in miners if item["status"] != "healthy"],
            "nodes": stale_nodes,
            "servers": stale_servers,
        }

    def deployment_retry_report(self) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for deployment in self.repository.list_deployments():
            if deployment.retry_count == 0 and not deployment.retry_exhausted:
                continue
            reports.append(
                {
                    "deployment_id": deployment.deployment_id,
                    "workload_id": deployment.workload_id,
                    "state": deployment.state.value,
                    "retry_count": deployment.retry_count,
                    "retry_exhausted": deployment.retry_exhausted,
                    "last_retry_reason": deployment.last_retry_reason,
                    "failure_class": deployment.failure_class,
                    "last_error": deployment.last_error,
                }
            )
        return reports

    def placement_exclusion_report(self, now: datetime | None = None) -> list[dict[str, Any]]:
        observed_at = now or datetime.now(UTC)
        servers = {server.server_id: server for server in self.repository.list_servers()}
        exclusions: list[dict[str, Any]] = []
        latest_by_node: dict[str, Any] = {}
        for placement in self.repository.list_placements(limit=1000):
            latest_by_node.setdefault(placement.node_id, placement)
        for node in self.repository.list_nodes():
            miner = self.repository.get_miner(node.hotkey)
            latest = latest_by_node.get(node.node_id)
            if miner is not None and miner.drained:
                exclusions.append({"hotkey": node.hotkey, "node_id": node.node_id, "reason": "miner_drained"})
                continue
            if self._is_node_stale(node, now=observed_at):
                exclusions.append({"hotkey": node.hotkey, "node_id": node.node_id, "reason": "node_stale"})
                continue
            server = servers.get(node.server_id or "")
            if server is not None and self._is_server_stale(server.observed_at, now=observed_at):
                exclusions.append({"hotkey": node.hotkey, "node_id": node.node_id, "reason": "server_stale"})
                continue
            if latest is not None and latest.cooldown_until is not None and self._ensure_utc(latest.cooldown_until) > observed_at:
                exclusions.append(
                    {
                        "hotkey": node.hotkey,
                        "node_id": node.node_id,
                        "reason": "placement_cooldown",
                        "cooldown_until": latest.cooldown_until,
                        "failure_count": latest.failure_count,
                    }
                )
        return exclusions

    def routing_eligibility_report(
        self,
        workload_id: str | None = None,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Whether each live deployment can take traffic, and if not, why.

        Finished deployments (terminated/failed) never take traffic and pile
        up into thousands of rows, so they're left out, and each lookup is made
        once per report rather than per deployment."""
        observed_at = now or datetime.now(UTC)
        reports: list[dict[str, Any]] = []
        nodes = {node.node_id: node for node in self.repository.list_nodes()}
        servers = {server.server_id: server for server in self.repository.list_servers()}
        cooling = {
            placement.node_id
            for placement in self.repository.list_placements(limit=1000)
            if placement.cooldown_until is not None and self._ensure_utc(placement.cooldown_until) > observed_at
        }
        miners: dict[str, Any] = {}
        heartbeats: dict[str, Any] = {}
        for deployment in self.repository.list_deployments():
            if deployment.state in (DeploymentState.TERMINATED, DeploymentState.FAILED):
                continue
            if workload_id is not None and deployment.workload_id != workload_id:
                continue
            reasons: list[str] = []
            node = nodes.get(deployment.node_id) if deployment.node_id else None
            hotkey = deployment.hotkey
            if hotkey and hotkey not in miners:
                miners[hotkey] = self.repository.get_miner(hotkey)
                heartbeats[hotkey] = self.repository.get_heartbeat(hotkey)
            miner = miners.get(hotkey) if hotkey else None
            heartbeat = heartbeats.get(hotkey) if hotkey else None
            if deployment.state != DeploymentState.READY:
                reasons.append(f"deployment_state:{deployment.state.value}")
            if deployment.endpoint is None:
                reasons.append("missing_endpoint")
            if deployment.hotkey is None:
                reasons.append("missing_hotkey")
            if miner is not None and miner.drained:
                reasons.append("miner_drained")
            if heartbeat is not None and not heartbeat.healthy:
                reasons.append("miner_unhealthy")
            if node is None and deployment.node_id is not None:
                reasons.append("node_missing")
            if node is not None and self._is_node_stale(node, now=observed_at):
                reasons.append("node_stale")
            server = servers.get(node.server_id) if node is not None and node.server_id else None
            if server is not None and self._is_server_stale(server.observed_at, now=observed_at):
                reasons.append("server_stale")
            if deployment.node_id and deployment.node_id in cooling:
                reasons.append("placement_cooldown")
            reports.append(
                {
                    "deployment_id": deployment.deployment_id,
                    "workload_id": deployment.workload_id,
                    "hotkey": deployment.hotkey,
                    "node_id": deployment.node_id,
                    "endpoint": deployment.endpoint,
                    "state": deployment.state.value,
                    "eligible": len(reasons) == 0,
                    "reasons": reasons,
                    "last_error": (deployment.last_error or "")[:300] or None,
                    "failure_class": deployment.failure_class,
                }
            )
        return reports

    def deployment_failure_report(self) -> list[dict[str, Any]]:
        """Failed deployments, newest first. Errors are capped: a model that
        dies on start stores its whole container log, and hundreds of those
        made admin pages download megabytes."""
        failed = [
            deployment
            for deployment in self.repository.list_deployments()
            if deployment.state == DeploymentState.FAILED or deployment.retry_exhausted
        ]
        failed.sort(key=lambda d: self._ensure_utc(d.updated_at), reverse=True)
        out = []
        for deployment in failed:
            item = deployment.model_dump(mode="json")
            if item.get("last_error") and len(item["last_error"]) > 2000:
                item["last_error"] = item["last_error"][:2000] + " …"
            out.append(item)
        return out

    def fleet_orchestration_report(self) -> dict[str, Any]:
        servers = self.repository.list_servers()
        nodes = self.repository.list_nodes()
        placements = self.repository.list_placements(limit=1000)
        leases = self.repository.list_lease_history(limit=1000)
        stale_inventory = self.miner_drift_report()
        exclusions = self.placement_exclusion_report()
        routing = self.routing_eligibility_report()
        deployment_failures = self.deployment_failure_report()

        placement_status_counts = Counter(placement.status for placement in placements)
        placement_server_counts = Counter((placement.server_id or "unknown") for placement in placements)
        lease_status_counts = Counter(lease.status for lease in leases)
        exclusion_reason_counts = Counter(
            str(item.get("reason") or "unknown")
            for item in exclusions
        )
        routing_reason_counts = Counter()
        for record in routing:
            for reason in record["reasons"]:
                routing_reason_counts[reason] += 1
        deployment_state_counts = Counter(deployment.state.value for deployment in self.repository.list_deployments())
        failure_class_counts = Counter(
            str(item.get("failure_class") or "unknown")
            for item in deployment_failures
        )

        return {
            "servers": {
                "total": len(servers),
                "stale": len(stale_inventory["servers"]),
                "by_hotkey": dict(Counter(server.hotkey for server in servers)),
                "items": [server.model_dump(mode="json") for server in servers],
            },
            "nodes": {
                "total": len(nodes),
                "stale": len(stale_inventory["nodes"]),
                "cooling_down": exclusion_reason_counts.get("placement_cooldown", 0),
                "total_gpus": sum(node.gpu_count for node in nodes),
                "available_gpus": sum(node.available_gpus for node in nodes),
                "by_hotkey": dict(Counter(node.hotkey for node in nodes)),
            },
            "placements": {
                "total": len(placements),
                "counts_by_status": dict(placement_status_counts),
                "by_server": dict(placement_server_counts),
                "recent": [placement.model_dump(mode="json") for placement in placements[:20]],
            },
            "leases": {
                "total": len(leases),
                "counts_by_status": dict(lease_status_counts),
                "recent": [lease.model_dump(mode="json") for lease in leases[:20]],
            },
            "routing": {
                "eligible": sum(1 for record in routing if record["eligible"]),
                "ineligible": sum(1 for record in routing if not record["eligible"]),
                "ineligible_reason_counts": dict(routing_reason_counts),
            },
            "exclusions": {
                "total": len(exclusions),
                "counts_by_reason": dict(exclusion_reason_counts),
                "items": exclusions,
            },
            "deployments": {
                "counts_by_state": dict(deployment_state_counts),
                "failure_classes": dict(failure_class_counts),
                "recent_failures": deployment_failures[:20],
            },
            "stale_inventory": stale_inventory,
        }

    def invocation_failure_report(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            record.model_dump(mode="json")
            for record in self.repository.list_invocation_records(limit=limit)
            if record.status != "succeeded"
        ]

    def operator_status(self) -> dict[str, Any]:
        unhealthy_miners = [item for item in self.miner_health_report() if item["status"] != "healthy"]
        stuck_deployments = self.stuck_deployments_report()
        failed_builds = []
        build_events = self.workflow_repository.list_events(subjects=["build.failed"], statuses=None)
        for event in build_events:
            failed_builds.append(event.model_dump(mode="json"))
        delivery_status_counts: dict[str, int] = {}
        for status in ["pending", "processing", "completed", "failed"]:
            delivery_status_counts[status] = len(self.bus.list_deliveries(statuses=[status]))
        return {
            "workers": {
                "queue_depth": delivery_status_counts["pending"],
                "delivery_status_counts": delivery_status_counts,
                "recovery": self.recovery_status(),
            },
            "fleet_orchestration": self.fleet_orchestration_report(),
            "unhealthy_miners": unhealthy_miners,
            "drained_miners": [item for item in self.miner_health_report() if item["drained"]],
            "stale_inventory": self.miner_drift_report(),
            "placement_exclusions": self.placement_exclusion_report(),
            "routing_eligibility": self.routing_eligibility_report(),
            "stuck_deployments": stuck_deployments,
            "deployment_failures": self.deployment_failure_report(),
            "failed_invocations": self.invocation_failure_report(limit=20),
            "failed_builds": failed_builds[-20:],
        }

    def requeue_deployment(self, deployment_id: str) -> DeploymentRecord:
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        assignment = next(
            (item for item in self.repository.list_assignments(statuses=["assigned", "activating", "active"]) if item.deployment_id == deployment_id),
            None,
        )
        if assignment is not None:
            requeued = self._requeue_assignment(assignment, "operator requested requeue", datetime.now(UTC))
            if requeued is not None:
                return requeued
        was_ready = deployment.model_copy() if deployment.state == DeploymentState.READY else None
        deployment.state = DeploymentState.PENDING
        deployment.hotkey = None
        deployment.node_id = None
        deployment.endpoint = None
        deployment.ssh_host_keys = []  # they belonged to that container
        deployment.ready_instances = 0
        deployment.retry_count = 0
        deployment.retry_exhausted = False
        deployment.last_error = "operator requested requeue"
        deployment.last_retry_reason = deployment.last_error
        deployment.updated_at = datetime.now(UTC)
        saved = self.repository.update_deployment(deployment)
        if was_ready is not None:
            self.settle_ready_spell(was_ready, ended_at=saved.updated_at)
        self.bus.publish(
            "deployment.requested",
            {"deployment_id": saved.deployment_id, "workload_id": saved.workload_id, "requested_instances": saved.requested_instances},
        )
        return saved

    def resume_deployment(self, deployment_id: str) -> DeploymentRecord:
        """Pod-safe resume of a SUSPENDED deployment — NO destroy &
        recreate.

        Re-acquires the GPU reservation on the SAME (hotkey, node) the
        deployment was suspended from and flips its lease back to 'active'. The
        node-agent, on its next reconcile, sees lease.status=='active' with a
        locally-'suspended' runtime and `docker start`s the SAME container,
        re-reporting STARTING then READY. The container filesystem / volume /
        SSH keys are preserved.

        The deployment row stays SUSPENDED until the miner reports READY (the
        relaxed SUSPENDED→{PULLING,STARTING,READY} transitions cover the resume
        reports). Metering only resumes once it's READY again.

        Raises:
          KeyError              — deployment not found.
          ValueError            — deployment is not SUSPENDED, or its prior
                                  placement is gone, or the node no longer has
                                  capacity to re-acquire the hold (caller may
                                  fall back to a fresh deploy rather than
                                  oversubscribe).
        """
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        if deployment.state != DeploymentState.SUSPENDED:
            raise ValueError(
                f"deployment {deployment_id} is not suspended "
                f"(current state: {deployment.state.value})"
            )
        if not deployment.hotkey or not deployment.node_id:
            raise MachineGone(
                f"deployment {deployment_id} has no recoverable placement to resume"
            )

        workload = self.repository.get_workload(deployment.workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {deployment.workload_id}")
        gpu_count = workload.requirements.gpu_count

        # Re-acquire the GPU hold on the original node — but only if the node
        # still has the effective headroom (so a resume can't oversubscribe a
        # node that filled up while this deployment was suspended). The
        # deployment's own (already-released) reservation is not counted, so a
        # re-acquire of exactly what it held is always admissible on an
        # otherwise-unchanged node.
        node = self._find_node(deployment.node_id)
        if node is None:
            raise MachineGone(
                f"node {deployment.node_id} for deployment {deployment_id} is no longer "
                "registered; cannot resume in place"
            )
        from greencompute_control_plane.domain.scheduler import effective_available_gpus

        reserved_by_node = self.repository.reserved_gpus_by_node()
        available = effective_available_gpus(node, reserved_by_node)
        if available < gpu_count:
            # The customer reads this message (the resume 409), so the free
            # count stays in the log: the public never sees GPU counts.
            logger.info(
                "resume %s refused: node %s has %d effective free, needs %d",
                deployment_id, deployment.node_id, available, gpu_count,
            )
            raise MachineFull(
                f"insufficient capacity to resume deployment {deployment_id}: the machine it was on "
                f"doesn't have room for its {gpu_count} GPU(s) right now. Try again later, or write to "
                "support@green-compute.com"
            )

        self.repository.reserve_gpus(
            deployment_id, deployment.hotkey, deployment.node_id, gpu_count
        )
        self.repository.adjust_node_capacity(
            deployment.hotkey, deployment.node_id, -gpu_count
        )
        # Flip the lease back to 'active' so list_leases drives the node-agent to
        # `docker start` the preserved container. The deployment row stays
        # SUSPENDED until the miner re-reports READY.
        self.repository.update_assignment_status(
            deployment_id, "active", reason="resume requested"
        )
        deployment.last_error = None
        deployment.failure_class = None
        deployment.updated_at = datetime.now(UTC)
        saved = self.repository.update_deployment(deployment)
        self.bus.publish(
            "deployment.resumed",
            {
                "deployment_id": saved.deployment_id,
                "workload_id": saved.workload_id,
                "hotkey": saved.hotkey,
                "node_id": saved.node_id,
            },
        )
        self.metrics.increment("deployment.resumed")
        logger.info(
            "Resuming deployment %s on node %s (re-acquired %d GPUs); lease back to active",
            deployment_id,
            deployment.node_id,
            gpu_count,
        )
        return saved

    def fail_deployment(self, deployment_id: str) -> DeploymentRecord:
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        assignment = next(
            (item for item in self.repository.list_assignments(statuses=["assigned", "activating", "active"]) if item.deployment_id == deployment_id),
            None,
        )
        if assignment is not None:
            workload = self.repository.get_workload(deployment.workload_id)
            self.repository.release_gpu_reservation(deployment_id)
            if workload is not None:
                self.repository.adjust_node_capacity(assignment.hotkey, assignment.node_id, workload.requirements.gpu_count)
            self.repository.update_assignment_status(deployment_id, "terminated", reason="operator forced failure")
            self.repository.update_placement_status(
                deployment_id,
                "failed",
                reason="operator forced failure",
                increment_failure=True,
                cooldown_until=datetime.now(UTC) + timedelta(seconds=settings.placement_failure_cooldown_seconds),
            )
        return self.update_deployment_status(
            DeploymentStatusUpdate(
                deployment_id=deployment_id,
                state=DeploymentState.FAILED,
                error="operator forced failure",
                observed_at=datetime.now(UTC),
            )
        )

    def cleanup_deployment(self, deployment_id: str, reason: str = "operator cleanup") -> DeploymentRecord:
        deployment = self.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        was_ready = deployment.model_copy() if deployment.state == DeploymentState.READY else None
        active_assignment = next(
            (
                item
                for item in self.repository.list_assignments(statuses=["assigned", "activating", "active"])
                if item.deployment_id == deployment_id
            ),
            None,
        )
        if active_assignment is not None:
            workload = self.repository.get_workload(deployment.workload_id)
            self.repository.release_gpu_reservation(deployment_id)
            if workload is not None:
                self.repository.adjust_node_capacity(
                    active_assignment.hotkey,
                    active_assignment.node_id,
                    workload.requirements.gpu_count,
                )
            self.repository.update_assignment_status(deployment_id, "terminated", reason=reason)
            self.repository.update_placement_status(
                deployment_id,
                "terminated",
                reason=reason,
                cooldown_until=datetime.min.replace(tzinfo=UTC),
            )
        elif deployment.state == DeploymentState.SUSPENDED:
            # A saved pod's lease sits at 'suspended' (its GPUs were freed when
            # it stopped), which the lookup above skips. Without flipping it the
            # node-agent kept the stopped container and its disk on the box
            # after the user deleted the pod.
            self.repository.update_assignment_status(deployment_id, "terminated", reason=reason)

        deployment.state = DeploymentState.TERMINATED
        deployment.ready_instances = 0
        deployment.endpoint = None
        deployment.ssh_host_keys = []  # they belonged to that container
        deployment.last_error = reason
        deployment.failure_class = "operator_cleanup"
        deployment.updated_at = datetime.now(UTC)
        saved = self.repository.update_deployment(deployment)
        if was_ready is not None:
            self.settle_ready_spell(was_ready, ended_at=saved.updated_at)
        self.repository.add_deployment_event(
            DeploymentStatusUpdate(
                deployment_id=deployment_id,
                state=DeploymentState.TERMINATED,
                error=reason,
                observed_at=saved.updated_at,
            )
        )
        self.metrics.increment("deployment.cleanup")
        return saved

    def stuck_deployments_report(self, now: datetime | None = None) -> list[dict[str, Any]]:
        observed_at = now or datetime.now(UTC)
        reports: list[dict[str, Any]] = []
        for deployment in self.repository.list_deployments():
            reason: str | None = None
            if deployment.state == DeploymentState.PENDING:
                reason = deployment.last_error or "awaiting scheduler assignment"
            elif deployment.state in {DeploymentState.SCHEDULED, DeploymentState.PULLING, DeploymentState.STARTING}:
                reason = deployment.last_error or f"deployment stalled in {deployment.state.value}"
            elif deployment.state == DeploymentState.READY and deployment.health_check_failures > 0:
                reason = deployment.last_error or "deployment has health check failures"
            if reason is None:
                continue
            updated_at = self._ensure_utc(deployment.updated_at)
            age_seconds = int((observed_at - updated_at).total_seconds())
            reports.append(
                {
                    "deployment_id": deployment.deployment_id,
                    "workload_id": deployment.workload_id,
                    "state": deployment.state.value,
                    "hotkey": deployment.hotkey,
                    "node_id": deployment.node_id,
                    "reason": reason,
                    "retry_count": deployment.retry_count,
                    "health_check_failures": deployment.health_check_failures,
                    "updated_at": updated_at,
                    "age_seconds": age_seconds,
                }
            )
        return sorted(reports, key=lambda item: item["age_seconds"], reverse=True)

    def process_timeouts(self, now: datetime | None = None) -> list[DeploymentRecord]:
        observed_at = now or datetime.now(UTC)
        expired: list[DeploymentRecord] = []
        for assignment in self.repository.list_assignments(statuses=["assigned", "activating"]):
            expires_at = assignment.expires_at
            if expires_at is None:
                continue
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at > observed_at:
                continue
            deployment = self.repository.get_deployment(assignment.deployment_id)
            if deployment is None or deployment.state in {
                DeploymentState.READY,
                DeploymentState.FAILED,
                DeploymentState.TERMINATED,
            }:
                continue
            expired.append(
                self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment.deployment_id,
                        state=DeploymentState.FAILED,
                        error="lease expired before deployment became ready",
                        observed_at=observed_at,
                    )
                )
            )
        return expired

    def process_unhealthy_miners(self, now: datetime | None = None) -> list[DeploymentRecord]:
        """Move work off machines that have stopped reporting, without tearing
        down running rentals over a network blip.

        - Not yet running: moved as soon as its machine looks gone.
        - A running model replica: moved once its machine has been silent for
          inference_requeue_after_seconds (or straight away if the machine
          reports itself unhealthy).
        - A running pod/VM: never moved, since its disk is on that machine. It
          keeps its lease (so the node agent keeps the container), isn't billed
          while silent (meter_usage), and is ended only after
          pod_offline_end_after_seconds of silence.
        - Every machine silent at once: nothing is done. That is far more likely
          the control plane being cut off, or an outage at the provider, than
          every miner failing together, and there is nowhere to move work to
          anyway.
        - Coming back from that (or starting up): machines report again one
          after another, so a machine's silence is counted only from when
          this side could hear again. Each gets the usual time to report
          before anything of its is moved or ended.
        """
        observed_at = now or datetime.now(UTC)
        reassigned: list[DeploymentRecord] = []
        assignments = self.repository.list_assignments(statuses=["assigned", "activating", "active"])
        if not self._any_miner_reporting(observed_at):
            self._heard_none = True
            if assignments:
                self.metrics.increment("deployment.requeue_skipped.all_silent")
                logger.warning("no miner is reporting; leaving all %d assignments in place", len(assignments))
            return reassigned
        if self._hearing_since is None or self._heard_none:
            self._hearing_since = observed_at
            self._heard_none = False
        heard_for = max(0.0, (observed_at - self._ensure_utc(self._hearing_since)).total_seconds())
        for assignment in assignments:
            problem = self._assignment_problem(assignment, observed_at)
            if problem is None:
                continue
            reason, silent_for = problem
            if silent_for is not None:
                if heard_for <= settings.miner_heartbeat_timeout_seconds:
                    continue
                silent_for = min(silent_for, heard_for)
            deployment = self.repository.get_deployment(assignment.deployment_id)
            if deployment is not None and deployment.state == DeploymentState.READY:
                workload = self.repository.get_workload(deployment.workload_id)
                if workload is None or workload.kind != WorkloadKind.INFERENCE:
                    if silent_for is not None and silent_for >= settings.pod_offline_end_after_seconds:
                        self._end_offline_pod(deployment, silent_for)
                    continue
                if silent_for is not None and silent_for < settings.inference_requeue_after_seconds:
                    continue
            requeued = self._requeue_assignment(assignment, reason, observed_at)
            if requeued is not None:
                reassigned.append(requeued)
        return reassigned

    def _any_miner_reporting(self, now: datetime) -> bool:
        return any(
            hb.observed_at is not None
            and (now - self._ensure_utc(hb.observed_at)).total_seconds() <= settings.miner_heartbeat_timeout_seconds
            for hb in self.repository.list_heartbeats()
        )

    def _assignment_problem(self, assignment, now: datetime) -> tuple[str, float | None] | None:
        """Why the machine behind an assignment looks gone, and for how many
        seconds it has been silent (None if it still reports, e.g. unhealthy
        or its node record is missing). None when the machine is fine."""
        heartbeat = self.repository.get_heartbeat(assignment.hotkey)
        if heartbeat is None or heartbeat.observed_at is None:
            return f"miner heartbeat missing for hotkey={assignment.hotkey}", None
        age = (now - self._ensure_utc(heartbeat.observed_at)).total_seconds()
        if age > settings.miner_heartbeat_timeout_seconds:
            return f"miner heartbeat stale after {int(age)} seconds for hotkey={assignment.hotkey}", age
        if not heartbeat.healthy:
            return f"miner marked unhealthy for hotkey={assignment.hotkey}", None
        # A fresh per-hotkey heartbeat can mask one dead box when
        # several boxes share the hotkey. Each box stamps its own node
        # inventory, so check this assignment's node too.
        node = self._find_node(assignment.node_id)
        if node is None:
            return f"node {assignment.node_id} inventory missing for hotkey={assignment.hotkey} (per-node staleness)", None
        if self._is_node_stale(node, now=now):
            node_age = (now - self._ensure_utc(self._as_datetime(node.observed_at))).total_seconds()
            return (
                f"node {assignment.node_id} inventory stale beyond {settings.node_inventory_timeout_seconds}s "
                f"for hotkey={assignment.hotkey} (per-node staleness)",
                node_age,
            )
        return None

    def _box_silent(self, deployment: DeploymentRecord, now: datetime) -> bool:
        """True while the machine running a deployment isn't reporting."""
        if not deployment.hotkey:
            return False
        heartbeat = self.repository.get_heartbeat(deployment.hotkey)
        node = self._find_node(deployment.node_id) if deployment.node_id else None
        return self._silent_at(
            deployment.hotkey,
            heartbeat.observed_at if heartbeat is not None else None,
            node is not None,
            self._as_datetime(node.observed_at) if node is not None and node.observed_at is not None else None,
            now,
        )

    def _silent_at(
        self, hotkey: str | None, heartbeat_seen: datetime | None, node_known: bool, node_seen: datetime | None,
        now: datetime,
    ) -> bool:
        """_box_silent's rule from when the machine's heartbeat and its node's
        inventory were last seen: no heartbeat, or one older than
        miner_heartbeat_timeout_seconds, or a known node's inventory older
        than node_inventory_timeout_seconds."""
        if not hotkey:
            return False
        if heartbeat_seen is None:
            return True
        if (now - self._ensure_utc(heartbeat_seen)).total_seconds() > settings.miner_heartbeat_timeout_seconds:
            return True
        return (node_known and node_seen is not None
                and (now - self._ensure_utc(node_seen)).total_seconds() > settings.node_inventory_timeout_seconds)

    def _end_offline_pod(self, deployment: DeploymentRecord, silent_for: float) -> None:
        reason = f"ended: the machine running it stopped reporting {int(silent_for // 3600)} hours ago"
        try:
            self.update_deployment_status(
                DeploymentStatusUpdate(
                    deployment_id=deployment.deployment_id, state=DeploymentState.TERMINATED, error=reason,
                )
            )
            self.metrics.increment("deployment.ended.machine_offline")
            logger.warning("Ended pod %s: %s", deployment.deployment_id, reason)
        except Exception as exc:
            logger.error("Failed to end offline pod %s: %s", deployment.deployment_id, exc)

    @staticmethod
    def _as_datetime(value) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value

    def process_idle_inference_deployments(self, now: datetime | None = None) -> list[str]:
        """Auto-suspend private-endpoint inference deployments with no
        recent invocations.

        Scope: READY deployments whose workload.kind is INFERENCE **and**
        that are NOT flux-managed (metadata['managed_by'] != 'flux').
        Flux-managed catalog replicas churn via demand-reactive rebalance,
        not a timer.

        Threshold is `settings.idle_private_endpoint_timeout_seconds`
        (default 1800s = 30 min) measured from the later of:
          - the last invocation against this deployment, or
          - the deployment's READY transition (if never invoked).

        Returns the list of deployment IDs that were suspended this cycle.
        """
        observed_at = now or datetime.now(UTC)
        timeout = settings.idle_private_endpoint_timeout_seconds
        suspended: list[str] = []
        for deployment in self.repository.list_deployments_by_state(DeploymentState.READY):
            workload = self.repository.get_workload(deployment.workload_id)
            if workload is None or workload.kind != WorkloadKind.INFERENCE:
                continue
            if (workload.metadata or {}).get("managed_by") == "flux":
                continue  # catalog replica — Flux rebalance owns lifecycle

            last_inv = self.repository.last_invocation_at(deployment.deployment_id)
            ready_since = self._ensure_utc(deployment.updated_at) if deployment.updated_at else observed_at
            last_activity = last_inv if last_inv is not None else ready_since
            last_activity = self._ensure_utc(last_activity)
            idle_seconds = (observed_at - last_activity).total_seconds()
            if idle_seconds < timeout:
                continue

            logger.info(
                "Auto-suspending idle private-endpoint inference deployment %s "
                "(idle %ds, threshold %ds, last_invocation=%s)",
                deployment.deployment_id,
                int(idle_seconds),
                timeout,
                last_inv.isoformat() if last_inv else "never",
            )
            try:
                self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment.deployment_id,
                        state=DeploymentState.SUSPENDED,
                        error=f"idle — no invocations in {timeout // 60} min",
                        suspended_reason="idle",
                    )
                )
                self.metrics.increment("deployment.suspended.idle_inference")
                suspended.append(deployment.deployment_id)
            except Exception:
                logger.exception(
                    "failed to suspend idle deployment %s", deployment.deployment_id
                )
        return suspended

    # A raising event gets this many handler attempts (claim_pending bumps
    # `attempts` on every claim) before it's parked as terminally 'failed'
    # instead of retried — a poison payload must not wedge the queue.
    _MAX_EVENT_ATTEMPTS = 5

    def process_pending_events(self, limit: int = 10) -> dict[str, list]:
        events = self.bus.claim_pending(
            "control-plane-worker",
            ["deployment.requested", "usage.recorded", "invocation.recorded", "deployment.replacement_requested"],
            limit=limit,
        )
        scheduled: list[DeploymentRecord] = []
        usage_records: list[UsageRecord] = []
        invocation_records: list[InvocationRecord] = []

        for event in events:
            # Per-event guard: claim_pending already flipped the delivery to
            # 'processing', so an exception that escapes the handler would
            # otherwise orphan it there forever (claim only selects 'pending';
            # stale-recovery used to run at startup only). Mark it back as
            # retryable-pending with a backoff — or terminally failed once the
            # attempt budget is spent, so a poison event can't loop forever.
            try:
                if event.subject == "deployment.requested":
                    processed = self._process_deployment_request(event)
                    if processed is not None:
                        scheduled.append(processed)
                elif event.subject == "usage.recorded":
                    usage_record = self._process_usage_record(event)
                    if usage_record is not None:
                        usage_records.append(usage_record)
                elif event.subject == "invocation.recorded":
                    invocation_record = self._process_invocation_record(event)
                    if invocation_record is not None:
                        invocation_records.append(invocation_record)
                elif event.subject == "deployment.replacement_requested":
                    self._process_replacement_request(event)
                else:
                    self.bus.mark_failed(
                        event.delivery_id, f"unsupported workflow subject={event.subject}"
                    )
            except Exception as exc:
                retryable = event.attempts < self._MAX_EVENT_ATTEMPTS
                logger.exception(
                    "event handler failed: subject=%s delivery=%s attempt=%d/%d retryable=%s",
                    event.subject,
                    event.delivery_id,
                    event.attempts,
                    self._MAX_EVENT_ATTEMPTS,
                    retryable,
                )
                if not retryable and event.subject == "deployment.replacement_requested":
                    self._note_replacement_given_up(event, exc)
                try:
                    self.bus.mark_failed(
                        event.delivery_id,
                        str(exc),
                        retryable=retryable,
                        retry_after_seconds=min(30.0 * event.attempts, 300.0),
                    )
                except Exception:
                    # DB hiccup while marking — the delivery stays
                    # 'processing'; the periodic stale-recovery in the worker
                    # loop reclaims it.
                    logger.exception(
                        "failed to mark delivery %s failed", event.delivery_id
                    )

        self.metrics.set_gauge(
            "workflow.pending.deployment.requested",
            float(
                len(
                    self.bus.list_deliveries(
                        consumer="control-plane-worker",
                        subjects=["deployment.requested"],
                        statuses=["pending"],
                    )
                )
            ),
        )
        self.metrics.set_gauge(
            "workflow.pending.usage.recorded",
            float(
                len(
                    self.bus.list_deliveries(
                        consumer="control-plane-worker",
                        subjects=["usage.recorded"],
                        statuses=["pending"],
                    )
                )
            ),
        )
        self.metrics.set_gauge(
            "workflow.pending.invocation.recorded",
            float(
                len(
                    self.bus.list_deliveries(
                        consumer="control-plane-worker",
                        subjects=["invocation.recorded"],
                        statuses=["pending"],
                    )
                )
            ),
        )
        return {
            "deployments": [item.model_dump(mode="json") for item in scheduled],
            "usage_records": [item.model_dump(mode="json") for item in usage_records],
            "invocation_records": [item.model_dump(mode="json") for item in invocation_records],
        }

    def _process_deployment_request(self, event) -> DeploymentRecord | None:
        deployment = self.repository.get_deployment(str(event.payload["deployment_id"]))
        if deployment is None:
            self.bus.mark_failed(event.delivery_id, "deployment not found")
            return None
        if deployment.state != DeploymentState.PENDING:
            self.bus.mark_completed(event.delivery_id)
            return None

        workload = self.repository.get_workload(deployment.workload_id)
        if workload is None:
            self.bus.mark_failed(event.delivery_id, "workload not found")
            return None

        assignment = self._assign_lease(workload, deployment.deployment_id)
        if assignment is None:
            deployment.retry_count = max(deployment.retry_count, event.attempts)
            deployment.last_error = "no compatible miner capacity available"
            deployment.last_retry_reason = deployment.last_error
            deployment.failure_class = "scheduler_failure"
            deployment.updated_at = datetime.now(UTC)
            self.repository.update_deployment(deployment)
            # Give up on TWO independent signals:
            #  - event.attempts: per-delivery bus retries (fast give-up when the
            #    scheduler simply can't place it at all). Resets to 0 on every
            #    new deployment.requested delivery published by _requeue_assignment.
            #  - deployment.retry_count: the PERSISTENT lifetime counter that
            #    survives requeue (incremented in _requeue_assignment), so a
            #    deployment that keeps landing on dying miners and getting
            #    reassigned forever is now bounded by deployment_reassign_retry_limit
            #    instead of looping indefinitely with attempts perpetually reset.
            attempts_exhausted = event.attempts >= settings.deployment_request_retry_limit
            reassign_exhausted = deployment.retry_count >= settings.deployment_reassign_retry_limit
            if attempts_exhausted or reassign_exhausted:
                deployment.retry_exhausted = True
                deployment.updated_at = datetime.now(UTC)
                self.repository.update_deployment(deployment)
                if reassign_exhausted and not attempts_exhausted:
                    give_up_reason = (
                        "no compatible miner capacity available after "
                        f"{deployment.retry_count} reassignments"
                    )
                else:
                    give_up_reason = (
                        "no compatible miner capacity available after "
                        f"{settings.deployment_request_retry_limit} attempts"
                    )
                # The customer reads last_error; the prefix above stays as it
                # was (analytics and the website match on it).
                give_up_reason += f". {NO_CAPACITY_NEXT_STEP}"
                failed = self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment.deployment_id,
                        state=DeploymentState.FAILED,
                        error=give_up_reason,
                        observed_at=deployment.updated_at,
                    )
                )
                self.bus.mark_failed(event.delivery_id, failed.last_error or "deployment scheduling failed")
                return None
            self.bus.mark_failed(
                event.delivery_id,
                "no compatible miner capacity available",
                retryable=True,
                retry_after_seconds=float(settings.deployment_request_retry_delay_seconds),
            )
            return None

        deployment.hotkey = assignment.hotkey
        deployment.node_id = assignment.node_id
        # Lock the per-GPU-per-hour rate onto the deployment row at placement
        # time based on the allocated node's GPU model. This way the metering
        # loop has a stable rate to debit against, and any future edits to
        # GPU_RATE_CENTS_PER_HOUR don't retroactively change active rentals.
        from greencompute_protocol import rate_for_gpu
        assigned_node = next(
            (n for n in self.repository.list_nodes() if n.node_id == assignment.node_id),
            None,
        )
        granted_rate = rate_for_gpu(assigned_node.gpu_model if assigned_node else None)
        # Never above the rate quoted at creation, which the one-hour credit
        # check and the website showed. A model with no GPU constraint can be
        # placed on any card with enough memory, including a class that isn't
        # offered right now, which would otherwise raise its price.
        quoted_rate = deployment.hourly_rate_cents or granted_rate
        deployment.hourly_rate_cents = min(granted_rate, quoted_rate)
        deployment.state = DeploymentState.SCHEDULED
        deployment.retry_count = max(deployment.retry_count, max(0, event.attempts - 1))
        deployment.health_check_failures = 0
        deployment.last_error = None
        deployment.last_retry_reason = None
        deployment.failure_class = None
        deployment.retry_exhausted = False
        deployment.updated_at = datetime.now(UTC)
        self.repository.save_assignment(assignment)
        saved = self.repository.update_deployment(deployment)
        self.bus.publish(
            "deployment.scheduled",
            {
                "deployment_id": saved.deployment_id,
                "workload_id": saved.workload_id,
                "hotkey": saved.hotkey,
                "node_id": saved.node_id,
            },
        )
        self.bus.mark_completed(event.delivery_id)
        self.metrics.increment("deployment.scheduled")
        return saved

    def _process_usage_record(self, event) -> UsageRecord | None:
        record = UsageRecord(**event.payload)
        saved = self.repository.add_usage_record(record)
        self.bus.mark_completed(event.delivery_id)
        self.metrics.increment("usage.persisted")
        return saved

    def record_invocation(self, record: InvocationRecord) -> InvocationRecord:
        self.bus.publish(
            "invocation.recorded",
            record.model_dump(mode="json"),
        )
        self.metrics.increment("invocation.queued")
        return record

    def list_invocations(self, limit: int | None = None) -> list[InvocationRecord]:
        return self.repository.list_invocation_records(limit=limit)

    def get_invocation(self, invocation_id: str) -> InvocationRecord | None:
        return self.repository.get_invocation_record(invocation_id)

    def export_recent_invocations(self, limit: int = 50) -> dict[str, Any]:
        invocations = self.repository.list_invocation_records(limit=limit)
        latencies = [record.latency_ms for record in invocations]
        success_count = len([record for record in invocations if record.status == "succeeded"])
        stream_count = len([record for record in invocations if record.stream])
        return {
            "items": [record.model_dump(mode="json") for record in invocations],
            "summary": {
                "count": len(invocations),
                "success_count": success_count,
                "failure_count": len(invocations) - success_count,
                "stream_count": stream_count,
                "latency_ms_avg": (sum(latencies) / len(latencies)) if latencies else 0.0,
                "latency_ms_max": max(latencies) if latencies else 0.0,
            },
        }

    def _process_invocation_record(self, event) -> InvocationRecord | None:
        record = InvocationRecord(**event.payload)
        saved = self.repository.add_invocation_record(record)
        self.bus.mark_completed(event.delivery_id)
        self.metrics.increment("invocation.persisted")
        return saved

    def _requeue_assignment(
        self,
        assignment: LeaseAssignment,
        reason: str,
        observed_at: datetime,
    ) -> DeploymentRecord | None:
        deployment = self.repository.get_deployment(assignment.deployment_id)
        if deployment is None or deployment.state in {DeploymentState.FAILED, DeploymentState.TERMINATED}:
            return None
        workload = self.repository.get_workload(deployment.workload_id)
        if workload is None:
            return None
        was_ready = deployment.model_copy() if deployment.state == DeploymentState.READY else None
        # Release the scheduler's GPU hold so the freed GPUs become
        # schedulable again. Reservation release is the authoritative free; the
        # adjust_node_capacity increment just keeps the reported value in sync.
        self.repository.release_gpu_reservation(assignment.deployment_id)
        self.repository.adjust_node_capacity(
            assignment.hotkey,
            assignment.node_id,
            workload.requirements.gpu_count,
        )
        self.repository.update_assignment_status(assignment.deployment_id, "reassigned", reason=reason)
        self.repository.update_placement_status(
            assignment.deployment_id,
            "failed",
            reason=reason,
            increment_failure=True,
            cooldown_until=observed_at + timedelta(seconds=settings.placement_failure_cooldown_seconds),
        )
        deployment.state = DeploymentState.PENDING
        deployment.hotkey = None
        deployment.node_id = None
        deployment.endpoint = None
        deployment.ssh_host_keys = []  # they belonged to that container
        deployment.ready_instances = 0
        deployment.health_check_failures = 0
        deployment.retry_count += 1
        deployment.last_error = reason
        deployment.last_retry_reason = reason
        deployment.failure_class = "miner_failure"
        deployment.retry_exhausted = False
        deployment.updated_at = observed_at
        saved = self.repository.update_deployment(deployment)
        if was_ready is not None:
            # Moved off a machine that went quiet: its spell ends here (the
            # silent time unbilled); the next machine's READY starts another.
            self.settle_ready_spell(was_ready, ended_at=observed_at)
        self.bus.publish(
            "deployment.requested",
            {
                "deployment_id": saved.deployment_id,
                "workload_id": saved.workload_id,
                "requested_instances": saved.requested_instances,
            },
        )
        self.bus.publish(
            "deployment.reassigned",
            {
                "deployment_id": saved.deployment_id,
                "previous_hotkey": assignment.hotkey,
                "previous_node_id": assignment.node_id,
                "reason": reason,
            },
        )
        self.metrics.increment("deployment.reassigned")
        return saved

    def _find_node(self, node_id: str) -> NodeCapability | None:
        for node in self.repository.list_nodes():
            if node.node_id == node_id:
                return node
        return None

    def _is_server_for_node_stale(self, node: NodeCapability, now: datetime | None = None) -> bool:
        if not node.server_id:
            return False
        for server in self.repository.list_servers():
            if server.server_id == node.server_id:
                return self._is_server_stale(server.observed_at, now=now)
        return False

    def _is_node_in_cooldown(
        self, node_id: str, now: datetime | None = None, deployment_id: str | None = None,
    ) -> bool:
        observed_at = now or datetime.now(UTC)
        for placement in self.repository.list_placements(limit=1000):
            if placement.node_id != node_id or placement.cooldown_until is None:
                continue
            if deployment_id is not None and placement.deployment_id != deployment_id:
                continue
            if self._ensure_utc(placement.cooldown_until) > observed_at:
                return True
        return False

    def _is_node_stale(self, node: NodeCapability, now: datetime | None = None) -> bool:
        observed_at = now or datetime.now(UTC)
        raw = node.observed_at
        if raw is None:
            return False
        if isinstance(raw, str):
            node_observed_at = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        else:
            node_observed_at = raw
        node_observed_at = self._ensure_utc(node_observed_at)
        return (observed_at - node_observed_at).total_seconds() > settings.node_inventory_timeout_seconds

    def _is_server_stale(self, observed_at: datetime, now: datetime | None = None) -> bool:
        current = now or datetime.now(UTC)
        return (current - self._ensure_utc(observed_at)).total_seconds() > settings.server_observed_timeout_seconds

    @staticmethod
    def _classify_deployment_failure(
        error: str | None,
        state: DeploymentState,
        existing: str | None,
    ) -> str | None:
        if state == DeploymentState.READY:
            return None
        if state not in {DeploymentState.FAILED, DeploymentState.TERMINATED}:
            return existing
        message = (error or "").lower()
        if "machine lost" in message or "machine_loss" in message:
            return "machine_loss"
        if "lease" in message:
            return "lease_loss"
        if "capacity" in message or "scheduler" in message:
            return "scheduler_failure"
        if "health" in message:
            return "health_check_failure"
        if "heartbeat" in message or "miner" in message:
            return "miner_failure"
        if "upstream" in message or "timeout" in message:
            return "upstream_failure"
        return existing or "deployment_failure"

    # --- Usage metering ---

    def meter_usage(
        self, elapsed_seconds: float | None = None, now: datetime | None = None
    ) -> dict[str, int]:
        """Charge the owners of READY deployments that are billed by the hour:
        pod/VM rentals and private models (see is_private_model). Shared
        catalog models are paid for per token at request time instead
        (gateway's _charge_inference_tokens), so they are skipped here.

        ``elapsed_seconds`` is the real wall-clock time since the previous
        metering cycle (the worker passes a monotonic delta). Charges are
        pro-rated by that delta rather than assuming a fixed 60s, so loop work
        time, DB contention and restarts can't make the cycle bill one minute of
        cost for >60s of real runtime (systematic under-billing). When omitted
        (tests / ad-hoc calls) it falls back to the nominal one-minute charge.
        A deployment is never charged for time before its billable_since (when
        it last became READY), so the cycle it starts or resumes in only
        counts the seconds since.

        No back-charging: a private model already running when hourly billing
        for models shipped may have no billable_since. The first pass that
        sees it stamps one and charges nothing, so it pays from then on and
        never from its ready_at. (Rentals without one were already metered
        before the column existed and keep being charged per cycle.)

        Each charge is also counted on the deployment's READY spell (seconds
        and millicents, accounted up to `now`; a silent machine's tick only
        moves the clock), so that when it leaves READY settle_ready_spell
        charges the rest of its started minutes, once. A spell some path left
        open on a deployment no longer READY is settled at the top of the
        cycle (settle_unsettled_spells).

        Returns dict of deployment_id -> cents actually debited. Drains the
        user's balance to its floor (never below 0, never free up to the
        balance they hold) and only suspends a deployment AFTER the balance is
        exhausted (a positive shortfall). Any whole-cents that couldn't be
        debited are carried back onto the deployment's millicent accumulator so
        no realized usage is silently dropped — billing stays exact across a
        suspend/top-up/resume cycle.
        """
        # Clamp to [0, 1h]: monotonic deltas never go backward, and a delta
        # larger than an hour means the cycle stalled badly — cap the charge
        # rather than bill a surprise multi-hour amount from one tick.
        cycle_seconds = 60.0
        if elapsed_seconds is not None:
            cycle_seconds = max(0.0, min(float(elapsed_seconds), 3600.0))
        now = now or datetime.now(UTC)
        from greencompute_gateway.infrastructure.billing_repository import BillingRepository

        billing_repo = BillingRepository()
        # Spells that ended by a path that didn't settle them (a crash in
        # between, a direct state write): settled here, at the latest a minute
        # on. Never in the way of metering what runs.
        try:
            self.settle_unsettled_spells(now)
        except Exception:
            logger.exception("settling ended spells failed; metering continues")
        ready_deployments = self.repository.list_deployments_by_state(DeploymentState.READY)
        result: dict[str, int] = {}

        for deployment in ready_deployments:
            if not deployment.owner_user_id:
                continue

            workload = self.repository.get_workload(deployment.workload_id)
            private_model = self.is_private_model(deployment, workload)
            # Shared catalog models are metered per token at request time;
            # charging hourly here too would be double-billing.
            if workload is not None and workload.kind == WorkloadKind.INFERENCE and not private_model:
                continue
            # A pod whose machine has stopped reporting is kept, not moved (see
            # process_unhealthy_miners); don't bill for time it may be unusable.
            # Its spell is accounted up to now all the same, so the settlement
            # when it stops doesn't charge the silent time either.
            if self._box_silent(deployment, now):
                self.repository.skip_metering(deployment.deployment_id, now)
                continue
            billed_seconds = cycle_seconds
            since = self.repository.get_billable_since(deployment.deployment_id)
            if since is not None:
                billed_seconds = min(billed_seconds, max(0.0, (now - since).total_seconds()))
            elif private_model:
                # Running since before private models were billed by the hour:
                # its billing starts now, never from ready_at.
                self.repository.set_billable_since(deployment.deployment_id, now)
                continue
            gpu_count = workload.requirements.gpu_count if workload else 1
            # Cost in *millicents* — integer math, no float rounding.
            # Hourly-cents × 1000 / 60 = millicents per minute.
            #   1× 4090 @ 40¢/hr  →  40 × 1000 / 60 = 667 mcents/min
            #   3× 5090 @ 70¢/hr  →  70 × 3 × 1000 / 60 = 3500 mcents/min
            # The accumulator on the deployment row holds any sub-cent
            # remainder so hourly totals converge exactly to the advertised
            # rate instead of biasing +50% (small) or −25% (2×).
            hourly_cents = deployment.hourly_rate_cents or 10
            # Bill the instances that actually RUN, not what was requested:
            # the scheduler places exactly one instance per deployment (and
            # the node-agent runs one container), so requested_instances>1
            # would charge N× for capacity that was never provisioned.
            # ready_instances is the node-reported truth; a READY deployment
            # with a stale 0 still bills its one running instance.
            billed_instances = max(deployment.ready_instances or 0, 1)
            # Millicents accrued this cycle, anchored to the seconds billed
            # (hourly_cents × 1000 / 3600 per second). Round-to-nearest; the
            # deployment's millicent accumulator carries any sub-cent remainder
            # so hourly totals converge exactly to the advertised rate.
            add_mcents = round(
                hourly_cents * 1000 * gpu_count * billed_instances * billed_seconds / 3600
            )
            whole_cents, _remainder = self.repository.accrue_metering(
                deployment.deployment_id,
                add_mcents=add_mcents,
                billed_seconds=billed_seconds,
                at=now,
            )
            if whole_cents <= 0:
                # Sub-cent accumulation this cycle — nothing to debit yet.
                # The remainder keeps adding up on the deployment row.
                continue
            amount = whole_cents

            # Drain-to-floor: take min(amount, balance), never raising and
            # never driving balance negative. Returns a dict
            # {"debited_cents": int, "shortfall_cents": int}.
            # The helper is the SHARED implementation on the gateway
            # BillingRepository (also used by inference billing). If a partial
            # rollout means it isn't present yet, fall back conservatively:
            # debit nothing this cycle and carry the whole accrued amount back
            # (never free compute, never a crash) until the gateway ships it.
            debit_to_floor = getattr(billing_repo, "debit_user_to_floor", None)
            if debit_to_floor is None:
                logger.error(
                    "BillingRepository.debit_user_to_floor unavailable — "
                    "carrying back %d cents for %s without debiting",
                    amount,
                    deployment.deployment_id,
                )
                try:
                    self.repository.return_metering_mcents(
                        deployment.deployment_id, mcents=amount * 1000
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to carry back %d cents for %s: %s",
                        amount,
                        deployment.deployment_id,
                        exc,
                    )
                continue

            try:
                _drain = debit_to_floor(
                    user_id=deployment.owner_user_id,
                    amount_cents=amount,
                    kind="usage",
                    reference_id=deployment.deployment_id,
                    description=(
                        self._private_model_charge_description(workload, gpu_count, hourly_cents)
                        if private_model
                        else metering.rental_charge_description(gpu_count, hourly_cents)
                    ),
                    node_id=deployment.node_id,
                )
            except KeyError:
                # User not found — skip (matches prior behavior).
                continue
            # debit_user_to_floor returns a dict, NOT a tuple.
            debited = int(_drain.get("debited_cents", 0))
            shortfall = int(_drain.get("shortfall_cents", 0))

            if debited > 0:
                result[deployment.deployment_id] = debited

            if shortfall > 0:
                # Carry the undebited whole-cents back onto the accumulator so
                # accrue_metering's eager remainder decrement isn't lost (no
                # free compute). Then suspend — the balance is now exhausted.
                try:
                    self.repository.return_metering_mcents(
                        deployment.deployment_id,
                        mcents=shortfall * 1000,
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to carry back %d undebited cents for %s: %s",
                        shortfall,
                        deployment.deployment_id,
                        exc,
                    )
                logger.warning(
                    "Suspending deployment %s — user %s balance drained (debited %d, shortfall %d)",
                    deployment.deployment_id,
                    deployment.owner_user_id,
                    debited,
                    shortfall,
                )
                try:
                    self.update_deployment_status(
                        DeploymentStatusUpdate(
                            deployment_id=deployment.deployment_id,
                            state=DeploymentState.SUSPENDED,
                            error="Insufficient balance — top up your credits to resume",
                            suspended_reason="balance",
                        )
                    )
                    self.metrics.increment("deployment.suspended.insufficient_balance")
                except Exception as exc:
                    logger.error("Failed to suspend deployment %s: %s", deployment.deployment_id, exc)

        if result:
            self.metrics.increment("metering.cycles")
            logger.info("Metered %d deployments, total %d cents", len(result), sum(result.values()))

        return result

    # --- Settlement: every started minute a deployment was READY ---

    #: The most a settlement charges for the time since the meter's last tick.
    #: The meter ticks about every 60 s, so this only bounds a stale tick (the
    #: control plane was down, the meter stalled), never a normal stop.
    SETTLE_TAIL_MAX_SECONDS = 90.0

    def settle_ready_spell(
        self, deployment: DeploymentRecord, *, ended_at: datetime | None = None, silent: bool | None = None,
    ) -> int:
        """Charge what a READY spell still owes as it ends (stopped, failed,
        deleted, paused for balance, a spend limit or idleness, moved): the
        rule is every started minute it was READY, at the meter's rate (per
        GPU × GPUs × running instances). The meter charged it minute by
        minute as it ran; this adds the seconds since its last tick, the rest
        of the started minute, and the sub-cent remainder it carried, rounded
        up to a cent. So a 10 s rental pays one minute and a 61 s one two.

        `deployment` is the record as it was while READY (its rate, instances
        and machine). Time its machine was silent is never charged: the meter
        skipped those ticks, and while it is silent as it ends (`silent`,
        found from its heartbeat when None) the time since the last tick is
        left out too. A deployment never READY has no spell and pays nothing.

        Settled once per spell whatever calls it (a repeated stop, a machine
        re-reporting, the reaper and the user together): the spell is closed
        under its row lock (settle_metering_spell). Never raises; returns the
        cents debited."""
        ended_at = ended_at or datetime.now(UTC)
        try:
            workload = self.repository.get_workload(deployment.workload_id)
            private_model = self.is_private_model(deployment, workload)
            billed = bool(deployment.owner_user_id) and not (
                workload is not None and workload.kind == WorkloadKind.INFERENCE and not private_model
            )
            gpu_count = workload.requirements.gpu_count if workload else 1
            hourly_cents = deployment.hourly_rate_cents or 10
            instances = max(deployment.ready_instances or 0, 1)
            if silent is None:
                silent = self._box_silent(deployment, ended_at)
            settled = self.repository.settle_metering_spell(
                deployment.deployment_id,
                ended_at=ended_at,
                mcents_per_hour=hourly_cents * 1000 * gpu_count * instances if billed else 0,
                charge_tail=billed and not silent,
                max_tail_seconds=self.SETTLE_TAIL_MAX_SECONDS,
            )
        except Exception as exc:
            logger.error("Failed to settle the ready spell of %s: %s", deployment.deployment_id, exc)
            return 0
        if settled is None or not billed or settled["cents"] <= 0:
            return 0
        cents = settled["cents"]
        description = (
            self._private_model_charge_description(workload, gpu_count, hourly_cents)
            if private_model
            else metering.rental_charge_description(gpu_count, hourly_cents)
        ) + " (final minute)"
        try:
            drained = self._settlement_billing().debit_user_to_floor(
                user_id=deployment.owner_user_id,
                amount_cents=cents,
                kind="usage",
                reference_id=deployment.deployment_id,
                description=description,
                node_id=deployment.node_id,
            )
        except KeyError:
            return 0  # the account is gone
        except Exception as exc:
            logger.error("Failed to debit the settlement of %s (%d cents): %s", deployment.deployment_id, cents, exc)
            drained = {"debited_cents": 0, "shortfall_cents": cents}
        debited = int(drained.get("debited_cents", 0))
        shortfall = int(drained.get("shortfall_cents", 0))
        if shortfall > 0:
            # Still owed: carried on the row like the meter's shortfall, and
            # charged by the meter if it runs again (a top-up and resume).
            try:
                self.repository.return_metering_mcents(deployment.deployment_id, mcents=shortfall * 1000)
            except Exception as exc:
                logger.error("Failed to carry back %d settlement cents for %s: %s",
                             shortfall, deployment.deployment_id, exc)
        if debited > 0:
            self.metrics.increment("metering.settlements")
            logger.info("Settled %s: %d cents for %d started minutes (%.0f s ready)",
                        deployment.deployment_id, debited, settled["minutes"], settled["billed_seconds"])
        return debited

    def _settlement_billing(self):
        """The BillingRepository settlements debit through: one per service,
        from the environment as the meter's (the same database)."""
        repo = getattr(self, "_settlement_billing_repo", None)
        if repo is None:
            from greencompute_gateway.infrastructure.billing_repository import BillingRepository

            repo = self._settlement_billing_repo = BillingRepository()
        return repo

    def settle_unsettled_spells(self, now: datetime | None = None) -> int:
        """Settle spells still open on deployments that are no longer READY:
        ended by a path that didn't settle them, or a crash between the state
        change and the settlement. The end is taken as the row's last change
        (when it left READY, as near as is known). Returns how many."""
        now = now or datetime.now(UTC)
        count = 0
        for deployment_id, changed_at in self.repository.list_unsettled_spells():
            # One row that can't be read or settled doesn't hold up the rest.
            try:
                deployment = self.repository.get_deployment(deployment_id)
                if deployment is None or deployment.state == DeploymentState.READY:
                    continue
                self.settle_ready_spell(deployment, ended_at=min(changed_at or now, now))
                count += 1
            except Exception:
                logger.exception("settling the ended spell of %s failed", deployment_id)
        return count

    def pending_usage_cents(self, user_id: str, now: datetime | None = None) -> int:
        """What the account has used but not yet been charged, in whole cents
        (each deployment rounded up): the seconds its READY rentals and
        private models ran since the meter's last tick (none while a machine
        is silent, at most SETTLE_TAIL_MAX_SECONDS), plus the sub-cent
        remainders and any shortfall carried on its deployments that can
        still be charged. The balance less this is what is really left.

        It is on every balance read (the website polls it), so it takes a
        fixed number of queries: one, finding nothing, for an account with
        nothing running or owed; else one each for those deployments, their
        workloads, their machines' heartbeats and their nodes' last reports.
        The meter's rules (hourly_charge_cents, _box_silent) applied to them."""
        now = now or datetime.now(UTC)
        rows = self.repository.metering_pending(user_id)
        if not rows:
            return 0
        running = {
            r["deployment_id"] for r in rows
            if r["state"] == DeploymentState.READY.value and r["metered_until"] is not None and not r["metered_silent"]
        }
        live = [r for r in rows if r["deployment_id"] in running]
        workloads = self.repository.get_workloads({r["workload_id"] for r in live}) if live else {}
        heartbeats = self.repository.heartbeats_seen({r["hotkey"] for r in live if r["hotkey"]}) if live else {}
        nodes = self.repository.nodes_seen({r["node_id"] for r in live if r["node_id"]}) if live else {}
        total = 0
        for row in rows:
            mcents = max(0, row["remainder_mcents"])
            if row["deployment_id"] in running:
                workload = workloads.get(row["workload_id"])
                shared_model = workload is not None and workload.kind == WorkloadKind.INFERENCE and not (
                    row["owner_user_id"] and metering.is_private_model(
                        row["owner_user_id"], workload.kind, workload.workload_id, workload.metadata))
                silent = self._silent_at(row["hotkey"], heartbeats.get(row["hotkey"]), row["node_id"] in nodes,
                                         nodes.get(row["node_id"]), now)
                if not shared_model and not silent:
                    gpu_count = (workload.requirements.gpu_count if workload else 1) or 1
                    per_hour = (row["hourly_rate_cents"] or 10) * gpu_count * max(row["ready_instances"] or 0, 1)
                    tail = min(max(0.0, (now - row["metered_until"]).total_seconds()), self.SETTLE_TAIL_MAX_SECONDS)
                    mcents += round(per_hour * 1000 * tail / 3600)
            total += -(-mcents // 1000)
        return total

    def hourly_charge_cents(
        self, deployment: DeploymentRecord, workload: WorkloadSpec | None = None, *, now: datetime | None = None,
    ) -> int | None:
        """What the hourly meter charges this deployment per hour while it is
        READY: None when it isn't billed by the hour at all (no owner, or a
        shared catalog model, which is paid per token), 0 while its machine
        isn't reporting (kept, not billed), else the locked rate (or the
        legacy 10c the meter also falls back to) per GPU for the one instance
        that runs. meter_usage's own rules, so the credit forecast and
        auto-resume can't drift from the ledger."""
        if not deployment.owner_user_id:
            return None
        if workload is None:
            workload = self.repository.get_workload(deployment.workload_id)
        if workload is not None and workload.kind == WorkloadKind.INFERENCE and not self.is_private_model(deployment, workload):
            return None
        if self._box_silent(deployment, now or datetime.now(UTC)):
            return 0
        gpu_count = (workload.requirements.gpu_count if workload else 1) or 1
        return (deployment.hourly_rate_cents or 10) * gpu_count * max(deployment.ready_instances or 0, 1)

    def is_private_model(self, deployment: DeploymentRecord, workload: WorkloadSpec | None = None) -> bool:
        """A customer's own model (domain.metering.is_private_model): billed by
        the hour while READY, like a rental, and never per token."""
        if not deployment.owner_user_id:
            return False
        workload = workload or self.repository.get_workload(deployment.workload_id)
        return workload is not None and metering.is_private_model(
            deployment.owner_user_id, workload.kind, workload.workload_id, workload.metadata
        )

    @staticmethod
    def _private_model_charge_description(
        workload: WorkloadSpec | None, gpu_count: int, hourly_cents: int
    ) -> str:
        """e.g. "Private model Llama-3.1-8B-Instruct · 1 GPU at $0.40/hr"."""
        name = None
        if workload is not None:
            model_id = getattr(workload.runtime, "model_identifier", None)
            name = workload.display_name or (model_id.rsplit("/", 1)[-1] if model_id else None) or workload.name
        gpus = "1 GPU" if gpu_count == 1 else f"{gpu_count} GPUs"
        each = "" if gpu_count == 1 else " each"
        return f"Private model {name or 'deployment'} · {gpus} at ${hourly_cents / 100:.2f}/hr{each}"

    def _is_rental(self, deployment: DeploymentRecord, workload: WorkloadSpec | None = None) -> bool:
        """A pod or VM rental. The saved-pod lifecycle (storage charge, delete
        deadline) is for these only: a private model is also SUSPENDED when it
        sits idle, and was being billed storage as a 'saved pod'."""
        workload = workload or self.repository.get_workload(deployment.workload_id)
        return workload is not None and workload.kind != WorkloadKind.INFERENCE

    def suspension_terms(
        self, deployment: DeploymentRecord, workload: WorkloadSpec | None = None
    ) -> tuple[int, datetime | None]:
        """For a suspended rental: what it costs per day while it waits (cents)
        and when the reaper deletes it, by the same rules as meter_pod_storage
        and reap_exhausted_pods. (0, None) for anything else."""
        if (
            deployment.state != DeploymentState.SUSPENDED
            or deployment.suspended_at is None
            or not self._is_rental(deployment, workload)
        ):
            return 0, None
        from greencompute_protocol.billing_rates import STORAGE_CENTS_PER_DAY

        saved = deployment.save_on_exhaustion
        cents = STORAGE_CENTS_PER_DAY if saved and settings.pod_storage_billing_enabled else 0
        deletes_at = None
        if settings.pod_exhaustion_reaper_enabled:
            keep = (
                timedelta(days=settings.pod_saved_retention_days)
                if saved
                else timedelta(minutes=settings.pod_unsaved_grace_minutes)
            )
            deletes_at = self._ensure_utc(deployment.suspended_at) + keep
        return cents, deletes_at

    def meter_pod_storage(self) -> dict[str, int]:
        """Charge SAVED suspended pods a per-day storage hold ($1/day) as a
        NEGATIVE-balance debt, so a later top-up settles it via ordinary balance
        arithmetic. Gated by settings.pod_storage_billing_enabled. Only SUSPENDED
        pods with save_on_exhaustion=True and a post-feature suspended_at stamp
        are billed (pre-existing suspended pods are grandfathered). The 30-day
        reaper bounds the worst-case debt to ~$30. Returns deployment_id -> cents
        debited this cycle."""
        if not settings.pod_storage_billing_enabled:
            return {}
        from greencompute_gateway.infrastructure.billing_repository import BillingRepository
        from greencompute_protocol.billing_rates import (
            STORAGE_CENTS_PER_DAY,
            storage_mcents_per_minute,
        )

        billing_repo = BillingRepository()
        debit = getattr(billing_repo, "debit_user", None)
        if debit is None:
            return {}
        add_mcents = storage_mcents_per_minute()
        result: dict[str, int] = {}
        for deployment in self.repository.list_deployments_by_state(DeploymentState.SUSPENDED):
            if not deployment.owner_user_id or not deployment.save_on_exhaustion:
                continue
            if deployment.suspended_at is None:
                continue  # grandfathered pre-feature suspend — never bill
            if not self._is_rental(deployment):
                continue  # an idle private model, not a saved pod
            whole_cents = self.repository.accrue_storage(
                deployment.deployment_id, add_mcents=add_mcents
            )
            if whole_cents <= 0:
                continue
            try:
                debit(
                    user_id=deployment.owner_user_id,
                    amount_cents=whole_cents,
                    kind="storage",
                    reference_id=deployment.deployment_id,
                    description=f"Saved-pod storage ${STORAGE_CENTS_PER_DAY / 100:.2f}/day",
                    allow_negative=True,
                )
            except KeyError:
                continue
            result[deployment.deployment_id] = whole_cents
        if result:
            self.metrics.increment("storage.cycles")
            logger.info(
                "Storage-billed %d saved pods, total %d cents",
                len(result),
                sum(result.values()),
            )
        return result

    def reap_exhausted_pods(self, now: datetime | None = None) -> list[str]:
        """Terminate suspended pods past their retention window. Gated by
        settings.pod_exhaustion_reaper_enabled. Only acts on pods carrying a
        post-feature suspended_at stamp (pre-existing suspended pods are
        grandfathered out entirely). Opt-OUT pods (save_on_exhaustion=False) are
        deleted pod_unsaved_grace_minutes after suspend; SAVED pods after
        pod_saved_retention_days. Returns the reaped deployment IDs."""
        if not settings.pod_exhaustion_reaper_enabled:
            return []
        observed_at = now or datetime.now(UTC)
        grace_seconds = settings.pod_unsaved_grace_minutes * 60
        retention_seconds = settings.pod_saved_retention_days * 86400
        reaped: list[str] = []
        for deployment in self.repository.list_deployments_by_state(DeploymentState.SUSPENDED):
            if deployment.suspended_at is None:
                continue  # grandfathered — never auto-reap
            if not self._is_rental(deployment):
                continue  # idle private models keep their own lifecycle
            age =(observed_at - self._ensure_utc(deployment.suspended_at)).total_seconds()
            deadline = retention_seconds if deployment.save_on_exhaustion else grace_seconds
            if age < deadline:
                continue
            # Why it was paused: an empty balance, or a spend limit.
            paused_by = (
                "a spend limit paused it"
                if deployment.suspended_reason == self.SUSPENDED_FOR_SPEND_LIMIT
                else "credits ran out"
            )
            reason = (
                f"saved-pod retention expired ({settings.pod_saved_retention_days}d)"
                if deployment.save_on_exhaustion
                else f"unsaved pod removed {settings.pod_unsaved_grace_minutes}min after {paused_by}"
            )
            try:
                self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment.deployment_id,
                        state=DeploymentState.TERMINATED,
                        error=reason,
                    )
                )
                self.metrics.increment(
                    "deployment.reaped.saved"
                    if deployment.save_on_exhaustion
                    else "deployment.reaped.unsaved"
                )
                reaped.append(deployment.deployment_id)
                logger.info("Reaped suspended deployment %s — %s", deployment.deployment_id, reason)
            except Exception as exc:
                logger.error("Failed to reap deployment %s: %s", deployment.deployment_id, exc)
        return reaped


    #: `suspended_reason` for a deployment paused at a spend limit (a key's,
    #: the account's, or a new wallet account's first-week one). Not "balance",
    #: so credit_watch's auto-resume after a top-up leaves it alone: it resumes
    #: by hand once the spending is back under the limit.
    SUSPENDED_FOR_SPEND_LIMIT = "spend_limit"

    def _pause_at_spend_limit(self, deployment: DeploymentRecord, reason: str, metric: str) -> bool:
        """Pause a running deployment at a spend limit the way the meter
        pauses one whose balance ran out (meter_usage): SUSPENDED, so its disk
        is kept (a saved pod for the saved-pod retention, at the storage
        charge; otherwise the unsaved grace) and it can be resumed. Only READY
        deployments are passed in, so one already paused isn't paused again."""
        try:
            self.update_deployment_status(
                DeploymentStatusUpdate(
                    deployment_id=deployment.deployment_id,
                    state=DeploymentState.SUSPENDED,
                    error=reason,
                    suspended_reason=self.SUSPENDED_FOR_SPEND_LIMIT,
                )
            )
        except Exception as exc:
            logger.error("Failed to pause deployment %s at a spend limit: %s", deployment.deployment_id, exc)
            return False
        self.metrics.increment(metric)
        logger.info("Paused deployment %s: %s", deployment.deployment_id, reason)
        return True

    def stop_rentals_over_key_limits(self) -> list[str]:
        """Pause (suspend) running rentals started by an API key that has
        reached its spend limit for the last 24 hours, so the limit actually
        stops spending rather than only blocking new rentals; their disks are
        kept as when credit runs out. Returns the paused deployment ids."""
        from greencompute_persistence.key_limits import key_spend_cents, keys_with_spend_limits

        limits = keys_with_spend_limits(self.repository.session_factory)
        if not limits:
            return []
        spent: dict[str, int] = {}
        paused: list[str] = []
        for deployment in self.repository.list_deployments_by_state(DeploymentState.READY):
            key_id = deployment.created_by_key_id
            if key_id not in limits:
                continue
            if key_id not in spent:
                spent[key_id] = key_spend_cents(self.repository.session_factory, key_id)
            if spent[key_id] < limits[key_id]:
                continue
            reason = (
                f"paused: its API key reached its spend limit of ${limits[key_id] / 100:.2f} for the last 24 hours"
            )
            if self._pause_at_spend_limit(deployment, reason, "deployment.suspended.key_limit"):
                paused.append(deployment.deployment_id)
        return paused

    def stop_rentals_over_account_limits(self) -> list[str]:
        """Pause (suspend) the running deployments of an account that has
        reached its spend limit for the last 24 hours, every key together: the
        one its owner set (key_limits.account_own_limits) or, for a new wallet
        account, its first-week limit (key_limits.new_account_limits),
        whichever is stricter. The same pause as at a key's limit
        (stop_rentals_over_key_limits), so the limit holds for rentals already
        running, not only new ones. Returns the paused deployment ids."""
        from greencompute_persistence.key_limits import (
            NEW_ACCOUNT,
            account_spend_cents,
            accounts_with_spend_limits,
            new_account_lift_text,
            new_account_limits,
            stricter,
        )

        sf = self.repository.session_factory
        own_limits = accounts_with_spend_limits(sf)
        # user -> (limit in cents, its source) when over it, else None
        verdict: dict[str, tuple[int, str] | None] = {}
        new_by_user: dict[str, dict | None] = {}
        paused: list[str] = []
        for deployment in self.repository.list_deployments_by_state(DeploymentState.READY):
            user_id = deployment.owner_user_id
            if not user_id:
                continue
            if user_id not in verdict:
                new = new_by_user[user_id] = new_account_limits(sf, user_id)
                limit, source = stricter(
                    own_limits.get(user_id), round(new["daily_spend_limit_usd"] * 100) if new else None)
                over = limit is not None and account_spend_cents(sf, user_id) >= limit
                verdict[user_id] = (limit, source) if over else None
            if verdict[user_id] is None:
                continue
            limit, source = verdict[user_id]
            if source == NEW_ACCOUNT:
                reason = (
                    f"paused: a new wallet account can spend ${limit / 100:.2f} in 24 hours in its first "
                    f"week, and this one has; to lift the limit, {new_account_lift_text(new_by_user[user_id])}"
                )
                metric = "deployment.suspended.new_account_limit"
            else:
                reason = (
                    f"paused: its account reached its spend limit of ${limit / 100:.2f} for the last 24 hours "
                    "(Settings > Account limits)"
                )
                metric = "deployment.suspended.account_spend_limit"
            if self._pause_at_spend_limit(deployment, reason, metric):
                paused.append(deployment.deployment_id)
        return paused

    def stop_expired_runtimes(self, now: datetime | None = None) -> list[str]:
        """Terminate ready deployments that have run for their
        max_runtime_minutes since ready_at, so a crashed or forgotten client
        stops paying. Returns the stopped deployment ids."""
        observed_at = now or datetime.now(UTC)
        stopped: list[str] = []
        for deployment in self.repository.list_deployments_by_state(DeploymentState.READY):
            if not deployment.max_runtime_minutes or deployment.ready_at is None:
                continue
            ran = (observed_at - self._ensure_utc(deployment.ready_at)).total_seconds()
            if ran < deployment.max_runtime_minutes * 60:
                continue
            reason = f"stopped automatically after max_runtime_minutes={deployment.max_runtime_minutes}"
            try:
                self.update_deployment_status(
                    DeploymentStatusUpdate(
                        deployment_id=deployment.deployment_id,
                        state=DeploymentState.TERMINATED,
                        error=reason,
                    )
                )
                self.metrics.increment("deployment.stopped.max_runtime")
                stopped.append(deployment.deployment_id)
                logger.info("Stopped deployment %s: %s", deployment.deployment_id, reason)
            except Exception as exc:
                logger.error("Failed to stop deployment %s at its runtime cap: %s", deployment.deployment_id, exc)
        return stopped


service = ControlPlaneService()
