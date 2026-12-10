from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import BigInteger, JSON, Boolean, Date, DateTime, Float, Index, Integer, String, Text, false, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class MinerORM(Base):
    __tablename__ = "miners"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    payout_address: Mapped[str] = mapped_column(String(256))
    api_base_url: Mapped[str] = mapped_column(String(512))
    validator_url: Mapped[str] = mapped_column(String(512))
    auth_secret: Mapped[str] = mapped_column(String(255))
    drained: Mapped[bool] = mapped_column(Boolean, default=False)
    supported_workload_kinds: Mapped[list[str]] = mapped_column(JSON)


class UserORM(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    bio: Mapped[str | None] = mapped_column(Text, nullable=True)
    website: Mapped[str | None] = mapped_column(String(255), nullable=True)
    profile_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    balance_credits: Mapped[int] = mapped_column(BigInteger, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # "wallet" for an account created by signing in with a wallet (no email,
    # no password); NULL for every account made through the website's email
    # or Google sign-up. New wallet accounts get lower limits for a week.
    signup_method: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # When the website confirmed the account's email by a link sent to it.
    # Only the website server sets it: an email typed into PATCH
    # /platform/users/{id} is a contact address, not proof of anything.
    email_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Limits the customer sets for the whole account, every key together
    # (GET/PUT /platform/account/limits): spend in any 24 hours and rentals
    # running at once. NULL: no limit.
    daily_spend_limit_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    max_active_rentals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Set by staff: the account's keys and wallets are refused until it is
    # cleared (gateway application/account_suspension.py).
    suspended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    suspended_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    suspended_notified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AdminAccountORM(Base):
    """Accounts with admin access to the website. Bound to the account (not
    the email string) when added, so registering later with an admin's email
    gives nothing. Each gets a managed admin key the website uses for admin
    pages; removing the row deletes that key."""

    __tablename__ = "admin_accounts"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(255))
    added_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class APIKeyORM(Base):
    __tablename__ = "api_keys"

    key_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(64))
    admin: Mapped[bool] = mapped_column(Boolean, default=False)
    scopes: Mapped[list[str]] = mapped_column(JSON)
    secret: Mapped[str] = mapped_column(String(255), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Optional limits: rentals running at once, and spend in any 24 hours.
    max_active_rentals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    daily_spend_limit_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # "<chain>:<address>" when the key was issued by signing in with that
    # wallet (POST /platform/auth/wallet/verify). Signing in again revokes
    # exactly these, never the website's key or keys the user made.
    issued_by_wallet: Mapped[str | None] = mapped_column(String(160), nullable=True, index=True)
    # When the key stops working (401 api_key_expired); NULL: never. A key
    # made with an expiring key never outlives it.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class HeartbeatORM(Base):
    __tablename__ = "heartbeats"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    healthy: Mapped[bool] = mapped_column(Boolean, default=True)
    active_deployments: Mapped[int] = mapped_column(Integer, default=0)
    active_leases: Mapped[int] = mapped_column(Integer, default=0)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CapacityORM(Base):
    __tablename__ = "capacities"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    nodes: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ServerORM(Base):
    __tablename__ = "servers"

    server_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    hostname: Mapped[str | None] = mapped_column(String(255), nullable=True)
    api_base_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    validator_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class NodeInventoryORM(Base):
    """The latest inventory each machine reported to the control plane
    (POST /miner/v1/capacity, a request signed by the reporting miner
    hotkey): the GPU model and count the node agent is configured with, and
    observed_at, the report time by the machine's own clock. The validator's
    capacity audit (services/validator/.../infrastructure/capacity_evidence.py)
    takes on-demand evidence from this table: listed machines for the audit,
    and machines that reported within the online window for the weights. A
    report time too far ahead of the validator's clock is not believed."""

    __tablename__ = "node_inventory"

    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    server_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CapacityHistoryORM(Base):
    __tablename__ = "capacity_history"

    history_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    server_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    node_id: Mapped[str] = mapped_column(String(128), index=True)
    available_gpus: Mapped[int] = mapped_column(Integer)
    total_gpus: Mapped[int] = mapped_column(Integer)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class WorkloadORM(Base):
    __tablename__ = "workloads"

    workload_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(100))
    image: Mapped[str] = mapped_column(String(512))
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    readme: Mapped[str | None] = mapped_column(Text, nullable=True)
    logo_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    workload_alias: Mapped[str | None] = mapped_column(String(100), nullable=True, unique=True, index=True)
    ingress_host: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True, index=True)
    kind: Mapped[str] = mapped_column(String(32))
    security_tier: Mapped[str] = mapped_column(String(32))
    pricing_class: Mapped[str] = mapped_column(String(32))
    requirements: Mapped[dict[str, Any]] = mapped_column(JSON)
    runtime: Mapped[dict[str, Any]] = mapped_column(JSON)
    lifecycle: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    public: Mapped[bool] = mapped_column(Boolean, default=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DeploymentORM(Base):
    __tablename__ = "deployments"

    deployment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    # The renter's name for it (passed to a pod as GC_DEPLOYMENT_NAME).
    name: Mapped[str | None] = mapped_column(String(48), nullable=True)
    owner_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    hotkey: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    requested_instances: Mapped[int] = mapped_column(Integer)
    ready_instances: Mapped[int] = mapped_column(Integer, default=0)
    endpoint: Mapped[str | None] = mapped_column(String(512), nullable=True)
    ssh_private_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    port_mappings: Mapped[dict[int, int]] = mapped_column(JSON, default=dict)
    # The pod's SSH host public keys ("type base64") from its last ready report.
    ssh_host_keys: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    # When the deployment first became ready (billing start), and the optional
    # automatic stop after that many minutes.
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    max_runtime_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # The API key that created it, so that key's limits apply.
    created_by_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    hourly_rate_cents: Mapped[int] = mapped_column(Integer, default=10)
    metering_remainder_mcents: Mapped[int] = mapped_column(Integer, default=0)
    # The hourly meter never charges for time before this: stamped each time
    # the deployment becomes READY, or by the first metering pass that finds a
    # READY private model without one (one already running when private models
    # started being billed by the hour), so it is charged from then, not from
    # ready_at. NULL on rentals that were running before it existed.
    billable_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # The current READY spell, for the settlement when it leaves READY (a
    # rental pays for every started minute it was READY): metered_until is
    # up to when the meter accounted for it (charged, or skipped while the
    # machine was silent), spell_billed_seconds / spell_billed_mcents what it
    # charged. Opened when the deployment becomes READY (or on the meter's
    # first tick for one without), cleared by the settlement: NULL
    # metered_until = no open spell.
    metered_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # The meter's last tick of the spell was skipped (machine silent): the
    # time since isn't charged by the settlement either.
    metered_silent: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    spell_billed_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    spell_billed_mcents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # Credit-exhaustion lifecycle (opt-in "save my pod").
    # save_on_exhaustion: preserve this pod (storage-billed) when credits run
    #   out instead of deleting it shortly after. Defaults TRUE (opt-OUT) so a
    #   customer's work is saved by default; they can untick to let it delete.
    # suspended_at: when the pod last entered SUSPENDED — the clock for the
    #   delete reaper and storage accrual. NULL on pre-existing suspended pods,
    #   which grandfathers them out of the reaper entirely.
    # storage_remainder_mcents: sub-cent storage-charge accumulator, mirrors
    #   metering_remainder_mcents.
    save_on_exhaustion: Mapped[bool] = mapped_column(Boolean, default=True)
    # resume_on_topup: opt-in; the gateway's credit watch resumes this pod
    #   once a top-up again covers an hour of it (credit_watch.auto_resume_once).
    resume_on_topup: Mapped[bool] = mapped_column(Boolean, default=False)
    suspended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # suspended_reason: "balance" | "idle" | "resuming" | NULL — for code that
    #   acts on WHY (auto-resume); last_error is for people and gets rewritten.
    suspended_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    storage_remainder_mcents: Mapped[int] = mapped_column(Integer, default=0)
    deployment_fee_usd: Mapped[float] = mapped_column(Float, default=0.0)
    fee_acknowledged: Mapped[bool] = mapped_column(Boolean, default=True)
    warmup_state: Mapped[str] = mapped_column(String(32), default="pending")
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_retry_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    retry_exhausted: Mapped[bool] = mapped_column(Boolean, default=False)
    health_check_failures: Mapped[int] = mapped_column(Integer, default=0)
    # Distributed-replica membership. NULL for every ordinary single-node
    # deployment. When set, this row is ONE RANK of a model served across
    # several nodes as a single engine:
    #   {"replica_id", "role": "head"|"worker", "rank", "node_count",
    #    "gpus_per_node", "tensor_parallel_size", "pipeline_parallel_size",
    #    "head_host"}
    # The node-agent reads it to decide whether to bring up a Ray head + serve,
    # or join the head and donate GPUs (see multinode_launch.py).
    multi_node: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FleetORM(Base):
    """"Keep N running" (gateway application/fleets.py): a target count of
    rentals from one workload, filled and refilled by the fleet loop."""
    __tablename__ = "fleets"

    fleet_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(String(64), index=True)
    created_by_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    workload_id: Mapped[str] = mapped_column(String(64))
    name_prefix: Mapped[str] = mapped_column(String(44))
    target: Mapped[int] = mapped_column(Integer)
    # True: replace members that stop. False: start `target` once, then done.
    replace: Mapped[bool] = mapped_column(Boolean, default=True)
    # active | paused | completed | stopped
    state: Mapped[str] = mapped_column(String(16), default="active", index=True)
    status_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    max_runtime_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    save_on_exhaustion: Mapped[bool] = mapped_column(Boolean, default=False)
    resume_on_topup: Mapped[bool] = mapped_column(Boolean, default=False)
    # Failures before this don't count toward pausing (set on resume).
    failures_reset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Set by DELETE /platform/fleets/{id} (with state "stopped"): no longer
    # listed, and 404 by id.
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class FleetMemberORM(Base):
    """A deployment a fleet started, and its slot (the NN in prefix-NN)."""
    __tablename__ = "fleet_members"

    deployment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    fleet_id: Mapped[str] = mapped_column(String(64), index=True)
    slot: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Set once the fleet sees it ended; `ran`: it was ready at some point.
    # Finished members older than a day are no longer loaded.
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ran: Mapped[bool] = mapped_column(Boolean, default=False)


class CreditWarningORM(Base):
    """The low-credit email a customer last got (gateway credit_watch): the
    level it was for (24 or 2 hours of credit left), so each level is sent
    once per run-down; cleared once they are back above 24 hours or nothing
    of theirs is running, so the next run-down warns again."""
    __tablename__ = "credit_warnings"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    level_hours: Mapped[int | None] = mapped_column(Integer, nullable=True)
    warned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    balance_cents: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LeaseAssignmentORM(Base):
    __tablename__ = "lease_assignments"

    assignment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="assigned")


class GpuReservationORM(Base):
    """Authoritative GPU-reservation ledger.

    A reservation is the scheduler's own record that a deployment holds a
    block of GPUs on a (hotkey, node). It is a SEPARATE source of truth from
    the miner-reported `CapacityORM.available_gpus`, so a stale/clobbering
    heartbeat can never silently free GPUs that the control-plane has
    committed. Effective availability is derived on read as the stricter of
    (physically-reported, total − sum(active reservations)).

    One active reservation per deployment (UNIQUE deployment_id). Releasing a
    reservation sets `status='released'` and stamps `released_at` rather than
    deleting the row, preserving an audit trail. Nothing here touches leases,
    deployment state, balances, or node-agent reconcile.
    """

    __tablename__ = "gpu_reservations"

    reservation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128), index=True)
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_gpu_reservations_hotkey_node_status", "hotkey", "node_id", "status"),
    )


class PlacementORM(Base):
    __tablename__ = "placements"

    placement_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    server_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    node_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="assigned")
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_count: Mapped[int] = mapped_column(Integer, default=0)
    cooldown_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LeaseHistoryORM(Base):
    __tablename__ = "lease_history"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class UsageRecordORM(Base):
    __tablename__ = "usage_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    request_count: Mapped[int] = mapped_column(Integer, default=1)
    streamed_request_count: Mapped[int] = mapped_column(Integer, default=0)
    stream_chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    compute_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms_p95: Mapped[float] = mapped_column(Float, default=0.0)
    occupancy_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class InvocationRecordORM(Base):
    __tablename__ = "invocation_records"

    invocation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    model: Mapped[str] = mapped_column(String(255), index=True)
    api_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    routed_host: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    resolution_basis: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    routing_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    stream: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), index=True, default="succeeded")
    error_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class UserSecretORM(Base):
    __tablename__ = "user_secrets"

    secret_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(128))
    value: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkloadShareORM(Base):
    __tablename__ = "workload_shares"

    share_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    owner_user_id: Mapped[str] = mapped_column(String(64), index=True)
    shared_with_user_id: Mapped[str] = mapped_column(String(64), index=True)
    permission: Mapped[str] = mapped_column(String(32), default="invoke")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DeploymentEventORM(Base):
    __tablename__ = "deployment_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BuildORM(Base):
    __tablename__ = "builds"

    build_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    image: Mapped[str] = mapped_column(String(512), index=True)
    owner_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    context_uri: Mapped[str] = mapped_column(String(1024))
    dockerfile_path: Mapped[str] = mapped_column(String(256))
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    readme: Mapped[str | None] = mapped_column(Text, nullable=True)
    logo_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    public: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), index=True)
    registry_repository: Mapped[str | None] = mapped_column(String(512), nullable=True)
    image_tag: Mapped[str | None] = mapped_column(String(128), nullable=True)
    artifact_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    artifact_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    registry_manifest_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    build_log_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    executor_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    build_duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_operation: Mapped[str | None] = mapped_column(String(128), nullable=True)
    cleanup_status: Mapped[str | None] = mapped_column(String(128), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    retry_exhausted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BuildContextORM(Base):
    __tablename__ = "build_contexts"

    build_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_uri: Mapped[str] = mapped_column(String(1024))
    normalized_context_uri: Mapped[str] = mapped_column(String(1024))
    dockerfile_path: Mapped[str] = mapped_column(String(256))
    dockerfile_object_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    context_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    staged_context_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    context_manifest_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BuildEventORM(Base):
    __tablename__ = "build_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    build_id: Mapped[str] = mapped_column(String(64), index=True)
    stage: Mapped[str] = mapped_column(String(64), index=True)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class BuildAttemptORM(Base):
    __tablename__ = "build_attempts"

    attempt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    build_id: Mapped[str] = mapped_column(String(64), index=True)
    attempt: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="accepted")
    restarted_from_attempt: Mapped[int | None] = mapped_column(Integer, nullable=True)
    restarted_from_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    restart_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    failure_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_operation: Mapped[str | None] = mapped_column(String(128), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BuildJobORM(Base):
    __tablename__ = "build_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    build_id: Mapped[str] = mapped_column(String(64), index=True)
    attempt: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued")
    current_stage: Mapped[str] = mapped_column(String(64), index=True, default="accepted")
    last_completed_stage: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    stage_state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    restarted_from_attempt: Mapped[int | None] = mapped_column(Integer, nullable=True)
    restarted_from_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    restart_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    executor_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    failure_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    progress_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    recovery_count: Mapped[int] = mapped_column(Integer, default=0)
    last_recovered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class BuildJobCheckpointORM(Base):
    __tablename__ = "build_job_checkpoints"

    checkpoint_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(String(64), index=True)
    build_id: Mapped[str] = mapped_column(String(64), index=True)
    attempt: Mapped[int] = mapped_column(Integer, index=True)
    stage: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    message: Mapped[str] = mapped_column(Text)
    recovered: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class BuildLogORM(Base):
    __tablename__ = "build_logs"

    log_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    build_id: Mapped[str] = mapped_column(String(64), index=True)
    attempt: Mapped[int] = mapped_column(Integer, index=True)
    stage: Mapped[str] = mapped_column(String(64), index=True)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class ValidatorCapabilityORM(Base):
    __tablename__ = "validator_capabilities"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class ProbeChallengeORM(Base):
    __tablename__ = "probe_challenges"

    challenge_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ProbeResultORM(Base):
    __tablename__ = "probe_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    challenge_id: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    latency_ms: Mapped[float] = mapped_column(Float)
    throughput: Mapped[float] = mapped_column(Float)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    benchmark_signature: Mapped[str | None] = mapped_column(String(256), nullable=True)
    proxy_suspected: Mapped[bool] = mapped_column(Boolean, default=False)
    readiness_failures: Mapped[int] = mapped_column(Integer, default=0)
    # A.5 audit-trail columns: digests of the exact prompt sent + response
    # received, so auditors can spot miners serving canned / proxied output.
    prompt_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    response_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ScoreCardORM(Base):
    __tablename__ = "scorecards"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    capacity_weight: Mapped[float] = mapped_column(Float)
    reliability_score: Mapped[float] = mapped_column(Float)
    performance_score: Mapped[float] = mapped_column(Float)
    security_score: Mapped[float] = mapped_column(Float)
    fraud_penalty: Mapped[float] = mapped_column(Float)
    utilization_score: Mapped[float] = mapped_column(Float, default=1.0)
    rental_revenue_bonus: Mapped[float] = mapped_column(Float, default=0.0)
    final_score: Mapped[float] = mapped_column(Float, index=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ScoreCardHistoryORM(Base):
    """Append-only history of scorecards, one row per (hotkey, epoch) pair.

    ScoreCardORM keeps 'latest wins' for fast queries; this table is what
    auditors need to re-derive the weights we published each epoch."""

    __tablename__ = "scorecard_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    epoch_id: Mapped[str] = mapped_column(String(64), index=True)
    snapshot_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    capacity_weight: Mapped[float] = mapped_column(Float)
    reliability_score: Mapped[float] = mapped_column(Float)
    performance_score: Mapped[float] = mapped_column(Float)
    security_score: Mapped[float] = mapped_column(Float)
    fraud_penalty: Mapped[float] = mapped_column(Float)
    utilization_score: Mapped[float] = mapped_column(Float, default=1.0)
    rental_revenue_bonus: Mapped[float] = mapped_column(Float, default=0.0)
    final_score: Mapped[float] = mapped_column(Float)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class AuditReportORM(Base):
    """Per-epoch audit report — the canonical artifact that independent
    auditors (greencompute-audit) fetch, SHA256-check against the on-chain
    Commitments hash, and use to replay our scoring math."""

    __tablename__ = "audit_reports"

    epoch_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    netuid: Mapped[int] = mapped_column(Integer, index=True)
    epoch_start_block: Mapped[int] = mapped_column(Integer)
    epoch_end_block: Mapped[int] = mapped_column(Integer, index=True)
    report_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    report_sha256: Mapped[str] = mapped_column(String(64), index=True)
    signature: Mapped[str] = mapped_column(Text, default="")
    signer_hotkey: Mapped[str] = mapped_column(String(128), default="")
    chain_commitment_tx: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class WeightSnapshotORM(Base):
    __tablename__ = "weight_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    netuid: Mapped[int] = mapped_column(Integer, index=True)
    weights: Mapped[dict[str, float]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkflowEventORM(Base):
    __tablename__ = "workflow_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    subject: Mapped[str] = mapped_column(String(128), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(32), index=True, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BusDeliveryORM(Base):
    __tablename__ = "bus_deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), index=True)
    consumer: Mapped[str] = mapped_column(String(128), index=True)
    subject: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Miner whitelist ---


class MinerWhitelistORM(Base):
    __tablename__ = "miner_whitelist"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    label: Mapped[str] = mapped_column(String(255), default="")
    energy_source: Mapped[str] = mapped_column(String(128), default="")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Platform-managed miner wallets ---


class ManagedWalletORM(Base):
    """A coldkey/hotkey pair the platform created and custodies for a provider.

    Lets a GPU operator mine without ever touching btcli: they apply with a
    payout address, we generate the keys, register the neuron on netuid 110 and
    forward their alpha emissions to the address they gave us.

    The two `*_mnemonic_enc` columns hold AES-256-GCM ciphertext from
    `infrastructure.secretbox` — NEVER plaintext, and never returned by any
    public route. `payout_address` is the provider's own address and is the one
    field here they control; it is SS58-checksum-validated before any transfer.

    Off by default (GREENCOMPUTE_MANAGED_WALLETS_ENABLED); while off, the
    validator generates no keypair and moves no funds.
    """

    __tablename__ = "managed_wallets"

    wallet_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    application_id: Mapped[str] = mapped_column(String(64), index=True)
    # Unique: one managed neuron per hotkey, and re-provisioning must never
    # produce two rows racing to register the same identity.
    coldkey_ss58: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    hotkey_ss58: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    coldkey_mnemonic_enc: Mapped[str] = mapped_column(Text)
    hotkey_mnemonic_enc: Mapped[str] = mapped_column(Text)
    payout_address: Mapped[str] = mapped_column(String(128))
    state: Mapped[str] = mapped_column(String(32), index=True)
    netuid: Mapped[int] = mapped_column(Integer, default=110)
    required_funding_tao: Mapped[float] = mapped_column(Float, default=0.0)
    funded_tao: Mapped[float] = mapped_column(Float, default=0.0)
    uid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_paid_alpha: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    funded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    registered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_payout_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class ManagedWalletPayoutORM(Base):
    """One alpha transfer from a managed coldkey to its provider.

    An append-only ledger, separate from the wallet row's running total, because
    `total_paid_alpha` alone cannot answer "did the transfer we submitted before
    the crash actually land?". `extrinsic_hash` is the on-chain receipt and is
    unique, so a retry that re-submits the same extrinsic cannot be recorded —
    or paid — twice.
    """

    __tablename__ = "managed_wallet_payouts"

    payout_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    wallet_id: Mapped[str] = mapped_column(String(64), index=True)
    destination: Mapped[str] = mapped_column(String(128))
    alpha_amount: Mapped[float] = mapped_column(Float)
    netuid: Mapped[int] = mapped_column(Integer, default=110)
    extrinsic_hash: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# --- Green-energy applications ---


class GreenEnergyApplicationORM(Base):
    __tablename__ = "green_energy_applications"

    application_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # Empty for managed-wallet applicants: they have no hotkey until the
    # platform provisions one for them. Kept non-nullable so the legacy
    # self-custody flow (applicant brings their own hotkey) is unchanged.
    hotkey: Mapped[str] = mapped_column(String(128), index=True, default="")
    # Managed-wallet flow: the provider's OWN address, where their alpha is
    # sent. Set instead of `hotkey` when the platform custodies the keys.
    payout_address: Mapped[str | None] = mapped_column(String(128), nullable=True)
    signature: Mapped[str] = mapped_column(Text, default="")
    organization: Mapped[str] = mapped_column(String(255), default="")
    energy_source: Mapped[str] = mapped_column(String(128), default="")
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Full structured form payload — business + DC address, accreditations,
    # renewable energy mix, infrastructure, support, environment, node specs.
    # Schema-less JSON so sales can iterate on the form without a migration.
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class GreenEnergyAttachmentORM(Base):
    __tablename__ = "green_energy_attachments"

    attachment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    application_id: Mapped[str] = mapped_column(String(64), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(128), default="application/octet-stream")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    data_b64: Mapped[str] = mapped_column(Text, default="")
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelCatalogORM(Base):
    """Admin-approved model that the inference pool hosts."""

    __tablename__ = "model_catalog"

    model_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(255), default="")
    hf_repo: Mapped[str] = mapped_column(String(255), default="")
    template: Mapped[str] = mapped_column(String(32), default="vllm")
    min_vram_gb_per_gpu: Mapped[int] = mapped_column(Integer, default=24)
    gpu_count: Mapped[int] = mapped_column(Integer, default=1)
    max_model_len: Mapped[int | None] = mapped_column(Integer, nullable=True)
    visibility: Mapped[str] = mapped_column(String(16), default="public", index=True)
    min_replicas: Mapped[int] = mapped_column(Integer, default=1)
    max_replicas: Mapped[int | None] = mapped_column(Integer, nullable=True)
    admin_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by_hotkey: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Distributed-serving topology for a model too large for one node (see
    # MultiNodeConfig). NULL for ordinary single-node catalog models, which is
    # every existing row. `gpu_count` above stays the single-node ask; when this
    # is set it is authoritative and describes the whole replica.
    multi_node: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Pin a serving image for this model (some models load on exactly one vLLM
    # build). NULL = the miner picks, which is every existing row.
    image_override: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Per-model engine tuning appended to the vLLM argv / exported into the rank
    # containers. NULL for every existing row. Kimi K3 on sm_120 needs
    # `--moe-backend marlin`; modelling every such knob as a column would never
    # keep up with the engine.
    extra_engine_args: Mapped[list | None] = mapped_column(JSON, nullable=True)
    extra_env: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CatalogSubmissionORM(Base):
    """Miner-proposed catalog addition; admin approves/rejects."""

    __tablename__ = "model_catalog_submissions"

    submission_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(128), index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True, default="")
    signature: Mapped[str] = mapped_column(Text, default="")
    # The signed-in account that proposed it, when the website sent its key.
    submitted_by_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    display_name: Mapped[str] = mapped_column(String(255), default="")
    hf_repo: Mapped[str] = mapped_column(String(255), default="")
    template: Mapped[str] = mapped_column(String(32), default="vllm")
    min_vram_gb_per_gpu: Mapped[int] = mapped_column(Integer, default=24)
    gpu_count: Mapped[int] = mapped_column(Integer, default=1)
    max_model_len: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class InferenceDemandStatsORM(Base):
    """Per-minute per-model invocation stats. Keyed by (model_id, window_start)
    where window_start is the minute truncation of the event timestamp."""

    __tablename__ = "inference_demand_stats"

    model_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    invocations: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens_sum: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens_sum: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms_sum: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MinerPayoutAccrualORM(Base):
    """One row per billable inference request. Captures what the miner
    earned for serving the call; aggregation + on-chain payout is a later
    admin job."""

    __tablename__ = "miner_payout_accrual"

    accrual_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    workload_id: Mapped[str] = mapped_column(String(64), index=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    model: Mapped[str] = mapped_column(String(128), default="")
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cents_earned: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


# --- Billing ---


class LedgerEntryORM(Base):
    __tablename__ = "ledger_entries"
    __table_args__ = (Index("ix_ledger_entries_user_created", "user_id", "created_at"),)

    entry_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # Indexed by (user_id, created_at) below, which also serves user_id alone.
    user_id: Mapped[str] = mapped_column(String(64))
    amount_cents: Mapped[int] = mapped_column(BigInteger)
    balance_after: Mapped[int] = mapped_column(BigInteger)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    reference_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # The machine a rental charge was for (node_inventory.node_id), written by
    # the meter: a rental can move to another machine, and a farmer's
    # statement must follow the machine that ran each charge. NULL on other
    # rows and on charges from before 2026-11-24.
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Globally-unique on-chain deposit reference for crypto top-ups, e.g.
    # "usdt-eth:0xabc…:7" (currency:tx_hash:log_index) or "tao:5123456:3"
    # (chain:block:event_index). UNIQUE so a single on-chain transfer can
    # credit at most ONE invoice, ever — this is the idempotency key that
    # stops the "create N same-amount invoices, pay once, get credited N
    # times" exploit. NULL for non-deposit ledger rows (usage, stripe,
    # manual adjustments); SQLite + Postgres both treat multiple NULLs as
    # distinct, so the unique constraint only bites real deposit refs.
    deposit_ref: Mapped[str | None] = mapped_column(String(300), nullable=True, unique=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class InferenceBalanceHoldORM(Base):
    """Short-lived authorization hold against a user's balance for one in-flight
    inference request. The pre-flight gate reserves the request's worst-case
    cost here; the gate's available balance is ``balance_credits - SUM(active
    holds)``, so N concurrent requests from a near-zero balance can't all pass
    (each must fit under the running reservation). The hold is released after
    the real charge settles; ``expires_at`` is a TTL backstop so a crashed /
    abandoned request can't reserve capacity forever. Keyed by request_id."""

    __tablename__ = "inference_balance_holds"

    reference_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # = request_id
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    amount_cents: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class CryptoInvoiceORM(Base):
    __tablename__ = "crypto_invoices"
    __table_args__ = (
        # Two OPEN invoices never ask for the same amount at the same address,
        # so the amount alone tells the deposit watcher whose payment it is.
        Index(
            "uq_crypto_invoices_pending_amount",
            "currency", "deposit_address", "amount_units",
            unique=True,
            postgresql_where=text("status = 'pending' AND amount_units IS NOT NULL"),
            sqlite_where=text("status = 'pending' AND amount_units IS NOT NULL"),
        ),
    )

    invoice_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    currency: Mapped[str] = mapped_column(String(32))
    amount_crypto: Mapped[float] = mapped_column(Float)
    # The exact amount to send, in millionths of the currency (6 decimals).
    # NULL on invoices created before amounts were made unique.
    amount_units: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    amount_usd: Mapped[float] = mapped_column(Float)
    bonus_pct: Mapped[float] = mapped_column(Float, default=0.0)
    total_credits: Mapped[int] = mapped_column(BigInteger)
    deposit_address: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    tx_hash: Mapped[str | None] = mapped_column(String(256), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # A user's request to have a payment for this invoice checked by hand:
    # "open", then "resolved" or "dismissed". tx_hash holds what they reported.
    review_status: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    review_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Why staff dismissed the review or rejected the invoice: a code from the
    # gateway's domain/payment_decisions.REASONS, their own words, and when.
    decision_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CryptoDepositORM(Base):
    """Every transfer the deposit watcher sees arrive at one of our deposit
    addresses, credited or not. Unmatched rows are what a wallet link can
    claim later, and what an admin assigns by hand."""

    __tablename__ = "crypto_deposits"

    # Same key as ledger_entries.deposit_ref, e.g. "tao:9131128:42" or
    # "usdc-base:0xabc…:7".
    deposit_ref: Mapped[str] = mapped_column(String(300), primary_key=True)
    currency: Mapped[str] = mapped_column(String(32), index=True)
    tx_hash: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    sender: Mapped[str] = mapped_column(String(128), index=True)
    deposit_address: Mapped[str] = mapped_column(String(256))
    # Integer amount in the token's smallest unit, with its decimals.
    amount_raw: Mapped[int] = mapped_column(BigInteger)
    decimals: Mapped[int] = mapped_column(Integer)
    block_number: Mapped[int] = mapped_column(BigInteger)
    # USD price of one token when the deposit was seen (1.0 for stablecoins).
    usd_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    # unmatched | credited | ignored (dust worth under a cent) | blocked (the
    # sender is on a sanctions list: never credited, for staff to handle)
    status: Mapped[str] = mapped_column(String(32), default="unmatched", index=True)
    # invoice | invoice_overpay | wallet | wallet_link | admin | sanctions:<source>
    matched_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    invoice_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    credited_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    credited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class VerifiedWalletORM(Base):
    """A wallet whose owner proved control of it by signing a message. Every
    payment it sends to our deposit addresses is credited to that user."""

    __tablename__ = "verified_wallets"
    __table_args__ = (
        # One owner per wallet, or payments would be ambiguous again.
        Index("uq_verified_wallets_chain_address", "chain", "address", unique=True),
    )

    wallet_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    # "bittensor" (TAO, alpha) or "evm" (USDT/USDC on Ethereum and Base).
    chain: Mapped[str] = mapped_column(String(16))
    # SS58 (prefix 42) for bittensor, lowercase 0x-hex for evm.
    address: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Set when a live check (the Chainalysis oracle) found the wallet
    # sanctioned: the account can't rent while it is set. Hits on the lists
    # are looked up in sanctioned_addresses each time instead, so a
    # delisting there takes effect on the next refresh.
    sanctions_hit: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sanctions_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Whether a signature from this wallet signs in to the account. On for the
    # wallet a wallet account was made with; off for a wallet an account linked
    # to receive payments, until its owner turns it on: a signature phished
    # from a payments wallet (Bittensor extensions don't check the site) must
    # not open the account.
    sign_in: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())


class GammaSpentTotalORM(Base):
    """What a hotkey has spent at one of our gamma service hotkeys, as the
    chain's GammaSpent(netuid, service, hotkey) read at the last finalized
    block the gamma watcher looked at. Nothing is sent to us when a customer
    pays in gamma: accepting it is crediting the growth of this total.

    `subnet_counter` is the subnet's RegisteredSubnetCounter when the total
    was read: dissolving the subnet clears the chain's totals, so a total
    under an older counter counts from zero again."""

    __tablename__ = "gamma_spent_totals"

    netuid: Mapped[int] = mapped_column(Integer, primary_key=True)
    service_hotkey: Mapped[str] = mapped_column(String(64), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(64), primary_key=True)
    subnet_counter: Mapped[int] = mapped_column(BigInteger, default=0)
    # Gamma in its smallest unit (1e9 per gamma, $1 each).
    total_raw: Mapped[int] = mapped_column(BigInteger, default=0)
    # customer (credited to user_id) | treasury (our own buyback, never
    # credited) | blocked (a sanctioned wallet: never credited)
    kind: Mapped[str] = mapped_column(String(16))
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # Every cent credited for this total so far, bonus included.
    credited_cents: Mapped[int] = mapped_column(BigInteger, default=0)
    last_block: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class GammaSpendORM(Base):
    """Each growth of a GammaSpent total the watcher saw: a customer's gamma
    payment (credited; also a crypto_deposits row with currency "gamma"), a
    buyback our treasury hotkey spent (never credited), or a spend from a
    sanctioned wallet (blocked). The public record of revenue paid or bought
    back in gamma."""

    __tablename__ = "gamma_spends"

    # "gamma:<netuid>:<counter>:<service>:<hotkey>:<total_raw after>": a total
    # only grows, so this names one growth; the ledger's deposit_ref for a
    # customer's.
    spend_id: Mapped[str] = mapped_column(String(300), primary_key=True)
    netuid: Mapped[int] = mapped_column(Integer)
    subnet_counter: Mapped[int] = mapped_column(BigInteger, default=0)
    service_hotkey: Mapped[str] = mapped_column(String(64))
    hotkey: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    amount_raw: Mapped[int] = mapped_column(BigInteger)
    total_raw: Mapped[int] = mapped_column(BigInteger)
    # The finalized block the growth was read at: the spend is in it or in
    # one of the blocks since the watcher's previous read.
    block_number: Mapped[int] = mapped_column(BigInteger, index=True)
    # The spend_gamma extrinsic, when the watcher found the spend's event
    # (it reads totals; events only for the few blocks since its last read).
    tx_hash: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # A customer's spend: the cents credited for it so far, and the cents
    # not yet credited (credited later, oldest spend first; application/gamma.py).
    credited_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    waiting_cents: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    # The coldkey that owned the hotkey's deposit when it spent, so that
    # gamma which waits can be screened again before it is credited.
    coldkey: Mapped[str | None] = mapped_column(String(64), nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class FarmerORM(Base):
    """A GPU provider ("farmer"): whose machines these are, and the terms we
    pay them on. The public report shows only `public_label` ("Farmer A");
    the name and terms are for staff."""

    __tablename__ = "farmers"

    farmer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    public_label: Mapped[str] = mapped_column(String(64), unique=True)
    # The provider's own miner hotkey on the subnet (its "proxy miner"): the
    # hotkey that writes its GPU capacity on chain, which the validator
    # audits against this provider's machines and contracts. None until it
    # has one.
    hotkey: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    # {"usd_per_gpu_hour", "revenue_share_pct", "monthly_fee_usd"}:
    # what a monthly statement owes; any may be absent.
    terms: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class NodeFarmerORM(Base):
    """Which provider (farmer) a machine (node_inventory.node_id) belongs to,
    and whether it is left out of the report (an internal test machine). Set
    by staff. The capacity audit credits a machine's GPUs to its provider's
    miner hotkey when the provider has one, whatever hotkey the machine
    reports under; probes follow the hotkey the machine reports under."""

    __tablename__ = "node_farmers"

    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    farmer_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    hidden: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ContractORM(Base):
    """A contract for machines rented outside the on-demand marketplace,
    entered by staff: who it is with, whose machines they are, how many
    GPUs of what type it covers and what it is worth. It is one of two
    kinds. By term (bare metal, by the month): worth `monthly_cents` a
    month from `starts_on` to `ends_on`. By budget (`budget_cents` set):
    worth that sum in all, with no months; the customer uses GPU-hours up
    to it, `used_cents` says how much is used so far, and it is over once
    the budget is used up or staff give it an end date. Its GPUs count as
    capacity under contract while it is active; its revenue is the
    payments recorded against it."""

    __tablename__ = "contracts"

    contract_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    farmer_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # Normalised like a node's model ("rtx5090", "h100"); "" when not said.
    gpu_model: Mapped[str] = mapped_column(String(64), default="")
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    monthly_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # A budget contract: what it is worth in all, and how much of that the
    # customer has used so far (staff keep it up to date). Both null on a
    # contract by term.
    budget_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    used_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    starts_on: Mapped[date] = mapped_column(Date)
    ends_on: Mapped[date | None] = mapped_column(Date, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    @property
    def used_up(self) -> bool:
        """A budget contract whose whole budget is used: it is over, whatever its dates."""
        return (self.budget_cents is not None and self.used_cents is not None
                and self.used_cents >= self.budget_cents)

    def running_on(self, today: date) -> bool:
        """Whether the contract is running on `today`: not archived, started
        and not over. A contract by term runs through its end date, its
        last day. A budget contract is over from the day staff closed it
        (its end date), or once its budget is used up."""
        if self.archived_at is not None or self.starts_on > today or self.used_up:
            return False
        if self.ends_on is None:
            return True
        return self.ends_on > today if self.budget_cents is not None else self.ends_on >= today


class ContractPaymentORM(Base):
    """Money received on a contract, entered by staff. It is revenue on the
    day it was received (`received_on`, a UTC day)."""

    __tablename__ = "contract_payments"

    payment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    contract_id: Mapped[str] = mapped_column(String(64), index=True)
    received_on: Mapped[date] = mapped_column(Date, index=True)
    amount_cents: Mapped[int] = mapped_column(BigInteger)
    reference: Mapped[str | None] = mapped_column(String(256), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TreasuryBuybackORM(Base):
    """SN110 alpha the subnet's treasury wallet bought with TAO and keeps: a
    treasury buyback. Not a burn (only gamma is bought back and burned).
    Read from the chain by the deposit watcher (source "chain": an add-stake
    by the treasury wallet on our subnet), or entered by staff for purchases
    made before the watcher followed the wallet (source "staff"), with the
    transaction so anyone can check it against the wallet."""

    __tablename__ = "treasury_buybacks"

    # "chain:<block>:<event index>" (one per StakeAdded event, so a block
    # read twice records it once) or "staff:<uuid>".
    buyback_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    netuid: Mapped[int] = mapped_column(Integer)
    # The treasury coldkey that bought, and the hotkey the alpha is staked to.
    wallet: Mapped[str] = mapped_column(String(64), index=True)
    hotkey: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(8))
    # How the alpha came to the wallet: "bought" (the wallet staked TAO for
    # it) or "transferred" (bought elsewhere and sent to the wallet; `origin`
    # is the wallet it came from). Both are treasury buybacks.
    kind: Mapped[str] = mapped_column(String(16), default="bought")
    origin: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bought_on: Mapped[date] = mapped_column(Date, index=True)
    block_number: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    tx_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tao_rao: Mapped[int] = mapped_column(BigInteger, default=0)
    alpha_rao: Mapped[int] = mapped_column(BigInteger, default=0)
    # What the TAO was worth when it was spent. None: read from the chain
    # while no TAO price could be had; staff fill it in, and until then the
    # purchase is listed but counts for nothing.
    usd_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # For alpha transferred in: the purchase behind it, when staff have
    # traced it on chain. The buyback then counts on the day it was bought
    # (`purchased_on`) for the TAO it cost (`cost_tao_rao`), with the
    # purchase's transactions (`purchase_tx`, comma-separated) to check it
    # by; `usd_cents` is that TAO's worth on that day. Without these a
    # transfer in counts on the day it arrived for what it was worth then.
    purchased_on: Mapped[date | None] = mapped_column(Date, nullable=True)
    cost_tao_rao: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    purchase_tx: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # The contract whose revenue this buyback was made from, when staff say.
    contract_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RevenueReceiptORM(Base):
    """A payment that arrived on chain at one of our billing wallets (TAO or
    alpha at the Bittensor deposit address, USDT or USDC at the EVM one),
    valued in US dollars at the price of the moment it arrived. The revenue
    report's crypto figures are these, so they can be checked against the
    wallets. Written by the deposit watcher as it sees each transfer, and
    read back from the chain for the time before it kept them (source
    "chain"). A refund sent back out of a billing wallet is a row with a
    negative amount. Never used to credit anybody: that is crypto_deposits."""

    __tablename__ = "revenue_receipts"

    # The same key the deposit log and the ledger use: "tao:<block>:<event>",
    # "usdc-base:0x<tx>:<log index>".
    receipt_id: Mapped[str] = mapped_column(String(300), primary_key=True)
    currency: Mapped[str] = mapped_column(String(32), index=True)
    tx_hash: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    # Who sent it (who it was sent to, for a refund) and which of our wallets.
    counterparty: Mapped[str | None] = mapped_column(String(128), nullable=True)
    wallet: Mapped[str] = mapped_column(String(256))
    amount_raw: Mapped[int] = mapped_column(BigInteger)
    decimals: Mapped[int] = mapped_column(Integer)
    block_number: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    # The price of one token then, and what the payment was worth: negative
    # for a refund. None while no price could be had: counts for nothing.
    usd_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    usd_cents: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # "watcher" (seen as it arrived) or "chain" (read back later).
    source: Mapped[str] = mapped_column(String(16), default="watcher")
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # Staff: not revenue (our own test transfer, money moved between our
    # wallets). Listed, never counted.
    excluded: Mapped[bool] = mapped_column(Boolean, default=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FarmerPaymentORM(Base):
    """A payment made to a farmer for a month's statement (in USD, from
    alpha sold for TAO and USD), entered by staff after it is sent."""

    __tablename__ = "farmer_payments"

    payment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    farmer_id: Mapped[str] = mapped_column(String(64), index=True)
    month: Mapped[str] = mapped_column(String(7), index=True)  # "2026-11"
    amount_cents: Mapped[int] = mapped_column(BigInteger)
    paid_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reference: Mapped[str | None] = mapped_column(String(256), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WalletAuthChallengeORM(Base):
    """A one-time sign-in message issued to a wallet (POST
    /platform/auth/wallet/challenge). The exact text is kept, so verify checks
    the signature over what we issued, never over anything the client sends.
    Single use: verify claims it (used_at) before looking at the signature."""

    __tablename__ = "wallet_auth_challenges"

    nonce: Mapped[str] = mapped_column(String(64), primary_key=True)
    chain: Mapped[str] = mapped_column(String(16))
    # Canonical form, as verified_wallets stores it.
    address: Mapped[str] = mapped_column(String(128))
    # sign_in, revoke_keys, approve_sign_in or add_email: what the signed
    # statement says it is for.
    action: Mapped[str] = mapped_column(String(16), default="sign_in")
    # What an approval is for: the wallet to let sign in ("<chain>:<address>")
    # or the email to add. NULL for sign_in and revoke_keys.
    subject: Mapped[str | None] = mapped_column(String(255), nullable=True)
    message: Mapped[str] = mapped_column(Text)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SanctionedAddressORM(Base):
    """A crypto address on a sanctions list we screen against, as of the
    list's last successful download. A refresh replaces one source's rows in
    one transaction, so a failed download leaves the last good copy."""

    __tablename__ = "sanctioned_addresses"
    __table_args__ = (Index("ix_sanctioned_addresses_chain_address", "chain", "address"),)

    # "ofac_sdn" or "uk_sanctions_list".
    source: Mapped[str] = mapped_column(String(32), primary_key=True)
    # "evm" or "bittensor", in verified_wallets' canonical form.
    chain: Mapped[str] = mapped_column(String(16), primary_key=True)
    address: Mapped[str] = mapped_column(String(128), primary_key=True)
    # Who the list names, for staff; never shown to customers.
    label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class StripeSessionORM(Base):
    __tablename__ = "stripe_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    stripe_session_id: Mapped[str] = mapped_column(String(256), unique=True)
    amount_usd: Mapped[float] = mapped_column(Float)
    amount_cents: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    # Stripe PaymentIntent id (e.g. "pi_…") for this checkout session, used to
    # join refund/dispute webhook events (which carry payment_intent / charge,
    # not the checkout session id) back to the originating top-up. Nullable +
    # non-unique: historical sessions predate this column
    # and stay NULL; only new checkouts populate it going forward.
    payment_intent_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# --- Flux orchestrator ---


class FluxStateORM(Base):
    __tablename__ = "flux_states"

    hotkey: Mapped[str] = mapped_column(String(128), primary_key=True)
    node_id: Mapped[str] = mapped_column(String(128), index=True)
    total_gpus: Mapped[int] = mapped_column(Integer)
    inference_gpus: Mapped[int] = mapped_column(Integer, default=0)
    rental_gpus: Mapped[int] = mapped_column(Integer, default=0)
    idle_gpus: Mapped[int] = mapped_column(Integer, default=0)
    inference_floor_pct: Mapped[float] = mapped_column(Float, default=0.20)
    rental_floor_pct: Mapped[float] = mapped_column(Float, default=0.10)
    inference_demand_score: Mapped[float] = mapped_column(Float, default=0.0)
    rental_demand_score: Mapped[float] = mapped_column(Float, default=0.0)
    last_rebalanced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FluxRebalanceEventORM(Base):
    __tablename__ = "flux_rebalance_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    gpu_index: Mapped[int] = mapped_column(Integer)
    from_mode: Mapped[str] = mapped_column(String(32))
    to_mode: Mapped[str] = mapped_column(String(32))
    reason: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RentalWaitQueueORM(Base):
    __tablename__ = "rental_wait_queue"

    deployment_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    position: Mapped[int] = mapped_column(Integer)
    estimated_wait_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Bittensor chain integration ---


class MetagraphEntryORM(Base):
    __tablename__ = "metagraph_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    netuid: Mapped[int] = mapped_column(Integer, index=True)
    uid: Mapped[int] = mapped_column(Integer, index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True)
    coldkey: Mapped[str] = mapped_column(String(128))
    stake: Mapped[float] = mapped_column(Float, default=0.0)
    trust: Mapped[float] = mapped_column(Float, default=0.0)
    incentive: Mapped[float] = mapped_column(Float, default=0.0)
    emission: Mapped[float] = mapped_column(Float, default=0.0)
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ChainWeightCommitORM(Base):
    __tablename__ = "chain_weight_commits"

    commit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    netuid: Mapped[int] = mapped_column(Integer, index=True)
    tx_hash: Mapped[str] = mapped_column(String(128))
    uids: Mapped[list[int]] = mapped_column(JSON)
    weights: Mapped[list[float]] = mapped_column(JSON)
    committed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BareMetalInquiryORM(Base):
    """Inbound lead from the dedicated bare-metal node CTA on /rental."""

    __tablename__ = "bare_metal_inquiries"

    inquiry_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), default="")
    email: Mapped[str] = mapped_column(String(255), index=True)
    company: Mapped[str] = mapped_column(String(255), default="")
    card_type: Mapped[str] = mapped_column(String(32), default="")
    node_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    required_vram_gb: Mapped[int | None] = mapped_column(Integer, nullable=True)
    storage_gb_per_node: Mapped[int | None] = mapped_column(Integer, nullable=True)
    work_type: Mapped[str] = mapped_column(String(64), default="")
    deployment_date: Mapped[str] = mapped_column(String(64), default="")
    duration: Mapped[str] = mapped_column(String(128), default="")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    discord: Mapped[str] = mapped_column(String(64), default="")
    phone: Mapped[str] = mapped_column(String(32), default="")
    source_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="new", index=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class GpuCapacityOverrideORM(Base):
    """Staff figures per GPU class, shown only in the admin view of
    /platform/v1/gpu-pool. One row per gpu_model; deleting it falls back to
    the measured counts. It never changes the public availability state, the
    /report GPU figures or the validator's capacity audit, which reads
    node_inventory and contracts only.
    """

    __tablename__ = "gpu_capacity_overrides"

    gpu_model: Mapped[str] = mapped_column(String(64), primary_key=True)
    total_gpus: Mapped[int] = mapped_column(Integer, default=0)
    available_gpus: Mapped[int] = mapped_column(Integer, default=0)
    note: Mapped[str] = mapped_column(String(255), default="")
    updated_by: Mapped[str] = mapped_column(String(255), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CommercialInquiryORM(Base):
    """Inbound lead from the public /contact-sales form.

    Stored append-only — sales triages by editing `status` + `notes`. No
    PII is normalized into separate columns; everything the prospect typed
    stays in the row so we don't lose context when a CRM import happens.
    """

    __tablename__ = "commercial_inquiries"

    inquiry_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), default="")
    email: Mapped[str] = mapped_column(String(255), index=True)
    company: Mapped[str] = mapped_column(String(255), default="")
    gpu_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration: Mapped[str] = mapped_column(String(128), default="")
    deployment_date: Mapped[str] = mapped_column(String(64), default="")
    budget: Mapped[str] = mapped_column(String(128), default="")
    use_case: Mapped[str | None] = mapped_column(Text, nullable=True)
    discord: Mapped[str] = mapped_column(String(64), default="")
    phone: Mapped[str] = mapped_column(String(32), default="")
    source_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="new", index=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class KeyValueStateORM(Base):
    """Generic key-value state, used by the on-chain deposit watcher to
    track per-chain `last_scanned_block` (e.g. key="watcher:eth:last_block",
    value="20500123"). Reusable for future watcher-like cron state."""

    __tablename__ = "key_value_state"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)



class ProviderServerORM(Base):
    """A provider's physical server onboarded via the self-service UI.

    No SSH credential is stored — provisioning uses it transiently then
    discards it. `provision_log` is append-only progress text shown live.
    """

    __tablename__ = "provider_servers"

    server_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    hotkey: Mapped[str] = mapped_column(String(128), index=True, default="")
    payout_address: Mapped[str] = mapped_column(String(256), default="")
    label: Mapped[str] = mapped_column(String(64), default="")
    ssh_host: Mapped[str] = mapped_column(String(255), default="")
    ssh_port: Mapped[int] = mapped_column(Integer, default=22)
    ssh_user: Mapped[str] = mapped_column(String(64), default="root")
    node_id: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    gpu_model: Mapped[str] = mapped_column(String(64), default="")
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    vram_gb_per_gpu: Mapped[int] = mapped_column(Integer, default=0)
    cpu_cores: Mapped[int] = mapped_column(Integer, default=0)
    memory_gb: Mapped[int] = mapped_column(Integer, default=0)
    public_ip: Mapped[str] = mapped_column(String(64), default="")
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    provision_log: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AccountEventORM(Base):
    """Something that happened on a customer's account that their code may
    act on: a deployment became ready, failed, was suspended or ended; the
    balance runs low. Read with GET /platform/events (`id` is the cursor) and
    pushed to the customer's webhooks. Kept 30 days."""

    __tablename__ = "account_events"
    __table_args__ = (Index("ix_account_events_user_event", "user_id", "event_id"),)

    event_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64))
    type: Mapped[str] = mapped_column(String(64))
    deployment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class WebhookORM(Base):
    """A customer's HTTPS endpoint for their account events. `last_event_id`
    is how far delivery has got (events are delivered in order, at least
    once); a webhook failing for 3 days in a row is turned off."""

    __tablename__ = "webhooks"

    webhook_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    url: Mapped[str] = mapped_column(String(2048))
    secret: Mapped[str] = mapped_column(String(128))
    events: Mapped[list[str]] = mapped_column(JSON, default=list)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    disabled_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    last_event_id: Mapped[int] = mapped_column(Integer, default=0)
    failures: Mapped[int] = mapped_column(Integer, default=0)
    failing_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_failure_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CapacityAlertORM(Base):
    """"Tell me when this GPU is free": fires once, when the
    pool has room for `count` rentals of `gpu_count` GPUs of `gpu_model`, as
    a capacity.available account event and an email; or expires."""

    __tablename__ = "capacity_alerts"

    alert_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    gpu_model: Mapped[str] = mapped_column(String(64))
    gpu_count: Mapped[int] = mapped_column(Integer, default=1)
    count: Mapped[int] = mapped_column(Integer, default=1)
    state: Mapped[str] = mapped_column(String(16), default="waiting", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    fired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
