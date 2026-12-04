import os

from pydantic import BaseModel, Field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    service_name: str = "greencompute-control-plane"
    # Green Compute netuid: 16 on testnet, 110 on mainnet. Override via
    # GREENCOMPUTE_NETUID env var.
    netuid: int = Field(default=16, ge=0)
    default_lease_ttl_seconds: int = Field(default=3600, ge=1)
    miner_heartbeat_timeout_seconds: int = Field(default=120, ge=1)
    # Generous so a HEALTHY box that briefly stops posting (e.g. a slow
    # node-agent restart/pip-install) is never treated as dead. A deployment is
    # requeued when its per-node inventory is stale beyond this — keep it well
    # above the capacity-post interval to avoid flapping a live tenant.
    node_inventory_timeout_seconds: int = Field(default=900, ge=1)
    server_observed_timeout_seconds: int = Field(default=300, ge=1)
    # A running pod whose machine stops reporting is kept (its disk is on that
    # machine, so it can't move) and not billed while silent; it is ended only
    # after the machine has been silent this long.
    pod_offline_end_after_seconds: int = Field(default=86400, ge=60)
    # A running model replica is moved to another machine only after its
    # machine has been silent this long, so a network blip doesn't tear it down.
    inference_requeue_after_seconds: int = Field(default=900, ge=60)
    deployment_request_retry_limit: int = Field(default=10, ge=1)
    # Lifetime cross-miner reassignment cap. Gates give-up on the PERSISTENT
    # deployment.retry_count (which survives requeue), separate from the
    # per-delivery bus-attempts cap above (which resets to 0 on every new
    # deployment.requested delivery). Without this, a deployment that keeps
    # landing on dying miners is reassigned forever and never fails. Defaulted
    # higher than the attempts cap so churn isn't terminated as aggressively as
    # same-miner scheduler retries.
    deployment_reassign_retry_limit: int = Field(default=10, ge=1)
    deployment_request_retry_delay_seconds: int = Field(default=10, ge=1)
    deployment_health_failure_threshold: int = Field(default=3, ge=1)
    # The threshold's failures must be spread over at least this long, with no
    # success between, before a deployment is FAILED: failures count at most
    # once per window / (threshold - 1), however many requests fail at once.
    # So a moment's stall, or a node agent restarting for 10-20 s with traffic,
    # never fails a model. 0 counts every failure (the old rule).
    deployment_health_failure_window_seconds: int = Field(default=30, ge=0)
    # A customer's own model that was serving and then FAILED its health
    # checks is redeployed at once (a new deployment of the same workload), at
    # most this many times an hour per model; 0 turns it off. Shared catalog
    # models are Flux's to replace.
    private_model_auto_replace_per_hour: int = Field(default=3, ge=0)
    placement_failure_cooldown_seconds: int = Field(default=120, ge=1)
    placement_failure_threshold: int = Field(default=3, ge=1)
    # Private-endpoint inference: auto-suspend if zero invocations within this
    # window. Catalog (Flux-managed) replicas are not subject to this timer;
    # they're rebalanced based on demand signals instead.
    idle_private_endpoint_timeout_seconds: int = Field(default=1800, ge=60)
    # Reject miner requests whose hotkey isn't in the miner_whitelist table.
    # When true, all /miner/v1/* endpoints enforce whitelist membership after
    # signature verification. Kept aligned with validator's whitelist_enabled
    # so both services share the same gate.
    # Miner access is permissioned: with this on (the default), only hotkeys
    # the subnet operator adds (validator POST /validator/v1/whitelist) may
    # call /miner/v1/*, so only machines they report enter node_inventory, the
    # on-demand evidence the capacity audit reads. What each miner committed
    # and what was verified is published per epoch at
    # GET /validator/v1/capacity-audit.
    whitelist_enabled: bool = True
    # A miner signs its requests with its hotkey (X-Miner-Auth-Mode: hotkey).
    # Signing with a shared secret is for local development only and is OFF
    # unless this is set: the secret is one the miner chose at registration,
    # so anyone who learns or guesses it can act as that miner. A hotkey
    # signature needs the hotkey's private key.
    miner_hmac_auth_enabled: bool = False

    # --- Credit-exhaustion pod lifecycle (opt-in "save my pod") ------------
    # When a rental's credits run out it is SUSPENDED (pod-safe docker stop,
    # GPU freed, work preserved). What happens next depends on the user's
    # opt-in `save_on_exhaustion` choice:
    #   • save ON  → bill STORAGE_CENTS_PER_DAY/day (negative-balance debt),
    #                keep up to `pod_saved_retention_days`, then terminate.
    #   • save OFF → terminate `pod_unsaved_grace_minutes` after suspend.
    # BOTH gates default OFF so shipping this code changes nothing live; the
    # reaper additionally only ever acts on pods carrying a NEW `suspended_at`
    # stamp, so pre-existing suspended pods are grandfathered (never reaped).
    pod_storage_billing_enabled: bool = False
    pod_exhaustion_reaper_enabled: bool = False
    pod_unsaved_grace_minutes: int = Field(default=15, ge=1)
    pod_saved_retention_days: int = Field(default=30, ge=1)


settings = Settings(
    netuid=_int("GREENCOMPUTE_NETUID", 16),
    default_lease_ttl_seconds=_int("GREENCOMPUTE_DEFAULT_LEASE_TTL_SECONDS", 3600),
    miner_heartbeat_timeout_seconds=_int("GREENCOMPUTE_MINER_HEARTBEAT_TIMEOUT_SECONDS", 120),
    node_inventory_timeout_seconds=_int("GREENCOMPUTE_NODE_INVENTORY_TIMEOUT_SECONDS", 900),
    server_observed_timeout_seconds=_int("GREENCOMPUTE_SERVER_OBSERVED_TIMEOUT_SECONDS", 300),
    pod_offline_end_after_seconds=_int("GREENCOMPUTE_POD_OFFLINE_END_AFTER_SECONDS", 86400),
    inference_requeue_after_seconds=_int("GREENCOMPUTE_INFERENCE_REQUEUE_AFTER_SECONDS", 900),
    deployment_request_retry_limit=_int("GREENCOMPUTE_DEPLOYMENT_REQUEST_RETRY_LIMIT", 10),
    deployment_reassign_retry_limit=_int("GREENCOMPUTE_DEPLOYMENT_REASSIGN_RETRY_LIMIT", 10),
    deployment_request_retry_delay_seconds=_int("GREENCOMPUTE_DEPLOYMENT_REQUEST_RETRY_DELAY_SECONDS", 10),
    deployment_health_failure_threshold=_int("GREENCOMPUTE_DEPLOYMENT_HEALTH_FAILURE_THRESHOLD", 3),
    deployment_health_failure_window_seconds=_int("GREENCOMPUTE_DEPLOYMENT_HEALTH_FAILURE_WINDOW_SECONDS", 30),
    private_model_auto_replace_per_hour=_int("GREENCOMPUTE_PRIVATE_MODEL_AUTO_REPLACE_PER_HOUR", 3),
    placement_failure_cooldown_seconds=_int("GREENCOMPUTE_PLACEMENT_FAILURE_COOLDOWN_SECONDS", 120),
    placement_failure_threshold=_int("GREENCOMPUTE_PLACEMENT_FAILURE_THRESHOLD", 3),
    idle_private_endpoint_timeout_seconds=_int("GREENCOMPUTE_IDLE_PRIVATE_ENDPOINT_TIMEOUT_SECONDS", 1800),
    whitelist_enabled=_bool("GREENCOMPUTE_WHITELIST_ENABLED", True),
    miner_hmac_auth_enabled=_bool("GREENCOMPUTE_MINER_HMAC_AUTH", False),
    pod_storage_billing_enabled=_bool("GREENCOMPUTE_POD_STORAGE_BILLING_ENABLED", False),
    pod_exhaustion_reaper_enabled=_bool("GREENCOMPUTE_POD_EXHAUSTION_REAPER_ENABLED", False),
    pod_unsaved_grace_minutes=_int("GREENCOMPUTE_POD_UNSAVED_GRACE_MINUTES", 15),
    pod_saved_retention_days=_int("GREENCOMPUTE_POD_SAVED_RETENTION_DAYS", 30),
)
