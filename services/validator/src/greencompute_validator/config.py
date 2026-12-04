import os

from pydantic import BaseModel, Field


def _env(key: str, alt: str | None = None, default: str = "") -> str:
    return os.getenv(key) or (os.getenv(alt) if alt else None) or default


def _bool(key: str, alt: str | None = None, default: bool = False) -> bool:
    val = os.getenv(key) or (os.getenv(alt) if alt else None)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _float(key: str, alt: str | None = None, default: float = 0.0) -> float:
    val = os.getenv(key) or (os.getenv(alt) if alt else None)
    return float(val) if val else default


def _int(key: str, alt: str | None = None, default: int = 0) -> int:
    val = os.getenv(key) or (os.getenv(alt) if alt else None)
    return int(val) if val else default


class Settings(BaseModel):
    service_name: str = "greencompute-validator"
    score_alpha: float = Field(default=1.0, ge=0.0)
    score_beta: float = Field(default=1.3, ge=0.0)
    score_gamma: float = Field(default=1.1, ge=0.0)
    score_delta: float = Field(default=0.8, ge=0.0)
    rental_revenue_bonus_cap: float = Field(default=0.1, ge=0.0)
    # Reliability/performance/fraud are computed over probes in this trailing
    # window only, not all-time — so a miner that had a rough bring-up but has
    # been healthy recently isn't penalized forever. (The signature-fraud check
    # already self-windows to the last N signed probes.)
    score_probe_lookback_days: int = Field(default=7, ge=1)
    # Anti-proxy penalty is rate-based: proxy_suspected at/below the noise
    # floor is treated as model flakiness (rare nonce-echo misses) and not
    # penalized; above the high threshold (a backend that ~never echoes the
    # nonce = a real proxy/cache) gets the full penalty.
    fraud_proxy_noise_floor: float = Field(default=0.02, ge=0.0, le=1.0)
    fraud_proxy_high_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    # Miners join by application: an approved application adds its hotkey to the
    # whitelist. With this on, only whitelisted hotkeys get scorecards, and in the
    # capacity audit only machines reporting under a whitelisted hotkey count as
    # operator evidence. Provider hotkeys come from the provider records. The
    # hotkeys are public at GET /validator/v1/whitelisted-miners (labels and notes
    # stay with staff); which hotkeys earned what is in each audit report
    # (scorecards, capacity_audit.miners) and on chain.
    whitelist_enabled: bool = True
    # Miners sign with their hotkey. Shared-secret signing is for local
    # development and OFF unless this is set (see the control plane's setting
    # of the same name).
    miner_hmac_auth_enabled: bool = False
    flux_inference_floor_pct: float = Field(default=0.20, ge=0.0, le=1.0)
    flux_rental_floor_pct: float = Field(default=0.10, ge=0.0, le=1.0)
    flux_rebalance_interval_seconds: float = Field(default=30.0, ge=1.0)
    bittensor_enabled: bool = False
    # Network + netuid:
    #   testnet = ("test",  netuid 16)
    #   mainnet = ("finney", netuid 110)
    # Override both via GREENCOMPUTE_BITTENSOR_NETWORK + _NETUID env vars.
    bittensor_network: str = "test"
    bittensor_netuid: int = 16
    bittensor_wallet_path: str | None = None
    metagraph_sync_interval_seconds: float = Field(default=60.0, ge=5.0)
    # --- GPU capacity on chain (domain/capacity.py) ---
    # Each epoch the validator reads every miner's capacity commitment,
    # audits it against the machines and contracts it knows, and puts the
    # result in the audit report and on chain. Reading only; on by default.
    # Off: no commitments are read and the report is exactly as before.
    capacity_audit_enabled: bool = True
    # KILL-SWITCH, default OFF: whether weights follow the audit. Off, the
    # audit only SAYS what the weights would be
    # (`capacity_audit.incentive.weights`, a dry run) and weights are set
    # from the scorecards exactly as before. Turning it on moves emission
    # between miners, so it is switched on deliberately. Every validator that
    # sets weights with greencompute-audit must run a version that reads
    # `incentive` first, or it stops setting weights.
    weights_from_capacity_audit: bool = False
    # How much a GPU on demand counts beside a GPU under contract in those
    # weights. 1: the same. Published in every report (`incentive.rules`).
    capacity_on_demand_factor: float = Field(default=1.0, ge=0.0)
    # --- Platform-managed provider wallets ---
    # KILL-SWITCH, default OFF. When false the validator never generates a
    # keypair, never burns a provider's TAO and never moves alpha, so the
    # feature can ship dark and be enabled deliberately. Turning it on with no
    # GREENCOMPUTE_WALLET_MASTER_KEY set fails loudly at construction rather
    # than storing mnemonics in plaintext.
    managed_wallets_enabled: bool = False
    # How often the funding/registration/payout ticks run. Registration and
    # payout submit extrinsics, so this is deliberately slow — nothing here is
    # latency-sensitive and a tight loop just burns RPC quota.
    managed_wallet_tick_interval_seconds: float = Field(default=300.0, ge=30.0)
    # Phase 2I — demand-reactive Flux
    # Target invocations/minute served by one replica; above this Flux
    # provisions more replicas of the model.
    target_rpm_per_replica: float = Field(default=30.0, gt=0.0)
    # Scale-down hysteresis — a model must stay below its scale-up threshold
    # for this long before Flux will actually drop a replica. Protects
    # against flapping when demand oscillates.
    flux_cooldown_seconds: float = Field(default=300.0, ge=0.0)
    # A node whose mirrored inventory hasn't refreshed within this many seconds
    # is treated as gone — Flux won't allocate catalog replicas to it. Guards
    # against a dead/renamed node_id (e.g. an old "-alpha" id left in inventory)
    # continuing to receive replicas that no live box runs. Generous default so
    # brief heartbeat gaps on a live box don't drop it mid-rebalance.
    node_inventory_timeout_seconds: float = Field(default=900.0, ge=1.0)
    # Phase 2F — inference attestation probes
    # Gateway URL for the canary chat completion. Empty disables the probe.
    gateway_url: str = ""
    inference_canary_api_key: str = ""
    inference_canary_timeout_seconds: float = Field(default=30.0, ge=1.0)
    inference_canary_interval_seconds: float = Field(default=300.0, ge=30.0)

    # --- Automated application review (Phase-1 automated onboarding) ---
    # Kill-switch: when False (default) applications are stored for manual
    # review exactly as before — nothing runs. Flip on once the signing helper
    # + certificate calibration are ready.
    review_enabled: bool = False
    # Below this eligibility confidence the review fails closed (rejects).
    review_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    review_timeout_seconds: float = Field(default=90.0, ge=1.0)
    # OpenRouter (OpenAI-compatible) vision model that reads the certificates.
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # OpenRouter model slug — override per deployment. Any vision-capable model
    # works; expensive/accurate is fine (review runs rarely).
    review_model: str = "anthropic/claude-opus-4.8"
    # Optional free Companies House key enables the UK company cross-check.
    companies_house_api_key: str = ""


settings = Settings(
    score_delta=_float("GREENCOMPUTE_SCORE_DELTA", "SCORE_DELTA", 0.8),
    rental_revenue_bonus_cap=_float("GREENCOMPUTE_RENTAL_REVENUE_BONUS_CAP", "RENTAL_REVENUE_BONUS_CAP", 0.1),
    score_probe_lookback_days=_int("GREENCOMPUTE_SCORE_PROBE_LOOKBACK_DAYS", "SCORE_PROBE_LOOKBACK_DAYS", 7),
    fraud_proxy_noise_floor=_float("GREENCOMPUTE_FRAUD_PROXY_NOISE_FLOOR", "FRAUD_PROXY_NOISE_FLOOR", 0.02),
    fraud_proxy_high_threshold=_float("GREENCOMPUTE_FRAUD_PROXY_HIGH_THRESHOLD", "FRAUD_PROXY_HIGH_THRESHOLD", 0.20),
    whitelist_enabled=_bool("GREENCOMPUTE_WHITELIST_ENABLED", "WHITELIST_ENABLED", True),
    miner_hmac_auth_enabled=_bool("GREENCOMPUTE_MINER_HMAC_AUTH", "MINER_HMAC_AUTH", False),
    flux_inference_floor_pct=_float("GREENCOMPUTE_FLUX_INFERENCE_FLOOR_PCT", "FLUX_INFERENCE_FLOOR_PCT", 20.0) / 100.0,
    flux_rental_floor_pct=_float("GREENCOMPUTE_FLUX_RENTAL_FLOOR_PCT", "FLUX_RENTAL_FLOOR_PCT", 10.0) / 100.0,
    flux_rebalance_interval_seconds=_float("GREENCOMPUTE_FLUX_REBALANCE_INTERVAL_SECONDS", "FLUX_REBALANCE_INTERVAL_SECONDS", 30.0),
    bittensor_enabled=_bool("GREENCOMPUTE_BITTENSOR_ENABLED", "BITTENSOR_ENABLED", False),
    bittensor_network=_env("GREENCOMPUTE_BITTENSOR_NETWORK", "BITTENSOR_NETWORK", "test"),
    bittensor_netuid=_int("GREENCOMPUTE_BITTENSOR_NETUID", "BITTENSOR_NETUID", 16),
    bittensor_wallet_path=_env("GREENCOMPUTE_BITTENSOR_WALLET_PATH", "BITTENSOR_WALLET_PATH") or None,
    metagraph_sync_interval_seconds=_float("GREENCOMPUTE_BITTENSOR_METAGRAPH_SYNC_INTERVAL", "BITTENSOR_METAGRAPH_SYNC_INTERVAL", 60.0),
    capacity_audit_enabled=_bool("GREENCOMPUTE_CAPACITY_AUDIT_ENABLED", "CAPACITY_AUDIT_ENABLED", True),
    weights_from_capacity_audit=_bool(
        "GREENCOMPUTE_WEIGHTS_FROM_CAPACITY_AUDIT", "WEIGHTS_FROM_CAPACITY_AUDIT", False),
    capacity_on_demand_factor=_float(
        "GREENCOMPUTE_CAPACITY_ON_DEMAND_FACTOR", "CAPACITY_ON_DEMAND_FACTOR", 1.0),
    managed_wallets_enabled=_bool("GREENCOMPUTE_MANAGED_WALLETS_ENABLED", "MANAGED_WALLETS_ENABLED", False),
    managed_wallet_tick_interval_seconds=_float("GREENCOMPUTE_MANAGED_WALLET_TICK_INTERVAL_SECONDS", "MANAGED_WALLET_TICK_INTERVAL_SECONDS", 300.0),
    target_rpm_per_replica=_float("GREENCOMPUTE_FLUX_TARGET_RPM_PER_REPLICA", "FLUX_TARGET_RPM_PER_REPLICA", 30.0),
    flux_cooldown_seconds=_float("GREENCOMPUTE_FLUX_COOLDOWN_SECONDS", "FLUX_COOLDOWN_SECONDS", 300.0),
    node_inventory_timeout_seconds=_float("GREENCOMPUTE_NODE_INVENTORY_TIMEOUT_SECONDS", "NODE_INVENTORY_TIMEOUT_SECONDS", 900.0),
    gateway_url=_env("GREENCOMPUTE_VALIDATOR_GATEWAY_URL", "VALIDATOR_GATEWAY_URL", "http://gateway:8000"),
    inference_canary_api_key=_env("GREENCOMPUTE_INFERENCE_CANARY_API_KEY", "INFERENCE_CANARY_API_KEY")
                              or _env("GREENCOMPUTE_ADMIN_API_KEY", "ADMIN_API_KEY", ""),
    inference_canary_timeout_seconds=_float("GREENCOMPUTE_INFERENCE_CANARY_TIMEOUT_SECONDS", "INFERENCE_CANARY_TIMEOUT_SECONDS", 30.0),
    inference_canary_interval_seconds=_float("GREENCOMPUTE_INFERENCE_CANARY_INTERVAL_SECONDS", "INFERENCE_CANARY_INTERVAL_SECONDS", 300.0),
    review_enabled=_bool("GREENCOMPUTE_REVIEW_ENABLED", "REVIEW_ENABLED", False),
    review_confidence_threshold=_float("GREENCOMPUTE_REVIEW_CONFIDENCE_THRESHOLD", "REVIEW_CONFIDENCE_THRESHOLD", 0.75),
    review_timeout_seconds=_float("GREENCOMPUTE_REVIEW_TIMEOUT_SECONDS", "REVIEW_TIMEOUT_SECONDS", 90.0),
    openrouter_api_key=_env("GREENCOMPUTE_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    openrouter_base_url=_env("GREENCOMPUTE_OPENROUTER_BASE_URL", "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    review_model=_env("GREENCOMPUTE_REVIEW_MODEL", "REVIEW_MODEL", "anthropic/claude-opus-4.8"),
    companies_house_api_key=_env("GREENCOMPUTE_COMPANIES_HOUSE_API_KEY", "COMPANIES_HOUSE_API_KEY"),
)
