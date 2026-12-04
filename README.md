# greencompute-api

Validator-side services for the Green Compute subnet. Three production services share one Postgres:

| Service | Port | Role |
|---|---|---|
| [`services/gateway`](services/gateway) | 28000 | User-facing ingress: OpenAI-compatible `/v1/chat/completions`, API-key auth, rate limits, per-token billing, miner routing, usage streaming, admin credit/debit |
| [`services/control-plane`](services/control-plane) | 28001 | Miner registration, heartbeats, capacity tracking, lease placement, deployment lifecycle, per-GPU-hour metering |
| [`services/validator`](services/validator) | 28002 | Probes + scoring + Flux orchestration + weight publishing + signed audit reports |

Supporting services:

| Path | Role |
|---|---|
| [`services/builder`](services/builder) | Resumable container-image build jobs with stage progression + SSE log streaming |
| [`packages/persistence`](packages/persistence) | Shared SQLAlchemy ORM, bus, metrics, rate-limiter |
| [`alembic`](alembic) | Schema migrations |
| [`infra/production`](infra/production) | Docker Compose for a validator host (api-only, no GPU) |
| [`infra/local`](infra/local) | Docker Compose for a local stack (control plane, validator, gateway, node agent) |
| [`tests`](tests) | Unit + integration coverage |

Docs: https://www.green-compute.com/docs.

## what each service owns

### gateway
- **OpenAI-compat routing**: `/v1/chat/completions` resolves the requested model (catalog slug or private workload), picks a healthy miner deployment via round-robin with latency-EMA sorting, streams or buffers the response, debits per-token cost for catalog models (private models are paid for by the hour by their owner, so their requests are free).
- **Catalog vs private**: the same endpoint serves both tiers. Catalog models are slug-resolved via `workload.name`; private endpoints resolve via `workload_id` UUIDs.
- **Billing**: pre-flight balance gate; on success, debits user + accrues miner reporting row + records demand-stats tick.
- **Streaming fix**: injects `stream_options.include_usage=true` so vLLM emits a final usage chunk (otherwise streaming calls would be un-billable).
- Auth: API-key-scoped user accounts, admin key bypasses balance gate.

### control-plane
- Miner registration (`POST /miner/v1/register`), heartbeats (`/miner/v1/heartbeat`), capacity reports (`/miner/v1/capacity`).
- Scheduler + placement policy: finds eligible miner nodes respecting health, staleness, cooldown, VRAM, GPU count.
- Lease assignment → `LeaseAssignmentORM`; miners poll `GET /miner/v1/leases/{hotkey}` to pick up.
- Hourly metering of pod rentals and private models (inference deployments with an owner, not catalog) with millicent fractional accumulator; never for time before `deployments.billable_since`.
- Idle-kill on private-endpoint inference workloads (`managed_by != flux`) after 30 min of zero invocations.

### validator
- Probe mechanism: nonce-bearing canary prompts miners with a random token; miner must echo it back verbatim (guards against caching/proxying).
- `ScoreEngine`: multi-factor formula combining `capacity_weight × security^α × reliability^β × performance^γ × fraud_penalty × utilization^δ × (1 + rental_bonus)`. Used when `capacity_audit.incentive.in_use` is false.
- **Flux orchestrator**: fleet brain that allocates per-miner GPU slots between inference/rental, picks catalog models to host based on demand, writes `DeploymentORM` rows that miners consume via existing sync_leases.
- Demand-reactive scaling: per-minute `inference_demand_stats` table + blended 10-min/1-hour EMA → `target_replicas` per catalog model with 5-min scale-down hysteresis.
- **Audit publishing**: every Bittensor epoch (~360 blocks / 72 min, same tempo on netuid 110 mainnet + netuid 16 testnet), generates a signed audit report (probes + scorecards + weight snapshot + chain commit), SHA256-anchors the hash on-chain via `Commitments.set_commitment`, exposes publicly at `/validator/v1/audit/*`.
- **GPU capacity on chain**: each provider's miner hotkey writes its capacity as a commitment (`gc1;od=rtx4090:16;ct=h100:20`: on demand, under contract; written with `tools/gc_commit.py` in [greencompute-node](https://github.com/greencompute110/greencompute-node)). Every epoch the validator reads all commitments, audits each against the provider's listed machines and active contracts, and publishes the result: `capacity_audit` inside the signed audit report, and a `gca1;…` text field after the hash in its own commitment once a miner has committed. Formats and rules: [`domain/capacity.py`](services/validator/src/greencompute_validator/domain/capacity.py). Weights follow the audit's `incentive` section when `GREENCOMPUTE_WEIGHTS_FROM_CAPACITY_AUDIT` is on (default off). The rule: value = list price x GPUs counted. On-demand GPUs count only on machines that reported within the online window (`incentive.rules.online_within_seconds`, validator setting `GREENCOMPUTE_NODE_INVENTORY_TIMEOUT_SECONDS`, 900 s by default), times the share of the epoch's `inference_verification` probes the miner passed (1 if it was not probed), times `GREENCOMPUTE_CAPACITY_ON_DEMAND_FACTOR` (`incentive.rules.on_demand_factor`, default 1). Contract GPUs count as verified. Weight = value / sum of values. Each report says which rule set that epoch's weights: `capacity_audit.incentive.in_use` true means `incentive.weights`, false means the ScoreEngine scorecards. `capacity_audit.weights` (plain capacity) is never set.

### what can and cannot be checked from outside

1. Every `gc1` commitment and the validator's anchor are on chain (`Commitments.CommitmentOf`, netuid 110).
2. [`greencompute-audit`](https://github.com/greencompute110/greencompute-audit) checks the report's signature and on-chain hash and recomputes all of its arithmetic: verified, values, shares and incentive weights.
3. The evidence is the validator's own record. On-demand GPUs are the GPU model and count each machine's node agent is configured with (`GREENCOMPUTE_GPU_MODEL` / `GREENCOMPUTE_GPU_COUNT`), sent in requests signed with the reporting miner hotkey (`POST /miner/v1/capacity`). Staff assign each machine to a provider (`node_farmers`). Contract GPUs are entered by staff from the signed contract; nothing measures them.
4. On-demand GPUs count for weights only while their machine keeps reporting within the online window, and failed nonce-canary probes reduce them. A miner that was not probed this epoch loses nothing. Canaries are routed by model name through the gateway, so another miner serving the same model may answer one. Probe outcomes are the validator's own observations; the prompt and response SHA256 are published.

## audit endpoints (public, no auth)

For independent verifiers running [`greencompute-audit`](https://github.com/greencompute110/greencompute-audit):

| Endpoint | Returns |
|---|---|
| `GET /validator/v1/audit/reports?limit=100&offset=0` | Paginated index of published reports with `{epoch_id, report_sha256, chain_commitment_tx}` |
| `GET /validator/v1/audit/reports/{epoch_id}` | Full signed report (canonical JSON, `json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False)`, + sr25519 signature by the validator hotkey + on-chain tx) |
| `GET /validator/v1/audit/commitment/{epoch_id}` | Just the anchor info (low-bandwidth path) |
| `GET /validator/v1/audit/hotkey.pub` | The validator's SS58 hotkey; pin it yourself with `VALIDATOR_HOTKEY` rather than trusting this endpoint |
| `GET /validator/v1/capacity-audit` | The latest audit of the capacity miners committed on chain, with its epoch and the report's SHA256 (404 before the first) |

## verify it yourself

1. **Miners' capacity.** Read `Commitments.CommitmentOf` for netuid 110 (all hotkeys). A field starting `gc1;` is a miner's commitment (format: [`domain/capacity.py`](services/validator/src/greencompute_validator/domain/capacity.py)). Or run `python tools/gc_commit.py show --netuid 110 --hotkey-address <ss58>` from [greencompute-node](https://github.com/greencompute110/greencompute-node).
2. **The validator's anchor.** `CommitmentOf(110, 5CCf21ieTFDMkVMs9BHe2Tb6ysVDGVHqbgKjU21CURLPq32d)`. Field 1 is the 32-byte SHA256 of its latest report; the following Raw field(s) hold the `gca1;` summary. It is overwritten each epoch, so read past epochs on an archive node (the auditor README says which block to read).
3. **The reports.** Fetch https://validator.green-compute.com/validator/v1/audit/reports/{epoch_id} and https://validator.green-compute.com/validator/v1/capacity-audit.
4. **Recompute.** Run [greencompute-audit](https://github.com/greencompute110/greencompute-audit) with `VALIDATOR_HOTKEY=5CCf21ieTFDMkVMs9BHe2Tb6ysVDGVHqbgKjU21CURLPq32d` and `python -m audit --once`. It checks the sr25519 signature and the on-chain hash and recomputes `capacity_audit` and `incentive`.
5. **The weights actually set.** Compare `SubtensorModule.Weights(110, <validator uid>)` (u16-normalised; compare proportions) with `incentive.weights` when `incentive.in_use` is true, or the scorecard weights otherwise.

## catalog endpoints

| Endpoint | Auth | Returns |
|---|---|---|
| `GET /validator/v1/catalog` | public | Approved catalog entries (filterable by visibility) |
| `GET /validator/v1/catalog-status` | public | Running replica counts + rpm per model (powers "hot/warm/cold" badges) |
| `GET /validator/v1/catalog/submissions/status/{hotkey}` | public | Miner's own submissions by hotkey |
| `POST /validator/v1/catalog/submissions` | public | Miner proposal |
| `GET /validator/v1/catalog/submissions` | admin | List pending/approved/rejected |
| `POST /validator/v1/catalog/submissions/{id}/approve` | admin | Approves → auto-creates canonical workload, Flux starts scheduling |
| `POST /validator/v1/catalog/submissions/{id}/reject` | admin | Rejects with notes |
| `POST /validator/v1/catalog` | admin | Direct upsert (skips review) |
| `DELETE /validator/v1/catalog/{model_id}` | admin | Removes entry — Flux drops replicas on next rebalance |

## flux dashboard endpoints (admin)

| Endpoint | Returns |
|---|---|
| `GET /validator/v1/flux/dashboard` | Fleet tiles, catalog pool, per-miner summary — one-shot snapshot, UI polls every 5s |
| `GET /validator/v1/flux/demand?model_id=...&window_minutes=60` | Per-minute invocation time series |
| `GET /validator/v1/flux/events?limit=50` | Recent Flux events feed |
| `GET /validator/v1/flux/{hotkey}` | Per-miner Flux state |
| `POST /validator/v1/flux/rebalance` | Force rebalance |
| `POST /validator/v1/probes/inference/{hotkey}/{model_id}` | Manually fire an attestation canary |

## migrations

```bash
docker compose -f infra/production/docker-compose.validator.yml run --rm migrate
```

The services that need the schema depend on `migrate`, so `up` runs it first. The head is the newest file in `alembic/versions` (`alembic heads`).

## testing

```bash
cd greencompute-api
uv run --package greencompute-gateway --with pytest --with cryptography --with substrate-interface --with websockets pytest tests/unit -q   # what CI runs
pytest tests/unit/test_capacity_commitments.py -q   # capacity format, audit and incentive; also runs greencompute-audit's and gc_commit.py's code when those repos sit beside this one
```

`tests/integration` needs running services.

## config

All services read env vars; defaults live in [`services/{name}/src/greencompute_{name}/config.py`](services/validator/src/greencompute_validator/config.py). Highlights:

- `GREENCOMPUTE_ADMIN_API_KEY` — bootstraps the admin API key that gates admin routes (also falls back as the inference canary auth key).
- `GREENCOMPUTE_BITTENSOR_ENABLED` / `_NETWORK` / `_NETUID` / `_WALLET_PATH` — on-chain integration. Network + netuid pairs: `("test", 16)` for testnet, `("finney", 110)` for mainnet. When enabled, validator publishes weights + audit commitments.
- `GREENCOMPUTE_CAPACITY_AUDIT_ENABLED=true` — read miners' on-chain capacity commitments each epoch and audit them (reads only). `GREENCOMPUTE_WEIGHTS_FROM_CAPACITY_AUDIT=false` — set weights from that audit instead of the scorecards (changes emission; each epoch's report says which rule was used: `capacity_audit.incentive.in_use`).
- `GREENCOMPUTE_CAPACITY_ON_DEMAND_FACTOR=1` — how much an on-demand GPU counts beside a contract GPU in the incentive weights; published in `incentive.rules`.
- `GREENCOMPUTE_WHITELIST_ENABLED=true` — only whitelisted hotkeys get scorecards; in the capacity audit, a machine not assigned to a provider counts as evidence only if it reports under a whitelisted hotkey.
- `POST /validator/v1/weights` (admin) reruns the normal weight computation now; it takes no weights as input, is not tied to an epoch (no audit report covers it), and the next epoch's publish supersedes it.
- `GREENCOMPUTE_FLUX_TARGET_RPM_PER_REPLICA=30` — Flux demand threshold per replica.
- `GREENCOMPUTE_FLUX_COOLDOWN_SECONDS=300` — scale-down hysteresis.
- `GREENCOMPUTE_IDLE_PRIVATE_ENDPOINT_TIMEOUT_SECONDS=1800` — idle-kill window for private endpoints.
- `GREENCOMPUTE_INFERENCE_CANARY_INTERVAL_SECONDS=300` — periodic attestation cadence.

## hardening highlights (recent rounds)

- Build history, attempts, logs, retry, cleanup, cancellation for container image jobs (builder).
- Deployment retry, lease history, drift detection, placement history, failover recovery (control-plane).
- Fractional-millicent metering accumulator (control-plane) — per-GPU-hour rates priced exactly even on sub-minute intervals.
- Streaming usage-chunk injection so streaming inference is billable (gateway).
- Nonce-bearing canary probes + proxy detection (validator).
- Per-epoch signed audit reports with on-chain SHA256 commitment (validator).
- Failure cooldown prevents infinite respawn on a broken miner (validator Flux).
- Admin/operator debug endpoints across all services.
