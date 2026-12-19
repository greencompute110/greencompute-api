import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Header, HTTPException, status
from greencompute_persistence.metrics import metrics_access
from fastapi.responses import PlainTextResponse
from starlette.middleware.cors import CORSMiddleware

from greencompute_persistence import (
    database_ready,
    get_metrics_store,
    load_runtime_settings,
    render_prometheus_text,
)
from greencompute_validator.application.services import CapacityAuditUnavailable, service
from greencompute_validator.config import settings as service_settings
from greencompute_validator.transport.routes import router

settings = load_runtime_settings("greencompute-validator")
_worker_state: dict[str, object | None] = {
    "running": False,
    "last_iteration": None,
    "last_successful_iteration": None,
    "last_failed_iteration": None,
    "last_error": None,
    # When the piece of worker work now running began (monotonic), else None.
    "busy_since": None,
    # Last time the event loop itself ran (monotonic).
    "loop_beat": time.monotonic(),
}
metrics = get_metrics_store("greencompute-validator")

# The worker's blocking work (database, chain, calls to machines) runs on a
# worker thread, never on the event loop, so the HTTP side keeps answering
# whatever that work is waiting for. A call that never returns cannot be
# cancelled from outside it, so when one piece of work, or the event loop
# itself, has been silent this long the process ends and the restart policy
# starts a clean one. 0 switches that off.
STALL_EXIT_SECONDS = float(os.getenv("GREENCOMPUTE_VALIDATOR_WORKER_STALL_EXIT_SECONDS", "1200") or 0)


def worker_busy_seconds(now: float | None = None) -> float:
    """How long the piece of worker work now running has been running."""
    since = _worker_state.get("busy_since")
    if since is None:
        return 0.0
    return max(0.0, (time.monotonic() if now is None else now) - float(since))


def loop_silent_seconds(now: float | None = None) -> float:
    """How long since the event loop last ran."""
    return max(0.0, (time.monotonic() if now is None else now) - float(_worker_state["loop_beat"]))


async def _off_loop(fn, *args):
    """Run blocking worker work on a worker thread, with the stall clock on."""
    _worker_state["busy_since"] = time.monotonic()
    try:
        return await asyncio.to_thread(fn, *args)
    finally:
        _worker_state["busy_since"] = None


async def _loop_heartbeat() -> None:
    while True:
        _worker_state["loop_beat"] = time.monotonic()
        await asyncio.sleep(1.0)


def _exit_process(code: int) -> None:
    os._exit(code)


def stall_verdict(limit: float, now: float | None = None) -> str | None:
    """Why the process should end, or None while everything is moving."""
    if limit <= 0:
        return None
    busy = worker_busy_seconds(now)
    if busy >= limit:
        return f"worker work has not returned for {busy:.0f} s"
    silent = loop_silent_seconds(now)
    if silent >= limit:
        return f"the event loop has not run for {silent:.0f} s"
    return None


def _stall_watchdog(limit: float, stop: threading.Event) -> None:
    """A thread of its own, so it keeps watching when the event loop is the
    thing that is stuck."""
    every = max(0.05, min(30.0, limit / 4))
    while not stop.wait(every):
        why = stall_verdict(limit)
        if why is not None:
            print(f"[WATCHDOG] {why}; exiting so the service restarts", flush=True)
            logging.getLogger(__name__).critical("%s; exiting so the service restarts", why)
            logging.shutdown()
            _exit_process(70)
            return


async def _validator_worker_loop() -> None:
    _worker_state["running"] = True
    _flux_counter = 0
    _metagraph_counter = 0
    _demand_prune_counter = 0
    _canary_counter = 0
    _last_audited_epoch_end: int | None = None
    flux_every = max(1, int(
        service_settings.flux_rebalance_interval_seconds / settings.worker_poll_interval_seconds
    ))
    metagraph_every = max(1, int(
        service_settings.metagraph_sync_interval_seconds / settings.worker_poll_interval_seconds
    ))
    # Prune demand stats every hour. retention is 48h so we're well within
    # the safety window even if a tick gets skipped.
    demand_prune_every = max(1, int(3600.0 / settings.worker_poll_interval_seconds))
    canary_every = max(1, int(
        service_settings.inference_canary_interval_seconds / settings.worker_poll_interval_seconds
    ))
    # Audit epoch check is light (one RPC), run every ~60s so we catch
    # epoch boundaries promptly without spamming the subtensor RPC.
    audit_check_every = max(1, int(60.0 / settings.worker_poll_interval_seconds))
    _audit_counter = 0
    # Managed provider wallets: funding -> registration -> payout. Deliberately
    # infrequent (default 5 min) — two of the three ticks submit extrinsics, and
    # nothing here is latency-sensitive.
    managed_wallet_every = max(1, int(
        service_settings.managed_wallet_tick_interval_seconds
        / settings.worker_poll_interval_seconds
    ))
    _managed_wallet_counter = 0

    # Eager initial metagraph sync — without this the in-memory cache stays
    # empty until the first tick fires, and any /weights call in that window
    # bails with "no valid uids for set_weights" because hotkey→uid lookups
    # all return None. Cheap one-shot sync at startup avoids the gap.
    if service_settings.bittensor_enabled:
        try:
            entries = await _off_loop(service.sync_metagraph)
            print(f"[STARTUP] initial metagraph sync: {len(entries)} entries", flush=True)
        except Exception as exc:
            print(f"[STARTUP] initial metagraph sync failed: {type(exc).__name__}: {exc}", flush=True)

    def _iteration() -> None:
        nonlocal _flux_counter, _metagraph_counter, _demand_prune_counter, _canary_counter
        nonlocal _audit_counter, _managed_wallet_counter, _last_audited_epoch_end
        service.process_pending_events()
        _flux_counter += 1
        if _flux_counter >= flux_every:
            service.rebalance_all_miners()
            _flux_counter = 0
        _metagraph_counter += 1
        if service_settings.bittensor_enabled and _metagraph_counter >= metagraph_every:
            service.sync_metagraph()
            _metagraph_counter = 0
        _demand_prune_counter += 1
        if _demand_prune_counter >= demand_prune_every:
            service.repository.prune_demand_stats(retention_hours=48)
            _demand_prune_counter = 0
        _canary_counter += 1
        if _canary_counter >= canary_every:
            service.run_attestation_tick()
            _canary_counter = 0

        # Epoch-boundary hook: publish weights + sign + anchor audit report
        # on-chain when we cross into a new Bittensor tempo window.
        _audit_counter += 1
        if service_settings.bittensor_enabled and _audit_counter >= audit_check_every:
            _audit_counter = 0
            try:
                chain = getattr(service, "_chain", None)
                current_block = chain.current_block_number() if chain else None
                if current_block is not None:
                    epoch_id, start_block, end_block = service._compute_epoch_window(
                        current_block, chain.netuid,
                    )
                    # Only act on freshly-closed epochs we haven't audited yet.
                    if _last_audited_epoch_end is None or end_block > _last_audited_epoch_end:
                        # Allow a small buffer (2 blocks) past the boundary so
                        # late-arriving probes this epoch are captured.
                        if current_block >= end_block + 2:
                            service.publish_weight_snapshot(
                                netuid=chain.netuid,
                                epoch_id=epoch_id,
                            )
                            service.generate_audit_report(
                                epoch_id=epoch_id,
                                start_block=start_block,
                                end_block=end_block,
                                netuid=chain.netuid,
                            )
                            _last_audited_epoch_end = end_block
            except CapacityAuditUnavailable as exc:
                # Weights follow the capacity audit and it couldn't be
                # made: nothing was published, the weights on chain
                # stand, and the epoch is tried again at the next check.
                logging.getLogger(__name__).error("epoch not closed yet: %s", exc)
            except Exception:
                logging.getLogger(__name__).exception("audit-epoch tick failed")
        # Managed provider wallets. Wrapped separately: this moves real
        # money, and a failure here must not stop weight publishing or
        # audit reports — the validator's chain duties outrank onboarding.
        _managed_wallet_counter += 1
        if _managed_wallet_counter >= managed_wallet_every:
            _managed_wallet_counter = 0
            try:
                from greencompute_validator.application.managed_wallet_factory import (
                    get_managed_wallet_service,
                )
                managed = get_managed_wallet_service()
                if managed is not None:
                    managed.tick_funding()
                    managed.tick_registration()
                    managed.tick_payouts()
            except Exception:
                logging.getLogger(__name__).exception("managed-wallet tick failed")

    while True:
        try:
            await _off_loop(_iteration)
            _worker_state["last_successful_iteration"] = asyncio.get_running_loop().time()
            _worker_state["last_error"] = None
        except Exception as exc:
            _worker_state["last_failed_iteration"] = asyncio.get_running_loop().time()
            _worker_state["last_error"] = str(exc)
        finally:
            _worker_state["last_iteration"] = asyncio.get_running_loop().time()
        await asyncio.sleep(settings.worker_poll_interval_seconds)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = None
    beat = None
    stop_watchdog = threading.Event()
    if settings.enable_background_workers:
        _worker_state["loop_beat"] = time.monotonic()
        beat = asyncio.create_task(_loop_heartbeat())
        task = asyncio.create_task(_validator_worker_loop())
        if STALL_EXIT_SECONDS > 0:
            threading.Thread(
                target=_stall_watchdog, args=(STALL_EXIT_SECONDS, stop_watchdog),
                name="worker-stall-watchdog", daemon=True,
            ).start()
    try:
        yield
    finally:
        stop_watchdog.set()
        for running in (task, beat):
            if running is not None:
                running.cancel()
                with suppress(asyncio.CancelledError):
                    await running


app = FastAPI(title="GreenCompute Validator", version="0.1.0", lifespan=lifespan)

_cors_raw = os.getenv("GREENCOMPUTE_CORS_ALLOW_ORIGINS", "").strip()
_cors_fallback = "http://localhost:3000,http://127.0.0.1:3000"
_origins_line = _cors_raw if _cors_raw else _cors_fallback
_origins = [o.strip() for o in _origins_line.split(",") if o.strip()]
_wildcard = len(_origins) == 1 and _origins[0] == "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _wildcard else _origins,
    allow_credentials=not _wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.include_router(router)


@app.get("/healthz")
def healthcheck() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "service": settings.service_name,
        "workers_enabled": settings.enable_background_workers,
        "bus_transport": settings.bus_transport,
    }


@app.get("/readyz")
def readiness() -> dict[str, object]:
    ready, error = database_ready(settings.database_url)
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "error", "service": settings.service_name, "database_error": error},
        )
    payload: dict[str, object] = {"status": "ok", "service": settings.service_name, "database": "ok"}
    payload["bus_transport"] = settings.bus_transport
    if settings.enable_background_workers:
        payload["workers_enabled"] = True
        payload["worker_running"] = bool(_worker_state["running"])
        payload["worker_last_iteration"] = _worker_state["last_iteration"]
        payload["worker_busy_seconds"] = round(worker_busy_seconds(), 1)
        payload["worker_last_successful_iteration"] = _worker_state["last_successful_iteration"]
        payload["worker_last_failed_iteration"] = _worker_state["last_failed_iteration"]
        payload["worker_last_error"] = _worker_state["last_error"]
    return payload


@app.get("/_metrics", include_in_schema=False)
def prometheus_metrics(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> PlainTextResponse:
    if not metrics_access(authorization, x_api_key):
        raise HTTPException(status_code=404, detail="Not Found")
    metrics.set_gauge(
        "workers.validator.running",
        1.0 if bool(_worker_state["running"]) else 0.0,
    )
    metrics.set_gauge(
        "event_deliveries.validator.pending",
        float(len(service.bus.list_deliveries(consumer="validator-worker", statuses=["pending"]))),
    )
    metrics.set_gauge(
        "event_deliveries.validator.failed",
        float(len(service.bus.list_deliveries(consumer="validator-worker", statuses=["failed"]))),
    )
    return PlainTextResponse(
        render_prometheus_text(settings.service_name, metrics),
        media_type="text/plain; version=0.0.4",
    )
