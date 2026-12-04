import base64
import logging
import os
from time import monotonic
from urllib import request as urlrequest
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, UploadFile, File, Form
from fastapi.responses import Response

from greencompute_persistence import get_metrics_store
from greencompute_protocol import (
    CatalogSubmission,
    GreenEnergyApplication,
    GreenEnergyAttachment,
    MinerWhitelistEntry,
    ModelCatalogEntry,
    NodeCapability,
    ProbeResult,
)
from greencompute_validator.config import settings as validator_settings
from greencompute_validator.application.services import (
    CapacityAuditUnavailable,
    InvalidProbeResultError,
    UnknownCapabilityError,
    UnknownProbeChallengeError,
    service,
)
from greencompute_validator.application.managed_wallet_factory import (
    get_managed_wallet_service,
)
from greencompute_validator.domain.managed_wallet import is_valid_ss58
from greencompute_control_plane.transport.raw_body import RawBody
from greencompute_validator.transport.security import (
    caller_user_id,
    require_admin_api_key,
    require_miner_request,
    verify_application_signature,
)

router = APIRouter()
metrics = get_metrics_store("greencompute-validator")
logger = logging.getLogger(__name__)


def _applicant_country(details: dict) -> str | None:
    """Best-effort country for registry routing, from the business or DC address."""
    if not isinstance(details, dict):
        return None
    for path in ("business", "data_center_address"):
        node = details.get(path)
        if isinstance(node, dict):
            addr = node.get("address") if isinstance(node.get("address"), dict) else node
            if isinstance(addr, dict) and addr.get("country"):
                return str(addr["country"])
    return None


def _build_reviewer():
    from greencompute_validator.infrastructure.openrouter import OpenRouterCertReviewer

    return OpenRouterCertReviewer(
        api_key=validator_settings.openrouter_api_key,
        model=validator_settings.review_model,
        base_url=validator_settings.openrouter_base_url,
        timeout=validator_settings.review_timeout_seconds,
    )


def _build_registry():
    from greencompute_validator.infrastructure.registry_verify import DefaultRegistryVerifier

    return DefaultRegistryVerifier(companies_house_api_key=validator_settings.companies_house_api_key)


@router.post("/validator/v1/capabilities", response_model=NodeCapability)
def register_capability(
    payload: NodeCapability,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> NodeCapability:
    require_miner_request(
        payload.hotkey,
        raw_body,
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    return service.register_capability(payload)


@router.post("/validator/v1/probes/{hotkey}/{node_id}")
def create_probe(
    hotkey: str,
    node_id: str,
    kind: str = "latency",
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.create_probe(hotkey=hotkey, node_id=node_id, kind=kind).model_dump(mode="json")
    except UnknownCapabilityError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidProbeResultError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/validator/v1/probes/results")
def submit_probe_result(
    payload: ProbeResult,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    require_miner_request(
        payload.hotkey,
        raw_body,
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    try:
        return service.submit_probe_result(payload).model_dump(mode="json")
    except UnknownProbeChallengeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UnknownCapabilityError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidProbeResultError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/validator/v1/scores")
def list_scores(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, dict]:
    require_admin_api_key(authorization, x_api_key)
    return {
        hotkey: scorecard.model_dump(mode="json")
        for hotkey, scorecard in service.repository.list_scorecards().items()
    }


@router.post("/validator/v1/weights")
def publish_weights(
    netuid: int | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — publish weight snapshot. netuid defaults to the configured
    GREENCOMPUTE_BITTENSOR_NETUID (16 on testnet, 110 on mainnet). Pass
    `?netuid=110` to force mainnet publication in a mixed deployment.

    Recomputes weights by the same rule as the epoch worker (it takes no
    weights as input). A publish from here is not tied to an epoch, so no audit
    report covers it; the epoch worker's next set_weights supersedes it."""
    require_admin_api_key(authorization, x_api_key)
    effective = netuid if netuid is not None else validator_settings.bittensor_netuid
    try:
        return service.publish_weight_snapshot(netuid=effective).model_dump(mode="json")
    except CapacityAuditUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/validator/v1/debug/results")
def debug_results(
    hotkey: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [result.model_dump(mode="json") for result in service.repository.list_results(hotkey)]


@router.get("/validator/v1/metrics")
def validator_metrics(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    metrics.set_gauge("probe.results.total", float(len(service.repository.list_results())))
    metrics.set_gauge("scorecards.total", float(len(service.repository.list_scorecards())))
    return metrics.snapshot()


# --- Flux orchestrator endpoints ---


@router.get("/validator/v1/flux/dashboard")
def flux_dashboard(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — single-shot snapshot of fleet, catalog pool, and miner summary.
    UI polls this every ~5s."""
    require_admin_api_key(authorization, x_api_key)
    return service.build_flux_dashboard()


@router.get("/validator/v1/flux/demand")
def flux_demand(
    model_id: str | None = None,
    window_minutes: int = 60,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    window_minutes = max(1, min(window_minutes, 60 * 24 * 2))
    return {"rows": service.demand_timeseries(model_id=model_id, window_minutes=window_minutes)}


@router.get("/validator/v1/flux/events")
def flux_events(
    limit: Annotated[int, Query(ge=1)] = 50,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    limit = max(1, min(limit, 500))
    return {"events": service.flux_events(limit=limit)}


@router.post("/validator/v1/probes/inference/{hotkey}/{model_id}")
def run_inference_probe(
    hotkey: str,
    model_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — fire an inference-verification canary against a specific miner
    hosting the catalog model. Records a ProbeResult that feeds
    reliability / fraud-penalty scoring via the existing pipeline."""
    require_admin_api_key(authorization, x_api_key)
    try:
        result = service.run_inference_canary(hotkey, model_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return result.model_dump(mode="json")


@router.get("/validator/v1/flux/distributed")
def list_distributed_replicas(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    """Admin — every distributed (multi-node) replica with per-rank health.

    Readiness is reported per REPLICA: a replica missing any rank serves
    nothing, because the head blocks waiting for the absent GPUs.

    MUST stay above /validator/v1/flux/{hotkey} — FastAPI matches routes in
    definition order, so the catch-all would otherwise swallow "distributed"
    as a hotkey (it did: the endpoint 404'd with 'no flux state for
    hotkey=distributed' until this was moved).
    """
    require_admin_api_key(authorization, x_api_key)
    return service.distributed_replica_status()


@router.get("/validator/v1/flux/{hotkey}")
def get_flux_state(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    state = service.get_flux_state(hotkey)
    if state is None:
        raise HTTPException(status_code=404, detail=f"no flux state for hotkey={hotkey}")
    return state.model_dump(mode="json")


@router.post("/validator/v1/flux/rebalance")
def flux_rebalance(
    hotkey: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    if hotkey:
        state, events = service.rebalance_miner(hotkey)
        return {
            "state": state.model_dump(mode="json"),
            "events": [e.model_dump(mode="json") for e in events],
        }
    results = service.rebalance_all_miners()
    return {
        hotkey: state.model_dump(mode="json")
        for hotkey, state in results.items()
    }


@router.get("/validator/v1/flux/wait-estimate/{deployment_id}")
def flux_wait_estimate(
    deployment_id: str,
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    estimate = service.estimate_rental_wait(deployment_id, hotkey)
    return estimate.model_dump(mode="json")


# --- Bittensor chain endpoints ---


@router.get("/validator/v1/metagraph")
def get_metagraph(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    return {
        "size": service.metagraph.size,
        "last_synced_at": service.metagraph.last_synced_at.isoformat() if service.metagraph.last_synced_at else None,
        "entries": [e.model_dump(mode="json") for e in service.metagraph.list_entries()],
    }


@router.post("/validator/v1/metagraph/sync")
def sync_metagraph(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    try:
        entries = service.sync_metagraph()
        return {"synced": len(entries)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"chain sync failed: {exc}") from exc


@router.get("/validator/v1/metagraph/{hotkey}")
def check_registration(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    entry = service.metagraph.get_by_hotkey(hotkey)
    if entry is None:
        return {"registered": False, "hotkey": hotkey}
    return {"registered": True, **entry.model_dump(mode="json")}


# --- Miner whitelist endpoints ---
# Miners join by application: an approved application adds its hotkey to the
# whitelist. With GREENCOMPUTE_WHITELIST_ENABLED on, only whitelisted hotkeys get
# scorecards, and in the capacity audit only machines reporting under a
# whitelisted hotkey count as operator evidence. Provider hotkeys come from the
# provider records. The hotkeys are public at GET /validator/v1/whitelisted-miners;
# labels and notes stay with staff (GET /validator/v1/whitelist, admin key). Which
# hotkeys earned what is in each audit report (scorecards, capacity_audit.miners)
# and on chain.


@router.get("/validator/v1/whitelist")
def list_whitelist(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [e.model_dump(mode="json") for e in service.repository.list_whitelist()]


@router.post("/validator/v1/whitelist", status_code=201)
def add_to_whitelist(
    payload: MinerWhitelistEntry,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    entry = service.repository.add_whitelist_entry(payload)
    return entry.model_dump(mode="json")


@router.delete("/validator/v1/whitelist/{hotkey}")
def remove_from_whitelist(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    removed = service.repository.remove_whitelist_entry(hotkey)
    if not removed:
        raise HTTPException(status_code=404, detail=f"hotkey {hotkey} not in whitelist")
    return {"removed": hotkey}


# --- Green-energy applications (provider onboarding) ---


# Server-side upload guard: cap per-file and total request bytes so the public
# endpoint can't be used to exhaust memory / bloat the DB (files are buffered in
# RAM and base64-inflated). Generous enough for real certificates + node photos.
_MAX_FILE_BYTES = 15 * 1024 * 1024
_MAX_TOTAL_UPLOAD_BYTES = 60 * 1024 * 1024


@router.post("/validator/v1/applications", status_code=201)
async def submit_application(
    # Exactly one of `hotkey` or `payout_address` identifies the applicant:
    #   * hotkey         — self-custody: they already registered their own neuron.
    #   * payout_address — managed wallet: the platform creates and holds the
    #     keys, registers the neuron, and forwards alpha to this address. This
    #     is the path for providers who do not use Bittensor directly.
    hotkey: str = Form(""),
    payout_address: str = Form(""),
    signature: str = Form(""),
    organization: str = Form(""),
    energy_source: str = Form(""),
    description: str = Form(""),
    # Full structured form payload (business + DC address, accreditations,
    # infrastructure, support, environment, node specs) as a JSON string.
    # Optional for backwards compatibility — legacy clients sending just
    # the five top-level fields above keep working.
    details: str = Form(""),
    # Applicant hotkey signature over the raw `details` bytes (proves the
    # applicant controls the hotkey we may auto-whitelist). Optional for legacy
    # clients; required to pass the automated review's identity check.
    nonce: str = Form(""),
    timestamp: str = Form(""),
    auth_mode: str = Form("hotkey"),
    files: list[UploadFile] = File(default=[]),
) -> dict:
    """Public endpoint — providers submit green-energy proof here."""
    hotkey, payout_address = hotkey.strip(), payout_address.strip()
    if not hotkey and not payout_address:
        raise HTTPException(
            status_code=400,
            detail="either hotkey (self-custody) or payout_address (managed wallet) is required",
        )
    if hotkey and payout_address:
        # Ambiguous: we would not know whether to register a neuron for them or
        # whitelist the one they already have. Fail rather than guess.
        raise HTTPException(
            status_code=400, detail="provide either hotkey or payout_address, not both",
        )
    # Validate the payout address at the door. It is the only field the provider
    # types by hand, and base58 has no redundancy — a single wrong character
    # still looks like an address but sends their earnings somewhere
    # unrecoverable. The blake2b checksum is what actually catches that.
    if payout_address and not is_valid_ss58(payout_address):
        raise HTTPException(
            status_code=400,
            detail=(
                "payout_address is not a valid Bittensor (SS58) address — "
                "check for a mistyped or missing character"
            ),
        )

    parsed_details: dict = {}
    if details:
        try:
            import json as _json
            parsed_details = _json.loads(details)
            if not isinstance(parsed_details, dict):
                raise ValueError("details must be a JSON object")
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=400, detail=f"details must be valid JSON: {exc}"
            ) from exc

    # Deterministic spec pre-filter (Phase 1 of automated onboarding). Records
    # an in-spec/flagged signal; consumed by the automated review below.
    from greencompute_validator.domain.spec_check import evaluate_provider_specs
    parsed_details["_spec_assessment"] = evaluate_provider_specs(parsed_details)

    # Does the applicant prove they control the hotkey? (Signed over the exact
    # `details` bytes.) Load-bearing once auto-approval is enabled.
    signature_verified = verify_application_signature(
        hotkey, details.encode(), signature, nonce, timestamp, auth_mode
    )

    # Buffer + size-guard the uploads once (used for both storage and review).
    stored: list[tuple[str, str, bytes]] = []
    total = 0
    for f in files:
        raw = await f.read()
        total += len(raw)
        if len(raw) > _MAX_FILE_BYTES or total > _MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="uploaded files exceed the size limit")
        stored.append((f.filename or "unnamed", f.content_type or "application/octet-stream", raw))

    # Automated review (behind the review_enabled kill-switch). Produces a
    # terminal decision (approve+whitelist / reject) or, on an infrastructure
    # error, leaves the application pending for a human.
    app_status, reviewer_notes, reviewed_at, do_whitelist = "pending", "", None, False
    if validator_settings.review_enabled:
        app_status, reviewer_notes, reviewed_at, do_whitelist = _run_automated_review(
            parsed_details, organization, hotkey, description, signature_verified, stored
        )

    app = GreenEnergyApplication(
        hotkey=hotkey,
        payout_address=payout_address or None,
        signature=signature,
        organization=organization,
        energy_source=energy_source,
        description=description,
        details=parsed_details,
        status=app_status,
        reviewer_notes=reviewer_notes,
        reviewed_at=reviewed_at,
    )
    service.repository.create_application(app)

    for filename, content_type, raw in stored:
        att = GreenEnergyAttachment(
            application_id=app.application_id,
            filename=filename,
            content_type=content_type,
            size_bytes=len(raw),
            data_b64=base64.b64encode(raw).decode(),
        )
        service.repository.add_attachment(att)

    if do_whitelist and not service.repository.is_whitelisted(app.hotkey):
        service.repository.add_whitelist_entry(
            MinerWhitelistEntry(
                hotkey=app.hotkey,
                label=organization or app.hotkey[:16],
                energy_source=energy_source,
                notes=f"Auto-approved by automated review (application {app.application_id})",
            )
        )

    return app.model_dump(mode="json")


def _run_automated_review(
    parsed_details: dict,
    organization: str,
    hotkey: str,
    description: str,
    signature_verified: bool,
    stored: list[tuple[str, str, bytes]],
) -> tuple[str, str, "object", bool]:
    """Run the automated review and map it to (status, notes, reviewed_at,
    whitelist?). An infrastructure failure leaves the application pending for a
    human — only a genuine content decision approves or rejects."""
    from greencompute_validator.domain.application_review import ReviewAttachment, run_review

    attachments = [ReviewAttachment(filename=n, content_type=c, data=d) for n, c, d in stored]
    try:
        decision = run_review(
            details=parsed_details,
            organization=organization,
            description=description,
            country=_applicant_country(parsed_details),
            signature_verified=signature_verified,
            attachments=attachments,
            reviewer=_build_reviewer(),
            registry=_build_registry(),
            confidence_threshold=validator_settings.review_confidence_threshold,
        )
    except Exception as exc:  # noqa: BLE001 — infra failure → human queue, never crash submit
        logger.warning("automated review errored for hotkey %s: %s", hotkey, exc)
        parsed_details["_review"] = {"status": "error", "error": str(exc), "reviewed_via": "automated"}
        metrics.increment("onboarding.review.error")
        return "pending", "Automated review unavailable — queued for manual review.", None, False

    decision.model = validator_settings.review_model
    parsed_details["_review"] = decision.model_dump(mode="json")
    metrics.increment(f"onboarding.review.{decision.decision}")
    notes = ("Auto-approved. " if decision.approved else "Auto-rejected. ") + " | ".join(decision.reasons)
    return ("approved" if decision.approved else "rejected"), notes.strip(), datetime.now(UTC), decision.approved


@router.get("/validator/v1/applications/status/{hotkey}")
def application_status(hotkey: str) -> list[dict]:
    """Public endpoint — check application status by hotkey."""
    apps = service.repository.list_applications_by_hotkey(hotkey)
    return [
        {
            "application_id": a.application_id,
            "status": a.status,
            "organization": a.organization,
            "energy_source": a.energy_source,
            "reviewer_notes": a.reviewer_notes,
            "submitted_at": a.submitted_at.isoformat() if a.submitted_at else None,
            "reviewed_at": a.reviewed_at.isoformat() if a.reviewed_at else None,
        }
        for a in apps
    ]


@router.get("/validator/v1/applications")
def list_applications(
    status: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    """Admin — list all applications, optionally filtered by status."""
    require_admin_api_key(authorization, x_api_key)
    apps = service.repository.list_applications(status=status)
    result = []
    for app in apps:
        d = app.model_dump(mode="json")
        atts = service.repository.list_attachments(app.application_id)
        d["attachments"] = [
            {
                "attachment_id": a.attachment_id,
                "filename": a.filename,
                "content_type": a.content_type,
                "size_bytes": a.size_bytes,
            }
            for a in atts
        ]
        result.append(d)
    return result


@router.get("/validator/v1/applications/{application_id}/attachments/{attachment_id}")
def download_attachment(
    application_id: str,
    attachment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> Response:
    """Admin — download a specific attachment."""
    require_admin_api_key(authorization, x_api_key)
    att = service.repository.get_attachment(attachment_id)
    if att is None or att.application_id != application_id:
        raise HTTPException(status_code=404, detail="attachment not found")
    raw = base64.b64decode(att.data_b64)
    return Response(
        content=raw,
        media_type=att.content_type,
        headers={"Content-Disposition": f'attachment; filename="{att.filename}"'},
    )


@router.post("/validator/v1/applications/{application_id}/approve")
def approve_application(
    application_id: str,
    reviewer_notes: str = "",
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — approve application and auto-add hotkey to whitelist."""
    require_admin_api_key(authorization, x_api_key)
    app = service.repository.update_application_status(application_id, "approved", reviewer_notes)
    if app is None:
        raise HTTPException(status_code=404, detail="application not found")

    # Managed-wallet applicant: they have no hotkey to whitelist yet. Provision
    # a custodied keypair and hand back the funding address. The hotkey is
    # whitelisted later by the registration tick, once the neuron actually has
    # a uid — whitelisting sooner would put a hotkey in the weight vector that
    # _commit_weights_to_chain silently skips, so the provider would look
    # onboarded and earn nothing.
    if app.payout_address and not app.hotkey:
        managed = get_managed_wallet_service()
        if managed is None:
            raise HTTPException(
                status_code=503,
                detail="managed wallets are not enabled on this validator",
            )
        try:
            wallet = managed.provision_for_application(application_id, app.payout_address)
        except Exception as exc:
            logger.exception("wallet provisioning failed for application %s", application_id)
            raise HTTPException(
                status_code=502, detail=f"could not provision wallet: {exc}"
            ) from exc
        return {
            "status": "approved",
            "application_id": application_id,
            "wallet_id": wallet.wallet_id,
            "funding_address": wallet.coldkey_ss58,
            "required_funding_tao": wallet.required_funding_tao,
            "next_step": (
                f"Send {wallet.required_funding_tao:.4f} TAO to {wallet.coldkey_ss58} "
                "to cover neuron registration. Mining starts automatically once it arrives."
            ),
        }

    # Self-custody applicant: whitelist the hotkey they registered themselves.
    entry = MinerWhitelistEntry(
        hotkey=app.hotkey,
        label=app.organization or app.hotkey[:16],
        energy_source=app.energy_source,
        notes=f"Auto-approved from application {application_id}",
    )
    service.repository.add_whitelist_entry(entry)

    return {"status": "approved", "hotkey": app.hotkey, "application_id": application_id}


@router.post("/validator/v1/applications/{application_id}/reject")
def reject_application(
    application_id: str,
    reviewer_notes: str = "",
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — reject an application."""
    require_admin_api_key(authorization, x_api_key)
    app = service.repository.update_application_status(application_id, "rejected", reviewer_notes)
    if app is None:
        raise HTTPException(status_code=404, detail="application not found")
    return {"status": "rejected", "application_id": application_id}


# --- Model catalog — Chutes-style shared inference pool ---

import re


_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,126}[a-z0-9]$")


def _validate_model_id(model_id: str) -> str:
    """Normalize + sanity-check. Catalog IDs are URL-safe slugs."""
    normalized = model_id.strip().lower()
    if not _MODEL_ID_RE.match(normalized):
        raise HTTPException(
            status_code=400,
            detail="model_id must be lowercase alphanumeric with dashes/dots (2–128 chars)",
        )
    return normalized


def _ensure_catalog_workload(entry: ModelCatalogEntry) -> None:
    """Auto-create or update the canonical WorkloadORM for a catalog entry.

    Keyed by workload.name == model_id. Multiple miners host this single
    workload by each creating their own DeploymentRecord pointing at it.
    The workload carries `metadata.managed_by = "flux"` so billing /
    idle-kill paths can distinguish catalog replicas from user-spun
    private endpoints.
    """
    # Direct DB access — validator and control-plane share the same Postgres;
    # we don't need a cross-service call for a single upsert.
    from sqlalchemy import select as _select
    from greencompute_persistence import session_scope as _session_scope
    from greencompute_persistence.orm import WorkloadORM

    repo = service.repository
    # vLLM-compatible default image. Miners override via the catalog template
    # if they need diffusion / vision variants.
    default_images = {
        # v0.19.1 with CUDA 13.0 is needed for Blackwell (sm_120 / RTX 5090).
        # Older tags like 0.8.5 crash at EngineCore init on RTX 5090.
        "vllm": "vllm/vllm-openai:v0.19.1-cu130-ubuntu2404",
        "vllm-vision": "vllm/vllm-openai:v0.19.1-cu130-ubuntu2404",
        "diffusion": "ghcr.io/greencompute110/diffusion:latest",
    }
    image = default_images.get(entry.template, default_images["vllm"])

    # For a distributed model the canonical workload describes ONE RANK, so the
    # per-deployment GPU ask is gpus_per_node — not the replica's total. Using
    # the total here would make each rank try to allocate the whole cluster's
    # worth of GPUs on a single box and fail placement.
    per_deployment_gpus = (
        entry.multi_node.gpus_per_node
        if entry.multi_node is not None and entry.multi_node.is_distributed
        else entry.gpu_count
    )
    requirements = {
        "gpu_count": per_deployment_gpus,
        "min_vram_gb_per_gpu": entry.min_vram_gb_per_gpu,
        "cpu_cores": 4,
        "memory_gb": 16,
        "storage_gb": 200,
        "supported_gpu_models": [],
    }
    runtime = {
        "template": entry.template,
        "model_identifier": entry.hf_repo or entry.model_id,
        "max_model_len": entry.max_model_len,
        # Pin the serving image when a model only loads on a specific vLLM
        # build (e.g. Kimi K3 needs one that registers its architecture).
        "image_override": entry.image_override,
        # Long tail of per-model engine tuning (e.g. K3 on sm_120 needs
        # `--moe-backend marlin` and raised distributed timeouts).
        "extra_engine_args": list(entry.extra_engine_args),
        "extra_env": dict(entry.extra_env),
    }
    metadata_json = {
        "managed_by": "flux",
        "catalog_model_id": entry.model_id,
    }

    with _session_scope(repo.session_factory) as session:
        row = session.scalar(
            _select(WorkloadORM).where(WorkloadORM.name == entry.model_id)
        )
        if row is None:
            row = WorkloadORM(
                workload_id=f"catalog-{entry.model_id}",
                owner_user_id=None,
                name=entry.model_id,
                image=image,
                display_name=entry.display_name or entry.model_id,
                tags=["catalog"],
                workload_alias=entry.model_id,
                kind="inference",
                security_tier="standard",
                pricing_class="standard",
                requirements=requirements,
                runtime=runtime,
                lifecycle={},
                public=(entry.visibility == "public"),
                metadata_json=metadata_json,
            )
        else:
            row.display_name = entry.display_name or entry.model_id
            row.image = image
            row.requirements = requirements
            row.runtime = runtime
            row.public = (entry.visibility == "public")
            row.metadata_json = metadata_json
        session.add(row)


@router.post("/validator/v1/catalog", status_code=201)
def upsert_catalog_entry(
    payload: ModelCatalogEntry,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — directly upsert a catalog entry (bypass submission flow)."""
    require_admin_api_key(authorization, x_api_key)
    payload.model_id = _validate_model_id(payload.model_id)
    # Reject an incoherent distributed topology at admission rather than letting
    # it sit in the catalog failing to place on every rebalance.
    if payload.multi_node is not None and payload.multi_node.is_distributed:
        from greencompute_validator.domain.multinode import validate_topology
        problems = validate_topology(payload.multi_node)
        if problems:
            raise HTTPException(
                status_code=400,
                detail="invalid multi-node topology: " + "; ".join(problems),
            )
    service.repository.upsert_catalog_entry(payload)
    _ensure_catalog_workload(payload)
    return payload.model_dump(mode="json")


@router.get("/validator/v1/catalog")
def list_catalog(visibility: str | None = None) -> list[dict]:
    """Public — list catalog entries (optionally filter by visibility)."""
    entries = service.repository.list_catalog_entries(visibility=visibility)
    return [e.model_dump(mode="json") for e in entries]


# NOTE: `/validator/v1/catalog/{model_id}` is defined AFTER the
# `/catalog/submissions*` routes below so FastAPI doesn't capture
# "submissions" as a model_id (first-match routing).


# ====================================================================
# Audit — public endpoints for independent verifiers (greencompute-audit).
# Verify it yourself:
#  1. GET /validator/v1/audit/reports lists epochs (epoch_id = "<netuid>-<end block>").
#     /validator/v1/audit/reports/{epoch_id} is the full report; sha256 of its
#     report_json (json.dumps sort_keys=True, separators=(",",":"),
#     ensure_ascii=False, UTF-8) equals report_sha256.
#  2. On chain, Commitments.CommitmentOf(netuid, validator hotkey), read at the
#     block that included chain_commitment_tx (archive node: it is overwritten
#     each epoch), holds that sha256 as field 1, then the gca1 summary once a
#     miner has committed.
#  3. Each miner's gc1 capacity is Commitments.CommitmentOf(netuid, miner hotkey)
#     at capacity_audit.block.
#  4. /validator/v1/audit/hotkey.pub gives the sr25519 signer.
#  5. greencompute-audit (`python -m audit --epoch <epoch_id>`) checks the hash,
#     the anchor and the signature, and recomputes the capacity audit, the
#     incentive and the scorecard weights from the report. The weights actually
#     set are SubtensorModule.Weights(netuid, validator uid).
# ====================================================================

@router.get("/validator/v1/audit/reports")
def list_audit_reports(limit: Annotated[int, Query(ge=1)] = 100, offset: Annotated[int, Query(ge=0)] = 0) -> dict:
    """Public — paginated index of audit reports published by this validator.
    Each entry includes the SHA256 anchored on-chain + its commitment tx."""
    limit = max(1, min(limit, 500))
    offset = max(0, offset)
    reports = service.repository.list_audit_reports(limit=limit, offset=offset)
    return {
        "reports": [
            {
                "epoch_id": r.epoch_id,
                "netuid": r.netuid,
                "epoch_start_block": r.epoch_start_block,
                "epoch_end_block": r.epoch_end_block,
                "report_sha256": r.report_sha256,
                "signer_hotkey": r.signer_hotkey,
                "chain_commitment_tx": r.chain_commitment_tx,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in reports
        ],
    }


@router.get("/validator/v1/audit/reports/{epoch_id}")
def get_audit_report(epoch_id: str) -> dict:
    """Public — full signed audit report for one epoch. Auditors
    recompute sha256(canonical_json) and verify it matches both the
    report_sha256 field and the on-chain Commitments entry."""
    report = service.repository.get_audit_report(epoch_id)
    if report is None:
        raise HTTPException(status_code=404, detail="audit report not found")
    return report.model_dump(mode="json")


@router.get("/validator/v1/audit/commitment/{epoch_id}")
def get_audit_commitment(epoch_id: str) -> dict:
    """Public — just the on-chain anchor info (convenience for
    low-bandwidth auditors that only care about the SHA256 + tx)."""
    report = service.repository.get_audit_report(epoch_id)
    if report is None:
        raise HTTPException(status_code=404, detail="audit report not found")
    return {
        "epoch_id": report.epoch_id,
        "report_sha256": report.report_sha256,
        "chain_commitment_tx": report.chain_commitment_tx,
        "signer_hotkey": report.signer_hotkey,
        "signature": report.signature,
    }


@router.get("/validator/v1/capacity-audit")
def get_capacity_audit() -> dict:
    """Public — the latest audit of the GPU capacity miners wrote on chain:
    per miner what it committed (`gc1`), what we could check it against,
    what is verified and the verdict, and the weights that follow it
    (`incentive.weights`; `incentive.in_use` says whether this epoch's weights
    were set from them, and while it is false the weights are the
    scorecards'). `weights`/`weights_in_use` are the older plain-capacity
    figures, kept for auditors and never set. It is part of that epoch's
    signed audit report, whose SHA256 is on chain: fetch
    /validator/v1/audit/reports/{epoch_id} to check it."""
    report = service.repository.latest_capacity_audit()
    if report is None:
        raise HTTPException(status_code=404, detail="no capacity audit yet")
    return {
        "epoch_id": report.epoch_id,
        "netuid": report.netuid,
        "report_sha256": report.report_sha256,
        "signer_hotkey": report.signer_hotkey,
        "chain_commitment_tx": report.chain_commitment_tx,
        "created_at": report.created_at.isoformat() if report.created_at else None,
        "capacity_audit": report.report_json["capacity_audit"],
    }


@router.get("/validator/v1/whitelisted-miners")
def get_whitelisted_miners() -> dict:
    """Public — the miner hotkeys this validator accepts machines from.
    `enabled`: whether the whitelist is enforced; when it is, a machine
    reporting under any other hotkey is not served and is not evidence in
    the capacity audit. Hotkeys only (they are public on chain); labels and
    notes stay with staff (GET /validator/v1/whitelist)."""
    hotkeys = sorted(entry.hotkey for entry in service.repository.list_whitelist())
    return {"enabled": bool(validator_settings.whitelist_enabled), "hotkeys": hotkeys}


@router.get("/validator/v1/audit/hotkey.pub")
def get_audit_hotkey() -> dict:
    """Public — the validator's SS58 hotkey address. Auditors use this to
    verify the sr25519 signature on each audit report (substrate
    Keypair(ss58_address=...).verify over the canonical JSON: sort_keys,
    separators (",", ":"), ensure_ascii=False, UTF-8). Same hotkey also signs
    set_weights and set_commitment on-chain.

    MUST load the wallet with `_load_keypair_from_wallet_file`, matching how
    `generate_audit_report` signs. `Keypair.create_from_uri(path)` derives a
    keypair from the PATH TEXT instead of opening the wallet. This endpoint and
    the signer must ALWAYS be changed together: changing only one silently
    breaks every auditor's verification."""
    hotkey = ""
    try:
        chain = getattr(service, "_chain", None)
        wallet_path = getattr(chain, "wallet_path", None) if chain else None
        if wallet_path:
            from greencompute_validator.domain.chain import (
                _load_keypair_from_wallet_file,
            )
            kp = _load_keypair_from_wallet_file(wallet_path)
            hotkey = kp.ss58_address
    except Exception:
        logger.exception("failed to resolve the validator audit hotkey")
    return {"ss58_address": hotkey}


def _external_upstreams() -> dict[str, str]:
    """model_id -> base URL for models hosted outside the miner fleet.

    Mirrors the gateway's map (same env var). The validator needs it so the
    public catalog can show these models as available: they have no flux
    assignment and no deployment rows, so without this they report
    running_replicas=0 and every UI paints them cold while they serve fine.
    """
    raw = os.getenv("GREENCOMPUTE_EXTERNAL_MODEL_UPSTREAMS", "")
    out: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        mid, _, url = item.partition("=")
        mid, url = mid.strip().lower(), url.strip().rstrip("/")
        if mid and url:
            out[mid] = url
    return out


#: model_id -> (checked_at_monotonic, healthy). Probes are CACHED because
#: catalog-status is polled by every open browser tab (10s interval) and the
#: upstream runs max_running_requests=1: probing per request queued health checks
#: behind each other and behind real inference, so the badge flapped
#: hot/cold/hot. One probe per TTL is both stable and far kinder to the upstream.
_EXTERNAL_HEALTH_TTL_S = 30.0
_external_health_cache: dict[str, tuple[float, bool]] = {}


def _external_is_healthy(url: str, model_id: str = "") -> bool:
    """Cached liveness probe.

    Timeout is 8s, not 3s: the upstream's /health takes ~1.1s idle and can queue
    behind an in-flight generation, and a 3s ceiling turned a busy-but-healthy
    model into a 'cold' badge. Never raises -- this endpoint is public and
    unauthenticated, so a wedged upstream must not hang or 500 it.
    """
    key = model_id or url
    now = monotonic()
    cached = _external_health_cache.get(key)
    if cached is not None and (now - cached[0]) < _EXTERNAL_HEALTH_TTL_S:
        return cached[1]
    try:
        with urlrequest.urlopen(f"{url}/health", timeout=8) as resp:  # noqa: S310
            healthy = 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        # Keep the last good answer for one TTL rather than flapping to cold on
        # a single slow probe; only a sustained failure flips the badge.
        healthy = False if cached is None else (cached[1] and (now - cached[0]) < _EXTERNAL_HEALTH_TTL_S * 2)
    _external_health_cache[key] = (now, healthy)
    return healthy


@router.get("/validator/v1/catalog-status")
def catalog_status() -> dict:
    """Public — running replica counts + recent demand per catalog entry.
    Non-admin so /models and landing pages can show 'Hot · 3 miners serving'
    without requiring an admin API key."""
    running_by_model: dict[str, int] = {}
    serving_miners_by_model: dict[str, list[str]] = {}
    for state in service._flux_states.values():
        for model_id, idxs in state.inference_assignments.items():
            if not idxs:
                continue
            running_by_model[model_id] = running_by_model.get(model_id, 0) + 1
            serving_miners_by_model.setdefault(model_id, []).append(state.hotkey)

    # Distributed models are NOT in inference_assignments — those track
    # single-node placements. A distributed replica is a set of rank rows in
    # `deployments`, so without this a model served across 8 nodes reports
    # running_replicas=0 and every UI shows it as cold/unavailable while it is
    # happily answering requests.
    distributed_by_model: dict[str, int] = {}
    distributed_miners: dict[str, set[str]] = {}
    try:
        by_replica: dict[str, list[dict]] = {}
        for row in service.repository.list_distributed_replica_rows():
            mn = row.get("multi_node") or {}
            replica_id = mn.get("replica_id")
            if replica_id:
                by_replica.setdefault(replica_id, []).append(row)
        for ranks in by_replica.values():
            # Only count a replica that is fully up: one dead rank means the
            # whole replica cannot serve (there is no partial serving mode).
            if not ranks or any(r.get("state") != "ready" for r in ranks):
                continue
            model_id = (ranks[0].get("multi_node") or {}).get("model_id")
            if not model_id:
                continue
            distributed_by_model[model_id] = distributed_by_model.get(model_id, 0) + 1
            for r in ranks:
                if r.get("hotkey"):
                    distributed_miners.setdefault(model_id, set()).add(r["hotkey"])
    except Exception:  # never let status reporting break the public endpoint
        logger.exception("catalog_status: distributed replica count failed")

    external = _external_upstreams()
    external_health: dict[str, bool] = {}

    rows: list[dict] = []
    for entry in service.repository.list_catalog_entries(visibility="public"):
        windows = service.repository.read_demand_windows(entry.model_id)
        ext_url = external.get(entry.model_id.lower())
        if ext_url is not None and entry.model_id not in external_health:
            external_health[entry.model_id] = _external_is_healthy(ext_url, entry.model_id)
        ext_running = 1 if external_health.get(entry.model_id) else 0
        rows.append({
            "model_id": entry.model_id,
            "display_name": entry.display_name,
            "externally_hosted": ext_url is not None,
            "running_replicas": (
                running_by_model.get(entry.model_id, 0)
                + distributed_by_model.get(entry.model_id, 0)
                + ext_running
            ),
            "serving_miners_count": (
                len(serving_miners_by_model.get(entry.model_id, []))
                + len(distributed_miners.get(entry.model_id, set()))
            ),
            "rpm_10m": round(windows["rpm_10m"], 2),
            "rpm_1h": round(windows["rpm_1h"], 2),
        })
    return {"catalog": rows}


@router.delete("/validator/v1/catalog/{model_id}")
def delete_catalog_entry(
    model_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — remove a catalog entry. Also drops the canonical workload
    (miners stop hosting it on the next Flux rebalance cycle)."""
    require_admin_api_key(authorization, x_api_key)
    removed = service.repository.delete_catalog_entry(model_id)
    if not removed:
        raise HTTPException(status_code=404, detail="catalog entry not found")
    # Best-effort workload cleanup.
    try:
        from sqlalchemy import delete as _delete
        from greencompute_persistence import session_scope as _session_scope
        from greencompute_persistence.orm import WorkloadORM

        with _session_scope(service.repository.session_factory) as session:
            session.execute(_delete(WorkloadORM).where(WorkloadORM.name == model_id))
    except Exception:
        pass
    return {"deleted": True, "model_id": model_id}


@router.get("/validator/v1/catalog/submissions/status/{hotkey}")
def catalog_submissions_status(hotkey: str) -> list[dict]:
    """Public — lookup a miner's own catalog submissions by hotkey."""
    subs = service.repository.list_catalog_submissions_by_hotkey(hotkey)
    return [s.model_dump(mode="json") for s in subs]


@router.post("/validator/v1/catalog/submissions", status_code=201)
def submit_catalog(
    payload: CatalogSubmission,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Public — a miner (or anyone) proposes a model for the catalog.
    Admin review required; approval triggers catalog-entry + workload creation.
    When the website sends the signed-in account's key, that account is
    recorded as the submitter.
    """
    payload.model_id = _validate_model_id(payload.model_id)
    service.repository.create_catalog_submission(
        payload, submitted_by_user_id=caller_user_id(authorization, x_api_key)
    )
    return payload.model_dump(mode="json")


@router.get("/validator/v1/catalog/submissions")
def list_catalog_submissions(
    status: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    """Admin — list catalog submissions, optionally filtered by status."""
    require_admin_api_key(authorization, x_api_key)
    subs = service.repository.list_catalog_submissions(status=status)
    submitters = service.repository.catalog_submitters([s.submission_id for s in subs])
    return [{**s.model_dump(mode="json"), "submitted_by": submitters.get(s.submission_id)} for s in subs]


# Defined AFTER /catalog/submissions* routes so FastAPI (first-match) doesn't
# capture "submissions" as a model_id. Must stay below the submissions GET.
@router.get("/validator/v1/catalog/{model_id}")
def get_catalog_entry(model_id: str) -> dict:
    """Public — fetch a single catalog entry."""
    entry = service.repository.get_catalog_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="catalog entry not found")
    return entry.model_dump(mode="json")


@router.post("/validator/v1/catalog/submissions/{submission_id}/approve")
def approve_catalog_submission(
    submission_id: str,
    reviewer_notes: str = "",
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — approve a submission. Auto-creates the canonical catalog
    entry and its workload; Flux picks it up on the next rebalance cycle."""
    require_admin_api_key(authorization, x_api_key)
    sub = service.repository.update_catalog_submission_status(
        submission_id, "approved", reviewer_notes
    )
    if sub is None:
        raise HTTPException(status_code=404, detail="submission not found")
    entry = ModelCatalogEntry(
        model_id=sub.model_id,
        display_name=sub.display_name or sub.model_id,
        hf_repo=sub.hf_repo,
        template=sub.template,
        min_vram_gb_per_gpu=sub.min_vram_gb_per_gpu,
        gpu_count=sub.gpu_count,
        max_model_len=sub.max_model_len,
        visibility="public",
        created_by_hotkey=sub.hotkey or None,
    )
    service.repository.upsert_catalog_entry(entry)
    _ensure_catalog_workload(entry)
    return {
        "status": "approved",
        "submission_id": submission_id,
        "model_id": sub.model_id,
    }


@router.post("/validator/v1/catalog/submissions/{submission_id}/reject")
def reject_catalog_submission(
    submission_id: str,
    reviewer_notes: str = "",
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — reject a catalog submission."""
    require_admin_api_key(authorization, x_api_key)
    sub = service.repository.update_catalog_submission_status(
        submission_id, "rejected", reviewer_notes
    )
    if sub is None:
        raise HTTPException(status_code=404, detail="submission not found")
    return {"status": "rejected", "submission_id": submission_id}


# --- Platform-managed provider wallets -------------------------------------
#
# The provider-facing half of custodied onboarding. A provider who applied with
# a payout address (no Bittensor wallet of their own) uses these to learn where
# to send their registration TAO and to watch their neuron come up.
#
# NOTE none of these ever return a mnemonic or ciphertext — `wallet_status`
# builds an explicit read model rather than dumping the row.


@router.get("/validator/v1/managed-wallets/status/{application_id}")
def managed_wallet_status(application_id: str) -> dict:
    """Public — funding address, amount outstanding, and mining state.

    Keyed on application_id, which the applicant already knows from their
    submission, so a provider can check progress without an API key. It exposes
    only public addresses and amounts.
    """
    managed = get_managed_wallet_service()
    if managed is None:
        raise HTTPException(
            status_code=503, detail="managed wallets are not enabled on this validator"
        )
    status = managed.wallet_status(application_id)
    if status is None:
        raise HTTPException(status_code=404, detail="no managed wallet for this application")
    return status


@router.get("/validator/v1/managed-wallets/{application_id}/payouts")
def managed_wallet_payouts(application_id: str) -> list[dict]:
    """Public — this provider's alpha payout history.

    A provider must be able to reconcile what we sent against what arrived,
    without asking us. Each row carries the on-chain extrinsic hash so they can
    verify it independently.
    """
    managed = get_managed_wallet_service()
    if managed is None:
        raise HTTPException(
            status_code=503, detail="managed wallets are not enabled on this validator"
        )
    wallet = service.repository.get_managed_wallet_by_application(application_id)
    if wallet is None:
        raise HTTPException(status_code=404, detail="no managed wallet for this application")
    return [
        {
            "alpha_amount": p["alpha_amount"],
            "destination": p["destination"],
            "status": p["status"],
            "extrinsic_hash": p["extrinsic_hash"],
            "failure_reason": p["failure_reason"],
            "created_at": p["created_at"].isoformat() if p["created_at"] else None,
            "confirmed_at": p["confirmed_at"].isoformat() if p["confirmed_at"] else None,
        }
        for p in service.repository.list_managed_payouts(wallet.wallet_id)
    ]


@router.get("/validator/v1/managed-wallets")
def list_managed_wallets(
    state: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    """Admin — every managed wallet, or just those in one state.

    Operational view for "who is stuck?". Summary fields only; the mnemonic
    columns are never read here.
    """
    require_admin_api_key(authorization, x_api_key)
    from greencompute_validator.domain.managed_wallet import WalletState

    states = [state] if state else [s.value for s in WalletState]
    out: list[dict] = []
    for s in states:
        for w in service.repository.list_managed_wallets_in_state(s):
            out.append({
                "wallet_id": w.wallet_id,
                "application_id": w.application_id,
                "state": str(w.state),
                "funding_address": w.coldkey_ss58,
                "hotkey": w.hotkey_ss58,
                "uid": w.uid,
                "payout_address": w.payout_address,
                "required_funding_tao": w.required_funding_tao,
                "funded_tao": w.funded_tao,
                "total_paid_alpha": w.total_paid_alpha,
                "failure_reason": w.failure_reason,
                "created_at": w.created_at.isoformat() if w.created_at else None,
            })
    return out


@router.post("/validator/v1/managed-wallets/tick")
def managed_wallet_tick(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Admin — run the three lifecycle ticks now instead of waiting.

    Useful for onboarding a provider who has just funded their coldkey, and for
    verifying the feature end-to-end after a deploy. Same code path as the
    worker, so it is safe to call at any time.
    """
    require_admin_api_key(authorization, x_api_key)
    managed = get_managed_wallet_service()
    if managed is None:
        raise HTTPException(
            status_code=503, detail="managed wallets are not enabled on this validator"
        )
    return {
        "funded": managed.tick_funding(),
        "registered": managed.tick_registration(),
        "paid": managed.tick_payouts(),
    }
