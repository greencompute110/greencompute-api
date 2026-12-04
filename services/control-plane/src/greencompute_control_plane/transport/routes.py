import json
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

from greencompute_persistence import get_metrics_store
from greencompute_protocol import CapacityUpdate, DeploymentState, DeploymentStatusUpdate, Heartbeat, MinerRegistration
from greencompute_control_plane.application.services import service
from greencompute_control_plane.domain.state import InvalidDeploymentTransition
from greencompute_control_plane.transport.raw_body import RawBody
from greencompute_control_plane.transport.security import caller_is_admin, require_admin_api_key, require_miner_request

router = APIRouter()


def _feature_disabled(feature: str) -> None:
    raise HTTPException(
        status_code=501,
        detail={
            "status": "disabled",
            "feature": feature,
            "reason": "not implemented in greencompute-api",
        },
    )
metrics = get_metrics_store("greencompute-control-plane")


def _miner_owned_deployment(
    deployment_id: str,
    body: bytes,
    x_miner_hotkey,
    x_miner_signature,
    x_miner_nonce,
    x_miner_timestamp,
    x_miner_auth_mode,
):
    """The deployment, for the miner that runs it. Authenticates the caller
    as the miner it claims to be BEFORE looking anything up, then answers
    404 alike for an id that doesn't exist, one not placed yet and one that
    is another miner's. Looking it up first told anyone which ids exist
    (404 for unknown, 401/403 for real ones), and an unplaced deployment was
    readable by any signed-in miner."""
    claimed = x_miner_hotkey if isinstance(x_miner_hotkey, str) else ""
    require_miner_request(
        claimed, body, x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    deployment = service.repository.get_deployment(deployment_id)
    if deployment is None or not deployment.hotkey or deployment.hotkey != claimed:
        raise HTTPException(status_code=404, detail="deployment not found")
    return deployment


def _endpoint_is_on_the_miners_machines(hotkey: str, deployment_id: str, endpoint: str) -> bool:
    """Whether an address a miner reports for a deployment is on one of its
    own machines. A model's address is where the gateway sends customers'
    requests, with the node secret in a header, so it must be on the reporting
    miner's own machines. An http(s) address must be
    `<a machine's agent address>/inference/<id>` (or `/vms/<id>`), the form
    the node agent reports. Other schemes (a pod's `ssh://user@host:port`)
    and miners whose machines don't report an agent address are not judged
    here. The agent address is the one the miner's own capacity report gives;
    this binds a model's endpoint to it, it does not prove where the machine
    is."""
    from urllib.parse import urlsplit

    try:
        got = urlsplit(endpoint)
    except ValueError:
        return False
    if got.scheme not in ("http", "https"):
        return True
    bases = [n.api_base_url for n in service.list_nodes() if n.hotkey == hotkey and n.api_base_url]
    if not bases:
        return True
    for base in bases:
        try:
            want = urlsplit(base)
        except ValueError:
            continue
        root = want.path.rstrip("/")
        if (got.scheme, got.netloc) == (want.scheme, want.netloc) and got.path.rstrip("/") in (
                f"{root}/inference/{deployment_id}", f"{root}/vms/{deployment_id}") and not got.query:
            return True
    return False


def _own(hotkey: str, deployments: list) -> list[dict]:
    """A miner's own deployments, as a list for that miner: never another
    miner's, and without the stored SSH private key (the lease carries what a
    machine needs to start a pod)."""
    return [d.model_dump(mode="json", exclude={"ssh_private_key"}) for d in deployments if d.hotkey == hotkey]


@router.post("/miner/v1/register", response_model=MinerRegistration)
def register_miner(
    payload: MinerRegistration,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> MinerRegistration:
    # A hotkey that is already registered must re-register as itself: with a
    # hotkey signature, or an HMAC signature under the secret ON FILE. Trusting
    # the secret in the request (as this did for every call) let anyone who
    # knew a registered hotkey replace its payout address, endpoint and secret.
    # Only a hotkey never seen before may bring its first secret.
    known = service.repository.get_miner(payload.hotkey) is not None
    require_miner_request(
        payload.hotkey,
        raw_body,
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        allow_unregistered=not known,
        registration_secret=None if known else payload.auth_secret,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    return service.register_miner(payload)


@router.post("/miner/v1/heartbeat", response_model=Heartbeat)
def heartbeat(
    payload: Heartbeat,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> Heartbeat:
    require_miner_request(
        payload.hotkey,
        raw_body,
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    return service.record_heartbeat(payload)


@router.post("/miner/v1/capacity", response_model=CapacityUpdate)
def capacity(
    payload: CapacityUpdate,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> CapacityUpdate:
    """A miner's report of its machines: the only way a machine enters
    node_inventory, the on-demand evidence the validator's capacity audit
    reads. See ControlPlaneService.update_capacity for what is and is not
    checked."""
    require_miner_request(
        payload.hotkey,
        raw_body,
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    return service.update_capacity(payload)


@router.get("/miner/v1/deployments/{deployment_id}")
def get_deployment(
    deployment_id: str,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    deployment = _miner_owned_deployment(
        deployment_id, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode,
    )
    return deployment.model_dump(mode="json")


@router.get("/miner/v1/workloads/{workload_id}")
def get_workload(
    workload_id: str,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    workload = service.repository.get_workload(workload_id)
    if workload is None:
        raise HTTPException(status_code=404, detail="workload not found")
    return _for_miner(workload, hotkey).model_dump(mode="json")


#: Workload metadata only the machine running it gets: the renter's env,
#: start command, SSH keys and HF token (and anything else named like a
#: credential).
_TENANT_META_KEYS = ("env", "command", "ssh_public_keys", "hf_token")
_CREDENTIAL_MARKERS = ("token", "secret", "password", "apikey", "privatekey")


def _for_miner(workload, hotkey: str):
    """The workload as this miner may see it. The node agent asks for a
    workload only for a lease it holds (starting it, or bringing back a
    suspended model); a miner without one gets it without the renter's data.
    The secrets it names (metadata.secret_env / hf_token_secret) are filled in
    only when every lease of it on this miner is a deployment of the
    workload's owner, whose secrets they are."""
    from greencompute_persistence.user_secrets import REFERENCE_KEYS, resolve_workload_secrets, secret_references

    leases = [lease for lease in service.list_leases(hotkey) if lease.workload_id == workload.workload_id]
    if not leases:
        meta = {
            k: v for k, v in (workload.metadata or {}).items()
            if k in REFERENCE_KEYS or (k not in _TENANT_META_KEYS
                                       and not any(m in k.lower().replace("_", "") for m in _CREDENTIAL_MARKERS))
        }
        return workload.model_copy(update={"metadata": meta})
    if not workload.owner_user_id or not secret_references(workload.metadata):
        return workload
    for lease in leases:
        deployment = service.repository.get_deployment(lease.deployment_id)
        if deployment is None or deployment.owner_user_id != workload.owner_user_id:
            return workload
    return resolve_workload_secrets(workload, service.repository.session_factory)


@router.get("/miner/v1/leases/{hotkey}")
def list_leases(
    hotkey: str,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> list[dict]:
    require_miner_request(
        hotkey,
        b"",
        x_miner_hotkey,
        x_miner_signature,
        x_miner_nonce,
        x_miner_timestamp,
        x_miner_auth_mode=x_miner_auth_mode,
    )
    return [lease.model_dump(mode="json") for lease in service.list_leases(hotkey)]


@router.post("/miner/v1/deployments/{deployment_id}/status")
def deployment_status(
    deployment_id: str,
    payload: DeploymentStatusUpdate,
    raw_body: RawBody,
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    if payload.deployment_id != deployment_id:
        raise HTTPException(status_code=400, detail="deployment id mismatch")
    _miner_owned_deployment(
        deployment_id, raw_body, x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp,
        x_miner_auth_mode,
    )
    # Why a deployment is suspended is the control plane's to say (the meter,
    # the idle sweep), never the machine's: a stamped "balance" from a miner
    # would drive auto-resume and its emails from the outside.
    if payload.suspended_reason is not None:
        payload = payload.model_copy(update={"suspended_reason": None})
    if payload.endpoint and not _endpoint_is_on_the_miners_machines(x_miner_hotkey or "", deployment_id,
                                                                    payload.endpoint):
        print(f"[STATUS REJECT] hotkey={x_miner_hotkey} deployment={deployment_id} "
              f"reason=endpoint_not_on_the_miners_machines endpoint={payload.endpoint[:200]!r}", flush=True)
        metrics.increment("deployment.status.rejected_endpoint")
        raise HTTPException(status_code=400, detail="endpoint is not on one of this miner's machines")
    try:
        saved = service.update_deployment_status(payload)
    except KeyError as exc:
        # Deleted between the ownership check and the update.
        raise HTTPException(status_code=404, detail="deployment not found") from exc
    except InvalidDeploymentTransition as exc:
        # Illegal transition from a live (non-terminal) state — surface as a
        # non-retryable 409 so the miner stops retrying, never a 500. Terminal
        # states are absorbed inside update_deployment_status (returns no-op).
        raise HTTPException(status_code=409, detail=str(exc))
    return saved.model_dump(mode="json")


def _sse_stream(items: list):
    for item in items:
        payload = item if isinstance(item, dict) else item.model_dump(mode="json")
        yield f"data: {json.dumps(payload)}\n\n"
    yield "data: NO_ITEMS\n\n"


@router.get("/miner/v1/workloads")
def miner_stream_workloads(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> StreamingResponse:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    # What this miner runs (its leases) and the platform's own catalog
    # workloads (no owner), not every customer's workload id.
    held = {lease.workload_id for lease in service.list_leases(hotkey)}
    workloads = [w for w in service.list_workloads() if w.owner_user_id is None or w.workload_id in held]
    items = [{"workload_id": w.workload_id, "name": w.name, "image": w.image, "kind": w.kind.value} for w in workloads]
    return StreamingResponse(
        _sse_stream(items),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


@router.get("/miner/v1/images")
def miner_stream_images(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> StreamingResponse:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    builds = service.repository.list_builds()
    items = [{"build_id": b["build_id"], "image": b["image"], "status": b["status"]} for b in builds]
    return StreamingResponse(
        _sse_stream(items),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


@router.get("/miner/v1/nodes")
def miner_stream_nodes(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> StreamingResponse:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    # A miner's own machines: another miner's addresses and capacity aren't its to read.
    nodes = [n for n in service.list_nodes() if n.hotkey == hotkey]
    items = [
        {"node_id": n.node_id, "hotkey": n.hotkey, "payload": n.model_dump(mode="json")}
        for n in nodes
    ]
    return StreamingResponse(
        _sse_stream(items),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


@router.get("/miner/v1/instances")
def miner_stream_instances(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> StreamingResponse:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    items = _own(hotkey, service.list_deployments())
    return StreamingResponse(
        _sse_stream(items),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


@router.get("/miner/v1/jobs")
def miner_list_jobs(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> list[dict]:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    _feature_disabled("miner_jobs")


@router.get("/miner/v1/inventory")
def miner_inventory(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    hk = x_miner_hotkey or ""
    require_miner_request(hk, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    # What this miner runs and has, not the whole network: its deployments
    # and machines, and the workloads of its leases plus the platform's own
    # catalog (each as `_for_miner` gives it).
    held = {lease.workload_id for lease in service.list_leases(hk)}
    workloads = [w for w in service.list_workloads() if w.owner_user_id is None or w.workload_id in held]
    return {
        "workloads": [_for_miner(w, hk).model_dump(mode="json") for w in workloads],
        "deployments": _own(hk, service.list_deployments()),
        "nodes": [n.model_dump(mode="json") for n in service.list_nodes() if n.hotkey == hk],
    }


@router.get("/miner/v1/metrics")
def miner_stream_metrics(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> StreamingResponse:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    mine = {d.deployment_id for d in service.list_deployments() if d.hotkey == hotkey}
    usage = service.usage_summary()
    items = [{"deployment_id": k, **v} for k, v in usage.items() if k in mine]
    return StreamingResponse(
        _sse_stream(items),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


@router.get("/miner/v1/active_instances")
def miner_active_instances(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> list[dict]:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    return _own(hotkey, [d for d in service.list_deployments() if d.state.value == "ready"])


@router.get("/miner/v1/stats")
def miner_stats(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    return {"deployments": len([d for d in service.list_deployments() if d.hotkey == hotkey]),
            "leases": len(service.repository.list_assignments(hotkey=hotkey))}


@router.get("/miner/v1/scores")
def miner_scores(
    x_miner_hotkey: str | None = Header(default=None, alias="X-Miner-Hotkey"),
    x_miner_signature: str | None = Header(default=None, alias="X-Miner-Signature"),
    x_miner_nonce: str | None = Header(default=None, alias="X-Miner-Nonce"),
    x_miner_timestamp: str | None = Header(default=None, alias="X-Miner-Timestamp"),
    x_miner_auth_mode: str | None = Header(default=None, alias="X-Miner-Auth-Mode"),
) -> dict:
    """The control plane keeps no scores and returns {}. What each miner
    committed, what was verified, the verdict and the weights by audited
    capacity are public at GET /validator/v1/capacity-audit, part of the
    signed report at /validator/v1/audit/reports/{epoch_id};
    greencompute-audit recomputes them."""
    hotkey = x_miner_hotkey or ""
    require_miner_request(hotkey, b"", x_miner_hotkey, x_miner_signature, x_miner_nonce, x_miner_timestamp, x_miner_auth_mode=x_miner_auth_mode)
    return {}


@router.get("/platform/v1/usage")
def usage_summary(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, dict[str, float]]:
    require_admin_api_key(authorization, x_api_key)
    return service.usage_summary()


@router.post("/platform/v1/events/process")
def process_events(
    limit: Annotated[int, Query(ge=1)] = 10,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, list]:
    require_admin_api_key(authorization, x_api_key)
    return service.process_pending_events(limit=limit)


@router.get("/platform/v1/debug/workflows")
def debug_workflows(
    subject: str | None = None,
    event_status: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    subjects = [subject] if subject else None
    statuses = [event_status] if event_status else None
    return [event.model_dump(mode="json") for event in service.workflow_repository.list_events(subjects, statuses)]


@router.get("/platform/v1/debug/deployments")
def debug_deployments(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [deployment.model_dump(mode="json") for deployment in service.list_deployments()]


@router.get("/platform/v1/debug/leases")
def debug_leases(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [lease.model_dump(mode="json") for lease in service.repository.list_assignments()]


@router.get("/platform/v1/debug/deployment-events")
def debug_deployment_events(
    deployment_id: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.repository.list_deployment_events(deployment_id=deployment_id)


@router.get("/platform/v1/debug/miners")
def debug_miners(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.miner_health_report()


@router.get("/platform/v1/debug/reassignments")
def debug_reassignments(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.reassignment_history()


@router.get("/platform/v1/debug/stuck-deployments")
def debug_stuck_deployments(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.stuck_deployments_report()


@router.get("/platform/v1/debug/servers")
def debug_servers(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [server.model_dump(mode="json") for server in service.list_servers()]


@router.get("/platform/v1/servers/{hotkey}")
def get_server(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Internal server lookup — used by the gateway to find a miner's
    api_base_url for request relay (e.g. live pod stats)."""
    require_admin_api_key(authorization, x_api_key)
    server = service.get_server_by_hotkey(hotkey)
    if server is None:
        raise HTTPException(status_code=404, detail="server not found")
    return server.model_dump(mode="json")


@router.get("/platform/v1/debug/nodes")
def debug_nodes(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [node.model_dump(mode="json") for node in service.list_nodes()]


@router.get("/platform/v1/debug/capacity-history")
def debug_capacity_history(
    limit: Annotated[int, Query(ge=1)] = 100,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [record.model_dump(mode="json") for record in service.list_capacity_history(limit=limit)]


@router.get("/platform/v1/debug/placements")
def debug_placements(
    limit: Annotated[int, Query(ge=1)] = 100,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [record.model_dump(mode="json") for record in service.list_placements(limit=limit)]


@router.get("/platform/v1/debug/lease-history")
def debug_lease_history(
    limit: Annotated[int, Query(ge=1)] = 100,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return [record.model_dump(mode="json") for record in service.list_lease_history(limit=limit)]


@router.get("/platform/v1/debug/deployment-retries")
def debug_deployment_retries(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.deployment_retry_report()


@router.get("/platform/v1/debug/placement-exclusions")
def debug_placement_exclusions(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.placement_exclusion_report()


@router.get("/platform/v1/debug/routing-eligibility")
def debug_routing_eligibility(
    workload_id: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.routing_eligibility_report(workload_id=workload_id)


@router.get("/platform/v1/debug/deployment-failures")
def debug_deployment_failures(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    return service.deployment_failure_report()


@router.get("/platform/v1/debug/miner-drift")
def debug_miner_drift(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    return service.miner_drift_report()


@router.get("/platform/v1/debug/fleet")
def debug_fleet_orchestration(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    return service.fleet_orchestration_report()


@router.get("/platform/v1/debug/scheduling")
def debug_scheduling(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Show why scheduling might fail: nodes, staleness, pending events."""
    require_admin_api_key(authorization, x_api_key)
    from greencompute_control_plane.config import settings as cp_settings
    from datetime import UTC, datetime
    now = datetime.now(UTC)
    all_nodes = service.repository.list_nodes()
    nodes_report = []
    for node in all_nodes:
        miner = service.repository.get_miner(node.hotkey)
        heartbeat = service.repository.get_heartbeat(node.hotkey)
        skip_reasons = []
        if miner is not None and miner.drained:
            skip_reasons.append("drained")
        if heartbeat and not heartbeat.healthy:
            skip_reasons.append("unhealthy_heartbeat")
        if not heartbeat:
            skip_reasons.append("no_heartbeat")
        if service._is_node_stale(node):
            age = None
            if node.observed_at:
                raw = node.observed_at
                if isinstance(raw, str):
                    from datetime import datetime as dt
                    raw = dt.fromisoformat(raw.replace("Z", "+00:00"))
                age = (now - raw).total_seconds()
            skip_reasons.append(f"stale(age={age:.0f}s, max={cp_settings.node_inventory_timeout_seconds}s)" if age else "stale(no_observed_at)")
        if service._is_server_for_node_stale(node):
            skip_reasons.append("server_stale")
        if service._is_node_in_cooldown(node.node_id):
            skip_reasons.append("cooldown")
        nodes_report.append({
            "node_id": node.node_id,
            "hotkey": node.hotkey,
            "gpu_model": node.gpu_model,
            "available_gpus": node.available_gpus,
            "gpu_count": node.gpu_count,
            "vram_gb_per_gpu": node.vram_gb_per_gpu,
            "cpu_cores": node.cpu_cores,
            "memory_gb": node.memory_gb,
            "observed_at": str(node.observed_at) if node.observed_at else None,
            "eligible": len(skip_reasons) == 0,
            "skip_reasons": skip_reasons,
        })
    pending_events = service.bus.list_deliveries(
        consumer="control-plane-worker",
        subjects=["deployment.requested"],
        statuses=["pending", "processing"],
    )
    pending_deployments = [
        d.model_dump(mode="json")
        for d in service.list_deployments()
        if d.state in (DeploymentState.PENDING,)
    ]
    return {
        "registered_nodes": len(all_nodes),
        "eligible_nodes": sum(1 for n in nodes_report if n["eligible"]),
        "nodes": nodes_report,
        "pending_deployment_events": len(pending_events),
        "pending_deployments": pending_deployments,
        "config": {
            "node_inventory_timeout_seconds": cp_settings.node_inventory_timeout_seconds,
            "server_observed_timeout_seconds": cp_settings.server_observed_timeout_seconds,
            "deployment_request_retry_limit": cp_settings.deployment_request_retry_limit,
            "deployment_request_retry_delay_seconds": cp_settings.deployment_request_retry_delay_seconds,
            "default_lease_ttl_seconds": cp_settings.default_lease_ttl_seconds,
        },
    }


@router.get("/platform/v1/debug/status")
def debug_status(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    return service.operator_status()


@router.post("/platform/v1/debug/deployments/{deployment_id}/requeue")
def requeue_deployment(
    deployment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.requeue_deployment(deployment_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/platform/v1/debug/deployments/{deployment_id}/fail")
def fail_deployment(
    deployment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.fail_deployment(deployment_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/platform/v1/debug/deployments/{deployment_id}/cleanup")
def cleanup_deployment(
    deployment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.cleanup_deployment(deployment_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/platform/v1/debug/deployments/{deployment_id}/resume")
def resume_deployment(
    deployment_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Pod-safe resume: flips a SUSPENDED deployment's lease back to
    'active' and re-acquires its GPU reservation so the node-agent `docker
    start`s the SAME container (no destroy-and-recreate). 409 if the deployment
    isn't suspended or its node lacks capacity to re-acquire the hold."""
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.resume_deployment(deployment_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/platform/v1/debug/miners/{hotkey}/drain")
def drain_miner(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Draining stops new placements only; the capacity audit does not
    read it."""
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.drain_miner(hotkey).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/platform/v1/debug/miners/{hotkey}/undrain")
def undrain_miner(
    hotkey: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Undraining lets the miner take new placements again; the capacity
    audit does not read the drained flag either way."""
    require_admin_api_key(authorization, x_api_key)
    try:
        return service.undrain_miner(hotkey).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/platform/v1/debug/workers")
def debug_workers(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    consumers = {
        "builder-worker": "greencompute-builder",
        "control-plane-worker": "greencompute-control-plane",
        "validator-worker": "greencompute-validator",
    }
    reports: list[dict] = []
    for consumer, service_name in consumers.items():
        deliveries = service.bus.list_deliveries(consumer=consumer)
        breakdown = {
            "pending": len(service.bus.list_deliveries(consumer=consumer, statuses=["pending"])),
            "processing": len(service.bus.list_deliveries(consumer=consumer, statuses=["processing"])),
            "completed": len(service.bus.list_deliveries(consumer=consumer, statuses=["completed"])),
            "failed": len(service.bus.list_deliveries(consumer=consumer, statuses=["failed"])),
        }
        reports.append(
            {
                "consumer": consumer,
                "service": service_name,
                "bus_transport": service.bus.active_transport,
                "backlog": breakdown["pending"] + breakdown["processing"],
                "status_breakdown": breakdown,
                "max_attempts": max((item.attempts for item in deliveries), default=0),
                "oldest_available_at": (
                    min((item.available_at for item in deliveries), default=None)
                ),
                "recovery": service.recovery_status() if consumer == "control-plane-worker" else None,
            }
        )
    return reports


@router.get("/platform/v1/debug/event-deliveries")
def debug_event_deliveries(
    consumer: str | None = None,
    subject: str | None = None,
    delivery_status: str | None = None,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    require_admin_api_key(authorization, x_api_key)
    subjects = [subject] if subject else None
    statuses = [delivery_status] if delivery_status else None
    return [
        delivery.model_dump(mode="json")
        for delivery in service.bus.list_deliveries(
            consumer=consumer,
            subjects=subjects,
            statuses=statuses,
        )
    ]


@router.get("/platform/v1/metrics")
def platform_metrics(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    require_admin_api_key(authorization, x_api_key)
    metrics.set_gauge(
        "leases.active",
        float(len(service.repository.list_assignments(statuses=["assigned", "activating", "active"]))),
    )
    metrics.set_gauge(
        "deployments.total",
        float(len(service.repository.list_deployments())),
    )
    metrics.set_gauge(
        "miners.unhealthy",
        float(len([miner for miner in service.miner_health_report() if miner["status"] != "healthy"])),
    )
    metrics.set_gauge("servers.total", float(len(service.list_servers())))
    metrics.set_gauge("nodes.total", float(len(service.list_nodes())))
    metrics.set_gauge("placements.total", float(len(service.list_placements(limit=1000))))
    metrics.set_gauge(
        "deployments.stuck",
        float(len(service.stuck_deployments_report())),
    )
    return metrics.snapshot()


# What the public sees of the pool: whether each GPU class can be deployed
# right now, as a state (domain.availability), never a count: no free count
# and no fleet size.
_PUBLIC_POOL_FIELDS = ("gpu_model", "vram_gb_per_gpu", "rentable_now", "availability")


@router.get("/platform/v1/gpu-pool")
def gpu_pool(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> list[dict]:
    """Public endpoint: GPU availability for the rental and capacity pages.

    The public gets each class's `availability` ("available",
    "almost_fully_rented", "fully_rented" or "on_request"), worked out from
    the scheduler's count exactly as /platform/pricing does, so the site and
    the API can't disagree. Admins also get the counts: available_gpus,
    max_gpus_per_deployment, total_gpus, node_count and override details.

    If an admin set a `gpu_capacity_overrides` row for a GPU class, the
    override REPLACES the measured counts in the admin view (e.g. contracted
    hardware not yet reporting). It never changes the public `availability`:
    a state from numbers no machine backs would put a Rent button on GPUs
    nobody can rent. Reads overrides via raw SQL so the control-plane doesn't have to import gateway code.

    Overrides change only this view; the validator's capacity audit never
    reads them (capacity_evidence reads node_inventory and contracts).
    """
    from collections import defaultdict
    from sqlalchemy import text

    from greencompute_control_plane.domain.availability import availability_of
    from greencompute_control_plane.domain.scheduler import normalize_gpu_model

    all_nodes = service.repository.list_nodes()
    # What the scheduler could place on each node right now. Summing the
    # miners' raw heartbeat instead (as this did) ignored committed
    # reservations and nodes placement skips, and advertised GPUs nobody
    # could rent. One snapshot for the counts and the public state.
    capacity = service.schedulable_capacity()
    free_by_node = {node.node_id: free for node, free in capacity}
    by_model = service._by_model(capacity)
    buckets: dict[str, dict] = defaultdict(lambda: {
        "gpu_model": "",
        "vram_gb_per_gpu": 0,
        "total_gpus": 0,
        "available_gpus": 0,
        "max_gpus_per_deployment": 0,
        "node_count": 0,
        "schedulable_nodes": 0,
        "overridden": False,
    })
    for node in all_nodes:
        if service._is_node_stale(node):
            continue
        key = (node.gpu_model or "unknown").lower()
        b = buckets[key]
        b["gpu_model"] = node.gpu_model or "unknown"
        b["vram_gb_per_gpu"] = max(b["vram_gb_per_gpu"], node.vram_gb_per_gpu or 0)
        b["total_gpus"] += node.gpu_count or 0
        if node.node_id in free_by_node:
            free = free_by_node[node.node_id]
            b["schedulable_nodes"] += 1
            b["available_gpus"] += free
            b["max_gpus_per_deployment"] = max(b["max_gpus_per_deployment"], free)
        b["node_count"] += 1

    # Merge admin overrides. Wrapped so a missing table (migration not run
    # yet) silently falls through to measured counts.
    try:
        with service.repository.session_factory() as session:
            rows = session.execute(
                text(
                    "SELECT gpu_model, total_gpus, available_gpus, note "
                    "FROM gpu_capacity_overrides"
                )
            ).all()
            for row in rows:
                key = (row.gpu_model or "unknown").lower()
                b = buckets[key]
                if not b["gpu_model"]:
                    # No live nodes for this class yet: list it from the
                    # override. Admins see the override's counts; the public
                    # sees only its state.
                    b["gpu_model"] = row.gpu_model or "unknown"
                b["total_gpus"] = int(row.total_gpus or 0)
                b["available_gpus"] = int(row.available_gpus or 0)
                b["max_gpus_per_deployment"] = b["available_gpus"]
                b["overridden"] = True
                if row.note:
                    b["note"] = row.note
    except Exception:
        pass

    # The PUBLIC rental pool lists only the GPU classes offered for rent
    # (GREENCOMPUTE_PUBLIC_RENTAL_GPU_FAMILIES, default 4090,5090). Nodes of
    # other classes (e.g. internal test machines) still register and accept
    # internal deployments, but never show on the public rentals page.
    # Match by model-family substring so "rtx4090", "rtx 4090", "4090" all pass
    # while "a4000" (or any other class) is filtered out. Override per-env if the
    # offered hardware ever changes.
    import os

    families = [
        f.strip().lower()
        for f in os.getenv(
            "GREENCOMPUTE_PUBLIC_RENTAL_GPU_FAMILIES", "4090,5090"
        ).split(",")
        if f.strip()
    ]
    public = [
        b
        for b in buckets.values()
        if any(fam in (b["gpu_model"] or "").lower() for fam in families)
    ]
    # An override can describe hardware with no live node, and its counts are
    # shown to admins only. Say plainly whether a node the scheduler would use
    # exists (not merely a non-stale one: a drained or unhealthy miner can't
    # take a rental either); `available_gpus` alone can't.
    for b in public:
        b["rentable_now"] = b["schedulable_nodes"] > 0
        b["availability"] = availability_of(by_model.get(normalize_gpu_model(b["gpu_model"])))
    if caller_is_admin(authorization, x_api_key):
        public.sort(key=lambda b: -b["available_gpus"])
        return public
    # By name, not by free count, so the order says nothing either.
    public.sort(key=lambda b: normalize_gpu_model(b["gpu_model"]))
    return [{k: b[k] for k in _PUBLIC_POOL_FIELDS} for b in public]
