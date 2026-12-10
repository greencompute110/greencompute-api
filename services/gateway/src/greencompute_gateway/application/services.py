from __future__ import annotations

import hashlib
import logging
import os
import re
import shlex
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from json import loads
from time import perf_counter
from uuid import uuid4
from urllib.parse import urlsplit

from pydantic import Field, model_validator

log = logging.getLogger(__name__)

from greencompute_builder.application.services import BuilderService, service as default_builder_service
from greencompute_control_plane.application.services import (
    ControlPlaneService,
    service as default_control_plane_service,
)
from greencompute_control_plane.domain import metering
from greencompute_persistence.credentials import StoredAPIKey
from greencompute_protocol import (
    WorkloadKind,
    APIKeyCreateRequest,
    BuildAttemptRecord,
    APIKeyRecord,
    DeploymentState,
    BuildContextRecord,
    BuildContextUploadRecord,
    BuildContextUploadRequest,
    BuildEventRecord,
    BuildJobCheckpointRecord,
    BuildJobRecord,
    BuildLogRecord,
    BuildRecord,
    BuildRequest,
    BareMetalInquiryCreateRequest,
    BareMetalInquiryRecord,
    ChatCompletionRequest,
    CommercialInquiryCreateRequest,
    CommercialInquiryRecord,
    DeploymentCreateRequest,
    DeploymentRecord,
    DeploymentUpdateRequest,
    GpuCapacityOverride,
    InvocationRecord,
    ProviderServerCreateRequest,
    ProviderServerRecord,
    UserRecord,
    UserProfileUpdateRequest,
    UserSecretCreateRequest,
    UserSecretRecord,
    UserRegistrationRequest,
    UsageRecord,
    WorkloadCreateRequest,
    WorkloadShareCreateRequest,
    WorkloadShareRecord,
    WorkloadSpec,
    WorkloadUpdateRequest,
)
from greencompute_gateway.application.image_reference import check_image_reference
from greencompute_gateway.domain.inference_requests import (
    MAX_N,
    check_chat_request,
    model_auto_tool_choice,
    model_context_limit,
)
from greencompute_gateway.domain.routing import (
    ModelNotFoundError,
    ModelNotRunningError,
    ModelUnavailableError,
    NoReadyDeploymentError,
)
from greencompute_gateway.infrastructure.inference_client import (
    HttpInferenceClient,
    InferenceBadResponseError,
    InferenceBusyError,
    InferenceConnectionError,
    InferenceRequestRejectedError,
    InferenceTimeoutError,
    InferenceUpstreamError,
)
from greencompute_gateway.infrastructure.repository import GatewayRepository
from greencompute_gateway.transport.security import metrics as gateway_metrics


#: A replica whose health check passes but that fails this many requests in
#: a row (5xx, timeouts, dropped answers; no success between, any callers)
#: gets a canary: the gateway's own 1-token completion, through the node,
#: billed to nobody. Only a failed canary counts as a health failure (then
#: the control plane's spread-over-a-window rule applies), so callers'
#: requests can never decide it: long requests running out of time on a
#: healthy model leave it alone, a wedged engine is caught even with one
#: customer's traffic. A canary that passes ends the streak.
#: This is a routing health check, not one of the validator's probes. Those
#: are nonce-bearing `inference_verification` challenges (services/validator
#: domain/capacity.py `probe_counts`); the audit's incentive uses their pass
#: rate, and they are recorded in each signed epoch report.
CANARY_AFTER_FAILURES = int(os.getenv("GREENCOMPUTE_CANARY_AFTER_FAILURES", "5"))
#: How long a canary may take (it asks for 1 token).
CANARY_TIMEOUT_SECONDS = float(os.getenv("GREENCOMPUTE_CANARY_TIMEOUT_SECONDS", "20"))
#: At most one canary per deployment this often. While canaries keep failing
#: they repeat at this pace, so a wedged model is FAILED (three counted
#: failures over 30 s) about a minute after the first.
CANARY_INTERVAL_SECONDS = float(os.getenv("GREENCOMPUTE_CANARY_INTERVAL_SECONDS", "30"))
_BUSY = object()  # a canary told the model is at capacity: no answer either way


def _short(text: str | None, limit: int = 300) -> str | None:
    """A deployment's last_error for a message (it can hold a container's
    log tail): one line, at most `limit` characters."""
    if not text:
        return None
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _without_null_tool_choice(request: ChatCompletionRequest) -> ChatCompletionRequest:
    """`tool_choice: null` means the default (as if left out); vLLM refuses
    the explicit null, so it isn't sent on."""
    extra = request.model_extra or {}
    if "tool_choice" not in extra or extra["tool_choice"] is not None:
        return request
    copied = request.model_copy()
    copied.__pydantic_extra__ = {k: v for k, v in extra.items() if k != "tool_choice"}
    return copied


def _external_model_upstreams() -> dict[str, str]:
    """model_id -> base URL for models served OUTSIDE the miner fleet.

    Some models run on hardware the platform does not manage (e.g. a
    multi-node SGLang cluster with its own distributed runtime). They still belong on the
    public OpenAI-compatible surface so callers select them by `model` exactly
    like any catalog model -- one base URL, many models, rather than a bespoke
    path or subdomain per deployment.

    Configured as GREENCOMPUTE_EXTERNAL_MODEL_UPSTREAMS="id=url,id2=url2".
    Routing them here rather than through a separate proxy keeps API-key auth,
    the balance gate, per-token billing and the streaming path identical.
    """
    raw = os.getenv("GREENCOMPUTE_EXTERNAL_MODEL_UPSTREAMS", "")
    out: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        model_id, _, url = item.partition("=")
        model_id, url = model_id.strip().lower(), url.strip().rstrip("/")
        if model_id and url:
            out[model_id] = url
    return out


#: An unsaved pod is deleted shortly after it stops, so there is nothing to resume.
RESUME_NEEDS_SAVE = (
    "resume_on_topup needs save_on_exhaustion: true; a pod that isn't saved is deleted "
    "15 minutes after it stops, so there would be nothing to resume"
)


class GatewayDeploymentCreateRequest(DeploymentCreateRequest):
    """POST /platform/deployments. Keeping a pod when credit runs out costs
    money every day, so it happens only when the caller asks for it; the
    protocol's own default (true) is left for internal callers."""

    resume_on_topup: bool = Field(
        default=False,
        description=(
            "Needs save_on_exhaustion. If this pod is paused because your balance ran out, resume it by itself "
            "within a minute of a top-up that covers an hour of everything you would then have running. "
            "You are emailed when it comes back. Off unless asked for."
        ),
    )

    @model_validator(mode="after")
    def _resume_needs_a_saved_pod(self):
        if self.resume_on_topup and not self.save_on_exhaustion:
            raise ValueError(RESUME_NEEDS_SAVE)
        return self

    save_on_exhaustion: bool = Field(
        default=False,
        description=(
            "Keep the pod and its disk if your balance runs out, at $1 per day for up to 30 days, "
            "so you can top up and resume. When false (the default) the pod and its disk are "
            "deleted 15 minutes after it stops."
        ),
    )


class UnsupportedGPUError(ValueError):
    """None of the GPU models a deployment allows exist in the public fleet.

    Covers both a GPU we don't sell and one we sell but have no live node for
    right now. Raised before the balance check so the caller learns *what* to
    ask for in one round trip, instead of a deployment that sits pending forever.
    """

    def __init__(self, requested: list[str], available: list[str]) -> None:
        self.requested = requested
        self.available = available
        super().__init__(
            f"no rentable GPU matches {requested}; available: {available}"
        )


class NoCapacityError(Exception):
    """Every GPU this deployment could run on is rented right now.

    Raised at create time, after the request has passed every other check, so
    an agent learns "busy, retry later" in one round trip. Before this the
    create was accepted and the scheduler retried it ten times over ~100 s
    before failing it with "no compatible miner capacity" -- indistinguishable,
    to the client, from a GPU we never had. The route turns it into a 503 with
    Retry-After; nothing is created, so a retry can't rent twice.

    The message never says how many GPUs are free (fleet numbers are
    not published); it says what to do instead: join the waitlist or ask
    the team for more. The counts stay on the exception for logs and tests.
    """

    retry_after_seconds = 60

    def __init__(
        self, *, requested: list[str], gpu_count: int, capacity: dict[str, dict[str, int]], min_vram_gb: int = 0,
    ) -> None:
        from greencompute_gateway.domain.gpu_catalog import display_gpu_name, normalize_gpu_model, public_gpu_models

        public = public_gpu_models()
        wanted = {normalize_gpu_model(m) for m in requested} if requested else {normalize_gpu_model(m) for m in public}
        self.gpu_models = [m for m in public if normalize_gpu_model(m) in wanted]
        self.gpu_count = gpu_count
        per_model = {m: capacity.get(normalize_gpu_model(m), {}) for m in self.gpu_models}
        self.available_gpus = {m: c.get("available_gpus", 0) for m, c in per_model.items()}
        self.max_gpus_per_deployment = {m: c.get("max_gpus_per_deployment", 0) for m, c in per_model.items()}
        names = " or ".join(display_gpu_name(m) for m in self.gpu_models) or "GPU"
        if sum(self.available_gpus.values()) == 0:
            why = f"every {names} is rented out right now"
        else:
            # Free cards exist, but not where this workload fits: it needs its
            # GPUs together on one machine, with enough VRAM, CPU and memory.
            vram = f" with {min_vram_gb} GB VRAM each" if min_vram_gb else ""
            gpus = "1 GPU" if gpu_count == 1 else f"{gpu_count} GPUs"
            why = f"no single machine has room for this rental right now (it needs {gpus} together{vram})"
        self.message = (
            f"{why}; nothing was created. Join the waitlist to hear the moment there is room, "
            f"or write to support@green-compute.com for more capacity"
        )
        super().__init__(self.message)


class KeyLimitError(Exception):
    """The API key a deployment is created with is at one of its limits:
    `reason` "active" (rentals at once) or "spend" (daily spend). Enforced
    in create_deployment itself, so every caller (the route, fleets) is held
    to the same rule."""

    def __init__(self, reason: str, *, max_active_rentals=None, daily_spend_limit_usd=None, numbers=None) -> None:
        self.reason = reason
        self.max_active_rentals = max_active_rentals
        self.daily_spend_limit_usd = daily_spend_limit_usd
        self.numbers = numbers or {}
        super().__init__(f"api key at its {reason} limit")


class EmailTakenError(ValueError):
    """The email belongs to another account."""


class NewAccountBusyError(Exception):
    """Another rental is being started right now for this account, which has a
    limit on rentals at once (a new wallet account, or one its owner set)."""


class NewAccountLimitError(Exception):
    """A wallet account in its first week is at the limits new wallet
    accounts have (key_limits.new_account_limits): `reason` "active" (rentals
    at once) or "spend" (spend in the last 24 hours), for every key together."""

    def __init__(self, reason: str, numbers: dict) -> None:
        self.reason = reason
        self.numbers = numbers
        super().__init__(f"new wallet account at its {reason} limit")


class AccountLimitError(Exception):
    """The account is at one of the limits its owner set for it, every key
    together (key_limits.account_own_limits): `reason` "active" (rentals at
    once) or "spend" (spend in the last 24 hours). `numbers` has the limit
    and what was measured."""

    def __init__(self, reason: str, numbers: dict) -> None:
        self.reason = reason
        self.numbers = numbers
        super().__init__(f"account at its own {reason} limit")


class SanctionedAccountError(Exception):
    """One of the account's verified wallets is on a sanctions list (or the
    oracle named it): the account can't rent."""


class InsufficientBalanceForRentalError(Exception):
    """Raised by GatewayService.create_deployment when the caller doesn't
    have enough credits to cover ≥ 1 hour of the requested workload at the
    highest possible GPU rate. The route layer catches this and returns a
    402 Payment Required with the details so the UI can prompt a top-up.
    `private_model` says the deployment is a private model (billed by the
    hour like a rental) rather than a pod/VM, for the error's wording.
    """

    def __init__(
        self,
        *,
        required_cents: int,
        current_cents: int,
        rate_cents_per_hour: int,
        gpu_count: int,
        requested_instances: int,
        private_model: bool = False,
    ) -> None:
        self.required_cents = required_cents
        self.current_cents = current_cents
        self.rate_cents_per_hour = rate_cents_per_hour
        self.gpu_count = gpu_count
        self.requested_instances = requested_instances
        self.private_model = private_model
        super().__init__(
            f"insufficient balance: need {required_cents}¢, have {current_cents}¢ "
            f"(rate {rate_cents_per_hour}¢/GPU/hr × {gpu_count} GPU × {requested_instances} inst × 1 hr)"
        )


class InsufficientBalanceForInferenceError(Exception):
    """Raised when a user attempts a chat completion with zero balance."""

    def __init__(self, *, current_cents: int) -> None:
        self.current_cents = current_cents
        super().__init__(
            f"insufficient balance: inference requires a positive credit balance "
            f"(current: {current_cents}¢)"
        )


# A deployed model can get its own hostname, <name>.<zone>, and requests sent
# there are routed to it by the Host header. Hostnames are confined to this one
# zone: a workload allowed to claim any host -- the API's own included -- would
# capture every request sent to it, whatever model the caller asked for.
_INGRESS_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])$")


# A pod's start command and environment (metadata.command, metadata.env), so
# a job can run unattended without an SSH session.
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
# Set by the platform for every pod; a user value would break SSH or GPU access.
_RESERVED_ENV = {
    "AUTHORIZED_KEYS", "GC_START_COMMAND_B64", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
    "GC_DEPLOYMENT_ID", "GC_DEPLOYMENT_NAME",  # set by the platform for every pod
    "GC_NEW_HOST_KEYS",  # each new pod gets its own SSH host keys
    "GC_RESTART_POLICY",  # metadata.restart_policy
}
#: When the start command is run again after it exits (metadata.restart_policy).
RESTART_POLICIES = ("never", "on-failure", "always")
_MAX_COMMAND_CHARS = 8192
_MAX_ENV_VARS = 64


def normalize_pod_start(metadata: dict) -> dict:
    """Validate a pod's `command` and `env` in place. `command` may be a shell
    command line or a list of arguments (shell-quoted and joined); `env` is
    an object of NAME: value. Raises ValueError with what to fix."""
    command = metadata.get("command")
    if command is not None:
        if isinstance(command, list) and command and all(isinstance(a, str) for a in command):
            command = shlex.join(command)
        if not isinstance(command, str) or not command.strip():
            raise ValueError("metadata.command must be a non-empty string, or a list of strings")
        if len(command) > _MAX_COMMAND_CHARS or "\x00" in command:
            raise ValueError(f"metadata.command must be at most {_MAX_COMMAND_CHARS} characters")
        metadata["command"] = command
    policy = metadata.get("restart_policy")
    if policy is not None:
        policy = policy.strip().lower().replace("_", "-") if isinstance(policy, str) else None
        if policy not in RESTART_POLICIES:
            raise ValueError("metadata.restart_policy must be one of: " + ", ".join(RESTART_POLICIES))
        if policy != "never" and not metadata.get("command"):
            raise ValueError(
                "metadata.restart_policy restarts metadata.command, so set that too "
                "(an image's own start command already restarts with its container)"
            )
        metadata["restart_policy"] = policy
    env = metadata.get("env")
    if env is not None:
        if not isinstance(env, dict):
            raise ValueError('metadata.env must be an object such as {"HF_HOME": "/workspace/hf"}')
        if len(env) > _MAX_ENV_VARS:
            raise ValueError(f"metadata.env can set at most {_MAX_ENV_VARS} variables")
        clean: dict[str, str] = {}
        for name, value in env.items():
            if not isinstance(name, str) or not _ENV_NAME.match(name):
                raise ValueError(f"metadata.env: {name!r} is not a valid variable name")
            if name.upper() in _RESERVED_ENV:
                raise ValueError(f"metadata.env: {name} is set by the platform and can't be changed")
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError(f"metadata.env.{name} must be a string")
            value = str(value)
            if len(value) > _MAX_COMMAND_CHARS or "\x00" in value:
                raise ValueError(f"metadata.env.{name} must be at most {_MAX_COMMAND_CHARS} characters")
            clean[name] = value
        metadata["env"] = clean
    return metadata


class SecretReferenceError(ValueError):
    """A workload names secrets wrongly, or ones the account doesn't have
    (shown as 422). `errors` is a list in the shape of a 422's `detail`."""

    def __init__(self, errors: list[dict]) -> None:
        self.errors = errors
        super().__init__("; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in errors))


#: The most GPUs on one machine when no machine is registered to say (8, a
#: common server size). GREENCOMPUTE_MAX_GPUS_PER_MACHINE overrides it.
DEFAULT_MAX_GPUS_PER_MACHINE = 8


class TooManyGpusError(ValueError):
    """More GPUs than any one machine has: a rental or model runs on one
    machine, so it could never be placed (shown as 422 with the limit)."""

    def __init__(self, requested: int, limit: int) -> None:
        self.requested = requested
        self.limit = limit
        super().__init__(
            f"at most {limit} GPUs: a rental or model runs on one machine, and the largest has {limit} "
            f"(asked for {requested}). For more, start several, or write to support@green-compute.com"
        )


def max_gpus_per_machine(control_plane, gpu_models: list[str] | None = None) -> int:
    """The most GPUs one rental (or model replica) can have: the largest
    registered machine of those GPU models (any public one, if none of those
    is registered), else GREENCOMPUTE_MAX_GPUS_PER_MACHINE (8)."""
    found = control_plane.max_gpus_per_machine(gpu_models)
    if found:
        return int(found)
    try:
        return max(1, int(os.environ.get("GREENCOMPUTE_MAX_GPUS_PER_MACHINE") or DEFAULT_MAX_GPUS_PER_MACHINE))
    except ValueError:
        return DEFAULT_MAX_GPUS_PER_MACHINE


def check_gpu_count(control_plane, workload) -> None:
    """TooManyGpusError when the workload asks for more GPUs than one machine has."""
    requested = int(workload.requirements.gpu_count or 1)
    if requested <= 1:
        return
    limit = max_gpus_per_machine(control_plane, list(workload.requirements.supported_gpu_models or []))
    if requested > limit:
        raise TooManyGpusError(requested, limit)


class SecretNameTakenError(Exception):
    """The account already has a secret with this name (shown as 409)."""

    def __init__(self, existing: UserSecretRecord) -> None:
        self.existing = existing
        super().__init__(f"a secret named {existing.name!r} already exists")


def _secret_error(where: list, msg: str) -> dict:
    return {"loc": ["body", "metadata", *where], "msg": msg, "type": "value_error"}


def check_secret_references(workload: WorkloadSpec, have: set[str]) -> None:
    """Validate the secrets a workload names (metadata.secret_env on a pod,
    metadata.hf_token_secret on a model) against the names the account has.
    Raises SecretReferenceError listing every problem."""
    from greencompute_persistence.user_secrets import HF_TOKEN_SECRET_KEY, SECRET_ENV_KEY

    meta = workload.metadata or {}
    errors: list[dict] = []
    wanted: list[tuple[list, str]] = []
    env_refs = meta.get(SECRET_ENV_KEY)
    if env_refs is not None:
        if workload.kind != WorkloadKind.POD:
            errors.append(_secret_error([SECRET_ENV_KEY], "secret_env is for GPU rentals (pods); a model takes "
                                                          "metadata.hf_token_secret"))
        elif not isinstance(env_refs, dict) or not env_refs:
            errors.append(_secret_error([SECRET_ENV_KEY], 'must be an object of VARIABLE: secret name, such as '
                                                          '{"HF_TOKEN": "hf-read"}'))
        else:
            plain = meta.get("env") if isinstance(meta.get("env"), dict) else {}
            if len(env_refs) + len(plain) > _MAX_ENV_VARS:
                errors.append(_secret_error([SECRET_ENV_KEY], f"env and secret_env together can set at most "
                                                              f"{_MAX_ENV_VARS} variables"))
            for var, name in env_refs.items():
                where = [SECRET_ENV_KEY, var]
                if not isinstance(var, str) or not _ENV_NAME.match(var):
                    errors.append(_secret_error(where, f"{var!r} is not a valid variable name"))
                elif var.upper() in _RESERVED_ENV:
                    errors.append(_secret_error(where, f"{var} is set by the platform and can't be changed"))
                elif var in plain:
                    errors.append(_secret_error(where, f"{var} is also in metadata.env; set it in one of them"))
                elif not isinstance(name, str) or not name.strip():
                    errors.append(_secret_error(where, "must be the name of one of your secrets"))
                else:
                    wanted.append((where, name.strip()))
    hf_ref = meta.get(HF_TOKEN_SECRET_KEY)
    if hf_ref is not None:
        where = [HF_TOKEN_SECRET_KEY]
        if workload.kind != WorkloadKind.INFERENCE:
            errors.append(_secret_error(where, 'hf_token_secret is for models; a rental takes metadata.secret_env, '
                                               'e.g. {"HF_TOKEN": "<secret name>"}'))
        elif not isinstance(hf_ref, str) or not hf_ref.strip():
            errors.append(_secret_error(where, "must be the name of one of your secrets"))
        elif isinstance(meta.get("hf_token"), str) and meta["hf_token"].strip():
            errors.append(_secret_error(where, "give hf_token or hf_token_secret, not both"))
        else:
            wanted.append((where, hf_ref.strip()))
    for where, name in wanted:
        if name not in have:
            errors.append(_secret_error(where, f"you have no secret named {name!r}; create it with POST "
                                               "/platform/secrets (GET /platform/secrets lists the names)"))
    if errors:
        raise SecretReferenceError(errors)


def _tidy_secret_references(metadata: dict) -> dict:
    """Names trimmed, as they are matched."""
    from greencompute_persistence.user_secrets import HF_TOKEN_SECRET_KEY, SECRET_ENV_KEY

    if isinstance(metadata.get(SECRET_ENV_KEY), dict):
        metadata[SECRET_ENV_KEY] = {var: name.strip() if isinstance(name, str) else name
                                    for var, name in metadata[SECRET_ENV_KEY].items()}
    if isinstance(metadata.get(HF_TOKEN_SECRET_KEY), str):
        metadata[HF_TOKEN_SECRET_KEY] = metadata[HF_TOKEN_SECRET_KEY].strip()
    return metadata


_SECRET_NAME_MAX = 128


def normalize_secret_name(name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > _SECRET_NAME_MAX or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError(f"name must be 1 to {_SECRET_NAME_MAX} characters, without control characters")
    return name


def model_ingress_zone() -> str:
    zone = os.environ.get("GREENCOMPUTE_MODEL_INGRESS_DOMAIN") or "inference.green-compute.com"
    return zone.strip().lower().strip(".")


# Words left out of an address because they add length, not meaning.
_LABEL_DROP_PREFIX = ("meta",)
_LABEL_DROP_ANYWHERE = ("instruct",)
_LABEL_DROP_SUFFIX = ("chat", "it", "hf")
_LABEL_SLUG_MAX = 24
# The protocol's placeholder model id, i.e. "no model given".
_PLACEHOLDER_MODEL_ID = "sshleifer/tiny-gpt2"


def default_ingress_label(
    name: str, workload_id: str, length: int = 6, model_identifier: str | None = None,
) -> str:
    """A model's address label: a short form of the model's name plus a short
    id, e.g. "llama-3-1-8b-7fb157" for meta-llama/Meta-Llama-3.1-8B-Instruct.
    The id is the workload id's start, or a hash of ids that aren't hex
    (catalog workloads are "catalog-<model>")."""
    words: list[str] = []
    for source in (model_identifier, name):
        if not source or source == _PLACEHOLDER_MODEL_ID or "://" in source:
            continue
        words = [w for w in re.split(r"[^a-z0-9]+", source.rsplit("/", 1)[-1].lower()) if w]
        if words:
            break
    if len(words) > 1 and words[0] in _LABEL_DROP_PREFIX:
        words = words[1:]
    words = [w for w in words if w not in _LABEL_DROP_ANYWHERE] or words
    while len(words) > 1 and words[-1] in _LABEL_DROP_SUFFIX:
        words = words[:-1]
    slug = ""
    for word in words:
        longer = f"{slug}-{word}" if slug else word
        if len(longer) > _LABEL_SLUG_MAX:
            break
        slug = longer
    slug = slug or (words[0][:_LABEL_SLUG_MAX] if words else "model")
    hexed = workload_id.replace("-", "")
    short = hexed[:length] if re.fullmatch(r"[0-9a-f]+", hexed) else hashlib.sha1(workload_id.encode()).hexdigest()[:length]
    return f"{slug}-{short}"


def model_url(ingress_host: str | None) -> str | None:
    """The OpenAI-compatible base URL a model is called at."""
    return f"https://{ingress_host}/v1" if ingress_host else None


def validate_ingress_host(host: str) -> str:
    """Normalise a requested ingress host, or raise ValueError unless it is a
    single label directly under the model ingress zone."""
    zone = model_ingress_zone()
    normalized = (host or "").strip().lower().rstrip(".")
    label, dot, rest = normalized.partition(".")
    if not dot or rest != zone or not _INGRESS_LABEL.match(label):
        raise ValueError(
            f"ingress_host must be <name>.{zone}, where <name> is 3-40 lowercase letters, digits or hyphens"
        )
    return normalized


# The managed key behind an admin account's website access (see add_admin).
WEBSITE_ADMIN_KEY_NAME = "website admin access"


def _owned_by(owner_user_id: str | None, user_id: str | None) -> bool:
    """True when `user_id` owns a workload or deployment. Platform rows (the
    shared catalog workloads and their replicas) have no owner, and a key that
    isn't bound to a user must not count as owning them because both are None:
    that let such a key list, stop and delete the catalog's replicas."""
    return user_id is not None and owner_user_id == user_id


@contextmanager
def _account_rental_lock(service, user_id: str | None):
    """Hold a Postgres advisory lock for this account while a deployment is
    checked against its limits and created. Only accounts with a limit on
    rentals at once take it (new wallet accounts, and accounts whose owner
    set one; user_id None: no lock); elsewhere than Postgres a no-op.

    Never waits: a second create for the same account while one is under way
    gets NewAccountBusyError at once. Waiting would park a pooled connection
    per request (the checks inside need more from the same pool), and 15
    requests in flight for one free account would stall every customer."""
    engine = getattr(getattr(service, "repository", None), "engine", None) if user_id else None
    if engine is None or engine.dialect.name != "postgresql":
        yield
        return
    from sqlalchemy import text

    key = int.from_bytes(hashlib.sha256(f"account-rentals:{user_id}".encode()).digest()[:8], "big", signed=True)
    with engine.connect() as conn:
        got = conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar()
        conn.commit()
        if not got:
            raise NewAccountBusyError(user_id)
        try:
            yield
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
            conn.commit()


class GatewayService:
    def __init__(
        self,
        repository: GatewayRepository | None = None,
        control_plane: ControlPlaneService | None = None,
        builder: BuilderService | None = None,
        inference_client: HttpInferenceClient | None = None,
    ) -> None:
        self.repository = repository or GatewayRepository()
        self.control_plane = control_plane or default_control_plane_service
        self.builder = builder or default_builder_service
        self.inference_client = inference_client or HttpInferenceClient()
        self.metrics = gateway_metrics
        self._round_robin_counter = 0
        # Per-deployment EMA of recent chat-completion latency (ms). Populated
        # on every successful invoke; `_select_healthy_deployments` sorts by
        # it so consistently faster miners get preferred. Missing entries
        # default to 0 → new deployments rank first, which we want (it lets
        # the scheduler learn their latency quickly).
        self._deployment_latency_ema: dict[str, float] = {}

    @property
    def billing_repo(self):
        """One BillingRepository (one engine and pool) per service, built from
        the environment on first use, like the control plane's meter does;
        never a new engine per request."""
        if getattr(self, "_billing_repo", None) is None:
            from greencompute_gateway.infrastructure.billing_repository import BillingRepository

            self._billing_repo = BillingRepository()
        return self._billing_repo

    def register_user(self, request: UserRegistrationRequest) -> UserRecord:
        # Idempotent: if a user with this email already exists, return it.
        # The UI's provisionGreenfKey flow retries registration on every new
        # OAuth signup, and email collisions would otherwise 500 out — which
        # breaks the sign-in flow via the JWT callback.
        if request.email:
            existing = self._registered_by_email(request.email)
            if existing is not None:
                return existing
        # `username` carries a UNIQUE index but the UI sends the user's DISPLAY
        # NAME, which is not unique; a collision would fail the INSERT and leave
        # the user with no platform account and no API key. Resolve
        # to a free username before inserting so a common name never blocks
        # signup.
        username = self._unique_username(request.username, request.email)
        user = UserRecord(username=username, email=request.email)
        return self.repository.save_user(user)

    def _registered_by_email(self, email: str) -> UserRecord | None:
        """The account a website sign-up with this email joins: the oldest
        made through the website, or a wallet account whose email the website
        confirmed. Never a wallet account that merely has the address."""
        from sqlalchemy import or_, select

        from greencompute_persistence import session_scope
        from greencompute_persistence.orm import UserORM

        with session_scope(self.repository.session_factory) as session:
            user_id = session.scalar(
                select(UserORM.user_id)
                .where(
                    UserORM.email == email,
                    or_(UserORM.signup_method.is_(None), UserORM.email_verified_at.is_not(None)),
                )
                .order_by(UserORM.created_at)
                .limit(1)
            )
        return self.repository.get_user(user_id) if user_id else None

    def _unique_username(self, desired: str | None, email: str | None) -> str:
        """Pick a username not already taken (ix_users_username is UNIQUE).
        Preference order: the display name as given → the email local-part
        (usually unique + meaningful) → numbered variants → a uuid suffix."""
        base = (desired or "").strip()
        local = email.split("@")[0].strip() if email else ""
        candidates: list[str] = []
        if base:
            candidates.append(base)
        if local and local != base:
            candidates.append(local)
        seed = base or local or "user"
        candidates.extend(f"{seed}{i}" for i in range(2, 100))
        for candidate in candidates:
            if self.repository.get_user_by_username(candidate) is None:
                return candidate
        return f"{seed}-{uuid4().hex[:8]}"

    def set_verified_email(self, user_id: str, email: str) -> dict:
        """Record an email the website confirmed for this account (it sent a
        link to the address, and the link was opened). Only the website
        server calls this: an email set through PATCH /platform/users is a
        contact address and proves nothing. Ends a new wallet account's
        limits. Raises KeyError, ValueError, or EmailTakenError when another
        account already has the address."""
        from sqlalchemy import func, select

        from greencompute_persistence import session_scope
        from greencompute_persistence.orm import UserORM

        address = (email or "").strip().lower()
        if "@" not in address or len(address) > 255 or any(c.isspace() for c in address):
            raise ValueError("email must be an email address")
        now = datetime.now(UTC)
        with session_scope(self.repository.session_factory) as session:
            user = session.get(UserORM, user_id, with_for_update=True)
            if user is None:
                raise KeyError(user_id)
            taken = session.scalar(
                select(UserORM.user_id).where(func.lower(UserORM.email) == address, UserORM.user_id != user_id).limit(1)
            )
            if taken:
                raise EmailTakenError("another account already uses this email")
            user.email, user.email_verified_at = address, now
        return {"user_id": user_id, "email": address, "email_verified_at": now.isoformat()}

    def get_user(self, user_id: str) -> UserRecord | None:
        return self.repository.get_user(user_id)

    def list_users(self) -> list[UserRecord]:
        return self.repository.list_users()

    def update_user_profile(self, user_id: str, request: UserProfileUpdateRequest) -> UserRecord:
        user = self.repository.get_user(user_id)
        if user is None:
            raise KeyError(f"user not found: {user_id}")
        if request.email is not None:
            user.email = request.email
        if request.display_name is not None:
            user.display_name = request.display_name
        if request.bio is not None:
            user.bio = request.bio
        if request.website is not None:
            user.website = request.website
        # Assign only when the caller actually SENT the field. Keying on
        # model_fields_set (not just a None check) keeps this correct under
        # both protocol versions: with the old `default_factory=dict` schema
        # an omitted field materializes as {} — assigning that wiped the
        # user's stored metadata on every partial update. Explicit {} still
        # clears; explicit null is ignored rather than nulling the column.
        if "metadata" in request.model_fields_set and request.metadata is not None:
            user.metadata = request.metadata
        return self.repository.save_user(user)

    def create_api_key(
        self,
        request: APIKeyCreateRequest,
        *,
        caller_user_id: str | None = None,
        caller_admin: bool | None = None,
        allow_user_id_override: bool | None = None,
        allow_admin_grant: bool = False,
        caller_scopes: list[str] | None = None,
        caller_limits: APIKeyRecord | None = None,
        expires_no_later_than: datetime | None = None,
    ) -> APIKeyRecord:
        """Mint an api key, deriving privilege from the authenticated caller
        rather than trusting the wire.

        - ``allow_user_id_override``: when True the client-supplied
          ``user_id``/``scopes`` are honored (master admin AND the provisioning
          principal both set this — the UI provisions a key for an explicit
          user_id). When False the key is bound to ``caller_user_id``
          (self-service) and client scopes are dropped.
        - ``allow_admin_grant``: only when True may the new key be
          ``admin=True`` (master admin only — the provision secret must NOT be
          able to mint admin keys).

        Caller tiers map to flags like this:
          - env master admin:  override=True,  admin_grant=True
          - provision secret:   override=True,  admin_grant=False
          - self-service user:  override=False, admin_grant=False

        Backward-compatibility: when neither ``caller_admin`` nor
        ``allow_user_id_override`` is supplied (the legacy in-process call
        shape, e.g. integration fixtures that already vetted the request) the
        request fields are honored verbatim, matching the original behavior.
        All HTTP entrypoints pass these explicitly so the wire is never trusted
        from a non-admin caller.
        """
        # Derive override from the legacy caller_admin flag when not given, so
        # existing call sites keep working.
        if allow_user_id_override is None:
            allow_user_id_override = caller_admin

        if allow_user_id_override is None:
            # Legacy trusted in-process caller — honor the request as-is.
            user_id = request.user_id
            scopes = request.scopes
            admin = request.admin
        elif allow_user_id_override:
            # Master admin or provisioning principal — explicit user_id allowed.
            user_id = request.user_id
            scopes = request.scopes
            admin = bool(request.admin) and allow_admin_grant
        else:
            # Self-service: bind to the authenticated principal, never admin —
            # even if the body asked for admin=true / another user. Scopes may
            # narrow the key, but a scoped caller can't mint anything broader
            # than itself (and never a full-access key).
            from greencompute_gateway.domain.scopes import normalize_scopes

            user_id = caller_user_id
            scopes = normalize_scopes(request.scopes)
            if caller_scopes and (not scopes or not set(scopes) <= set(caller_scopes)):
                raise PermissionError(
                    f"a key with scopes {sorted(caller_scopes)} can only create keys with some of those scopes"
                )
            admin = False
            # A key with limits of its own makes no keys: each new key would
            # start with a fresh 24-hour budget and rental count, so the
            # limits wouldn't bound a leaked key. (An expiring key may: what it
            # makes expires no later, below.)
            if caller_limits is not None and (
                caller_limits.max_active_rentals is not None or caller_limits.daily_spend_limit_usd is not None
            ):
                raise PermissionError(
                    "a key with its own limits (max_active_rentals or daily_spend_limit_usd) can't create keys; "
                    "create keys under Settings at https://www.green-compute.com/settings, or with a key without "
                    "limits"
                )
            max_active = request.max_active_rentals
            daily_limit = request.daily_spend_limit_usd
        if allow_user_id_override is not False:
            max_active = request.max_active_rentals
            daily_limit = request.daily_spend_limit_usd
        # When it stops working (schemas.KeyExpiry; a plain protocol request
        # has none). A key never outlives the key that made it, so a leaked
        # short-lived key can't mint itself a lasting one.
        # `expires_no_later_than`: the expiry of the key making this one, on
        # paths that don't pass it as caller_limits (an admin key from the DB).
        requested = getattr(request, "requested_expiry", None)
        expires_at = requested() if callable(requested) else None
        parent_expiry = expires_no_later_than
        if parent_expiry is None and caller_limits is not None:
            parent_expiry = getattr(caller_limits, "expires_at", None)
        if parent_expiry is not None:
            expires_at = parent_expiry if expires_at is None else min(expires_at, parent_expiry)
        api_key = StoredAPIKey(
            name=request.name,
            user_id=user_id,
            admin=admin,
            scopes=scopes,
            secret=f"gk_{secrets.token_urlsafe(24)}",
            max_active_rentals=max_active,
            daily_spend_limit_usd=daily_limit,
            expires_at=expires_at,
        )
        return self.repository.save_api_key(api_key)

    def list_api_keys(self, user_id: str | None = None, *, admin: bool = False) -> list[APIKeyRecord]:
        keys = self.repository.list_api_keys(user_id=None if admin else user_id)
        if admin:
            return keys
        return [k for k in keys if k.user_id == user_id]

    def get_api_key(self, key_id: str, user_id: str | None = None, *, admin: bool = False) -> APIKeyRecord | None:
        key = self.repository.get_api_key(key_id)
        if key is None:
            return None
        if admin or key.user_id == user_id:
            return key
        return None

    def delete_api_key(self, key_id: str, *, user_id: str | None, admin: bool = False) -> APIKeyRecord:
        key = self.repository.get_api_key(key_id)
        if key is None:
            raise KeyError(f"api key not found: {key_id}")
        if not admin and key.user_id != user_id:
            raise PermissionError(f"api key delete denied: {key_id}")
        deleted = self.repository.delete_api_key(key_id)
        if deleted is None:
            raise KeyError(f"api key not found: {key_id}")
        return deleted

    # --- website admins (by account) -------------------------------------------
    # Admins are accounts, added by email. Each gets one managed admin key that
    # the website server fetches for them (never the account's own keys, so an
    # admin's agent keys and personal pages stay non-admin). Removing an admin
    # deletes that key, which ends their access at once.

    def list_admins(self) -> list[dict]:
        return self.repository.list_admin_accounts()

    def add_admin(self, email: str, *, added_by: str | None) -> dict:
        address = (email or "").strip().lower()
        if "@" not in address or len(address) > 255:
            raise ValueError("email must be an email address")
        user = self.repository.find_user_by_email(address)
        if user is None:
            raise KeyError(f"no account uses {address}; they need to sign up on the website first")
        if self.repository.count_users_with_email(address) > 1:
            raise ValueError(f"more than one account uses {address}; add the admin by user id with support's help")
        self.repository.add_admin_account(user.user_id, user.email or address, added_by)
        return next(a for a in self.repository.list_admin_accounts() if a["user_id"] == user.user_id)

    def remove_admin(self, ident: str) -> dict:
        """`ident` is the account's email or user id."""
        user = self.repository.find_user_by_email(ident) if "@" in ident else self.repository.get_user(ident)
        user_id = user.user_id if user else ident
        if not self.repository.remove_admin_account(user_id):
            raise KeyError(f"{ident} is not an admin")
        for key in self.repository.list_api_keys(user_id=user_id):
            if key.admin and key.name == WEBSITE_ADMIN_KEY_NAME:
                self.repository.delete_api_key(key.key_id)
        return {"removed": True, "user_id": user_id}

    def website_admin_key(self, user_id: str) -> str | None:
        """The account's managed admin key, created on first use; None if the
        account isn't an admin."""
        if not self.repository.is_admin_account(user_id):
            return None
        for key in self.repository.list_api_keys(user_id=user_id):
            if key.admin and key.name == WEBSITE_ADMIN_KEY_NAME:
                return key.secret
        created = self.repository.save_api_key(APIKeyRecord(
            name=WEBSITE_ADMIN_KEY_NAME, user_id=user_id, admin=True, scopes=[],
            secret=f"gk_{secrets.token_urlsafe(24)}",
        ))
        return created.secret

    def start_build(self, request: BuildRequest, owner_user_id: str | None = None) -> BuildRecord:
        return self.builder.start_build(request, owner_user_id=owner_user_id)

    def upload_build_context(self, request: BuildContextUploadRequest) -> BuildContextUploadRecord:
        return self.builder.upload_build_context(request)

    def list_builds(self, user_id: str | None = None, *, admin: bool = False) -> list[BuildRecord]:
        builds = self.builder.list_builds()
        if admin:
            return builds
        # Own builds only. With no review step, `public` would show any user's
        # self-flagged image to every API key. Until there is a
        # curated/reviewed catalog, a user's images are visible to that user.
        return [build for build in builds if build.owner_user_id == user_id]

    def get_build(self, build_id: str, user_id: str | None = None, *, admin: bool = False) -> BuildRecord | None:
        build = self.builder.get_build(build_id)
        if build is None:
            return None
        if admin or build.owner_user_id == user_id:
            return build
        return None

    def get_build_context(self, build_id: str) -> BuildContextRecord | None:
        return self.builder.get_build_context(build_id)

    def list_build_events(self, build_id: str) -> list[BuildEventRecord]:
        return self.builder.list_build_events(build_id)

    def list_build_logs(self, build_id: str) -> list[BuildLogRecord]:
        return self.builder.list_build_logs(build_id)

    def stream_build_logs(self, build_id: str, *, follow: bool = False):
        return self.builder.stream_build_logs(build_id, follow=follow)

    def get_build_attempt(self, build_id: str, attempt: int) -> BuildAttemptRecord | None:
        return self.builder.get_build_attempt(build_id, attempt)

    def get_build_job(self, build_id: str, attempt: int | None = None) -> BuildJobRecord | None:
        return self.builder.get_build_job(build_id, attempt=attempt)

    def list_build_jobs(self, build_id: str) -> list[BuildJobRecord]:
        return self.builder.list_build_jobs(build_id)

    def latest_build_job_timeline(self, build_id: str) -> list[BuildJobCheckpointRecord]:
        return self.builder.latest_build_job_timeline(build_id)

    def cancel_latest_build_job(self, build_id: str) -> BuildRecord:
        return self.builder.cancel_latest_job(build_id)

    def restart_latest_build_job(self, build_id: str) -> BuildRecord:
        return self.builder.restart_latest_job(build_id)

    def recover_build_jobs(self) -> dict[str, object | None]:
        return self.builder.recover_inflight_jobs()

    def build_recovery_status(self) -> dict[str, object | None]:
        return self.builder.recovery_status()

    def build_recovery_summary(self, build_id: str) -> dict[str, object]:
        build = self.builder.get_build(build_id)
        if build is None:
            raise KeyError(f"build not found: {build_id}")
        return self.builder.latest_build_job_recovery_summary(build_id)

    def build_attempts(self, build_id: str) -> list[dict]:
        return self.builder.build_attempts(build_id)

    def retry_build(self, build_id: str) -> BuildRecord:
        return self.builder.retry_build(build_id)

    def cleanup_build(self, build_id: str) -> BuildRecord:
        return self.builder.cleanup_build(build_id)

    def cancel_build(self, build_id: str) -> BuildRecord:
        return self.builder.cancel_build(build_id)

    def list_image_history(self, image: str, user_id: str | None = None, *, admin: bool = False) -> list[BuildRecord]:
        builds = self.builder.list_image_history(image)
        if admin:
            return builds
        # Own builds only. With no review step, `public` would show any user's
        # self-flagged image to every API key. Until there is a
        # curated/reviewed catalog, a user's images are visible to that user.
        return [build for build in builds if build.owner_user_id == user_id]

    def list_failed_builds(self) -> list[BuildRecord]:
        return [build for build in self.builder.list_builds() if build.status == "failed"]

    def create_workload(self, request: WorkloadCreateRequest, owner_user_id: str | None = None) -> WorkloadSpec:
        workload = WorkloadSpec(**request.model_dump(), owner_user_id=owner_user_id)
        workload.image = check_image_reference(workload.image)
        if workload.kind == WorkloadKind.POD:
            workload.metadata = normalize_pod_start(dict(workload.metadata or {}))
        self._check_workload_secrets(workload)
        if workload.ingress_host is not None:
            workload.ingress_host = self._claim_ingress_host(workload.ingress_host, workload.workload_id)
        elif workload.kind == WorkloadKind.INFERENCE:
            workload.ingress_host = self._assign_ingress_host(workload)
        return self.control_plane.upsert_workload(workload)

    def max_gpus_per_machine(self, gpu_models: list[str] | None = None) -> int:
        return max_gpus_per_machine(self.control_plane, gpu_models)

    def check_gpu_count(self, workload: WorkloadCreateRequest | WorkloadSpec) -> None:
        check_gpu_count(self.control_plane, workload)

    def _check_workload_secrets(self, workload: WorkloadSpec) -> None:
        """The secrets a workload names must be the owner's (422 otherwise).
        Only names are stored; values are filled in for the machine."""
        from greencompute_persistence.user_secrets import secret_names, secret_references

        meta = workload.metadata or {}
        if not any(k in meta for k in ("secret_env", "hf_token_secret")):
            return
        workload.metadata = _tidy_secret_references(dict(meta))
        have = secret_names(self.repository.session_factory, workload.owner_user_id) if secret_references(
            workload.metadata) else set()
        check_secret_references(workload, have)

    def get_workload(self, workload_id: str, user_id: str | None = None, *, admin: bool = False) -> WorkloadSpec | None:
        workload = self.control_plane.repository.get_workload(workload_id)
        if workload is None:
            return None
        if admin or self._user_can_access_workload(workload, user_id):
            return workload
        return None

    def update_workload(
        self,
        workload_id: str,
        request: WorkloadUpdateRequest,
        *,
        actor_user_id: str | None,
        admin: bool = False,
    ) -> WorkloadSpec:
        workload = self.control_plane.repository.get_workload(workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {workload_id}")
        if not admin and not _owned_by(workload.owner_user_id, actor_user_id):
            raise PermissionError(f"workload update denied: {workload_id}")
        if request.display_name is not None:
            workload.display_name = request.display_name
        if request.readme is not None:
            workload.readme = request.readme
        if request.logo_uri is not None:
            workload.logo_uri = request.logo_uri
        if request.tags is not None:
            workload.tags = request.tags
        if request.clear_workload_alias:
            workload.workload_alias = None
        elif request.workload_alias is not None:
            workload.workload_alias = request.workload_alias
        if request.ingress_host is not None:
            workload.ingress_host = self._claim_ingress_host(request.ingress_host, workload.workload_id)
        if request.pricing_class is not None:
            workload.pricing_class = request.pricing_class
        if request.public is not None:
            workload.public = request.public
        if request.lifecycle is not None:
            workload.lifecycle = request.lifecycle
        return self.control_plane.upsert_workload(workload)

    def list_workloads(
        self, user_id: str | None = None, *, admin: bool = False, mine: bool = False
    ) -> list[WorkloadSpec]:
        workloads = self.control_plane.list_workloads()
        if mine:
            # Only the caller's own: not public catalog models, not other
            # customers' public or shared ones (admin keys included).
            return [w for w in workloads if _owned_by(w.owner_user_id, user_id)]
        if admin:
            return workloads
        shared_ids = set()
        if user_id is not None:
            shared_ids = {share.workload_id for share in self.repository.list_shared_workloads_for_user(user_id)}
        return [
            workload
            for workload in workloads
            if workload.public or workload.owner_user_id == user_id or workload.workload_id in shared_ids
        ]

    def create_deployment(
        self,
        request: DeploymentCreateRequest | dict,
        *,
        user_id: str | None = None,
        admin: bool = False,
        created_by_key_id: str | None = None,
    ) -> DeploymentRecord:
        payload = request if isinstance(request, DeploymentCreateRequest) else GatewayDeploymentCreateRequest(**request)
        workload = self.control_plane.repository.get_workload(payload.workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {payload.workload_id}")
        if not admin and not self._user_can_access_workload(workload, user_id):
            raise PermissionError(f"workload access denied: {payload.workload_id}")
        if not admin and user_id is not None:
            from greencompute_gateway.application.sanctions import account_blocked

            if account_blocked(self.repository.session_factory, user_id):
                raise SanctionedAccountError(user_id)
        if not admin:
            check_gpu_count(self.control_plane, workload)  # one made before the check at create
        if workload.owner_user_id and any(k in (workload.metadata or {}) for k in ("secret_env", "hf_token_secret")):
            # Its secrets are its owner's: anyone else it is shared with (or
            # public to) would get them in a pod they can SSH into.
            if not admin and user_id != workload.owner_user_id:
                raise PermissionError(
                    f"workload {payload.workload_id} uses its owner's secrets, so only its owner can start it")
            # A secret it names may have been deleted since the workload was made.
            self._check_workload_secrets(workload.model_copy(deep=True))
        if not admin and (workload.metadata or {}).get("managed_by") == "flux":
            # A shared catalog model: the platform runs its replicas. Customers
            # call it by name, or deploy their own copy from its HF id.
            raise PermissionError(
                f"{workload.name} is a shared model: call it by name, or create your own workload to deploy a private copy"
            )

        # Fail fast on a GPU we don't have. Without this the deployment is
        # accepted and then never schedules, which an agent can only discover by
        # polling until it gives up. Spelling is normalised the same way the
        # scheduler and billing do, so "RTX 4090" / "rtx-4090" are fine.
        if not admin:
            requested = list(workload.requirements.supported_gpu_models or [])
            if requested:
                from greencompute_gateway.domain.gpu_catalog import normalize_gpu_model

                available = self.control_plane.online_gpu_models()
                wanted = {normalize_gpu_model(m) for m in requested}
                if not wanted & {normalize_gpu_model(m) for m in available}:
                    raise UnsupportedGPUError(requested, available)

        # Pre-flight balance check: require enough credits for at least 1 hour
        # of runtime at the highest possible rate among the user's requested
        # GPU models. Using MAX (worst case) guarantees the user has enough
        # balance regardless of which GPU they actually get scheduled on.
        # Admin deployments bypass the check.
        if not admin and user_id is not None:
            from greencompute_protocol import rate_for_gpu

            supported = workload.requirements.supported_gpu_models or []
            if supported:
                max_rate_cents_per_hour = max(
                    (rate_for_gpu(m) for m in supported), default=10
                )
            else:
                # No GPU constraint: the most it can cost is the priciest GPU
                # that can actually be placed right now. Using the whole price
                # table here demanded balance for an RTX 5090 that no live node
                # could provide. Must agree with the control-plane's creation
                # quote (`_quoted_hourly_rate_cents`).
                from greencompute_protocol import GPU_RATE_CENTS_PER_HOUR, LEGACY_FALLBACK_CENTS_PER_HOUR

                rentable = self.control_plane.online_gpu_models()
                max_rate_cents_per_hour = max(
                    [rate_for_gpu(m) for m in rentable]
                    or list(GPU_RATE_CENTS_PER_HOUR.values()) + [LEGACY_FALLBACK_CENTS_PER_HOUR]
                )

            gpu_count = workload.requirements.gpu_count or 1
            # The gate mirrors what metering will actually charge: one
            # placed instance (the scheduler never scales out
            # requested_instances — see meter_usage's billed_instances).
            # Gating on requested_instances would 402 users for balance
            # they'll never be billed.
            required_cents = max_rate_cents_per_hour * gpu_count
            current_cents = self.billing_repo.get_balance(user_id)
            if current_cents < required_cents:
                # Raised as ValueError so the route layer can catch and return
                # 402 with the detail payload — see create_deployment route.
                # A private model is billed by the hour like a rental, so it
                # needs the same hour of credit at the rate it will be charged.
                raise InsufficientBalanceForRentalError(
                    required_cents=required_cents,
                    current_cents=current_cents,
                    rate_cents_per_hour=max_rate_cents_per_hour,
                    gpu_count=gpu_count,
                    requested_instances=1,
                    private_model=metering.is_private_model(
                        user_id, workload.kind, workload.workload_id, workload.metadata
                    ),
                )

        # The creating key's own limits (rentals at once, daily spend).
        if not admin and created_by_key_id:
            key = self.repository.get_api_key(created_by_key_id)
            if key is not None and not key.admin and (
                key.max_active_rentals is not None or key.daily_spend_limit_usd is not None
            ):
                from greencompute_persistence.key_limits import key_rental_room

                _room, why, numbers = key_rental_room(
                    self.repository.session_factory, key.key_id, key.max_active_rentals, key.daily_spend_limit_usd,
                )
                if why:
                    raise KeyLimitError(why, max_active_rentals=key.max_active_rentals,
                                        daily_spend_limit_usd=key.daily_spend_limit_usd, numbers=numbers)

        # The account's limits, whichever key it uses: the ones its owner set
        # (GET/PUT /platform/account/limits) and, for a wallet account's first
        # week, the new-account ones, the stricter of each. With a limit on
        # rentals at once, checked and created under a per-account lock, so
        # requests sent at once can't each see room for one more.
        from greencompute_persistence.key_limits import NEW_ACCOUNT, account_limits, account_room

        limits = None if admin or user_id is None else account_limits(self.repository.session_factory, user_id)
        counted = limits is not None and limits["max_active_rentals"] is not None
        with _account_rental_lock(self, user_id if counted else None):
            if limits is not None:
                why, source, numbers = account_room(self.repository.session_factory, user_id, limits=limits)
                if why and source == NEW_ACCOUNT:
                    raise NewAccountLimitError(why, numbers)
                if why:
                    raise AccountLimitError(why, numbers)

            # Fail fast when the fleet is full, too (after the balance check, so a
            # caller who must top up hears that first and is ready to go when a GPU
            # frees up). Mirrors the scheduler's own ranking, net of reservations.
            if not admin:
                can_place, capacity = self.control_plane.placement_preview(workload)
                if not can_place:
                    raise NoCapacityError(
                        requested=list(workload.requirements.supported_gpu_models or []),
                        gpu_count=workload.requirements.gpu_count or 1,
                        capacity=capacity,
                        min_vram_gb=workload.requirements.min_vram_gb_per_gpu or 0,
                    )

            return self.control_plane.create_deployment(
                {
                    "workload_id": payload.workload_id,
                    "name": payload.name,
                    "requested_instances": payload.requested_instances,
                    "accept_fee": payload.accept_fee,
                    "save_on_exhaustion": payload.save_on_exhaustion,
                    "resume_on_topup": payload.resume_on_topup,
                    "max_runtime_minutes": payload.max_runtime_minutes,
                    "owner_user_id": user_id,
                    "created_by_key_id": created_by_key_id,
                }
            )


    def resume_deployment(
        self,
        deployment_id: str,
        *,
        user_id: str | None = None,
        admin: bool = False,
    ) -> DeploymentRecord:
        """Pod-safe IN-PLACE resume of a SUSPENDED deployment — restarts the
        SAME container so the user's preserved work comes back (no destroy &
        recreate, no lost disk).

        Flow:
          1. Load the suspended deployment; ownership check; must be SUSPENDED.
          2. Credit gate (skipped for admin): require >= 1 hour of runtime at
             the deployment's LOCKED rate. Any accrued storage hold already
             shows as a NEGATIVE balance, so a top-up nets against it
             automatically — we just require the resulting balance to cover an
             hour before the meter restarts.
          3. Hand to the control-plane's in-place resume: re-acquire the GPU
             hold on the original (hotkey, node) and `docker start` the SAME
             container. It raises ValueError (→ 409) if the original node is
             full or its placement is gone — surfaced rather than silently
             rebuilding, which would lose the saved work.
        """
        old = self.control_plane.repository.get_deployment(deployment_id)
        if old is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        if not admin and not _owned_by(old.owner_user_id, user_id):
            raise PermissionError(f"deployment access denied: {deployment_id}")
        if old.state != DeploymentState.SUSPENDED:
            raise ValueError(
                f"deployment {deployment_id} is not suspended "
                f"(current state: {old.state.value})"
            )
        if self._resume_under_way(deployment_id):
            # Its lease is live again: someone (the auto-resume sweep, a fleet,
            # another request) already resumed it and the machine hasn't
            # reported it running yet. A second resume would hold its GPUs twice.
            raise ValueError(f"deployment {deployment_id} is already being resumed")
        if not admin and user_id is not None:
            from greencompute_gateway.application.sanctions import account_blocked

            if account_blocked(self.repository.session_factory, user_id):
                raise SanctionedAccountError(user_id)

        if not admin and user_id is not None:
            workload = self.control_plane.repository.get_workload(old.workload_id)
            gpu_count = (workload.requirements.gpu_count if workload else 1) or 1
            # One hour at the billed quantity — a single placed instance
            # (matches meter_usage's billed_instances, not requested_instances).
            required_cents = old.hourly_rate_cents * gpu_count
            current_cents = self.billing_repo.get_balance(user_id)
            if current_cents < required_cents:
                # Raised as InsufficientBalanceForRentalError so the route
                # returns 402 with the settle/top-up detail.
                raise InsufficientBalanceForRentalError(
                    required_cents=required_cents,
                    current_cents=current_cents,
                    rate_cents_per_hour=old.hourly_rate_cents,
                    gpu_count=gpu_count,
                    requested_instances=1,
                    private_model=self.control_plane.is_private_model(old, workload),
                )
            # Not while a spend limit that paused it (or would pause it again
            # at once) is reached.
            self._refuse_resume_at_spend_limits(old, user_id)

        # In-place restart of the SAME container — preserves the saved work.
        return self.control_plane.resume_deployment(deployment_id)

    def _resume_under_way(self, deployment_id: str) -> bool:
        """A SUSPENDED deployment whose lease is live again is being resumed
        (credit_watch's _LIVE_LEASE_STATUSES)."""
        return self.lease_status(deployment_id) in ("assigned", "activating", "active")

    def lease_status(self, deployment_id: str) -> str | None:
        """The status of the deployment's lease, read now (None: no lease)."""
        from sqlalchemy import select

        from greencompute_persistence import session_scope
        from greencompute_persistence.orm import LeaseAssignmentORM

        repo = getattr(self.control_plane, "repository", None)
        factory = getattr(repo, "session_factory", None)
        if factory is None:
            return None
        with session_scope(factory) as session:
            return session.scalar(
                select(LeaseAssignmentORM.status).where(LeaseAssignmentORM.deployment_id == deployment_id))

    def _refuse_resume_at_spend_limits(self, deployment: DeploymentRecord, user_id: str) -> None:
        """Raise KeyLimitError when the key that started the deployment is at
        its own spend limit, and AccountLimitError / NewAccountLimitError when
        the account is at the spend limit in force (its own or, for a new
        wallet account, the stricter first-week one). The control plane pauses
        a deployment at either (stop_rentals_over_*_limits); resuming it there
        would only spend more past the limit."""
        from greencompute_persistence.key_limits import NEW_ACCOUNT, account_room, key_spend_cents

        sf = self.repository.session_factory
        key = self.repository.get_api_key(deployment.created_by_key_id) if deployment.created_by_key_id else None
        if key is not None and not key.admin and key.daily_spend_limit_usd is not None:
            spent = key_spend_cents(sf, key.key_id)
            if spent >= round(key.daily_spend_limit_usd * 100):
                raise KeyLimitError("spend", max_active_rentals=key.max_active_rentals,
                                    daily_spend_limit_usd=key.daily_spend_limit_usd,
                                    numbers={"spent_cents": spent, "key_id": key.key_id})
        why, source, numbers = account_room(sf, user_id, starting_rental=False)
        if why == "spend":
            raise NewAccountLimitError(why, numbers) if source == NEW_ACCOUNT else AccountLimitError(why, numbers)

    def list_deployments(self, user_id: str | None = None, *, admin: bool = False) -> list[DeploymentRecord]:
        deployments = self.control_plane.list_deployments()
        if admin:
            return deployments
        return [
            deployment
            for deployment in deployments
            if _owned_by(deployment.owner_user_id, user_id)
        ]

    def list_deployments_page(
        self,
        user_id: str | None = None,
        *,
        admin: bool = False,
        states: set[str] | None = None,
        limit: int = 100,
        after: tuple[datetime, str] | None = None,
    ) -> list[DeploymentRecord]:
        """One page of list_deployments, newest first, filtered and limited in
        the database (control-plane repository list_deployments_page)."""
        if not admin and user_id is None:
            return []  # a key bound to no account owns nothing (see _owned_by)
        return self.control_plane.repository.list_deployments_page(
            owner_user_id=None if admin else user_id, states=states, limit=limit, after=after,
        )

    def get_deployment(self, deployment_id: str, user_id: str | None = None, *, admin: bool = False) -> DeploymentRecord | None:
        deployment = self.control_plane.repository.get_deployment(deployment_id)
        if deployment is None:
            return None
        if admin or _owned_by(deployment.owner_user_id, user_id):
            return deployment
        return None

    def update_deployment(
        self,
        deployment_id: str,
        request: DeploymentUpdateRequest,
        *,
        actor_user_id: str | None,
        admin: bool = False,
    ) -> DeploymentRecord:
        deployment = self.control_plane.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        if not admin and not _owned_by(deployment.owner_user_id, actor_user_id):
            raise PermissionError(f"deployment update denied: {deployment_id}")
        if request.resume_on_topup and not deployment.save_on_exhaustion:
            raise ValueError(RESUME_NEEDS_SAVE)
        return self.control_plane.update_deployment(deployment_id, request)

    def terminate_deployment(
        self,
        deployment_id: str,
        *,
        actor_user_id: str | None,
        admin: bool = False,
        reason: str = "user terminated",
    ) -> DeploymentRecord:
        deployment = self.control_plane.repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        if not admin and not _owned_by(deployment.owner_user_id, actor_user_id):
            raise PermissionError(f"deployment terminate denied: {deployment_id}")
        return self.control_plane.cleanup_deployment(deployment_id, reason=reason)

    # --- Commercial inquiries (public /contact-sales) ----------------------

    def submit_commercial_inquiry(
        self,
        request: CommercialInquiryCreateRequest,
        *,
        source_ip: str | None = None,
        user_agent: str | None = None,
    ) -> CommercialInquiryRecord:
        """Public — anyone can POST. Best-effort spam filter + webhook ping.

        - Honeypot: bots fill `website`; real users leave it blank. Silent
          accept-then-drop so spammers don't probe the rule.
        - Rate limit: max 5 inquiries from the same IP per hour.
        - Webhook: fire-and-forget Slack/Discord ping with the lead summary.
        """
        if request.website:
            # Honeypot tripped. Return a fake-success record so the bot
            # doesn't learn it failed.
            return CommercialInquiryRecord(email=request.email or "honeypot@spam")
        if source_ip:
            recent = self.repository.count_commercial_inquiries_from_ip_since(
                source_ip, since_seconds=3600
            )
            if recent >= 5:
                raise PermissionError("rate limit exceeded for commercial inquiries")
        inquiry = CommercialInquiryRecord(
            name=request.name,
            email=request.email,
            company=request.company,
            gpu_count=request.gpu_count,
            duration=request.duration,
            deployment_date=request.deployment_date,
            budget=request.budget,
            use_case=request.use_case,
            discord=request.discord,
            phone=request.phone,
            source_ip=source_ip,
            user_agent=user_agent,
        )
        saved = self.repository.save_commercial_inquiry(inquiry)
        try:
            from greencompute_gateway.infrastructure.notifications import (
                notify_commercial_inquiry,
            )

            notify_commercial_inquiry(saved)
        except Exception:
            # Notification is best-effort; never let it block the lead.
            log.exception("sales webhook dispatch failed for %s", saved.inquiry_id)
        return saved

    def list_commercial_inquiries(
        self, *, status: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[CommercialInquiryRecord]:
        return self.repository.list_commercial_inquiries(
            status=status, limit=limit, offset=offset
        )

    def update_commercial_inquiry_status(
        self, inquiry_id: str, *, status: str | None = None, notes: str | None = None
    ) -> CommercialInquiryRecord:
        updated = self.repository.update_commercial_inquiry_status(
            inquiry_id, status=status, notes=notes
        )
        if updated is None:
            raise KeyError(f"inquiry not found: {inquiry_id}")
        return updated

    # --- Bare-metal inquiries (dedicated /rental sales form) ---------------

    def submit_bare_metal_inquiry(
        self,
        request: BareMetalInquiryCreateRequest,
        *,
        source_ip: str | None = None,
        user_agent: str | None = None,
    ) -> BareMetalInquiryRecord:
        """Public — same hardening as the commercial form (honeypot + IP rate
        limit). Persists, then fires a webhook with a [Bare-metal] prefix."""
        if request.website:
            return BareMetalInquiryRecord(email=request.email or "honeypot@spam")
        if source_ip:
            recent = self.repository.count_bare_metal_inquiries_from_ip_since(
                source_ip, since_seconds=3600
            )
            if recent >= 5:
                raise PermissionError("rate limit exceeded for bare-metal inquiries")
        inquiry = BareMetalInquiryRecord(
            name=request.name,
            email=request.email,
            company=request.company,
            card_type=request.card_type,
            node_count=request.node_count,
            required_vram_gb=request.required_vram_gb,
            storage_gb_per_node=request.storage_gb_per_node,
            work_type=request.work_type,
            deployment_date=request.deployment_date,
            duration=request.duration,
            notes=request.notes,
            discord=request.discord,
            phone=request.phone,
            source_ip=source_ip,
            user_agent=user_agent,
        )
        saved = self.repository.save_bare_metal_inquiry(inquiry)
        try:
            from greencompute_gateway.infrastructure.notifications import (
                notify_bare_metal_inquiry,
            )

            notify_bare_metal_inquiry(saved)
        except Exception:
            log.exception("bare-metal webhook dispatch failed for %s", saved.inquiry_id)
        return saved

    def list_bare_metal_inquiries(
        self, *, status: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[BareMetalInquiryRecord]:
        return self.repository.list_bare_metal_inquiries(
            status=status, limit=limit, offset=offset
        )

    def update_bare_metal_inquiry_status(
        self, inquiry_id: str, *, status: str | None = None, review_notes: str | None = None
    ) -> BareMetalInquiryRecord:
        updated = self.repository.update_bare_metal_inquiry_status(
            inquiry_id, status=status, review_notes=review_notes
        )
        if updated is None:
            raise KeyError(f"bare-metal inquiry not found: {inquiry_id}")
        return updated

    # --- GPU capacity overrides: staff-set counts per GPU class for the
    # control plane's gpu-pool admin view. They never change public
    # availability or rentable_now, the network report or the validator's
    # capacity evidence. ---

    def list_gpu_capacity_overrides(self) -> list[GpuCapacityOverride]:
        return self.repository.list_gpu_capacity_overrides()

    def upsert_gpu_capacity_override(
        self, override: GpuCapacityOverride
    ) -> GpuCapacityOverride:
        return self.repository.upsert_gpu_capacity_override(override)

    def delete_gpu_capacity_override(self, gpu_model: str) -> bool:
        return self.repository.delete_gpu_capacity_override(gpu_model)

    # --- Provider server onboarding ----------------------------------------

    def _hotkey_whitelisted(self, hotkey: str) -> bool:
        """Whether the hotkey is on the miner whitelist (miner_whitelist; staff
        add entries through the validator's admin /validator/v1/whitelist).
        The validator's capacity evidence uses the same list: a machine not
        assigned to a provider with a miner hotkey counts only under a
        whitelisted hotkey (services/validator
        infrastructure/capacity_evidence.py)."""
        from greencompute_persistence import session_scope
        from greencompute_persistence.orm import MinerWhitelistORM

        with session_scope(self.repository.session_factory) as session:
            return session.get(MinerWhitelistORM, hotkey) is not None

    def create_provider_server(
        self,
        request: ProviderServerCreateRequest,
        *,
        user_id: str | None,
        admin: bool = False,
    ) -> tuple[ProviderServerRecord, "ProvisionInputs"]:  # noqa: F821
        """Validate + persist a pending server record and build the (non-
        persisted) provisioning inputs. The route layer kicks off the actual
        SSH provisioning in a background task. Raises ValueError/PermissionError
        which the route maps to 400/403."""
        from greencompute_gateway.infrastructure.server_provisioner import (
            ProvisionInputs,
            resolve_and_guard_host,
        )

        hotkey = request.hotkey.strip()
        if not hotkey:
            raise ValueError("hotkey is required")
        # Reject control chars (CR/LF) in any field that flows into the node
        # .env, so a malicious value can't inject extra GREENCOMPUTE_* lines.
        # Fail fast at the API edge (ValueError -> 400) in addition to the
        # render-time guard (defense in depth).
        def _no_ctrl(value: str | None, field: str) -> None:
            v = value or ""
            if any(c in v for c in "\r\n") or any(ord(c) < 32 and c != "\t" for c in v):
                raise ValueError(f"{field} contains invalid control characters")

        _no_ctrl(request.hotkey, "hotkey")
        _no_ctrl(request.payout_address, "payout_address")
        _no_ctrl(request.label, "label")
        _no_ctrl(request.hf_token, "hf_token")
        _no_ctrl(request.ssh_user, "ssh_user")
        # Staff only: naming a whitelisted hotkey proves nothing about who
        # holds it, and this makes the gateway open SSH connections.
        if not admin:
            raise PermissionError(
                "adding a server is done by our team: submit a provider application"
            )
        if not request.ssh_password.strip() and not request.ssh_private_key.strip():
            raise ValueError("provide an SSH password or private key")
        # SSRF guard — resolve ssh_host and reject private/loopback/link-local/
        # multicast/reserved/unspecified destinations BEFORE persisting or
        # queuing, so the API returns 400 synchronously and no provider_servers
        # row is left in `provisioning`. Re-checked again right before connect
        # (server_provisioner._SSH) to defeat DNS rebinding.
        resolve_and_guard_host(request.ssh_host.strip(), request.ssh_port)

        # Unique node_id (PK on node_inventory). Slugify the label + random.
        slug = re.sub(r"[^a-z0-9]+", "-", (request.label or "node").lower()).strip("-") or "node"
        node_id = f"{slug[:32]}-{secrets.token_hex(3)}"

        record = ProviderServerRecord(
            owner_user_id=user_id,
            hotkey=hotkey,
            payout_address=request.payout_address.strip(),
            label=request.label.strip(),
            ssh_host=request.ssh_host.strip(),
            ssh_port=request.ssh_port,
            ssh_user=request.ssh_user.strip() or "root",
            node_id=node_id,
            status="pending",
        )
        self.repository.save_provider_server(record)

        inputs = ProvisionInputs(
            server_id=record.server_id,
            hotkey=hotkey,
            payout_address=record.payout_address,
            label=record.label,
            ssh_host=record.ssh_host,
            ssh_port=record.ssh_port,
            ssh_user=record.ssh_user,
            ssh_password=request.ssh_password,
            ssh_private_key=request.ssh_private_key,
            hf_token=request.hf_token,
            node_id=node_id,
        )
        return record, inputs

    def run_provisioning(self, inputs: "ProvisionInputs") -> None:  # noqa: F821
        """Background entry — runs the SSH provisioning and streams progress
        into the server record. Never raises (called from BackgroundTasks)."""
        from greencompute_gateway.infrastructure.server_provisioner import provision_server

        sid = inputs.server_id

        def on_log(chunk: str) -> None:
            try:
                self.repository.update_provider_server_status(sid, append_log=chunk)
            except Exception:
                log.exception("provisioning log append failed for %s", sid)

        def on_status(status: str) -> None:
            try:
                self.repository.update_provider_server_status(sid, status=status)
            except Exception:
                log.exception("provisioning status update failed for %s", sid)

        result = provision_server(inputs, on_log, on_status)
        if result.ok:
            self.repository.update_provider_server_status(
                sid,
                status="running",
                last_error="",
                public_ip=result.public_ip,
                hardware={
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "vram_gb_per_gpu": result.vram_gb_per_gpu,
                    "cpu_cores": result.cpu_cores,
                    "memory_gb": result.memory_gb,
                },
            )
        else:
            self.repository.update_provider_server_status(
                sid, status="failed", last_error=result.error,
            )

    def list_provider_servers(self, user_id: str | None, *, admin: bool = False) -> list[ProviderServerRecord]:
        return self.repository.list_provider_servers(user_id, admin=admin)

    def get_provider_server(self, server_id: str, *, user_id: str | None, admin: bool = False) -> ProviderServerRecord:
        rec = self.repository.get_provider_server(server_id)
        if rec is None:
            raise KeyError(f"server not found: {server_id}")
        if not admin and rec.owner_user_id != user_id:
            raise PermissionError("server access denied")
        return rec

    def delete_provider_server(self, server_id: str, *, user_id: str | None, admin: bool = False) -> ProviderServerRecord:
        rec = self.repository.get_provider_server(server_id)
        if rec is None:
            raise KeyError(f"server not found: {server_id}")
        if not admin and rec.owner_user_id != user_id:
            raise PermissionError("server access denied")
        deleted = self.repository.delete_provider_server(server_id)
        if deleted is None:
            raise KeyError(f"server not found: {server_id}")
        return deleted

    def create_secret(self, user_id: str, request: UserSecretCreateRequest) -> UserSecretRecord:
        """Store a new secret. Names are unique per account (SecretNameTakenError
        when taken; replace a value with update_secret). An `ssh-key:` name
        holds an SSH public key for the website's rental form."""
        from greencompute_persistence.user_secrets import SSH_KEY_PREFIX, is_ssh_public_key

        name = normalize_secret_name(request.name)
        if name.startswith(SSH_KEY_PREFIX) and not is_ssh_public_key(request.value):
            raise ValueError(f"a {SSH_KEY_PREFIX} secret holds an SSH public key, such as the contents of "
                             "~/.ssh/id_ed25519.pub (never a private key)")
        secret = UserSecretRecord(user_id=user_id, name=name, value=request.value)
        saved = self.repository.create_secret_unique(secret)
        if saved is None:
            raise SecretNameTakenError(self.repository.find_secret_by_name(user_id, name) or secret)
        return saved

    def update_secret(self, secret_id: str, value: str, *, user_id: str | None, admin: bool = False) -> UserSecretRecord:
        """Replace a secret's value (its name, and so every workload naming
        it, stays). Rentals already running keep the value they started with."""
        from greencompute_persistence.user_secrets import SSH_KEY_PREFIX, is_ssh_public_key

        secret = self.repository.get_secret(secret_id)
        if secret is None or (not admin and secret.user_id != user_id):
            raise KeyError(f"secret not found: {secret_id}")
        if secret.name.startswith(SSH_KEY_PREFIX) and not is_ssh_public_key(value):
            raise ValueError(f"a {SSH_KEY_PREFIX} secret holds an SSH public key (never a private key)")
        updated = self.repository.update_secret_value(secret_id, value, datetime.now(UTC))
        if updated is None:
            raise KeyError(f"secret not found: {secret_id}")
        return updated

    def list_secrets(self, user_id: str) -> list[UserSecretRecord]:
        return self.repository.list_secrets(user_id)

    def delete_secret(self, secret_id: str, *, user_id: str | None, admin: bool = False) -> UserSecretRecord:
        secret = self.repository.get_secret(secret_id)
        if secret is None:
            raise KeyError(f"secret not found: {secret_id}")
        if not admin and secret.user_id != user_id:
            raise KeyError(f"secret not found: {secret_id}")  # another account's: as if it didn't exist
        deleted = self.repository.delete_secret(secret_id)
        if deleted is None:
            raise KeyError(f"secret not found: {secret_id}")
        return deleted

    def share_workload(
        self,
        workload_id: str,
        request: WorkloadShareCreateRequest,
        *,
        actor_user_id: str | None,
        admin: bool = False,
    ) -> WorkloadShareRecord:
        workload = self.control_plane.repository.get_workload(workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {workload_id}")
        if not admin and not _owned_by(workload.owner_user_id, actor_user_id):
            raise PermissionError(f"workload share denied: {workload_id}")
        if self.repository.get_user(request.shared_with_user_id) is None:
            raise KeyError(f"user not found: {request.shared_with_user_id}")
        share = WorkloadShareRecord(
            workload_id=workload_id,
            owner_user_id=workload.owner_user_id or "",
            shared_with_user_id=request.shared_with_user_id,
            permission=request.permission,
        )
        return self.repository.save_workload_share(share)

    def list_workload_shares(
        self,
        workload_id: str,
        *,
        actor_user_id: str | None,
        admin: bool = False,
    ) -> list[WorkloadShareRecord]:
        workload = self.control_plane.repository.get_workload(workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {workload_id}")
        if not admin and not _owned_by(workload.owner_user_id, actor_user_id):
            raise PermissionError(f"workload share denied: {workload_id}")
        return self.repository.list_workload_shares(workload_id)

    def delete_workload(
        self,
        workload_id: str,
        *,
        actor_user_id: str | None,
        admin: bool = False,
    ) -> WorkloadSpec:
        workload = self.control_plane.repository.get_workload(workload_id)
        if workload is None:
            raise KeyError(f"workload not found: {workload_id}")
        if not admin and not _owned_by(workload.owner_user_id, actor_user_id):
            raise PermissionError(f"workload delete denied: {workload_id}")
        # Stop anything still live the normal way first (lease released, GPUs
        # freed, metering ends, recorded as terminated), so deleting a model
        # over the API with something running behaves like Stop then Delete,
        # as the website does it.
        for deployment in self.control_plane.repository.list_deployments_for_workload(workload_id):
            if deployment.state in (DeploymentState.TERMINATED, DeploymentState.FAILED):
                continue
            try:
                self.control_plane.cleanup_deployment(deployment.deployment_id, reason="workload deleted")
            except KeyError:
                pass
        deleted = self.control_plane.repository.delete_workload(workload_id)
        if deleted is None:
            raise KeyError(f"workload not found: {workload_id}")
        return deleted

    def list_invocations(self, limit: int | None = None) -> list[InvocationRecord]:
        return self.control_plane.list_invocations(limit=limit)

    def get_invocation(self, invocation_id: str) -> InvocationRecord | None:
        return self.control_plane.get_invocation(invocation_id)

    def export_recent_invocations(self, limit: int = 50) -> dict:
        return self.control_plane.export_recent_invocations(limit=limit)

    def payment_summary(self) -> dict:
        usage = self.control_plane.usage_summary()
        return {
            "usage": usage,
            "revenue_usd": 0.0,
            "tao_total": 0.0,
            "fmv_usd_per_tao": 0.0,
            "pricing": {"compute_unit_usd": 0.0001, "inference_per_token_usd": 0.000001},
        }

    def workload_utilization(self, workload_id: str) -> dict:
        usage = self.control_plane.usage_summary()
        deployments = self.control_plane.list_deployments()
        workload_deployment_ids = {d.deployment_id for d in deployments if d.workload_id == workload_id}
        request_count = 0.0
        compute_seconds = 0.0
        occupancy_seconds = 0.0
        for dep_id in workload_deployment_ids:
            dep_usage = usage.get(dep_id, {})
            request_count += dep_usage.get("requests", 0) + dep_usage.get("streamed_requests", 0)
            compute_seconds += dep_usage.get("compute_seconds", 0.0)
            occupancy_seconds += dep_usage.get("occupancy_seconds", 0.0)
        return {
            "workload_id": workload_id,
            "request_count": int(request_count),
            "compute_seconds": compute_seconds,
            "occupancy_seconds": occupancy_seconds,
        }

    def list_routing_decisions(self, limit: int = 50) -> list[dict]:
        return self.repository.list_routing_decisions(limit=limit)

    def invoke_chat_completion(
        self,
        request: ChatCompletionRequest,
        api_key_id: str | None = None,
        user_id: str | None = None,
        routed_host: str | None = None,
        admin: bool = False,
    ):
        request_id = str(uuid4())
        started = perf_counter()
        candidates, routing = self._select_healthy_deployments(
            request, routed_host=routed_host, user_id=user_id, admin=admin
        )
        # Reserve this request's worst-case cost so concurrent requests from a
        # near-zero balance can't all pass the gate. Released in finally once the
        # real charge has settled (or the request failed). Not for a private
        # model: its owner pays for it by the hour, so the request costs nothing.
        if user_id and not admin and not self._is_private_model(candidates[0]):
            self._reserve_inference_budget(user_id, request_id, request)
        try:
            return self._invoke_from_candidates(
                request, candidates, routing,
                request_id=request_id, started=started,
                api_key_id=api_key_id, user_id=user_id,
            )
        finally:
            if user_id:
                self._release_inference_budget(request_id)

    def _invoke_from_candidates(
        self,
        request: ChatCompletionRequest,
        candidates: list[DeploymentRecord],
        routing: dict,
        *,
        request_id: str,
        started: float,
        api_key_id: str | None,
        user_id: str | None,
    ):
        last_exc: RuntimeError | None = None
        for deployment in candidates:
            try:
                response = self._invoke_upstream_response(deployment, request, request_id=request_id)
            except RuntimeError as exc:
                last_exc = exc
                self._handle_upstream_failure(deployment, routing, exc, caller=user_id or api_key_id)
                self._record_invocation(
                    deployment,
                    request,
                    routing=routing,
                    request_id=request_id,
                    api_key_id=api_key_id,
                    stream=False,
                    started=started,
                    status="failed",
                    error_class=self._classify_inference_error(exc),
                )
                if not self._worth_another_replica(exc):
                    raise
                continue
            self._handle_upstream_success(deployment, routing)
            self._record_usage(deployment, stream=False, stream_chunk_count=0)
            latency_ms = (perf_counter() - started) * 1000.0
            self.metrics.observe("invoke.latency_ms", latency_ms)
            self._track_latency_ema(deployment.deployment_id, latency_ms)
            response.id = request_id
            # Miner-reported usage is clamped to the request's plausible
            # bounds before it feeds billing, accrual, or demand stats.
            billed_prompt = billed_completion = 0
            if response.usage is not None:
                billed_prompt, billed_completion = self._clamp_reported_usage(
                    request,
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                    deployment=deployment,
                )
            # Record demand stats for every successful call (admin + anon
            # included). Gives Flux a signal even when the caller doesn't pay.
            if response.usage is not None:
                try:
                    from greencompute_gateway.infrastructure.billing_repository import BillingRepository
                    BillingRepository().record_demand_tick(
                        model_id=request.model,
                        prompt_tokens=billed_prompt,
                        completion_tokens=billed_completion,
                        latency_ms=latency_ms,
                    )
                except Exception:
                    self.metrics.increment("inference.demand.record_failed")

            # Per-token charge: only if miner returned a usage block AND the
            # caller is a real user (admin / anonymous is free by policy).
            if user_id and response.usage is not None:
                self._charge_inference_tokens(
                    user_id=user_id,
                    reference_id=request_id,
                    model=request.model,
                    prompt_tokens=billed_prompt,
                    completion_tokens=billed_completion,
                    deployment=deployment,
                )
            self._record_invocation(
                deployment,
                request,
                routing=routing,
                request_id=request_id,
                api_key_id=api_key_id,
                stream=False,
                started=started,
                status="succeeded",
            )
            return response
        raise last_exc  # type: ignore[misc]

    def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        api_key_id: str | None = None,
        user_id: str | None = None,
        routed_host: str | None = None,
        admin: bool = False,
    ) -> Iterator[str]:
        # NOT a generator: deployment selection must run EAGERLY, at call
        # time, so NoReadyDeploymentError reaches the route's except and maps
        # to a 409. With selection inside the generator body it ran lazily on
        # first SSE iteration — after StreamingResponse had already begun the
        # 200 — so routing errors surfaced as a dead stream instead of a
        # status code.
        request_id = str(uuid4())
        started = perf_counter()
        candidates, routing = self._select_healthy_deployments(
            request, routed_host=routed_host, user_id=user_id, admin=admin
        )
        # Reserve eagerly (before returning the generator) so an insufficient
        # balance raises HERE and maps to a 402, instead of dying mid-stream.
        # A private model is paid for by the hour: nothing to reserve.
        if user_id and not admin and not self._is_private_model(candidates[0]):
            self._reserve_inference_budget(user_id, request_id, request)
        inner = self._stream_from_candidates(
            request,
            candidates,
            routing,
            request_id=request_id,
            started=started,
            api_key_id=api_key_id,
            user_id=user_id,
        )
        if not user_id:
            return inner

        # Wrap so the hold is released when the stream finishes — including a
        # client disconnect (GeneratorExit propagates through `yield from` to the
        # inner generator's finalize-and-bill path FIRST, then this finally runs).
        def _with_release() -> Iterator[str]:
            try:
                yield from inner
            finally:
                self._release_inference_budget(request_id)

        return _with_release()

    def _stream_from_candidates(
        self,
        request: ChatCompletionRequest,
        candidates: list[DeploymentRecord],
        routing: dict,
        *,
        request_id: str,
        started: float,
        api_key_id: str | None,
        user_id: str | None,
    ) -> Iterator[str]:
        last_exc: RuntimeError | None = None
        for deployment in candidates:
            chunk_count = 0
            # Accumulated usage from the final OpenAI streaming chunk (which
            # only arrives when stream_options.include_usage is True —
            # injected by the node-agent automatically).
            stream_usage: dict | None = None
            served_any = False
            try:
                for line in self._invoke_upstream_stream(deployment, request, request_id=request_id):
                    stripped = line.strip()
                    if stripped.startswith("data: ") and stripped != "data: [DONE]":
                        try:
                            payload = loads(stripped[6:])
                        except ValueError:
                            payload = {}  # a line cut off: passed on, but nothing to count in it
                        if not isinstance(payload, dict):
                            payload = {}
                        choices = payload.get("choices") or []
                        if choices and choices[0].get("delta", {}).get("content"):
                            chunk_count += 1
                        # OpenAI streams emit usage ONLY in the final chunk
                        # (choices=[] at that point, usage populated).
                        if isinstance(payload.get("usage"), dict):
                            stream_usage = payload["usage"]
                    served_any = True
                    yield line
            except GeneratorExit:
                # The client disconnected mid-stream. Starlette closes this sync
                # generator by raising GeneratorExit AT the `yield` above — which
                # is NOT a RuntimeError, so without this handler it would skip
                # ALL settlement below: repeatable free inference. Bill for what
                # was actually served, then re-raise so the generator closes.
                if served_any:
                    self._finalize_stream(
                        deployment, request, routing,
                        request_id=request_id, started=started,
                        api_key_id=api_key_id, user_id=user_id,
                        chunk_count=chunk_count, stream_usage=stream_usage,
                        status="client_disconnected",
                    )
                raise
            except RuntimeError as exc:
                last_exc = exc
                self._handle_upstream_failure(deployment, routing, exc, caller=user_id or api_key_id)
                self._record_invocation(
                    deployment,
                    request,
                    routing=routing,
                    request_id=request_id,
                    api_key_id=api_key_id,
                    stream=True,
                    started=started,
                    status="failed",
                    error_class=self._classify_inference_error(exc),
                )
                # Only retry if no chunks have been yielded yet
                if chunk_count > 0 or not self._worth_another_replica(exc):
                    raise
                continue
            self._finalize_stream(
                deployment, request, routing,
                request_id=request_id, started=started,
                api_key_id=api_key_id, user_id=user_id,
                chunk_count=chunk_count, stream_usage=stream_usage,
                status="succeeded",
            )
            return
        if last_exc is not None:
            raise last_exc

    def _finalize_stream(
        self,
        deployment: DeploymentRecord,
        request: ChatCompletionRequest,
        routing: dict,
        *,
        request_id: str,
        started: float,
        api_key_id: str | None,
        user_id: str | None,
        chunk_count: int,
        stream_usage: dict | None,
        status: str,
    ) -> None:
        """Settle one streamed completion exactly once — on normal completion
        AND on a mid-stream client disconnect — so a disconnect can't yield free
        inference. Marks the upstream healthy, records usage, bills the user,
        accrues to the miner, emits the demand tick and records the invocation.
        """
        self._handle_upstream_success(deployment, routing)
        self._record_usage(deployment, stream=True, stream_chunk_count=chunk_count)

        # Miner-reported usage from the final chunk is clamped to the request's
        # plausible bounds before any money moves.
        billed_prompt = billed_completion = 0
        if stream_usage:
            billed_prompt, billed_completion = self._clamp_reported_usage(
                request,
                int(stream_usage.get("prompt_tokens", 0) or 0),
                int(stream_usage.get("completion_tokens", 0) or 0),
                deployment=deployment,
            )
        elif chunk_count > 0:
            # No final usage chunk (client disconnected before it arrived, or an
            # older vLLM omitted it) yet content WAS streamed. Bill the prompt —
            # known entirely from the request, independent of the miner — plus
            # the content chunks actually delivered (≈1 token/chunk for vLLM),
            # so partial delivery is never free.
            billed_prompt = self._prompt_token_bound(request)
            billed_completion = min(chunk_count, self._completion_token_bound(request))

        if user_id and (billed_prompt or billed_completion):
            self._charge_inference_tokens(
                user_id=user_id,
                reference_id=request_id,
                model=request.model,
                prompt_tokens=billed_prompt,
                completion_tokens=billed_completion,
                deployment=deployment,
            )

        stream_latency_ms = (perf_counter() - started) * 1000.0
        self.metrics.observe("invoke.latency_ms", stream_latency_ms)
        self._track_latency_ema(deployment.deployment_id, stream_latency_ms)
        if billed_prompt or billed_completion:
            try:
                from greencompute_gateway.infrastructure.billing_repository import BillingRepository
                BillingRepository().record_demand_tick(
                    model_id=request.model,
                    prompt_tokens=billed_prompt,
                    completion_tokens=billed_completion,
                    latency_ms=stream_latency_ms,
                )
            except Exception:
                self.metrics.increment("inference.demand.record_failed")
        self._record_invocation(
            deployment,
            request,
            routing=routing,
            request_id=request_id,
            api_key_id=api_key_id,
            stream=True,
            started=started,
            status=status,
        )

    def _assign_ingress_host(self, workload: WorkloadSpec) -> str:
        """Every model gets its own address, <name>-<id>.<zone>, so it can be
        called without naming it and without exposing the box serving it."""
        zone = model_ingress_zone()
        for length in (6, 9):  # label stays within 40 characters
            label = default_ingress_label(
                workload.name, workload.workload_id, length,
                model_identifier=getattr(workload.runtime, "model_identifier", None),
            )
            host = f"{label}.{zone}"
            holder = self.control_plane.find_workload_by_ingress_host(host)
            if holder is None or holder.workload_id == workload.workload_id:
                return host
        raise ValueError("could not assign a model address")

    def _claim_ingress_host(self, host: str, workload_id: str) -> str:
        normalized = validate_ingress_host(host)
        holder = self.control_plane.find_workload_by_ingress_host(normalized)
        if holder is not None and holder.workload_id != workload_id:
            raise ValueError(f"ingress_host {normalized} is already taken")
        return normalized

    def resolve_workload_reference(
        self, model: str, routed_host: str | None = None, *, user_id: str | None = None, admin: bool = False,
    ) -> tuple[WorkloadSpec, dict]:
        normalized_host = self._normalize_host(routed_host)
        # Only hosts in the model ingress zone route by hostname, so a stored
        # value outside it (e.g. the API's own name) can never take traffic.
        if normalized_host and normalized_host.endswith("." + model_ingress_zone()):
            hosted = self.control_plane.find_workload_by_ingress_host(normalized_host)
            if hosted is not None:
                return hosted, {
                    "matched_by": "ingress_host",
                    "host": normalized_host,
                    "model": model,
                }

        workload = self.control_plane.repository.get_workload(model)
        if workload is not None:
            return workload, {"matched_by": "workload_id", "host": normalized_host, "model": model}

        aliased = self.control_plane.find_workload_by_alias(model)
        if aliased is not None:
            return aliased, {"matched_by": "workload_alias", "host": normalized_host, "model": model}

        named = self._pick_named_workload(model, user_id=user_id, admin=admin)
        if named is not None:
            return named, {"matched_by": "name", "host": normalized_host, "model": model}
        raise ModelNotFoundError(f"unknown model={model}")

    def _pick_named_workload(self, name: str, *, user_id: str | None, admin: bool) -> WorkloadSpec | None:
        """The workload a name means for this caller. Names repeat (everyone
        who deploys Llama 3.1 8B from the dashboard gets the same one), and
        taking the first match sent customers to someone else's private
        model, which then failed the access check. Prefer, in order: the
        caller's own, then shared/public ones, each with a ready deployment
        first, newest first. With none accessible, the first match is
        returned so the access check still answers "unknown model"."""
        candidates = self.control_plane.repository.list_workloads_by_name(name)
        if not candidates:
            return None

        def rank(workload: WorkloadSpec) -> tuple[int, int, float]:
            if admin or (user_id is not None and workload.owner_user_id == user_id):
                access = 0
            elif self._user_can_access_workload(workload, user_id):
                access = 1
            else:
                access = 2
            ready = 0 if self.control_plane.repository.list_ready_deployments(workload.workload_id) else 1
            return access, ready, -(workload.created_at.timestamp() if workload.created_at else 0)

        return min(candidates, key=rank)

    def _track_latency_ema(self, deployment_id: str, latency_ms: float, alpha: float = 0.3) -> None:
        """EMA of recent chat-completion latencies. Alpha=0.3 means a single
        slow sample shifts the score but transient spikes don't dominate."""
        prev = self._deployment_latency_ema.get(deployment_id)
        if prev is None:
            self._deployment_latency_ema[deployment_id] = latency_ms
        else:
            self._deployment_latency_ema[deployment_id] = (alpha * latency_ms) + ((1 - alpha) * prev)

    def _select_healthy_deployments(
        self,
        request: ChatCompletionRequest,
        routed_host: str | None = None,
        *,
        user_id: str | None = None,
        admin: bool = False,
    ) -> tuple[list[DeploymentRecord], dict]:
        """Return all healthy deployments in round-robin order, plus routing metadata."""
        # Externally-hosted models resolve to a synthetic record before any
        # workload lookup: there is no miner, deployment row, or health probe
        # behind them. Everything downstream (billing, streaming, per-model
        # timeouts) treats them like any other deployment because it only ever
        # reads `.endpoint`.
        external = _external_model_upstreams().get((request.model or "").strip().lower())
        if external:
            # Nothing known about it but its address: the generic checks only.
            check_chat_request(request)
            record = DeploymentRecord(
                workload_id=f"external:{request.model}",
                state=DeploymentState.READY,
                ready_instances=1,
                endpoint=external,
            )
            return [record], {
                "matched_by": "external_upstream",
                "model": request.model,
                "host": self._normalize_host(routed_host),
            }
        workload, routing = self.resolve_workload_reference(
            request.model, routed_host=routed_host, user_id=user_id, admin=admin
        )
        # Authorization: a caller may only invoke a workload they own, one shared
        # with them, or a public one. Otherwise report it as an unknown model so
        # a private workload's existence is not enumerable via its id/alias/name.
        if not admin and not self._user_can_access_workload(workload, user_id):
            raise ModelNotFoundError(f"unknown model={request.model}")
        # Before anything reaches (or probes) a backend: a request no model
        # here can serve is answered at once, with the reason.
        check_chat_request(
            request,
            context_limit=model_context_limit(workload),
            auto_tool_choice=model_auto_tool_choice(workload),
        )
        workload_id = workload.workload_id
        candidates = [
            deployment
            for deployment in self.control_plane.list_ready_deployments(workload_id)
            if deployment.endpoint is not None
        ]
        if not candidates:
            self.repository.record_routing_decision(
                {
                    **routing,
                    "workload_id": workload_id,
                    "decision": "rejected",
                    "reason": "no_ready_deployment",
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
            raise self._why_no_replica(workload, request.model, owner_view=admin or _owned_by(workload.owner_user_id, user_id))

        healthy: list[DeploymentRecord] = []
        for deployment in candidates:
            if not self.inference_client.check_deployment_health(deployment):
                self.control_plane.record_deployment_health_failure(
                    deployment.deployment_id,
                    f"deployment endpoint unhealthy: {deployment.endpoint}",
                )
                self.repository.record_routing_decision(
                    {
                        **routing,
                        "workload_id": workload_id,
                        "deployment_id": deployment.deployment_id,
                        "decision": "skipped",
                        "reason": "endpoint_unhealthy",
                        "created_at": datetime.now(UTC).isoformat(),
                    }
                )
                continue
            self.repository.record_routing_decision(
                {
                    **routing,
                    "workload_id": workload_id,
                    "deployment_id": deployment.deployment_id,
                    "decision": "selected",
                    "reason": "ready_and_healthy",
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
            healthy.append(deployment)

        if not healthy:
            self.repository.record_routing_decision(
                {
                    **routing,
                    "workload_id": workload_id,
                    "decision": "rejected",
                    "reason": "no_healthy_deployment",
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
            raise ModelUnavailableError(f"no replica of model={request.model} is answering its health check right now")

        # Latency-aware: sort healthy deployments by EMA latency ascending
        # (faster miners first). Deployments without a latency sample keep
        # their index stable via 0.0 — they get probed first, we learn
        # their latency, then the scheduler sorts them accordingly. After
        # sorting, still rotate to balance load across the top-N.
        healthy.sort(key=lambda d: self._deployment_latency_ema.get(d.deployment_id, 0.0))

        # Round-robin: rotate the (latency-sorted) healthy list so each request starts at a different deployment
        offset = self._round_robin_counter % len(healthy)
        self._round_robin_counter += 1
        ordered = healthy[offset:] + healthy[:offset]

        routing_out = {
            **routing,
            "workload_id": workload_id,
            "selected_deployment_id": ordered[0].deployment_id,
            "selected_hotkey": ordered[0].hotkey,
            "routing_reason": "ready_and_healthy",
            "candidate_count": len(ordered),
        }
        return ordered, routing_out

    _STARTING = frozenset({DeploymentState.PENDING, DeploymentState.SCHEDULED, DeploymentState.PULLING,
                           DeploymentState.STARTING})

    def _why_no_replica(self, workload: WorkloadSpec, model: str, *, owner_view: bool = False) -> NoReadyDeploymentError:
        """Why a known model has nothing to route to, as the error the caller
        acts on: starting (retry shortly), its machine silent or a shared
        model with no replica up (the platform brings one back: retry later),
        or a customer's own model that isn't running (paused or ended:
        retrying won't help until it is resumed or redeployed). Which
        deployment, and why it stopped, only for its owner (`owner_view`):
        someone it is shared with learns just that it isn't running."""
        deployments = self.control_plane.repository.list_deployments_for_workload(workload.workload_id)
        states = {d.state for d in deployments}
        if states & self._STARTING:
            return NoReadyDeploymentError(f"model={model} is starting; it answers once a replica is ready")
        if states & {DeploymentState.READY, DeploymentState.DRAINING}:
            return ModelUnavailableError(f"the machine serving model={model} isn't reporting right now")
        platform_run = (workload.metadata or {}).get("managed_by") == "flux" or not workload.owner_user_id
        if platform_run:
            return ModelUnavailableError(f"no replica of model={model} is running right now")

        def when(d: DeploymentRecord) -> float:
            at = d.updated_at or d.created_at
            if at is None:
                return 0.0
            return (at if at.tzinfo else at.replace(tzinfo=UTC)).timestamp()

        latest = sorted(deployments, key=when, reverse=True)
        paused = next((d for d in latest if d.state == DeploymentState.SUSPENDED), None)
        if not owner_view:
            return ModelNotRunningError(
                f"model={model} isn't running right now; its owner can resume or redeploy it",
                paused=paused is not None,
            )
        if paused is not None:
            why = _short(paused.last_error) or "no requests for a while"
            return ModelNotRunningError(
                f"model={model} is paused ({why}); resume it with POST /platform/deployments/"
                f"{paused.deployment_id}/resume, or from its page in the dashboard",
                deployment_id=paused.deployment_id, paused=True,
            )
        last = latest[0] if latest else None
        why = (f"its last deployment ended: {_short(last.last_error)}" if last is not None and last.last_error
               else "it has no deployment")
        return ModelNotRunningError(
            f"model={model} isn't running ({why}); deploy it again",
            deployment_id=last.deployment_id if last is not None else None,
        )

    def _select_deployment_for_request(
        self,
        request: ChatCompletionRequest,
        routed_host: str | None = None,
    ) -> tuple[DeploymentRecord, dict]:
        """Select a single deployment (backwards compat). Prefers round-robin."""
        candidates, routing = self._select_healthy_deployments(request, routed_host=routed_host)
        return candidates[0], routing

    def _rewrite_model_for_upstream(
        self,
        request: ChatCompletionRequest,
        deployment: DeploymentRecord | None = None,
    ) -> ChatCompletionRequest:
        """Rewrite request.model from workload name to the actual HF model identifier.

        External upstreams are exempt: they have no workload row, and the id the
        caller sent is already the name their server publishes. Resolving them
        here raised NoReadyDeploymentError("unknown model=...") on every call.
        """
        if deployment is not None and self._is_external(deployment):
            return _without_null_tool_choice(request)
        # The deployment was already chosen (by model address or by name), so
        # its workload is the model. Resolving `model` again would ignore the
        # address and fail on a name the caller didn't need to send.
        workload = (
            self.control_plane.repository.get_workload(deployment.workload_id) if deployment is not None else None
        )
        if workload is None:
            workload, _ = self.resolve_workload_reference(request.model)
        request = _without_null_tool_choice(request)
        if workload.runtime and workload.runtime.model_identifier:
            return request.model_copy(update={"model": workload.runtime.model_identifier})
        return request

    def _invoke_upstream_response(
        self,
        deployment: DeploymentRecord,
        request: ChatCompletionRequest,
        *,
        request_id: str,
    ):
        upstream_request = self._rewrite_model_for_upstream(request, deployment)
        return self.inference_client.invoke_chat_completion(deployment, upstream_request, request_id=request_id)

    def _invoke_upstream_stream(
        self,
        deployment: DeploymentRecord,
        request: ChatCompletionRequest,
        *,
        request_id: str,
    ) -> Iterator[str]:
        upstream_request = self._rewrite_model_for_upstream(request, deployment)
        return self.inference_client.stream_chat_completion(deployment, upstream_request, request_id=request_id)

    @staticmethod
    def _is_external(deployment: DeploymentRecord) -> bool:
        """External upstreams have no deployment row, so per-deployment health
        bookkeeping must be skipped -- otherwise the control plane raises
        KeyError on a synthetic id and that masks the REAL upstream error
        behind a 500."""
        return str(getattr(deployment, "workload_id", "") or "").startswith("external:")

    def _handle_upstream_success(self, deployment: DeploymentRecord, routing: dict) -> None:
        if not self._is_external(deployment):
            self.control_plane.clear_deployment_health_failures(deployment.deployment_id)
            with self._canary_lock():
                self._silent_failures().pop(deployment.deployment_id, None)
        self.repository.record_routing_decision(
            {
                **routing,
                "deployment_id": deployment.deployment_id,
                "decision": "completed",
                "reason": "upstream_succeeded",
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    def _silent_failures(self) -> dict[str, int]:
        """deployment id -> requests failed in a row while its health check
        passed."""
        if getattr(self, "_silent_failure_counts", None) is None:
            self._silent_failure_counts = {}
        return self._silent_failure_counts

    def _canary_lock(self):
        if getattr(self, "_canary_state_lock", None) is None:
            self._canary_state_lock = threading.Lock()
            self._canaries_running: set[str] = set()
            self._canary_last_at: dict[str, float] = {}
        return self._canary_state_lock

    def _note_silent_failure(self, deployment: DeploymentRecord) -> None:
        """Count a request the replica failed although its health check
        passed; at CANARY_AFTER_FAILURES in a row, send it a canary."""
        with self._canary_lock():
            failures = self._silent_failures()
            failures[deployment.deployment_id] = count = failures.get(deployment.deployment_id, 0) + 1
            due = (
                count >= CANARY_AFTER_FAILURES
                and deployment.deployment_id not in self._canaries_running
                and perf_counter() - self._canary_last_at.get(deployment.deployment_id, -1e9) >= CANARY_INTERVAL_SECONDS
            )
            if due:
                self._canaries_running.add(deployment.deployment_id)
        if due:
            threading.Thread(target=self._canary_loop, args=(deployment,), daemon=True,
                             name=f"canary-{deployment.deployment_id[:8]}").start()

    def _canary_loop(self, deployment: DeploymentRecord) -> None:
        """Canaries for one deployment, CANARY_INTERVAL_SECONDS apart, until
        one passes (the streak ends) or it is no longer READY (FAILED by
        them, or anything else). Off the request path; never raises."""
        dep_id = deployment.deployment_id
        try:
            for _ in range(20):  # at most ~10 min of canaries, then a new streak starts them again
                with self._canary_lock():
                    self._canary_last_at[dep_id] = perf_counter()
                error = self._run_canary(deployment)
                if error is _BUSY:
                    # At capacity: it can't say, and full isn't failing.
                    self._canary_sleep(CANARY_INTERVAL_SECONDS)
                    continue
                if error is None:
                    self.metrics.increment("inference.canary.passed")
                    with self._canary_lock():
                        self._silent_failures().pop(dep_id, None)
                    return
                self.metrics.increment("inference.canary.failed")
                log.warning("canary failed for deployment %s: %s", dep_id, error)
                record = self.control_plane.record_deployment_health_failure(
                    dep_id, f"its health check passes but a 1-token test request failed: {error}")
                if record.state != DeploymentState.READY:
                    return
                self._canary_sleep(CANARY_INTERVAL_SECONDS)
                current = self.control_plane.repository.get_deployment(dep_id)
                if current is None or current.state != DeploymentState.READY:
                    return
        except Exception:  # noqa: BLE001 - a canary must never take anything else down
            log.exception("canary loop for deployment %s stopped", dep_id)
        finally:
            with self._canary_lock():
                self._canaries_running.discard(dep_id)

    @staticmethod
    def _canary_sleep(seconds: float) -> None:
        import time as _time

        _time.sleep(seconds)

    def _run_canary(self, deployment: DeploymentRecord) -> str | None:
        """One 1-token completion straight to the deployment (no billing, no
        invocation record). None when it answered, else why not."""
        workload = self.control_plane.repository.get_workload(deployment.workload_id)
        model = (workload.runtime.model_identifier if workload is not None and workload.runtime else None) or (
            workload.name if workload is not None else "model")
        probe = ChatCompletionRequest(model=model, messages=[{"role": "user", "content": "Say OK."}], max_tokens=1,
                                      temperature=0.0)
        try:
            self.inference_client.invoke_chat_completion(deployment, probe, timeout=CANARY_TIMEOUT_SECONDS)
        except InferenceBusyError:
            return _BUSY
        except InferenceUpstreamError as exc:
            return str(exc)
        return None

    def _handle_upstream_failure(
        self, deployment: DeploymentRecord, routing: dict, exc: RuntimeError, *, caller: str | None = None,
    ) -> None:
        failure_class = self._classify_inference_error(exc)
        decision = "failed"
        if isinstance(exc, InferenceBusyError):
            # At its limit of requests at once: full, not failing.
            decision = "busy"
            self.metrics.increment("inference.replica_busy")
        elif isinstance(exc, InferenceRequestRejectedError):
            # The model refused the request itself (a 4xx): the caller's
            # fault, never the model's. Counting these let three bad requests
            # from one caller mark a shared model FAILED for everyone.
            decision = "rejected"
            self.metrics.increment("inference.request_rejected")
        elif self._is_external(deployment):
            log.warning("external upstream failed model=%s: %s", routing.get("model"), exc)
            if isinstance(exc, InferenceUpstreamError) and exc.model_healthy is None:
                # Nothing to probe: unreachable means down; any other failure
                # was this request's.
                exc.model_healthy = not isinstance(exc, InferenceConnectionError)
        else:
            # A timeout, a dropped connection or a 5xx counts against the
            # model only if it fails a health probe right now too. A healthy
            # probe means this request failed (one huge completion timing
            # out, say), not the model: counting those let a few long
            # requests mark a shared model FAILED for everyone.
            healthy = not getattr(exc, "model_unreachable", False) and self.inference_client.check_deployment_health(
                deployment
            )
            if isinstance(exc, InferenceUpstreamError):
                exc.model_healthy = healthy
            if healthy:
                decision = "failed_model_healthy"
                self.metrics.increment("inference.failure.model_healthy")
                # It answers its health check yet failed this request: after a
                # few in a row, the gateway's own canary decides (a hung
                # engine, a misconfigured server), never the callers' requests.
                self._note_silent_failure(deployment)
            else:
                self.control_plane.record_deployment_health_failure(deployment.deployment_id, str(exc))
        self.repository.record_routing_decision(
            {
                **routing,
                "deployment_id": deployment.deployment_id,
                "decision": decision,
                "reason": failure_class,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    @staticmethod
    def _worth_another_replica(exc: RuntimeError) -> bool:
        """Whether a failed request should be sent to the next replica. Not
        when the request itself was refused (every replica would refuse it),
        nor when a healthy model ran out of time on it (a long generation:
        another would take as long, after another full wait). Yes when the
        model is down, the connection dropped, or it answered with a 5xx
        (another replica may well serve it)."""
        if isinstance(exc, InferenceRequestRejectedError):
            return False
        if isinstance(exc, InferenceTimeoutError) and getattr(exc, "model_healthy", None) is True:
            return False
        return True

    @staticmethod
    def _classify_inference_error(exc: RuntimeError) -> str:
        if isinstance(exc, InferenceRequestRejectedError):
            return "request_rejected"
        if isinstance(exc, InferenceBusyError):
            return "replica_busy"
        if isinstance(exc, InferenceTimeoutError):
            return "upstream_timeout"
        if isinstance(exc, InferenceConnectionError):
            return "upstream_connection_failure"
        if isinstance(exc, InferenceBadResponseError):
            return "upstream_bad_response"
        return "upstream_failure"

    def _record_usage(self, deployment: DeploymentRecord, *, stream: bool, stream_chunk_count: int) -> None:
        self.control_plane.record_usage(
            UsageRecord(
                deployment_id=deployment.deployment_id,
                workload_id=deployment.workload_id,
                hotkey=deployment.hotkey or "unknown",
                request_count=0 if stream else 1,
                streamed_request_count=1 if stream else 0,
                stream_chunk_count=stream_chunk_count,
                compute_seconds=0.25,
                latency_ms_p95=42.0,
                occupancy_seconds=0.25,
            )
        )

    # Bounds for billable token counts. The miner's self-reported usage is
    # the ONLY usage signal we have, and the miner profits from it (accrual)
    # while the caller pays for it — so it is never trusted raw. Completion
    # is capped by what the caller asked for; prompt by an upper bound
    # derived from the request itself: a text token is never shorter than a
    # character, plus generous allowances for chat-template overhead and
    # multimodal image tokens. Legitimate usage stays under these bounds;
    # a 10^9-token report gets clamped to the request's plausible maximum.
    _BILLED_COMPLETION_TOKENS_CEILING = 131_072
    _BILLED_PROMPT_TOKENS_PER_IMAGE = 16_384
    _BILLED_PROMPT_TOKENS_PER_MESSAGE = 32
    _BILLED_PROMPT_TOKENS_BASE = 256

    def _prompt_token_bound(self, request: ChatCompletionRequest) -> int:
        """Upper bound on plausible prompt tokens, derived purely from the
        request content (no miner input). Also used to bill the prompt when a
        client disconnects before the upstream's usage chunk arrives."""
        chars = 0
        images = 0
        for message in request.messages:
            if isinstance(message.content, str):
                chars += len(message.content)
            else:
                for block in message.content:
                    if block.text:
                        chars += len(block.text)
                    if block.type == "image_url":
                        images += 1
        return (
            chars
            + images * self._BILLED_PROMPT_TOKENS_PER_IMAGE
            + len(request.messages) * self._BILLED_PROMPT_TOKENS_PER_MESSAGE
            + self._BILLED_PROMPT_TOKENS_BASE
        )

    def _completion_token_bound(self, request: ChatCompletionRequest) -> int:
        """Upper bound on plausible completion tokens for this request."""
        completion_bound = self._BILLED_COMPLETION_TOKENS_CEILING
        requested_max = request.max_tokens
        # OpenAI's newer field name, passed through via extra=allow and
        # honored by vLLM — take whichever cap the caller set higher.
        max_completion_tokens = (request.model_extra or {}).get("max_completion_tokens")
        if isinstance(max_completion_tokens, int) and max_completion_tokens > 0:
            requested_max = max(requested_max or 0, max_completion_tokens)
        if requested_max:
            completion_bound = min(requested_max, completion_bound)
        # `n` completions are generated (and reported) for one request: the
        # bound is per completion. Validation keeps n within 1..MAX_N.
        n = (request.model_extra or {}).get("n")
        if isinstance(n, int) and not isinstance(n, bool) and n > 1:
            completion_bound *= min(n, MAX_N)
        return completion_bound

    def _is_private_model(self, deployment: DeploymentRecord) -> bool:
        """A customer's own model, paid for by the hour by its owner (see
        ControlPlaneService.is_private_model): requests to it are not charged
        per token, whoever makes them. Shared catalog models and external
        upstreams (no owner) are."""
        return bool(deployment.owner_user_id) and self.control_plane.is_private_model(deployment)

    def bills_per_token(
        self,
        request: ChatCompletionRequest,
        routed_host: str | None = None,
        *,
        user_id: str | None = None,
        admin: bool = False,
    ) -> bool:
        """Whether this request would be charged per token, i.e. it isn't for a
        private model. For the chat route's up-front balance check, so someone
        a private model is shared with can call it on an empty balance. An
        unknown model counts as per token (the request fails later anyway)."""
        if _external_model_upstreams().get((request.model or "").strip().lower()):
            return True
        try:
            workload, _routing = self.resolve_workload_reference(
                request.model, routed_host=routed_host, user_id=user_id, admin=admin
            )
        except NoReadyDeploymentError:
            return True
        if not admin and not self._user_can_access_workload(workload, user_id):
            return True  # answered exactly as an unknown model, so it isn't enumerable
        ready = self.control_plane.repository.list_ready_deployments(workload.workload_id)
        return not ready or not self._is_private_model(ready[0])

    def is_callers_own_model(
        self, request: ChatCompletionRequest, routed_host: str | None = None, *, user_id: str | None = None,
    ) -> bool:
        """Whether the request is for a private model the caller owns (their
        own GPU, paid by the hour): the per-account limit on /v1 requests in
        progress is for the shared models only."""
        if not user_id or _external_model_upstreams().get((request.model or "").strip().lower()):
            return False
        try:
            workload, _routing = self.resolve_workload_reference(request.model, routed_host=routed_host,
                                                                 user_id=user_id)
        except NoReadyDeploymentError:
            return False
        return (
            workload.owner_user_id == user_id
            and workload.kind == WorkloadKind.INFERENCE
            and metering.is_private_model(user_id, workload.kind, workload.workload_id, workload.metadata)
        )

    def _reserve_inference_budget(
        self, user_id: str, reference_id: str, request: ChatCompletionRequest
    ) -> None:
        """Reserve this request's WORST-CASE cost against the user's available
        balance (balance − other active holds) before dispatch, raising
        InsufficientBalanceForInferenceError if it can't be covered. Together
        with the post-response settle this stops a near-zero balance from fanning
        out into many concurrent ~free completions (each in-flight request must
        fit under the running reservation). Fails OPEN on a DB/holds-table error
        so a migration lag can't 500 all paid inference — the route's balance>0
        gate still applies.
        """
        from greencompute_protocol import inference_cost_cents
        from greencompute_gateway.infrastructure.billing_repository import BillingRepository
        try:
            estimate = inference_cost_cents(
                self._prompt_token_bound(request),
                self._completion_token_bound(request),
                model=request.model,
            )
            reserved = BillingRepository().reserve_inference_hold(user_id, estimate, reference_id)
        except Exception:
            self.metrics.increment("inference.hold.reserve_error")
            return  # fail open — do not block paid inference on a holds-table fault
        if not reserved:
            current = 0
            try:
                current = BillingRepository().get_balance(user_id)
            except Exception:
                pass
            raise InsufficientBalanceForInferenceError(current_cents=current)

    def _release_inference_budget(self, reference_id: str) -> None:
        """Release the in-flight hold once the real charge has settled."""
        from greencompute_gateway.infrastructure.billing_repository import BillingRepository
        try:
            BillingRepository().release_inference_hold(reference_id)
        except Exception:
            self.metrics.increment("inference.hold.release_failed")

    def _clamp_reported_usage(
        self,
        request: ChatCompletionRequest,
        prompt_tokens: int,
        completion_tokens: int,
        deployment: DeploymentRecord | None = None,
    ) -> tuple[int, int]:
        """Clamp miner-reported token counts to what this request could
        plausibly have produced, before any money moves. Returns the
        (billable_prompt_tokens, billable_completion_tokens) pair used for
        the user debit, the miner accrual, and the demand signal — so an
        inflated report can neither drain the caller nor pay the miner.
        Clamps are flagged (metric + log) so a consistently-inflating miner
        shows up in ops."""
        reported_prompt = max(int(prompt_tokens or 0), 0)
        reported_completion = max(int(completion_tokens or 0), 0)

        prompt_bound = self._prompt_token_bound(request)
        completion_bound = self._completion_token_bound(request)

        billed_prompt = min(reported_prompt, prompt_bound)
        billed_completion = min(reported_completion, completion_bound)
        if billed_prompt < reported_prompt or billed_completion < reported_completion:
            self.metrics.increment("inference.usage.clamped")
            log.warning(
                "Implausible miner-reported usage clamped: model=%s hotkey=%s "
                "prompt %d→%d (bound %d) completion %d→%d (bound %d)",
                request.model,
                deployment.hotkey if deployment else None,
                reported_prompt,
                billed_prompt,
                prompt_bound,
                reported_completion,
                billed_completion,
                completion_bound,
            )
        return billed_prompt, billed_completion

    def _charge_inference_tokens(
        self,
        *,
        user_id: str,
        reference_id: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        deployment: DeploymentRecord | None = None,
    ) -> None:
        """Debit a user's balance for one chat-completion call + record a
        per-miner accrual row.

        The accrual table is **reporting-only** — it does not create a
        liability. Miners earn from TAO emissions via the subnet's weight
        snapshot (publish_weight_snapshot). When the validator's
        weights_from_capacity_audit is on, that snapshot is
        capacity_audit.incentive (verified GPUs at list price; on-demand GPUs
        counted while online x probe pass rate), and the report's
        `incentive.in_use` says whether it was. `cents_earned` is never read
        by the validator and does not feed weights. The `cents_earned` column is
        kept so a future miner dashboard can show "you served N requests
        worth ~$X equivalent this week." If you later want to run direct
        fiat payouts, a separate batch job signs transactions with the
        treasury wallet and reads these rows.

        Uses the shared `inference_cost_cents` helper so the UI's estimate
        matches the actual charge. We DRAIN the user's balance to zero via
        `debit_user_to_floor` (never raises, never goes negative) instead of
        the old all-or-nothing debit that took NOTHING when the balance
        couldn't cover the full cost — that gave the user "keep your cent AND
        get the request free". Now the remaining balance is always captured and
        the pre-flight `<=0` gate blocks the NEXT request. A shortfall (the
        single overdrawn request) is recorded as a metric, not swallowed
        silently. By the time we get here the response has already been yielded,
        so we never raise.
        """
        from greencompute_protocol import inference_cost_cents
        from greencompute_gateway.infrastructure.billing_repository import (
            BillingRepository,
        )

        if deployment is not None and self._is_private_model(deployment):
            # The owner pays for a private model by the hour, whoever calls it
            # (control-plane meter_usage): no per-token charge or accrual. The
            # request is still recorded (invocation, usage, demand stats).
            self.metrics.increment("inference.private_model.not_charged")
            return
        cents = inference_cost_cents(prompt_tokens, completion_tokens, model=model)
        billing = BillingRepository()
        try:
            result = billing.debit_user_to_floor(
                user_id=user_id,
                amount_cents=cents,
                kind="inference",
                reference_id=reference_id,
                description=(
                    f"Inference {model}: "
                    f"{prompt_tokens} in + {completion_tokens} out tokens"
                ),
            )
        except Exception:
            self.metrics.increment("inference.debit.failed")
            return
        if result.get("shortfall_cents", 0) > 0:
            # The user couldn't fully cover this one request; we drained what
            # they had. The pre-flight gate blocks subsequent requests.
            self.metrics.increment("inference.debit.shortfall")

        # Debit succeeded → accrue the miner's cut. Accrual captures the
        # full revenue for now; a payout split and on-chain transfer are not
        # done here.
        if deployment and deployment.hotkey:
            try:
                billing.accrue_miner_payout(
                    hotkey=deployment.hotkey,
                    deployment_id=deployment.deployment_id,
                    workload_id=deployment.workload_id,
                    request_id=reference_id,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cents_earned=cents,
                )
                self.metrics.increment("inference.accrual.recorded")
            except Exception:
                self.metrics.increment("inference.accrual.failed")

        # Demand tick is recorded by the caller (invoke_chat_completion /
        # stream_chat_completion) so admin + anonymous invocations also
        # contribute the signal Flux needs.

    def _record_invocation(
        self,
        deployment: DeploymentRecord,
        request: ChatCompletionRequest,
        *,
        routing: dict,
        request_id: str,
        api_key_id: str | None,
        stream: bool,
        started: float,
        status: str,
        error_class: str | None = None,
    ) -> None:
        self.control_plane.record_invocation(
            InvocationRecord(
                request_id=request_id,
                deployment_id=deployment.deployment_id,
                workload_id=deployment.workload_id,
                hotkey=deployment.hotkey or "unknown",
                model=request.model,
                api_key_id=api_key_id,
                routed_host=routing.get("host"),
                resolution_basis=routing.get("matched_by"),
                routing_reason=routing.get("routing_reason"),
                stream=stream,
                status=status,
                error_class=error_class,
                latency_ms=(perf_counter() - started) * 1000.0,
                message_count=len(request.messages),
                created_at=datetime.now(UTC),
            )
        )

    @staticmethod
    def _normalize_host(host: str | None) -> str | None:
        if not isinstance(host, str):
            return None
        stripped = host.strip().lower()
        if not stripped:
            return None
        parsed = urlsplit(f"//{stripped}")
        return parsed.hostname or stripped

    def _user_can_access_workload(self, workload: WorkloadSpec, user_id: str | None) -> bool:
        if workload.public:
            return True
        if _owned_by(workload.owner_user_id, user_id):
            return True
        if user_id is None:
            return False
        shares = self.repository.list_workload_shares(workload.workload_id)
        return any(share.shared_with_user_id == user_id for share in shares)


service = GatewayService()
