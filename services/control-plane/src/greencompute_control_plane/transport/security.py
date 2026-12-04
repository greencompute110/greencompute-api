from __future__ import annotations

from fastapi import HTTPException, status

from greencompute_persistence import CredentialStore, get_metrics_store, key_expired
from greencompute_control_plane.application.services import service
from greencompute_control_plane.config import settings
from greencompute_protocol import MemoryReplayStore, SignedRequest, verify_payload, verify_payload_hotkey



credential_store = CredentialStore(
    engine=service.repository.engine,
    session_factory=service.repository.session_factory,
)
metrics = get_metrics_store("greencompute-control-plane")
replay_store = MemoryReplayStore()


def caller_is_admin(authorization: str | None, x_api_key: str | None) -> bool:
    """For public routes that show admins more. Never raises, and an anonymous
    or ordinary caller isn't counted as an auth failure."""
    secret = x_api_key if isinstance(x_api_key, str) else None
    if not secret and isinstance(authorization, str) and authorization.lower().startswith("bearer "):
        secret = authorization[7:].strip()
    if not secret:
        return False
    api_key = credential_store.get_api_key_by_secret(secret)
    return bool(api_key and api_key.admin and not key_expired(api_key))


def require_admin_api_key(authorization: str | None, x_api_key: str | None) -> None:
    if not isinstance(x_api_key, str):
        x_api_key = None
    if not isinstance(authorization, str):
        authorization = None
    secret = x_api_key
    if secret is None and authorization and authorization.lower().startswith("bearer "):
        secret = authorization[7:].strip()
    if not secret:
        metrics.increment("auth.failure.missing_admin_key")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing admin api key")
    api_key = credential_store.get_api_key_by_secret(secret)
    if api_key is None:
        metrics.increment("auth.failure.invalid_admin_key")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid admin api key")
    if key_expired(api_key):
        metrics.increment("auth.failure.expired_admin_key")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="expired admin api key")
    if not api_key.admin:
        metrics.increment("auth.failure.non_admin_key")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="admin api key required")
    metrics.increment("auth.success.admin")


def require_miner_request(
    expected_hotkey: str,
    payload_bytes: bytes,
    x_miner_hotkey: str | None,
    x_miner_signature: str | None,
    x_miner_nonce: str | None,
    x_miner_timestamp: str | int | None,
    *,
    allow_unregistered: bool = False,
    registration_secret: str | None = None,
    x_miner_auth_mode: str | None = None,
) -> None:
    """Check a /miner/v1/* request: the hotkey's signature, then (when
    whitelist_enabled) the whitelist.

    Miner access is permissioned: with whitelist_enabled on (the default),
    only hotkeys the subnet operator adds (validator POST
    /validator/v1/whitelist) may call /miner/v1/*, so only machines they
    report enter node_inventory, the on-demand evidence the capacity audit
    reads. What each miner committed and what was verified is published per
    epoch at GET /validator/v1/capacity-audit.
    """
    if not isinstance(x_miner_hotkey, str):
        x_miner_hotkey = None
    if not x_miner_hotkey:
        metrics.increment("auth.failure.missing_miner_header")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing miner hotkey header")
    if x_miner_hotkey != expected_hotkey:
        metrics.increment("auth.failure.miner_hotkey_mismatch")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="miner hotkey mismatch")
    if not isinstance(x_miner_signature, str) or not x_miner_signature:
        metrics.increment("auth.failure.missing_miner_signature")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing miner signature")
    if not isinstance(x_miner_nonce, str) or not x_miner_nonce:
        metrics.increment("auth.failure.missing_miner_nonce")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing miner nonce")
    try:
        timestamp = int(x_miner_timestamp) if x_miner_timestamp is not None else None
    except (TypeError, ValueError) as exc:
        metrics.increment("auth.failure.invalid_miner_timestamp")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid miner timestamp") from exc
    if timestamp is None:
        metrics.increment("auth.failure.missing_miner_timestamp")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing miner timestamp")

    auth_mode = x_miner_auth_mode or "hmac"
    if auth_mode != "hotkey" and not settings.miner_hmac_auth_enabled:
        # The caller picks the mode, so a shared-secret sign-in must not be a
        # way round the hotkey: whoever knows (or guesses) a miner's secret
        # would be that miner. Refused before the secret is even looked up.
        metrics.increment("auth.failure.miner_shared_secret_off")
        print(f"[AUTH REJECT] hotkey={expected_hotkey} auth_mode={auth_mode} reason=shared_secret_sign_in_is_off",
              flush=True)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="miner requests must be signed with the miner hotkey (X-Miner-Auth-Mode: hotkey)",
        )
    signed = SignedRequest(
        actor_id=expected_hotkey,
        nonce=x_miner_nonce,
        timestamp=timestamp,
        signature=x_miner_signature,
        auth_mode=auth_mode,
    )

    if auth_mode == "hotkey":
        # sr25519 signature by the miner hotkey (substrateinterface Keypair
        # default) over the raw body, nonce and timestamp; no shared secret.
        result = verify_payload_hotkey(signed, payload_bytes, replay_store)
    else:
        # HMAC verification — needs shared secret from DB or registration
        miner = service.repository.get_miner(expected_hotkey)
        if not allow_unregistered and miner is None:
            metrics.increment("auth.failure.unknown_miner")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unknown miner")
        secret = registration_secret if allow_unregistered else (miner.auth_secret if miner is not None else None)
        if not secret:
            metrics.increment("auth.failure.missing_miner_secret")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing miner secret")
        result = verify_payload(secret, signed, payload_bytes, replay_store)

    if not result.valid:
        metrics.increment(f"auth.failure.miner_{result.reason or 'invalid'}")
        # Concise audit log — body bytes are NOT logged because they may
        # carry secrets (auth_secret, payout addresses). Re-add temporarily
        # only when actively debugging signature canonicalization drift.
        print(
            f"[AUTH FAIL] hotkey={expected_hotkey} auth_mode={auth_mode} "
            f"reason={result.reason!r} body_len={len(payload_bytes)}",
            flush=True,
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=result.reason or "invalid miner signature")

    if settings.whitelist_enabled and not service.repository.is_hotkey_whitelisted(expected_hotkey):
        metrics.increment("auth.failure.miner_not_whitelisted")
        print(f"[AUTH REJECT] hotkey={expected_hotkey} reason=not_whitelisted", flush=True)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="hotkey not whitelisted")

    metrics.increment("auth.success.miner")
