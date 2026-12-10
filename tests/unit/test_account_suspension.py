"""Suspending an account: its keys and wallets are refused until staff lift
it; staff only; the account is emailed once when asked."""
from eth_keys import keys

from tests.unit.test_wallet_sign_in import (  # noqa: F401  (the app and a clean database)
    PROVISION,
    call,
    challenge,
    env,
    evm_sign,
    sign_in_evm,
    verify,
)

ADMIN = "admin-key-for-tests"


def _admin(monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_ADMIN_API_KEY", ADMIN)


def _set_email(env, user_id, email):
    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import UserORM

    with session_scope(env.sf) as s:
        s.get(UserORM, user_id).email = email


def test_a_suspended_accounts_key_is_refused_until_the_suspension_is_lifted(env, monkeypatch):
    _admin(monkeypatch)
    account = sign_in_evm()
    key, uid = account["api_key"], account["user_id"]
    assert call("GET", "/platform/billing/balance", key=key)[0] == 200

    status, out = call("POST", f"/platform/admin/users/{uid}/suspend", {"reason": "abuse"}, key=ADMIN)
    assert status == 200 and out["suspended"] and out["changed"] and out["suspended_reason"] == "abuse"
    status, body = call("GET", "/platform/billing/balance", key=key)
    assert status == 403 and body["error"]["code"] == "account_suspended"
    assert "support@green-compute.com" in body["error"]["message"]

    status, out = call("POST", f"/platform/admin/users/{uid}/unsuspend", key=ADMIN)
    assert status == 200 and not out["suspended"] and out["changed"]
    assert call("GET", "/platform/billing/balance", key=key)[0] == 200


def test_a_suspended_accounts_wallet_cant_sign_in_and_others_can(env, monkeypatch):
    _admin(monkeypatch)
    uid = sign_in_evm()["user_id"]
    assert call("POST", f"/platform/admin/users/{uid}/suspend", key=ADMIN)[0] == 200
    ch = challenge(keys.PrivateKey(bytes.fromhex("31" * 32)).public_key.to_checksum_address())
    status, body = verify(ch["nonce"], evm_sign(ch["message"]))
    assert status == 403 and body["error"]["code"] == "account_suspended"
    other = keys.PrivateKey(bytes.fromhex("32" * 32))
    assert sign_in_evm(other)["account_created"] is True


def test_only_staff_suspend_and_an_unknown_account_is_404(env, monkeypatch):
    _admin(monkeypatch)
    account = sign_in_evm()
    status, _ = call("POST", f"/platform/admin/users/{account['user_id']}/suspend", key=account["api_key"])
    assert status == 403
    assert call("GET", "/platform/billing/balance", key=account["api_key"])[0] == 200
    assert call("POST", "/platform/admin/users/no-such-user/suspend", key=ADMIN)[0] == 404
    assert call("POST", "/platform/admin/users/no-such-user/unsuspend", key=ADMIN)[0] == 404


def _mail(monkeypatch, answers):
    """Stand in for the website: each send takes the next answer."""
    sent = []

    def email_user_now(_sf, user_id, kind, _fields):
        sent.append((user_id, kind))
        return answers.pop(0) if answers else (True, None)

    monkeypatch.setattr("greencompute_gateway.infrastructure.notify_website.email_user_now", email_user_now)
    return sent


def test_the_account_is_emailed_once_when_asked_and_never_at_a_test_address(env, monkeypatch):
    _admin(monkeypatch)
    sent = _mail(monkeypatch, [])
    uid = sign_in_evm()["user_id"]
    _set_email(env, uid, "ada@mail.green-compute.com")
    status, out = call("POST", f"/platform/admin/users/{uid}/suspend", {"notify": True}, key=ADMIN)
    assert status == 200 and out["emailed"] is True and out["emailed_at"] and out["email_error"] is None
    assert sent == [(uid, "account_suspended")]
    # Already suspended and told: nothing changes and nobody is written to again.
    status, again = call("POST", f"/platform/admin/users/{uid}/suspend", {"notify": True, "reason": "x"}, key=ADMIN)
    assert status == 200 and again["changed"] is False and again["emailed"] is False
    assert again["suspended_at"] == out["suspended_at"] and again["emailed_at"] == out["emailed_at"]
    assert len(sent) == 1

    other = sign_in_evm(keys.PrivateKey(bytes.fromhex("33" * 32)))["user_id"]
    _set_email(env, other, "someone@example.com")
    status, out = call("POST", f"/platform/admin/users/{other}/suspend", {"notify": True}, key=ADMIN)
    assert status == 200 and out["suspended"] and out["emailed"] is False and len(sent) == 1
    # Without "notify" nobody is written to.
    third = sign_in_evm(keys.PrivateKey(bytes.fromhex("34" * 32)))["user_id"]
    _set_email(env, third, "bob@mail.green-compute.com")
    assert call("POST", f"/platform/admin/users/{third}/suspend", key=ADMIN)[1]["emailed"] is False
    assert len(sent) == 1


def test_an_email_the_mail_service_refused_can_be_asked_for_again(env, monkeypatch):
    _admin(monkeypatch)
    sent = _mail(monkeypatch, [(False, "daily_quota_exceeded")])
    uid = sign_in_evm()["user_id"]
    _set_email(env, uid, "ada@mail.green-compute.com")
    status, out = call("POST", f"/platform/admin/users/{uid}/suspend", {"notify": True}, key=ADMIN)
    assert status == 200 and out["suspended"] and out["emailed"] is False
    assert out["email_error"] == "daily_quota_exceeded" and out["emailed_at"] is None
    status, again = call("POST", f"/platform/admin/users/{uid}/suspend", {"notify": True}, key=ADMIN)
    assert status == 200 and again["changed"] is False and again["emailed"] is True and again["emailed_at"]
    assert len(sent) == 2
    # Lifting it and suspending again is a new suspension, with its own email.
    call("POST", f"/platform/admin/users/{uid}/unsuspend", key=ADMIN)
    assert call("POST", f"/platform/admin/users/{uid}/suspend", {"notify": True}, key=ADMIN)[1]["emailed"] is True
    assert len(sent) == 3


def test_a_suspended_accounts_website_session_ends(env, monkeypatch):
    from greencompute_gateway.application import wallet_auth

    _admin(monkeypatch)
    account = sign_in_evm()
    wallet = {"user_id": account["user_id"], "chain": "evm",
              "address": keys.PrivateKey(bytes.fromhex("31" * 32)).public_key.to_checksum_address()}
    assert wallet_auth.website_session_ok(env.sf, **wallet) is True
    call("POST", f"/platform/admin/users/{account['user_id']}/suspend", key=ADMIN)
    assert wallet_auth.website_session_ok(env.sf, **wallet) is False


def test_the_staff_account_list_shows_who_is_suspended(env, monkeypatch):
    _admin(monkeypatch)
    uid = sign_in_evm()["user_id"]
    other = sign_in_evm(keys.PrivateKey(bytes.fromhex("35" * 32)))["user_id"]
    call("POST", f"/platform/admin/users/{uid}/suspend", {"reason": "abuse"}, key=ADMIN)
    status, users = call("GET", "/platform/users", key=ADMIN)
    assert status == 200
    by_id = {u["user_id"]: u for u in users}
    assert by_id[uid]["suspended_at"] and by_id[uid]["suspended_reason"] == "abuse"
    assert by_id[other]["suspended_at"] is None


def test_an_admin_key_is_never_refused_as_suspended(env, monkeypatch):
    from greencompute_gateway.application import account_suspension
    from greencompute_gateway.transport import security

    class Key:
        user_id, admin = "u-admin", True

    monkeypatch.setattr(account_suspension, "is_suspended", lambda sf, uid: True)
    security._refuse_suspended(Key())  # no error


def test_a_failed_read_of_the_list_keeps_the_last_one_and_refuses_nobody_new(env, monkeypatch):
    from greencompute_gateway.application import account_suspension

    _admin(monkeypatch)
    bad, good = sign_in_evm(), sign_in_evm(keys.PrivateKey(bytes.fromhex("33" * 32)))
    assert call("POST", f"/platform/admin/users/{bad['user_id']}/suspend", key=ADMIN)[0] == 200
    assert call("GET", "/platform/billing/balance", key=bad["api_key"])[0] == 403

    def broken(_factory):
        raise RuntimeError("database away")

    monkeypatch.setattr(account_suspension, "session_scope", broken)
    account_suspension.forget()
    assert call("GET", "/platform/billing/balance", key=bad["api_key"])[0] == 403
    assert call("GET", "/platform/billing/balance", key=good["api_key"])[0] == 200
