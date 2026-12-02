"""The site notice: a switch and a text staff set, shown on the website
while it is on."""
import json

from tests.unit.test_network_report import call, env  # noqa: F401  (the app, an admin key and a clean database)

from greencompute_gateway.application import site_notice


def test_nothing_is_shown_until_staff_switch_it_on(env):
    status, body = call("GET", "/platform/notice")
    assert status == 200 and body == {"enabled": False, "text": ""}
    assert call.last_headers.get("access-control-allow-origin") == "*"
    # Staff see the wording that is ready to go.
    status, body = call("GET", "/platform/admin/notice", key="gk_admin")
    assert status == 200 and body["enabled"] is False and body["text"] == site_notice.DEFAULT_TEXT
    assert "re-onboarding GPU providers" in body["text"] and body["max_length"] == 400

    status, body = call("PUT", "/platform/admin/notice", {"enabled": True}, key="gk_admin")
    assert status == 200 and body["enabled"] is True and body["updated_at"]
    assert call("GET", "/platform/notice")[1] == {"enabled": True, "text": site_notice.DEFAULT_TEXT}

    # The wording can be changed; it is kept on one line.
    status, body = call("PUT", "/platform/admin/notice", {"text": "  More GPUs\n arrive   on Friday. "},
                        key="gk_admin")
    assert status == 200 and body["text"] == "More GPUs arrive on Friday."
    assert call("GET", "/platform/notice")[1] == {"enabled": True, "text": "More GPUs arrive on Friday."}

    # Off: the public gets no text at all, and the wording is kept for next time.
    call("PUT", "/platform/admin/notice", {"enabled": False}, key="gk_admin")
    assert call("GET", "/platform/notice")[1] == {"enabled": False, "text": ""}
    assert call("GET", "/platform/admin/notice", key="gk_admin")[1]["text"] == "More GPUs arrive on Friday."


def test_only_staff_change_it_and_bad_values_are_refused(env):
    assert call("GET", "/platform/admin/notice")[0] == 401
    assert call("PUT", "/platform/admin/notice", {"enabled": True})[0] == 401
    for bad in ({"enabled": "yes"}, {"text": ""}, {"text": "   "}, {"text": "x" * 401}, {"text": 5},
                {"colour": "red"}):
        assert call("PUT", "/platform/admin/notice", bad, key="gk_admin")[0] == 400, bad
    assert call("GET", "/platform/notice")[1] == {"enabled": False, "text": ""}
    # In the public spec; the staff routes are not.
    from greencompute_gateway.main import app

    app.openapi_schema = None
    paths = app.openapi()["paths"]
    app.openapi_schema = None
    assert "/platform/notice" in paths and "/platform/admin/notice" not in paths
    assert json.dumps(paths["/platform/notice"])


def _users(sf):
    from datetime import UTC, datetime

    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import UserORM

    now = datetime(2026, 12, 1, tzinfo=UTC)
    people = [
        ("u1", "ann", "Ann@Example.io", {}),                 # written to
        ("u2", "bob", "bob@mail.example.io", {}),            # written to
        ("u3", "ann2", "ann@example.io", {}),                # the same address again: once
        ("u4", "deleted-u4", "gone@example.io", {}),         # deleted (old marker)
        ("u5", "eve", "eve@example.io", {"deleted_at": "2026-11-01"}),   # deleted
        ("u6", "wal", "", {}),                               # a wallet-only account
        ("u7", "t1", "t1@test.com", {}),                     # our own test accounts
        ("u8", "t2", "t2@example.com", {}),
        ("u9", "t3", "t3@green-compute.invalid", {}),
    ]
    with session_scope(sf) as s:
        for user_id, username, email, meta in people:
            s.add(UserORM(user_id=user_id, username=username, email=email or None, display_name=username.title(),
                          profile_metadata=meta, balance_credits=0, created_at=now))


def test_the_notice_is_emailed_once_to_every_real_account(env, monkeypatch):
    import time

    _users(env.sf)
    # The fixture's own two accounts have x.io addresses: they count too.
    people = site_notice.recipients(env.sf)
    assert [p["email"] for p in people if p["user_id"].startswith("u")] == ["Ann@Example.io", "bob@mail.example.io"]
    total = len(people)

    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    posted = []
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or ("sent", None))

    status, body = call("GET", "/platform/admin/notice/email", key="gk_admin")
    assert status == 200 and body["recipients"] == total and body["last"] is None and body["configured"] is True

    # A test goes only to an account's own address.
    assert call("POST", "/platform/admin/notice/email", {"test_to": "stranger@nowhere.io"}, key="gk_admin")[0] == 400
    status, body = call("POST", "/platform/admin/notice/email", {"test_to": "ann@example.io"}, key="gk_admin")
    assert status == 200 and body == {"sent": True, "reason": None}
    assert posted[-1]["to"] == "Ann@Example.io" and posted[-1]["type"] == "site_notice"
    assert posted[-1]["text"] == site_notice.DEFAULT_TEXT and posted[-1]["subject"] == site_notice.EMAIL_SUBJECT
    posted.clear()

    def finished():
        for _ in range(200):
            last = site_notice.email_status(env.sf)["last"]
            if last and last["finished_at"]:
                return last
            time.sleep(0.01)
        raise AssertionError("the send did not finish")

    status, started = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 200 and started["total"] == total and "sent_ids" not in started
    last = finished()
    assert (last["sent"], last["failed"], last["total"]) == (total, 0, total)
    assert sorted(e["to"] for e in posted) == sorted(p["email"] for p in people)
    assert len({e["event_id"] for e in posted}) == total  # one event per account
    assert all(e["event_id"].startswith(f"site_notice:{started['campaign_id']}:") for e in posted)

    # The same text again this week is refused unless asked for on purpose.
    posted.clear()
    status, body = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 400 and "already emailed" in body["error"]["message"] and posted == []
    # A new text is a new send.
    call("PUT", "/platform/admin/notice", {"text": "More GPUs arrive on Friday."}, key="gk_admin")
    status, second = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 200 and second["campaign_id"] != started["campaign_id"]
    finished()
    assert {e["text"] for e in posted} == {"More GPUs arrive on Friday."} and len(posted) == total


def test_a_send_that_stopped_part_way_is_carried_on_not_started_over(env, monkeypatch):
    import time

    _users(env.sf)
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    people = site_notice.recipients(env.sf)
    # As if the gateway restarted after the first account was written to.
    site_notice._save_state(env.sf, {
        "campaign_id": "abc", "text": site_notice.DEFAULT_TEXT, "subject": site_notice.EMAIL_SUBJECT, "by": None,
        "started_at": "2026-12-01T10:00:00+00:00", "finished_at": None, "total": len(people), "sent": 1,
        "failed": 0, "sent_ids": [people[0]["user_id"]]})
    posted = []
    # One address can't be delivered: it is tried twice (the second time under a new
    # event id), counted as failed, and the rest still go.
    monkeypatch.setattr(site_notice.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or (
        ("failed", "validation_error") if event["to"] == people[-1]["email"] else ("sent", None)))
    status, carried = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 200 and carried["campaign_id"] == "abc"
    for _ in range(200):
        last = site_notice.email_status(env.sf)["last"]
        if last["finished_at"]:
            break
        time.sleep(0.01)
    assert people[0]["email"] not in [e["to"] for e in posted]  # not written to twice
    assert (last["sent"], last["failed"]) == (len(people) - 1, 1)
    # Carried on, so it is the campaign's second round: its ids are fresh.
    tries = [e["event_id"] for e in posted if e["to"] == people[-1]["email"]]
    assert tries == [f"site_notice:abc:{people[-1]['user_id']}:r2", f"site_notice:abc:{people[-1]['user_id']}:r2:2"]
    assert last["paused"] is None and last["round"] == 2


def test_a_try_the_website_never_answered_is_repeated_safely(monkeypatch):
    """No answer: the same event id again, so a first try that did get
    through makes the second a duplicate, which counts as delivered."""
    monkeypatch.setattr(site_notice.time, "sleep", lambda _seconds: None)
    state = {"campaign_id": "abc", "subject": "s", "text": "t"}
    person = {"user_id": "u1", "email": "a@b.io", "name": None}
    for answers, delivered, ids in (
        ([None, "duplicate"], True, ["site_notice:abc:u1", "site_notice:abc:u1"]),
        ([None, None], False, ["site_notice:abc:u1", "site_notice:abc:u1"]),
        (["failed", "sent"], True, ["site_notice:abc:u1", "site_notice:abc:u1:2"]),
        (["sent"], True, ["site_notice:abc:u1"]),
    ):
        seen, queue = [], list(answers)
        monkeypatch.setattr(site_notice, "_post",
                            lambda event: seen.append(event["event_id"]) or (queue.pop(0), "why"))
        assert site_notice._deliver(state, person)[0] is delivered and seen == ids


def test_a_full_mail_quota_pauses_the_send_and_the_rest_go_out_later(env, monkeypatch):
    """What happened on 1 December 2026: the mail service took the first
    emails and then refused every one. The send must stop there, say why,
    and later reach only the accounts that are still without it."""
    import time

    from datetime import UTC, datetime

    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import UserORM

    with session_scope(env.sf) as s:
        for i in range(30):
            s.add(UserORM(user_id=f"q{i:02d}", username=f"q{i:02d}", email=f"q{i:02d}@mail.example.io",
                          display_name=f"Q{i}", profile_metadata={}, balance_credits=0,
                          created_at=datetime(2026, 12, 1, 0, i, tzinfo=UTC)))
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    monkeypatch.setattr(site_notice.time, "sleep", lambda _seconds: None)
    people = site_notice.recipients(env.sf)
    total, quota, posted = len(people), {"left": 12}, []

    def post(event):
        posted.append(event)
        if quota["left"] <= 0:
            return "failed", "daily_quota_exceeded"
        quota["left"] -= 1
        return "sent", None

    monkeypatch.setattr(site_notice, "_post", post)

    def wait():
        for _ in range(300):
            last = site_notice.email_status(env.sf)["last"]
            if last and last["finished_at"]:
                return last
            time.sleep(0.01)
        raise AssertionError("the send did not stop")

    assert call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")[0] == 200
    last = wait()
    # Twelve went out; after five refusals in a row it stopped instead of failing its way through the rest.
    assert (last["sent"], last["failed"], last["paused"]) == (12, total - 12, "daily_quota_exceeded")
    assert len({e["to"] for e in posted}) == 12 + site_notice.FAILURES_IN_A_ROW_BEFORE_PAUSE

    # The quota is back: started again, it carries on with only those still without it.
    quota["left"], first_round = 10_000, list(posted)
    posted.clear()
    status, carried = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 200 and carried["campaign_id"] == last["campaign_id"] and carried["round"] == 2
    last = wait()
    assert (last["sent"], last["failed"], last["paused"]) == (total, 0, None)
    reached_before = {e["to"] for e in first_round[:12]}
    assert len(posted) == total - 12 and not ({e["to"] for e in posted} & reached_before)
    assert all(e["event_id"].endswith(":r2") for e in posted)  # fresh ids: the refused ones were used up
    # Everyone has it now: the same text again is refused.
    assert call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")[0] == 400


def test_the_email_routes_are_staff_only_and_need_the_mail_secret(env, monkeypatch):
    assert call("GET", "/platform/admin/notice/email")[0] == 401
    assert call("POST", "/platform/admin/notice/email", {"send": True})[0] == 401
    monkeypatch.delenv("GREENCOMPUTE_PROVISION_SECRET", raising=False)
    status, body = call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert status == 400 and "isn't configured" in body["error"]["message"]
    assert call("POST", "/platform/admin/notice/email", {}, key="gk_admin")[0] == 400


def test_a_send_can_be_limited_to_so_many_accounts_a_run(env, monkeypatch):
    """With a daily quota at the mail service, a send takes only part of it:
    so many accounts now, the rest in later runs, nobody twice."""
    import time

    _users(env.sf)
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    posted = []
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or ("sent", None))
    total = len(site_notice.recipients(env.sf))
    assert total >= 4

    def run(body):
        status, _ = call("POST", "/platform/admin/notice/email", body, key="gk_admin")
        assert status == 200
        for _ in range(300):
            last = site_notice.email_status(env.sf)["last"]
            if last["finished_at"]:
                return last
            time.sleep(0.01)
        raise AssertionError("the send did not stop")

    last = run({"send": True, "limit": 2})
    assert (last["sent"], last["failed"], len(posted)) == (2, total - 2, 2)
    last = run({"send": True, "limit": 1})
    assert (last["sent"], len(posted)) == (3, 3)
    last = run({"send": True})
    assert (last["sent"], last["failed"], len(posted)) == (total, 0, total)
    assert len({e["to"] for e in posted}) == total  # nobody twice
    for bad in (0, -1, "ten", True, 1.5):
        assert call("POST", "/platform/admin/notice/email", {"send": True, "limit": bad}, key="gk_admin")[0] == 400, bad


def test_what_is_left_goes_out_in_daily_batches(env, monkeypatch):
    """So many accounts a day, a day apart, until everyone has it: a send
    never takes the mail service's whole daily quota. The batches stop when
    the notice is switched off."""
    import time

    from datetime import UTC, datetime, timedelta

    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import UserORM

    with session_scope(env.sf) as s:
        for i in range(12):
            s.add(UserORM(user_id=f"d{i:02d}", username=f"d{i:02d}", email=f"d{i:02d}@mail.example.io",
                          display_name=f"D{i}", profile_metadata={}, balance_credits=0,
                          created_at=datetime(2026, 12, 1, 0, i, tzinfo=UTC)))
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    posted = []
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or ("sent", None))
    call("PUT", "/platform/admin/notice", {"enabled": True}, key="gk_admin")
    total = len(site_notice.recipients(env.sf))

    def wait():
        for _ in range(300):
            last = site_notice.email_status(env.sf)["last"]
            if last and last["finished_at"] and not site_notice._running.locked():
                return last
            time.sleep(0.01)
        raise AssertionError("the send did not stop")

    # No send yet: there is nothing to carry on.
    assert call("POST", "/platform/admin/notice/email", {"daily": 5}, key="gk_admin")[0] == 400
    # A first send by hand reaches four accounts.
    call("POST", "/platform/admin/notice/email", {"send": True, "limit": 4}, key="gk_admin")
    first = wait()
    finished = datetime.fromisoformat(first["finished_at"])
    status, body = call("POST", "/platform/admin/notice/email", {"daily": 5}, key="gk_admin")
    assert status == 200 and body["last"]["daily_limit"] == 5
    due = datetime.fromisoformat(body["last"]["next_batch_at"])
    assert due - finished == timedelta(hours=24)  # a day after the last send, never the same day

    # Not due yet: nothing goes out.
    assert site_notice.run_due_batch(env.sf, now=due - timedelta(minutes=1)) is False and len(posted) == 4
    # Due: five more, and the next batch is a day later.
    assert site_notice.run_due_batch(env.sf, now=due) is True
    last = wait()
    assert (last["sent"], len(posted)) == (9, 9) and last["next_batch_at"] is not None
    # The following days: until everyone has it, then the batches end by themselves.
    days = 0
    while site_notice.email_status(env.sf)["last"]["next_batch_at"]:
        due = datetime.fromisoformat(site_notice.email_status(env.sf)["last"]["next_batch_at"])
        assert site_notice.run_due_batch(env.sf, now=due) is True
        wait()
        days += 1
        assert days < 10
    last = site_notice.email_status(env.sf)["last"]
    assert (last["sent"], last["failed"], len(posted)) == (total, 0, total)
    assert len({e["to"] for e in posted}) == total  # nobody twice
    assert site_notice.run_due_batch(env.sf, now=datetime.now(UTC) + timedelta(days=30)) is False

    # A bad number is refused; null stops the batches.
    for bad in (0, -3, "many", True, 2.5):
        assert call("POST", "/platform/admin/notice/email", {"daily": bad}, key="gk_admin")[0] == 400, bad
    assert call("POST", "/platform/admin/notice/email", {"daily": None}, key="gk_admin")[1]["last"]["daily_limit"] is None


def test_daily_batches_stop_when_the_notice_comes_down(env, monkeypatch):
    import time

    from datetime import UTC, datetime, timedelta

    _users(env.sf)
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    posted = []
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or ("sent", None))
    call("PUT", "/platform/admin/notice", {"enabled": True}, key="gk_admin")
    call("POST", "/platform/admin/notice/email", {"send": True, "limit": 1}, key="gk_admin")
    for _ in range(300):
        last = site_notice.email_status(env.sf)["last"]
        if last["finished_at"] and not site_notice._running.locked():
            break
        time.sleep(0.01)
    call("POST", "/platform/admin/notice/email", {"daily": 1}, key="gk_admin")
    later = datetime.now(UTC) + timedelta(days=2)
    # The notice is switched off: the batch that was due does not go, and none is planned any more.
    call("PUT", "/platform/admin/notice", {"enabled": False}, key="gk_admin")
    assert site_notice.run_due_batch(env.sf, now=later) is False and len(posted) == 1
    last = site_notice.email_status(env.sf)["last"]
    assert last["daily_limit"] is None and last["next_batch_at"] is None


def test_a_send_is_for_the_accounts_there_were_when_it_started(env, monkeypatch):
    """What happened on 2 December 2026: 41 accounts were opened the evening
    after the send began (mostly test accounts), and the daily batches would
    have written to them days later. A send, and its batches, stay with the
    accounts that existed when it started."""
    import time

    from datetime import UTC, datetime, timedelta

    from greencompute_persistence import session_scope
    from greencompute_persistence.orm import UserORM

    _users(env.sf)
    monkeypatch.setenv("GREENCOMPUTE_PROVISION_SECRET", "s3cret")
    monkeypatch.setattr(site_notice, "SECONDS_BETWEEN_EMAILS", 0)
    posted = []
    monkeypatch.setattr(site_notice, "_post", lambda event: posted.append(event) or ("sent", None))
    call("PUT", "/platform/admin/notice", {"enabled": True}, key="gk_admin")
    before = len(site_notice.recipients(env.sf))

    def wait():
        for _ in range(300):
            last = site_notice.email_status(env.sf)["last"]
            if last["finished_at"] and not site_notice._running.locked():
                return last
            time.sleep(0.01)
        raise AssertionError("the send did not stop")

    call("POST", "/platform/admin/notice/email", {"send": True, "limit": 1}, key="gk_admin")
    wait()
    # Accounts opened after the send started.
    with session_scope(env.sf) as s:
        for i in range(5):
            s.add(UserORM(user_id=f"late{i}", username=f"late{i}", email=f"late{i}@mail.example.io",
                          display_name=f"Late{i}", profile_metadata={}, balance_credits=0,
                          created_at=datetime.now(UTC) + timedelta(seconds=5)))
    status = site_notice.email_status(env.sf)
    assert status["recipients"] == before + 5          # they are accounts now
    assert status["last"]["total"] == before           # but not part of this send
    call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    last = wait()
    assert (last["sent"], last["failed"], last["total"], len(posted)) == (before, 0, before, before)
    assert not [e for e in posted if e["to"].startswith("late")]
    # A new text is a new send, and that one is for everyone there is by then.
    call("PUT", "/platform/admin/notice", {"text": "Capacity is back."}, key="gk_admin")
    posted.clear()
    time.sleep(0.01)
    with session_scope(env.sf) as s:
        for row in s.query(UserORM).filter(UserORM.user_id.like("late%")).all():
            row.created_at = datetime.now(UTC) - timedelta(minutes=1)
    call("POST", "/platform/admin/notice/email", {"send": True}, key="gk_admin")
    assert wait()["total"] == before + 5 and len(posted) == before + 5
