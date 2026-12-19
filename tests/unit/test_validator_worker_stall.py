"""The validator's worker runs its blocking work off the event loop, and a
watchdog ends the process when that work, or the loop, stops moving."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from greencompute_validator import main


@pytest.fixture(autouse=True)
def _clean_state():
    main._worker_state["busy_since"] = None
    main._worker_state["loop_beat"] = time.monotonic()
    yield
    main._worker_state["busy_since"] = None
    main._worker_state["loop_beat"] = time.monotonic()


def test_blocking_work_does_not_stop_the_event_loop():
    release = threading.Event()
    seen: dict[str, object] = {}

    def blocked_call():
        release.wait(5)
        return "done"

    async def scenario():
        work = asyncio.create_task(main._off_loop(blocked_call))
        ticks = 0
        for _ in range(20):
            await asyncio.sleep(0.01)
            ticks += 1
        seen["ticks_while_blocked"] = ticks
        seen["busy_while_blocked"] = main.worker_busy_seconds()
        release.set()
        seen["result"] = await work
        seen["busy_after"] = main.worker_busy_seconds()

    asyncio.run(scenario())
    assert seen["ticks_while_blocked"] == 20
    assert seen["busy_while_blocked"] > 0.1
    assert seen["result"] == "done"
    assert seen["busy_after"] == 0.0


def test_stall_clock_stops_when_the_work_raises():
    def failing():
        raise RuntimeError("chain unreachable")

    async def scenario():
        with pytest.raises(RuntimeError):
            await main._off_loop(failing)

    asyncio.run(scenario())
    assert main.worker_busy_seconds() == 0.0


def test_verdict_names_stuck_work_and_a_silent_loop():
    now = time.monotonic()
    main._worker_state["loop_beat"] = now
    assert main.stall_verdict(60.0, now) is None

    main._worker_state["busy_since"] = now - 61
    assert "worker work has not returned" in main.stall_verdict(60.0, now)
    main._worker_state["busy_since"] = now - 59
    assert main.stall_verdict(60.0, now) is None

    main._worker_state["busy_since"] = None
    main._worker_state["loop_beat"] = now - 61
    assert "event loop has not run" in main.stall_verdict(60.0, now)

    # 0 switches the watchdog off.
    main._worker_state["busy_since"] = now - 10_000
    assert main.stall_verdict(0.0, now) is None


def test_watchdog_ends_the_process_when_work_never_returns(monkeypatch):
    codes: list[int] = []
    monkeypatch.setattr(main, "_exit_process", codes.append)
    monkeypatch.setattr(main.logging, "shutdown", lambda: None)
    main._worker_state["busy_since"] = time.monotonic() - 5
    stop = threading.Event()
    watchdog = threading.Thread(target=main._stall_watchdog, args=(0.2, stop), daemon=True)
    watchdog.start()
    watchdog.join(3)
    stop.set()
    assert codes == [70]


def test_watchdog_stays_quiet_while_things_move(monkeypatch):
    codes: list[int] = []
    monkeypatch.setattr(main, "_exit_process", codes.append)
    stop = threading.Event()
    watchdog = threading.Thread(target=main._stall_watchdog, args=(0.4, stop), daemon=True)
    watchdog.start()
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        main._worker_state["loop_beat"] = time.monotonic()
        time.sleep(0.05)
    stop.set()
    watchdog.join(2)
    assert codes == []


def test_loop_heartbeat_keeps_the_clock_fresh():
    async def scenario():
        main._worker_state["loop_beat"] = time.monotonic() - 100
        beat = asyncio.create_task(main._loop_heartbeat())
        await asyncio.sleep(0.05)
        beat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await beat

    asyncio.run(scenario())
    assert main.loop_silent_seconds() < 5
