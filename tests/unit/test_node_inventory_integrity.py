"""node_inventory is the on-demand evidence the validator's capacity audit
reads, so what lands in it must be the reporting miner's own, current record:

- placing or releasing work on one machine doesn't refresh the timestamps of
  the hotkey's other machines (a silent machine stays stale);
- a hotkey can't take a node_id another hotkey reported recently;
- a report dated ahead of now is stamped now, so it can't keep a silent
  machine looking alive."""
from datetime import UTC, datetime, timedelta

import pytest

from greencompute_control_plane.application.services import ControlPlaneService
from greencompute_control_plane.config import settings
from greencompute_control_plane.infrastructure.repository import ControlPlaneRepository
from greencompute_persistence.orm import NodeInventoryORM
from greencompute_persistence import session_scope
from greencompute_protocol import CapacityUpdate, Heartbeat, NodeCapability, DeploymentRecord


@pytest.fixture
def cp():
    repo = ControlPlaneRepository(database_url="sqlite+pysqlite:///:memory:", bootstrap=True)
    return ControlPlaneService(repository=repo)


def _report(hotkey, node_id, seen, gpus=8, free=8):
    return CapacityUpdate(hotkey=hotkey, observed_at=seen, nodes=[NodeCapability(
        hotkey=hotkey, node_id=node_id, gpu_model="rtx4090", gpu_count=gpus, available_gpus=free,
        vram_gb_per_gpu=24, cpu_cores=64, memory_gb=256, observed_at=seen,
    )])


def _inventory(cp, node_id):
    with session_scope(cp.repository.session_factory) as session:
        row = session.get(NodeInventoryORM, node_id)
        return row.hotkey, row.observed_at.replace(tzinfo=None), dict(row.payload)


def test_adjusting_one_machine_leaves_the_others_timestamps_alone(cp):
    now = datetime.now(UTC)
    cp.repository.upsert_capacity(_report("5TestOp", "box-a", now - timedelta(minutes=14)))
    cp.repository.upsert_capacity(_report("5TestOp", "box-b", now))
    _, a_seen, a_payload = _inventory(cp, "box-a")
    _, _, b_payload = _inventory(cp, "box-b")

    cp.repository.adjust_node_capacity("5TestOp", "box-b", -1)

    _, a_seen_after, a_payload_after = _inventory(cp, "box-a")
    assert a_seen_after == a_seen
    assert a_payload_after["observed_at"] == a_payload["observed_at"]
    assert a_payload_after["available_gpus"] == a_payload["available_gpus"]
    _, _, b_payload_after = _inventory(cp, "box-b")
    assert b_payload_after["available_gpus"] == b_payload["available_gpus"] - 1
    # box-a goes stale on its own schedule, whatever lands on box-b.
    later = now + timedelta(minutes=2)
    node_a = next(n for n in cp.repository.list_nodes() if n.node_id == "box-a")
    assert cp._is_node_stale(node_a, now=later)


def test_adjusting_stays_within_the_schema(cp):
    now = datetime.now(UTC)
    cp.repository.upsert_capacity(_report("5TestOp", "box-a", now, gpus=2, free=1))
    cp.repository.adjust_node_capacity("5TestOp", "box-a", -5)
    assert _inventory(cp, "box-a")[2]["available_gpus"] == 0
    cp.repository.adjust_node_capacity("5TestOp", "box-a", +9)
    assert _inventory(cp, "box-a")[2]["available_gpus"] == 2
    assert [n.available_gpus for n in cp.repository.list_nodes()] == [2]


def test_a_hotkey_cannot_take_a_node_another_reported_recently(cp):
    now = datetime.now(UTC)
    cp.repository.upsert_capacity(_report("5TestA", "node-a", now, gpus=4, free=4))
    cp.repository.upsert_capacity(_report("5TestB", "node-a", now, gpus=8, free=8))
    nodes = cp.repository.list_nodes()
    assert [(n.node_id, n.hotkey, n.gpu_count) for n in nodes] == [("node-a", "5TestA", 4)]


def test_a_silent_owners_node_can_be_taken_over(cp):
    now = datetime.now(UTC)
    old = now - timedelta(seconds=settings.node_inventory_timeout_seconds + 60)
    cp.repository.upsert_capacity(_report("5TestA", "node-a", old, gpus=4, free=4))
    cp.repository.upsert_capacity(_report("5TestB", "node-a", now, gpus=8, free=8))
    nodes = cp.repository.list_nodes()
    assert [(n.node_id, n.hotkey) for n in nodes] == [("node-a", "5TestB")]


def test_a_report_dated_ahead_doesnt_keep_a_silent_machine_alive(cp):
    now = datetime.now(UTC)
    ahead = now + timedelta(days=365)
    cp.record_heartbeat(Heartbeat(hotkey="5TestA", healthy=True, observed_at=ahead))
    cp.update_capacity(_report("5TestA", "node-a", ahead))
    assert cp.repository.get_heartbeat("5TestA").observed_at.replace(tzinfo=UTC) <= datetime.now(UTC)

    later = now + timedelta(days=30)
    node = next(n for n in cp.repository.list_nodes() if n.node_id == "node-a")
    assert cp._is_node_stale(node, now=later)
    dep = DeploymentRecord(workload_id="w1", hotkey="5TestA", node_id="node-a")
    assert cp._box_silent(dep, later)


def test_a_report_dated_in_the_past_is_kept(cp):
    past = datetime.now(UTC) - timedelta(minutes=5)
    cp.record_heartbeat(Heartbeat(hotkey="5TestA", healthy=True, observed_at=past))
    seen = cp.repository.get_heartbeat("5TestA").observed_at
    assert seen.replace(tzinfo=UTC) == past
