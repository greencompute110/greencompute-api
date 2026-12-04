"""What the validator can check a capacity commitment against: the evidence
side of domain/capacity.py, read from the database.

- GPUs on demand: the machines that report to the network. A machine counts
  while it is LISTED, by the network report's own rule (the gateway's
  `network_report.machines`): it reported within the report setting
  `listed_within_days` (30 by default) and staff didn't leave it out. A test
  keeps `listed_machines` in step with the gateway's.
  Whose it is: the provider staff assigned it to (`node_farmers`), when that
  provider has a miner hotkey (`farmers.hotkey`); otherwise the hotkey the
  machine reports under (an operator hotkey), when it is whitelisted. So
  every listed GPU that reports under a whitelisted hotkey belongs to
  exactly one miner.
  A machine's GPU model and count are what its node agent declares (its
  GREENCOMPUTE_GPU_MODEL and GREENCOMPUTE_GPU_COUNT settings, greencompute-node),
  sent in reports signed with the miner hotkey. The validator does not measure
  them. What it observes is whether the machine keeps reporting (online) and
  the inference canaries on machines that serve catalog models.
- GPUs under contract: the provider's contracts that are active today
  (started, not ended, not archived) and name GPUs, plus the GPUs staff set on
  the provider (`terms.contract_gpus`). Staff enter both from the signed
  contract; nothing measures them, and they count without a probe.

The validator and the gateway are separate services, so the gateway's
package isn't imported here: the tables are read directly.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from greencompute_persistence import session_scope
from greencompute_persistence.orm import (
    ContractORM,
    FarmerORM,
    KeyValueStateORM,
    MinerWhitelistORM,
    NodeFarmerORM,
    NodeInventoryORM,
)
from greencompute_validator.domain.capacity import HOURS_PER_MONTH, gpu_key

REPORT_SETTINGS_KEY = "report:settings"  # the gateway's network report settings
DEFAULT_LISTED_WITHIN_DAYS = 30
# How far ahead of our clock a machine's own report time may be and still be believed.
CLOCK_AHEAD_SECONDS = 300


def _aware(dt: datetime | None) -> datetime | None:
    return dt if dt is None or dt.tzinfo else dt.replace(tzinfo=UTC)


def listed_within_days(session) -> int:
    """The report's setting; its default when it isn't set or isn't sane."""
    row = session.get(KeyValueStateORM, REPORT_SETTINGS_KEY)
    try:
        days = json.loads(row.value).get("listed_within_days") if row is not None and row.value else None
    except (ValueError, AttributeError):
        days = None
    if isinstance(days, int) and not isinstance(days, bool) and 1 <= days <= 3650:
        return days
    return DEFAULT_LISTED_WITHIN_DAYS


def listed_machines(session, *, now: datetime | None = None) -> list[dict]:
    """The machines the network report lists: {node_id, hotkey, gpu_model,
    gpu_count, farmer_id, observed_at (when it last reported)}."""
    now = now or datetime.now(UTC)
    within = timedelta(days=listed_within_days(session))
    owners = {r.node_id: r for r in session.scalars(select(NodeFarmerORM)).all()}
    out = []
    for node_id, hotkey, payload, observed_at in session.execute(
        select(NodeInventoryORM.node_id, NodeInventoryORM.hotkey, NodeInventoryORM.payload,
               NodeInventoryORM.observed_at)
    ).all():
        payload = payload if isinstance(payload, dict) else {}
        seen = _aware(observed_at)
        owner = owners.get(node_id)
        if seen is None or now - seen > within or (owner is not None and owner.hidden):
            continue
        out.append({
            "node_id": node_id,
            "hotkey": hotkey,
            "gpu_model": gpu_key(payload.get("gpu_model")),
            "gpu_count": int(payload.get("gpu_count") or 0),
            "farmer_id": owner.farmer_id if owner is not None else None,
            "observed_at": seen,
        })
    out.sort(key=lambda m: m["node_id"])
    return out


def _add(into: dict[str, dict[str, int]], hotkey: str, model: str, count: int) -> None:
    if count > 0:
        by_model = into.setdefault(hotkey, {})
        by_model[model] = by_model.get(model, 0) + count


def load_evidence(session_factory, *, now: datetime | None = None, whitelist_enabled: bool = True,
                  online_within_seconds: float = 900.0) -> dict:
    """Everything `audit_capacity` and `incentive` need from the database:
    `{"providers": {hotkey: public label}, "operators": {hotkey},
      "od": {hotkey: {model: GPUs}}, "ct": {hotkey: {model: GPUs}},
      "contract_rates": {model: cents per GPU-hour},
      "online_od": {hotkey: {model: GPUs}}, "online_known": bool,
      "reporters": {hotkey: [hotkeys its listed machines report under]}}`.
    A contract rate is what the active contracts for a model pay, all of
    them together (their monthly value over their GPUs and the hours in a
    month): the audit has one price per model, whoever the provider is.
    `online_od` is the part of `od` on machines that reported within
    `online_within_seconds`: the weights count those alone. `online_known`
    is false when machines are listed and not one of them reported in that
    time, which is the control plane having been away, not every machine
    at once. The time a machine reported is the one it sent, by its own
    clock: one that is ahead of ours by more than `CLOCK_AHEAD_SECONDS` is
    not believed, and that machine is not online (else a machine could
    date one report years ahead and stay online for ever)."""
    now = now or datetime.now(UTC)
    today = now.astimezone(UTC).date()
    with session_scope(session_factory) as session:
        farmers = {f.farmer_id: f for f in session.scalars(select(FarmerORM)).all()}
        hotkey_of = {fid: f.hotkey for fid, f in farmers.items() if f.hotkey}
        providers = {f.hotkey: f.public_label for f in farmers.values() if f.hotkey}
        whitelist = {h for h in session.scalars(select(MinerWhitelistORM.hotkey)).all()}

        od: dict[str, dict[str, int]] = {}
        online_od: dict[str, dict[str, int]] = {}
        reporters: dict[str, set[str]] = {}
        fresh = timedelta(seconds=online_within_seconds)
        ahead = timedelta(seconds=CLOCK_AHEAD_SECONDS)
        listed = any_online = False
        operators: set[str] = set()
        for machine in listed_machines(session, now=now):
            owner = hotkey_of.get(machine["farmer_id"])
            if owner is None:
                # Not a provider's with a hotkey: it is the operator's it
                # reports under, if that hotkey is one of ours.
                if whitelist_enabled and machine["hotkey"] not in whitelist:
                    continue
                owner = machine["hotkey"]
                operators.add(owner)
            _add(od, owner, machine["gpu_model"], machine["gpu_count"])
            reporters.setdefault(owner, set()).add(machine["hotkey"])
            listed = True
            if -ahead <= now - machine["observed_at"] <= fresh:
                any_online = True
                _add(online_od, owner, machine["gpu_model"], machine["gpu_count"])

        ct: dict[str, dict[str, int]] = {}
        monthly: dict[str, list[int]] = {}  # model -> [cents a month, GPUs] of contracts that say their value
        for row in session.scalars(select(ContractORM).where(ContractORM.gpu_count > 0)).all():
            owner = hotkey_of.get(row.farmer_id)
            if owner is None or not row.gpu_model or not row.running_on(today):
                continue
            model = gpu_key(row.gpu_model)
            _add(ct, owner, model, int(row.gpu_count))
            if row.monthly_cents and row.monthly_cents > 0:
                totals = monthly.setdefault(model, [0, 0])
                totals[0] += int(row.monthly_cents)
                totals[1] += int(row.gpu_count)
        # A contract miner's GPUs under contract, as staff set them on the
        # provider (`terms.contract_gpus`): the bare metal it keeps for the
        # platform's contract customers. The contracts above that it serves
        # run on those GPUs, so per model it has the larger of the two, never
        # their sum.
        for farmer in farmers.values():
            if not farmer.hotkey or farmer.archived_at is not None:
                continue
            gpus = (farmer.terms or {}).get("contract_gpus") if isinstance(farmer.terms, dict) else None
            for model, n in (gpus.items() if isinstance(gpus, dict) else ()):
                if isinstance(n, int) and not isinstance(n, bool) and n > 0 and gpu_key(str(model)):
                    held = ct.setdefault(farmer.hotkey, {})
                    held[gpu_key(str(model))] = max(held.get(gpu_key(str(model)), 0), n)
    contract_rates = {model: cents / gpus / HOURS_PER_MONTH for model, (cents, gpus) in monthly.items() if gpus > 0}
    return {"providers": providers, "operators": operators, "od": od, "ct": ct, "contract_rates": contract_rates,
            "online_od": online_od, "online_known": any_online or not listed,
            "reporters": {owner: sorted(hotkeys) for owner, hotkeys in reporters.items()}}
