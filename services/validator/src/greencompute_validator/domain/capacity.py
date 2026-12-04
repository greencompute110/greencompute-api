"""GPU capacity written on chain, and its audit.

Many of the network's GPUs are under private contract between a GPU
provider (a "farmer") and Green Compute, so they are not visible from
outside. Since 1 December 2026 each provider has a miner hotkey of its own
on the subnet (a "proxy miner": it stands for that provider's GPUs). That
hotkey writes what it has on chain, the owner validator audits what was
written against what it can check, and publishes the result, on chain and in
its signed audit report, for the other validators to read.

Three formats, shared with the miner's commit tool and the independent
auditor (greencompute-node, greencompute-audit). Change one only with them.

1. A miner's commitment: one Raw field of the Commitments pallet, ASCII, at
   most 128 bytes:

       gc1;od=<model>:<n>[,<model>:<n>...];ct=<model>:<n>[,...]

   `od` is GPUs on demand (machines connected to the network), `ct` GPUs
   under private contract. Either may be absent, one must be there, od comes
   first. A model is lowercase letters and digits, 2 to 16 of them ("RTX
   4090" is "rtx4090"); n is 1 to 99999 with no leading zero; models are in
   alphabetical order within a section and never repeated; no spaces.
   Further `key=value` sections may follow, only after ours, with a key of
   lowercase letters, digits and "_"; they are ignored (room to grow). No
   empty section, no trailing ";". Only this canonical form is a
   commitment. A text that starts with `gc1;` and breaks any of this states
   no capacity: it is never read in part.
   Which of a hotkey's fields is its commitment: the first one that is
   printable ASCII and starts with `gc1;`. If that one is broken, the hotkey
   has no commitment, whatever its other fields say.

2. The validator's result on chain: its commitment keeps field 1, the
   SHA256 of the full audit report, and gains a Raw text field:

       gca1;e=<epoch id>;b=<block the commitments were read at>;<uid>=<code>:<verified GPUs>[;...]

   codes: `ok` (everything committed is verified), `ov` (more committed than
   the evidence shows), `nc` (no commitment). Miners are named by uid, in
   uid order. Two kinds of miner can't be in that list and are only in the
   report: one whose hotkey isn't registered (it has no uid), and one whose
   verdict is "unlinked" (there is no code for it). Longer than 128 bytes,
   the text continues in a third field: the first part ends with the `;` it
   was cut at, so the two fields read one after the other are the whole
   text. Longer than that, the short form
   `gca1;e=…;b=…;n=<miners>;ok=<count>;ov=<count>;nc=<count>` is written:
   n is every miner in the report, the three counts are the verdicts ok,
   over and no_commitment (unlinked miners are in n alone).

3. `capacity_audit`, inside the audit report (so it is hashed, signed and
   anchored with the rest): see `audit_capacity`. The independent auditor
   (greencompute-audit, audit/capacity.py) recomputes it from the report's
   own figures and rejects a report that differs, so its rules are this
   module's: one price per model for both kinds, shares and weights as
   plain unrounded divisions, a verdict of "unlinked" for any commitment
   whose miner has no provider. tests/unit/test_capacity_commitments.py
   runs that auditor's code on this module's output.

4. `capacity_audit.incentive`, the weights that follow the audit: see
   `incentive`. It is a section of its own, added on 4 December 2026, so
   that everything in 3 reads as it always did (an auditor that doesn't
   know it ignores it). The rule, the same for every miner:

       value = list price x GPUs counted
       on demand: GPUs counted = verified GPUs on machines that are online,
                  x the share of the epoch's probes the miner passed
                  x `on_demand_factor` (a validator setting, default 1;
                  published in `incentive.rules`)
       contract:  GPUs counted = verified GPUs (the contracts on file)
       weight = value / everybody's value

   A miner under private contract has no machine a validator can probe:
   its GPUs are taken from the contracts on file, and count as they are.
   Staff enter those contracts from the signed contract; nothing measures
   them, they are not probed and have no online check, and the records are
   not published. An outside auditor can check that the rule was applied to
   the counts in the report, not the counts themselves. A miner on demand is paid for standing ready, so a machine that
   stopped reporting counts for nothing, and failed probes take their
   share away. A miner nobody probed this epoch (none of its GPUs runs a
   catalog model, all of them rented for example) loses nothing: probes
   only ever take away. Its on-demand GPUs then rest on its machines' own
   inventory reports, sent as signed miner requests, and on those machines
   having reported within the online window; no probe checks them. Whether
   a miner was probed can be read from the report's `probes` list. A probe
   is recorded under the hotkey the machine reports under (the hotkey it
   was meant for; the gateway picks which replica answers), so a miner's
   probes are those of the hotkeys its
   machines report under (`reports_as`), which is its own unless an
   operator runs its machines. A probe the validator could not put to
   the miner (no key, its own gateway unreachable, the model still
   loading) is void and counts for nobody. A canary is sent by model name
   through the gateway, which picks the replica, so a probe credited to a
   hotkey may have been answered by another miner serving the same model.

What can be checked from outside: every gc1 commitment
(Commitments.CommitmentOf, this netuid, at `capacity_audit.block`); the
report's SHA256, field 1 of the validator hotkey's own CommitmentOf as of the
epoch it was written (overwritten each epoch, so past ones need an archive
node); the report's signature; and all the arithmetic (verified = the smaller
of committed and evidence, values, weights), which greencompute-audit
recomputes. What cannot: the evidence itself. GPUs on demand are the counts
the machines' node agents declare. GPUs under contract are the contracts and
provider terms staff enter from the signed contract; nothing measures them.
Probe outcomes are the validator's own observations (the prompt and response
SHA256 are published). A hotkey the validator holds no evidence for (not a
provider, not an operator) has no verified GPUs, so its weight is 0.

Everything here is pure: no chain, no database. The chain reader is
domain/chain.py (`read_commitments`), the evidence is
infrastructure/capacity_evidence.py.
"""
from __future__ import annotations

import math
import re
from datetime import UTC, datetime

COMMITMENT_PREFIX = "gc1;"
SUMMARY_PREFIX = "gca1;"
# The Commitments pallet's Raw fields hold at most this many bytes each.
MAX_FIELD_BYTES = 128
MAX_COUNT = 99_999
KINDS = ("od", "ct")
# Average hours in a month: a contract's monthly value as an hourly rate.
HOURS_PER_MONTH = 730

_MODEL = re.compile(r"[a-z0-9]{2,16}")
_COUNT = re.compile(r"[1-9][0-9]{0,4}")
_KEY = re.compile(r"[a-z0-9_]+")
_SUMMARY_ENTRY = re.compile(r"(\d+)=(ok|ov|nc):(\d+)")
# The code on chain for each verdict. "unlinked" has none: such a miner is
# in the report, and not in the per-uid list on chain.
_CODES = {"ok": "ok", "over": "ov", "no_commitment": "nc"}


class CommitmentError(ValueError):
    """Capacity that can't be written as a commitment; the message says why."""


def gpu_key(model: str | None) -> str:
    """A GPU model as it is written everywhere: "RTX 4090" -> "rtx4090".
    The gateway's `_gpu_key`, kept the same by a test."""
    return re.sub(r"[^a-z0-9]", "", (model or "").lower()) or "unknown"


# --- a miner's commitment (gc1) ------------------------------------------------------


def _section(kind: str, counts: dict[str, int] | None) -> str | None:
    clean: dict[str, int] = {}
    for model, count in (counts or {}).items():
        key = gpu_key(model)
        if not _MODEL.fullmatch(key):
            raise CommitmentError(f"{model!r} can't be written as a model: 2 to 16 letters and digits")
        if isinstance(count, bool) or not isinstance(count, int):
            raise CommitmentError(f"{kind} {model}: the count must be a whole number")
        if count == 0:
            continue
        if not 1 <= count <= MAX_COUNT:
            raise CommitmentError(f"{kind} {model}: the count must be 1 to {MAX_COUNT}")
        if key in clean:
            raise CommitmentError(f"{kind}: {key} is there twice")
        clean[key] = count
    if not clean:
        return None
    return f"{kind}=" + ",".join(f"{model}:{clean[model]}" for model in sorted(clean))


def encode_commitment(od: dict[str, int] | None = None, ct: dict[str, int] | None = None) -> str:
    """The commitment for these GPUs on demand and under contract. Model
    names are normalised; a count of 0 is left out."""
    sections = [s for s in (_section("od", od), _section("ct", ct)) if s]
    if not sections:
        raise CommitmentError("a commitment needs at least one GPU, on demand or under contract")
    text = COMMITMENT_PREFIX + ";".join(sections)
    if len(text.encode("ascii")) > MAX_FIELD_BYTES:
        raise CommitmentError(f"the commitment is {len(text)} bytes; at most {MAX_FIELD_BYTES} fit on chain")
    return text


def _parse_counts(value: str) -> dict[str, int] | None:
    counts: dict[str, int] = {}
    last = ""
    for item in value.split(","):
        model, sep, count = item.partition(":")
        if not sep or not _MODEL.fullmatch(model) or not _COUNT.fullmatch(count):
            return None
        if model <= last:  # alphabetical, never twice
            return None
        counts[model] = int(count)
        last = model
    return counts


def parse_commitment(data: str | bytes | None) -> dict | None:
    """`{"version": 1, "od": {model: n}, "ct": {model: n}}`, or None when
    this isn't a capacity commitment in its canonical form."""
    if isinstance(data, (bytes, bytearray)):
        if len(data) > MAX_FIELD_BYTES:
            return None
        try:
            text = bytes(data).decode("ascii")
        except UnicodeDecodeError:
            return None
    elif isinstance(data, str):
        text = data
        if not text.isascii() or len(text) > MAX_FIELD_BYTES:
            return None
    else:
        return None
    if not text.startswith(COMMITMENT_PREFIX):
        return None
    out: dict = {"version": 1, "od": {}, "ct": {}}
    expected = list(KINDS)  # od, then ct; after them only sections we don't know
    seen_any = False
    for section in text[len(COMMITMENT_PREFIX):].split(";"):
        key, sep, value = section.partition("=")
        if not sep or not _KEY.fullmatch(key):
            return None
        if key in KINDS:
            if key not in expected:
                return None  # twice, or ct before od
            del expected[: expected.index(key) + 1]
            counts = _parse_counts(value)
            if counts is None:
                return None
            out[key] = counts
            seen_any = True
        else:
            if not seen_any:
                return None  # sections we don't know only come after ours
            expected = []
    return out if seen_any else None


# --- the fields of a commitment as the chain returns them -----------------------------


def _as_bytes(payload) -> bytes | None:
    if payload is None:
        return None
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        if payload.startswith("0x"):
            try:
                return bytes.fromhex(payload[2:])
            except ValueError:
                return None
        return payload.encode("utf-8", "replace")
    if isinstance(payload, (list, tuple)):
        if all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in payload):
            return bytes(payload)
        if len(payload) == 1:
            return _as_bytes(payload[0])
    return None


def decode_fields(info) -> list[bytes]:
    """The fields of a `CommitmentOf` value's `info`, each as its bytes, in
    order. Clients decode them differently (a list of `{"Raw32": "0x…"}`, the
    same nested once more, payloads as tuples of numbers): all are read; a
    field that holds nothing readable is skipped."""
    fields = info.get("fields") if isinstance(info, dict) else info
    out: list[bytes] = []

    def walk(item) -> None:
        if isinstance(item, dict):
            for payload in item.values():
                data = _as_bytes(payload)
                if data is not None:
                    out.append(data)
        elif isinstance(item, (list, tuple)):
            for sub in item:
                walk(sub)

    walk(fields)
    return out


def capacity_text(fields: list[bytes]) -> str | None:
    """The field that is a hotkey's capacity commitment, as written: the
    first one that is printable ASCII and starts with `gc1;`, whether or not
    it then keeps to the format."""
    for field in fields or []:
        try:
            text = bytes(field).decode("ascii")
        except (UnicodeDecodeError, TypeError, ValueError):
            continue
        if text.isprintable() and text.startswith(COMMITMENT_PREFIX):
            return text
    return None


def commitment_in(fields: list[bytes]) -> tuple[str, dict] | None:
    """A hotkey's capacity commitment among its fields: (its text, parsed).
    None when it has none, or when the one it has breaks the format (it
    then states no capacity; a later field doesn't stand in for it)."""
    text = capacity_text(fields)
    parsed = parse_commitment(text) if text is not None else None
    return (text, parsed) if parsed is not None else None


# --- the validator's result on chain (gca1) --------------------------------------------


def build_summary(epoch_id: str, block: int, miners: list[dict]) -> list[str]:
    """The audit's result as text for the validator's commitment: one field,
    or two when it is long (read one after the other they are the whole
    text), or the short form when even two are not enough."""
    head = f"{SUMMARY_PREFIX}e={epoch_id};b={int(block)}"
    named = sorted((m for m in miners if _listed_by_uid(m)), key=lambda m: m["uid"])
    entries = [f"{m['uid']}={_CODES[m['verdict']]}:{int(m['verified_gpus'])}" for m in named]
    full = ";".join([head, *entries])
    if len(full) <= MAX_FIELD_BYTES:
        return [full]
    first = head + ";"
    used = 0
    for entry in entries:
        if len(first) + len(entry) + 1 > MAX_FIELD_BYTES:
            break
        first += entry + ";"
        used += 1
    rest = ";".join(entries[used:])
    if used and rest and len(rest) <= MAX_FIELD_BYTES:
        return [first, rest]
    counts = {code: sum(1 for m in miners if m.get("verdict") == verdict) for verdict, code in _CODES.items()}
    return [f"{head};n={len(miners)};ok={counts['ok']};ov={counts['ov']};nc={counts['nc']}"]


def _listed_by_uid(miner: dict) -> bool:
    """Whether a miner is in the per-uid list on chain: it has a uid, and a
    verdict there is a code for."""
    uid = miner.get("uid")
    return isinstance(uid, int) and not isinstance(uid, bool) and miner.get("verdict") in _CODES


def parse_summary(fields: list[str | bytes]) -> dict | None:
    """What a validator's `gca1` says: `{"epoch_id", "block", "miners":
    {uid: {"code", "verified_gpus"}}}`, or with `"counts"` in place of
    `"miners"` for the short form. None when there is no `gca1` here. The
    `;` a long one was cut at may be at the end of one field, at the start
    of the next, or dropped: all three read the same."""
    parts: list[str] = []
    for field in fields or []:
        text = field.decode("ascii", "replace") if isinstance(field, (bytes, bytearray)) else str(field)
        if parts or text.startswith(SUMMARY_PREFIX):
            parts.append(text)
    if not parts:
        return None
    sections = ";".join(part.strip(";") for part in parts if part.strip(";")).split(";")[1:]
    out: dict = {"epoch_id": None, "block": None}
    miners: dict[int, dict] = {}
    counts: dict[str, int] = {}
    for section in sections:
        entry = _SUMMARY_ENTRY.fullmatch(section)
        if entry:
            miners[int(entry.group(1))] = {"code": entry.group(2), "verified_gpus": int(entry.group(3))}
            continue
        key, _, value = section.partition("=")
        if key == "e":
            out["epoch_id"] = value
        elif key == "b" and value.isdigit():
            out["block"] = int(value)
        elif key in ("n", "ok", "ov", "nc") and value.isdigit():
            counts[key] = int(value)
    if counts:
        out["counts"] = counts
    else:
        out["miners"] = miners
    return out


# --- the audit -------------------------------------------------------------------------


def _positive(counts: dict | None) -> dict[str, int]:
    return {model: int(n) for model, n in sorted((counts or {}).items()) if int(n) > 0}



# The label of the operator's own miner in the audit: the hotkey machines
# report under, which holds every machine that isn't assigned to a provider
# with a hotkey of its own. It is Green Compute's, so it is named, not
# lettered like the providers; with a label it is judged like any provider
# (ok, over, no commitment) instead of counting as a stranger.
OPERATOR_LABEL = "Green Compute"

def audit_capacity(
    *,
    netuid: int,
    block: int,
    audited_at: datetime | str | None = None,
    commitments: dict[str, dict],
    uids: dict[str, int],
    providers: dict[str, str | None],
    operators: set[str] | list[str],
    evidence_od: dict[str, dict[str, int]],
    evidence_ct: dict[str, dict[str, int]],
    prices: dict[str, int | float],
    contract_rates: dict[str, int | float] | None = None,
) -> dict:
    """Every miner's commitment against the evidence: the `capacity_audit`
    of the audit report.

    - `commitments`: hotkey -> {"block": the block it was written at,
      "fields": the commitment's fields as bytes}, for every hotkey with a
      commitment on the subnet (ours, the validator's hash, anybody's).
    - `uids`: hotkey -> uid, the metagraph.
    - `providers`: a provider's hotkey -> its public label (never its name).
    - `operators`: the hotkeys machines report under.
    - `evidence_od`: hotkey -> {model: GPUs} of its machines that are listed.
    - `evidence_ct`: hotkey -> {model: GPUs} of its active contracts.
    - `prices`: model -> cents per GPU-hour at list price; `contract_rates`:
      model -> cents per GPU-hour that contracts for it pay, for a model
      with no list price.

    A miner is every provider, every operator, and any other hotkey that
    wrote a valid capacity commitment (every valid `gc1` on chain at `block`
    is in the list). Per kind and model, verified is the smaller of
    committed and evidence, and over is what was committed beyond the
    evidence; a model at 0 is left out. Only providers and operators have
    evidence. The verdict: "no_commitment" when the miner wrote none (or a
    broken one); else "unlinked" when it has no provider (an operator's own
    hotkey, a stranger's), "over" when anything is over, "ok" otherwise.

    One price per model, the same for both kinds, all of them in
    `prices_cents_per_gpu_hour`: the list price; where there is none, the
    contracts' rate as whole cents; 0 for a verified model with neither. A
    miner's value is its verified GPUs at those prices, its share its part
    of everybody's value, and `weights` the shares of the miners that are
    registered and have verified capacity, adding up to 1: what weights by
    audited capacity would be. Shares and weights are plain divisions, not
    rounded. Whether the weights are used is the caller's to say
    (`weights_in_use`)."""
    operators = set(operators or ())
    written: dict[str, tuple[str, dict, int | None]] = {}
    for hotkey, entry in (commitments or {}).items():
        found = commitment_in((entry or {}).get("fields") or [])
        if found is not None:
            written[hotkey] = (found[0], found[1], (entry or {}).get("block"))

    price_list: dict[str, int | float] = dict(prices or {})
    for model, rate in (contract_rates or {}).items():
        if model not in price_list and rate and rate > 0:
            price_list[model] = int(round(rate))

    miners = []
    for hotkey in sorted(set(providers) | operators | set(written)):
        raw = written.get(hotkey)
        known = hotkey in providers or hotkey in operators  # we hold evidence for it
        committed = {kind: _positive(raw[1][kind]) if raw else {} for kind in KINDS}
        evidence = {
            "od": _positive(evidence_od.get(hotkey)) if known else {},
            "ct": _positive(evidence_ct.get(hotkey)) if known else {},
        }
        verified: dict[str, dict[str, int]] = {"od": {}, "ct": {}}
        over: dict[str, dict[str, int]] = {"od": {}, "ct": {}}
        value: int | float = 0
        for kind in KINDS:
            for model, said in committed[kind].items():
                have = evidence[kind].get(model, 0)
                good = min(said, have)
                if good:
                    verified[kind][model] = good
                    value += good * price_list.setdefault(model, 0)
                if said > have:
                    over[kind][model] = said - have
        if raw is None:
            verdict = "no_commitment"
        elif not providers.get(hotkey):
            verdict = "unlinked"
        elif over["od"] or over["ct"]:
            verdict = "over"
        else:
            verdict = "ok"
        miners.append({
            "hotkey": hotkey,
            "uid": uids.get(hotkey),
            "provider": providers.get(hotkey) or None,
            "commitment": {"raw": raw[0], "block": raw[2]} if raw else None,
            "committed": committed,
            "evidence": evidence,
            "verified": verified,
            "over": over,
            "verdict": verdict,
            "verified_gpus": sum(verified["od"].values()) + sum(verified["ct"].values()),
            "value_cents_per_hour": value,
        })

    total = sum(m["value_cents_per_hour"] for m in miners)
    eligible = {m["hotkey"]: m["value_cents_per_hour"] for m in miners
                if m["uid"] is not None and m["verified_gpus"] > 0 and m["value_cents_per_hour"] > 0}
    eligible_total = sum(eligible.values())
    for m in miners:
        m["share"] = m["value_cents_per_hour"] / total if total > 0 else 0.0
    if isinstance(audited_at, datetime):
        audited_at = audited_at.astimezone(UTC).isoformat(timespec="seconds")
    return {
        "version": 1,
        "netuid": int(netuid),
        "block": int(block),
        "audited_at": audited_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "prices_cents_per_gpu_hour": {model: price_list[model] for model in sorted(price_list)},
        "miners": miners,
        "weights": ({hotkey: value / eligible_total for hotkey, value in sorted(eligible.items())}
                    if eligible_total > 0 else {}),
        "weights_in_use": False,
    }


# --- the incentive: the weights that follow the audit ------------------------------------

# The probes that count: the validator's own canary, a prompt with a fresh
# nonce that the answer must echo, so a passing answer was produced for this
# prompt (not cached or precomputed). It does not show which model or GPU
# produced it, and it goes through the validator's gateway by model name, so
# the replica that answered is the gateway's choice and is not always the
# targeted miner's (see run_inference_canary).
PROBE_KIND = "inference_verification"


def probe_counts(probes: list[dict] | None) -> dict[str, dict[str, int]]:
    """How each hotkey did on the epoch's probes: hotkey -> {"sent",
    "passed"}, counted from the audit report's own `probes` list, so that
    anybody holding the report counts the same. A probe is a challenge of
    kind `inference_verification` with an answer on file: the first result
    under it that names the challenge's hotkey. It passed when that result
    says `success` is true. Not counted either way: a challenge with no
    answer (the validator stopped between asking and recording); one whose
    payload says it is `void` (the validator could not put it to the
    miner: see `run_inference_canary`); and a challenge id seen before in
    the list."""
    counts: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    for item in probes if isinstance(probes, list) else []:
        challenge = item.get("challenge") if isinstance(item, dict) else None
        if not isinstance(challenge, dict) or challenge.get("kind") != PROBE_KIND:
            continue
        hotkey = challenge.get("hotkey")
        if not isinstance(hotkey, str) or not hotkey:
            continue
        payload = challenge.get("payload")
        if isinstance(payload, dict) and payload.get("void"):
            continue
        challenge_id = challenge.get("challenge_id")
        if isinstance(challenge_id, str) and challenge_id:
            if challenge_id in seen:
                continue
            seen.add(challenge_id)
        answer = next((r for r in item.get("results") or []
                       if isinstance(r, dict) and r.get("hotkey") == hotkey), None)
        if answer is None:
            continue
        entry = counts.setdefault(hotkey, {"sent": 0, "passed": 0})
        entry["sent"] += 1
        if answer.get("success") is True:
            entry["passed"] += 1
    return counts


def incentive(
    audit: dict,
    *,
    online_od: dict[str, dict[str, int]] | None,
    online_known: bool = True,
    probes: dict[str, dict[str, int]] | None = None,
    reporters: dict[str, list[str]] | None = None,
    on_demand_factor: float = 1.0,
    online_within_seconds: int | float = 900,
) -> dict:
    """The weights that follow a capacity audit: its `incentive` section.

    - `audit`: what `audit_capacity` returned.
    - `online_od`: hotkey -> {model: GPUs} on its listed machines that
      reported within `online_within_seconds`. `online_known` false means
      no machine at all reported in that time: then the control plane was
      away, not every machine at once, and each miner's listed machines
      count as online (nobody loses weight to our own outage).
    - `probes`: `probe_counts` of the epoch's probes.
    - `reporters`: miner hotkey -> the hotkeys its listed machines report
      under. A miner not named reports under its own.
    - `on_demand_factor`: how much a GPU on demand counts beside a GPU
      under contract. 1: the same. A number from 0 up.

    Per miner, in the audit's order: `online`, the GPUs online per model;
    `reports_as`, the hotkeys its machines report under (sorted); `probes`
    sent and passed, those of the hotkeys in `reports_as` added up, and
    `quality`, passed over sent (1 when none was sent); `counted`, per kind and model the GPUs its weight counts (on
    demand: the smaller of verified and online; contract: verified); and
    `value_cents_per_hour`: counted GPUs at the audit's prices, the part on
    demand times `quality` times `on_demand_factor`. `weights` are the
    values of the miners that are registered and have any, over their sum:
    plain divisions, not rounded. Whether they are used is the caller's to
    say (`in_use`)."""
    prices = audit.get("prices_cents_per_gpu_hour") or {}
    counts = probes or {}
    factor = float(on_demand_factor)
    if not math.isfinite(factor) or factor < 0:
        raise ValueError(f"on_demand_factor must be a number from 0 up, not {on_demand_factor!r}")
    miners = []
    for m in audit.get("miners") or []:
        hotkey = m["hotkey"]
        online = _positive((online_od or {}).get(hotkey)) if online_known else _positive(m["evidence"]["od"])
        counted = {
            "od": {model: min(n, online.get(model, 0)) for model, n in m["verified"]["od"].items()
                   if min(n, online.get(model, 0)) > 0},
            "ct": dict(m["verified"]["ct"]),
        }
        reports_as = sorted({r for r in (reporters or {}).get(hotkey) or [hotkey] if isinstance(r, str) and r})
        sent = sum(int((counts.get(r) or {}).get("sent", 0)) for r in reports_as)
        passed = sum(int((counts.get(r) or {}).get("passed", 0)) for r in reports_as)
        quality = passed / sent if sent > 0 else 1.0
        on_demand = sum(n * prices.get(model, 0) for model, n in counted["od"].items())
        contract = sum(n * prices.get(model, 0) for model, n in counted["ct"].items())
        miners.append({
            "hotkey": hotkey,
            "uid": m.get("uid"),
            "online": online,
            "reports_as": reports_as,
            "probes": {"sent": sent, "passed": passed},
            "quality": quality,
            "counted": counted,
            "value_cents_per_hour": on_demand * quality * factor + contract,
        })
    eligible = {m["hotkey"]: m["value_cents_per_hour"] for m in miners
                if isinstance(m["uid"], int) and not isinstance(m["uid"], bool) and m["value_cents_per_hour"] > 0}
    total = sum(eligible.values())
    return {
        "version": 1,
        "rules": {"on_demand_factor": factor, "online_within_seconds": online_within_seconds},
        "online_known": bool(online_known),
        "miners": miners,
        "weights": {hotkey: value / total for hotkey, value in sorted(eligible.items())} if total > 0 else {},
        "in_use": False,
    }


def has_commitment(audit: dict | None) -> bool:
    """Whether any miner in the audit wrote a commitment."""
    return any(m.get("commitment") for m in (audit or {}).get("miners") or [])
