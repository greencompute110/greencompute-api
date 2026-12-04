"""GPU capacity on chain: a miner's commitment (`gc1`), the validator's audit
of it, the result it publishes (`gca1`, and `capacity_audit` in the signed
audit report), and what the gateway shows of it.

Each provider gets a miner hotkey that writes its capacity on chain, the
owner validator audits it and publishes the result, and other validators
read that. Weights do NOT follow the audit unless
GREENCOMPUTE_WEIGHTS_FROM_CAPACITY_AUDIT is turned on; several tests here
hold that line.

No chain is touched: commitments come from fakes, keys are throwaway
derivations. The parity and auditor tests load greencompute-audit and
greencompute-node from beside this repo; without them they skip.

Verify it yourself: miners' gc1 text is in Commitments.CommitmentOf for
netuid 110 (mainnet). The validator hotkey's own commitment there holds the
epoch report's SHA256 as its first field, and the gca1 summary in the fields
after it when the chain accepts them. GET /validator/v1/capacity-audit and
/validator/v1/audit/reports/{epoch_id} serve the report, and
/validator/v1/audit/hotkey.pub its signing key. In greencompute-audit,
`python -m audit --once` checks the signature and anchor and recomputes
capacity_audit and incentive.weights (audit/capacity.py
verify_capacity_audit). It cannot check the evidence itself (which machines
report and are online, the contracts on file, reports_as): that is the
validator's own record, and the auditor says so ("evidence NOT checked").
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from substrateinterface import Keypair

from greencompute_gateway.application import network_report as report
from greencompute_gateway.infrastructure.analytics_repository import _gpu_key
from greencompute_persistence import session_scope
from greencompute_persistence.orm import (
    AuditReportORM,
    ContractORM,
    FarmerORM,
    MinerWhitelistORM,
    NodeFarmerORM,
    NodeInventoryORM,
    WeightSnapshotORM,
)
from greencompute_protocol import ChainWeightCommit, MetagraphEntry, NodeCapability, ProbeResult
from greencompute_validator.application import services as validator_services
from greencompute_validator.application.services import ValidatorService
from greencompute_validator.domain import capacity
from greencompute_validator.domain import chain as chain_mod
from greencompute_validator.infrastructure import capacity_evidence
from greencompute_validator.infrastructure.repository import ValidatorRepository
from greencompute_validator.transport import routes as validator_routes

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
EPOCH = "110-9626400"
BLOCK = 9_626_402


@pytest.fixture(autouse=True)
def _fixed_list_prices(monkeypatch):
    """The figures in these tests are worked out by hand at these list
    prices, so they don't change when the price list does."""
    from greencompute_protocol import GPU_RATE_CENTS_PER_HOUR

    monkeypatch.setitem(GPU_RATE_CENTS_PER_HOUR, "rtx4090", 40)
    monkeypatch.setitem(GPU_RATE_CENTS_PER_HOUR, "rtx5090", 70)


def _key(name: str) -> str:
    return Keypair.create_from_uri(f"//{name}").ss58_address


OPERATOR = _key("Operator")      # uid 155: the hotkey every machine reports under
FARM_A = _key("FarmerA")         # uid 201
FARM_B = _key("FarmerB")         # uid 202
FARM_D = _key("FarmerD")         # a provider's hotkey that isn't registered yet
STRANGER = _key("Stranger")      # uid 300: no provider of ours
VALIDATOR = _key("Validator")    # uid 0: its commitment is the audit hash
ROGUE = _key("Rogue")            # machines reporting under a hotkey that isn't whitelisted
UIDS = {VALIDATOR: 0, OPERATOR: 155, FARM_A: 201, FARM_B: 202, STRANGER: 300}
PRICES = {"rtx4090": 40, "rtx5090": 70}


# --- a miner's commitment (gc1) ------------------------------------------------------


def test_a_commitment_is_written_in_one_canonical_form():
    text = capacity.encode_commitment({"RTX 5090": 8, "rtx4090": 16, "a4000": 0}, {"H100": 20})
    assert text == "gc1;od=rtx4090:16,rtx5090:8;ct=h100:20"
    assert capacity.parse_commitment(text) == {
        "version": 1, "od": {"rtx4090": 16, "rtx5090": 8}, "ct": {"h100": 20}}
    # Either section alone.
    assert capacity.encode_commitment({"rtx4090": 1}) == "gc1;od=rtx4090:1"
    assert capacity.encode_commitment(ct={"h100": 99999}) == "gc1;ct=h100:99999"
    assert capacity.parse_commitment(b"gc1;ct=h100:99999") == {"version": 1, "od": {}, "ct": {"h100": 99999}}
    # The same model may be on demand and under contract.
    both = capacity.encode_commitment({"rtx5090": 8}, {"rtx5090": 40})
    assert capacity.parse_commitment(both) == {"version": 1, "od": {"rtx5090": 8}, "ct": {"rtx5090": 40}}


@pytest.mark.parametrize("od, ct, why", [
    ({}, {}, "at least one GPU"),
    ({"rtx4090": 0}, None, "at least one GPU"),
    ({"x": 1}, None, "2 to 16"),
    ({"a" * 17: 1}, None, "2 to 16"),
    ({"rtx4090": 100_000}, None, "1 to 99999"),
    ({"rtx4090": -1}, None, "1 to 99999"),
    ({"rtx4090": 1.5}, None, "whole number"),
    ({"rtx4090": True}, None, "whole number"),
    ({"RTX 4090": 1, "rtx4090": 2}, None, "twice"),
    ({f"model{i:02d}abcdefgh": 99999 for i in range(8)}, None, "at most 128"),
])
def test_capacity_that_cannot_be_written_is_refused(od, ct, why):
    with pytest.raises(capacity.CommitmentError, match=why):
        capacity.encode_commitment(od, ct)


@pytest.mark.parametrize("text", [
    "gc1;od=rtx4090:16;ct=h100:20;x=whatever",     # a section we don't know, after ours
    "gc1;od=rtx4090:16;note=a=b;v2=1",             # several, with anything in them
    "gc1;ct=h100:1;region=uk",
    "gc1;od=rtx4090:1;a_b9=x:1",                   # a key is lowercase letters, digits and "_"
    "gc1;od=rtx4090:1;empty=",                     # with nothing after the "="
])
def test_sections_we_do_not_know_are_ignored_after_ours(text):
    parsed = capacity.parse_commitment(text)
    assert parsed is not None and parsed["version"] == 1
    assert set(parsed) == {"version", "od", "ct"}


@pytest.mark.parametrize("text", [
    "", "gc1", "gc1;", "gc2;od=rtx4090:1", "GC1;od=rtx4090:1", " gc1;od=rtx4090:1",
    "gc1;x=1",                               # none of ours
    "gc1;x=1;od=rtx4090:1",                  # one we don't know before ours
    "gc1;ct=h100:1;od=rtx4090:1",            # ct before od
    "gc1;od=rtx4090:1;od=rtx5090:1",         # od twice
    "gc1;od=rtx4090:1;x=1;ct=h100:1",        # ours after one we don't know
    "gc1;od=",                               # empty
    "gc1;od=rtx4090",                        # no count
    "gc1;od=rtx4090:0",                      # zero
    "gc1;od=rtx4090:016",                    # leading zero
    "gc1;od=rtx4090:100000",                 # too many
    "gc1;od=rtx4090:-1",
    "gc1;od=rtx4090:1.5",
    "gc1;od=RTX4090:1",                      # capitals
    "gc1;od=rtx 4090:1",                     # a space
    "gc1;od=rtx4090: 1",
    "gc1;od=r:1",                            # model too short
    "gc1;od=" + "a" * 17 + ":1",             # model too long
    "gc1;od=rtx5090:8,rtx4090:16",           # not alphabetical
    "gc1;od=rtx4090:8,rtx4090:8",            # twice
    "gc1;od=rtx4090:8,",                     # trailing comma
    "gc1;od=rtx4090:8;",                     # trailing semicolon
    "gc1;od=rtx4090:8;;ct=h100:1",
    "gc1;od=rtx4090:8;junk",                 # not key=value
    "gc1;od=rtx4090:8;=1",
    "gc1;od=rtx4090:8;Loc=uk",               # a key in capitals
    "gc1;od=rtx4090:8;lo-c=uk",              # a key with anything but letters, digits and "_"
    "gc1;od=rtx4090:8;lo c=uk",
    "gc1;od=rtx4090:1;ct=h100:1;ct=h200:1",  # ct twice
    "gc1;od=rtx4090:+5",
    "gc1;od=rtx4090:5 ",
    "gc1;od=rtx4090:1;x=" + "y" * 120,       # longer than a field holds
    "gc1;od=rtx409é:1",                 # not ASCII
])
def test_anything_but_the_canonical_form_is_not_a_commitment(text):
    assert capacity.parse_commitment(text) is None


def test_other_things_on_chain_are_not_commitments():
    assert capacity.parse_commitment(bytes.fromhex("7f" * 32)) is None   # the validator's audit hash
    assert capacity.parse_commitment(b"\xff\xfegc1;od=rtx4090:1") is None
    assert capacity.parse_commitment(b"x" * 200) is None
    assert capacity.parse_commitment(None) is None
    assert capacity.parse_commitment(12) is None


def test_every_valid_commitment_is_its_own_encoding():
    """Canonical: what parses, encodes back to itself (without the sections
    we don't know)."""
    for text in ("gc1;od=a4000:2", "gc1;od=rtx4090:16,rtx5090:8;ct=h100:20", "gc1;ct=h100:1,l40s:6"):
        parsed = capacity.parse_commitment(text)
        assert capacity.encode_commitment(parsed["od"], parsed["ct"]) == text


def test_models_are_named_as_the_gateway_names_them():
    for name in ("RTX 4090", "rtx-5090", "H100", "NVIDIA RTX A4000", "L40S", "", None, "Tesla V100 Tensor Core GPU"):
        assert capacity.gpu_key(name) == _gpu_key(name), name


# --- three implementations, one format -------------------------------------------------
#
# The format is written in three places: here (the validator), in the
# independent auditor (greencompute-audit, audit/commitments.py) and in the
# miner's one-file commit tool (greencompute-node, tools/gc_commit.py). The
# auditor rejects a report whose reading of a commitment differs from its
# own, so all three must read every text the same. This is the auditor's own
# corpus, with what each text states; below it is run against the other two
# when their repos are checked out beside this one.

_A4000 = {"version": 1, "od": {"a4000": 10}, "ct": {}}
CORPUS = [
    ("gc1;od=rtx4090:16,rtx5090:8;ct=h100:20",
     {"version": 1, "od": {"rtx4090": 16, "rtx5090": 8}, "ct": {"h100": 20}}),
    ("gc1;od=rtx4090:1", {"version": 1, "od": {"rtx4090": 1}, "ct": {}}),
    ("gc1;ct=h100:99999", {"version": 1, "od": {}, "ct": {"h100": 99999}}),
    ("gc1;od=a4000:10;loc=uk", _A4000),
    ("gc1;od=rtx4090:16;ct=h100:2;loc=uk;v2=x:1", {"version": 1, "od": {"rtx4090": 16}, "ct": {"h100": 2}}),
    ("gc1;", None), ("gc1;od=", None), ("gc1;loc=uk", None), ("gc1;loc=uk;od=rtx4090:1", None),
    ("gc1;ct=h100:1;od=rtx4090:1", None), ("gc1;od=rtx4090:1;od=rtx5090:1", None),
    ("gc1;od=rtx5090:1,rtx4090:1", None), ("gc1;od=rtx4090:1,rtx4090:2", None), ("gc1;od=rtx4090:0", None),
    ("gc1;od=rtx4090:016", None), ("gc1;od=rtx4090:100000", None), ("gc1;od=RTX4090:5", None),
    ("gc1;od=rtx 4090:5", None), ("gc1;od=a:5", None), ("gc1;od=abcdefghijklmnopq:5", None),
    ("gc1;od=rtx4090", None), ("gc1;od=rtx4090:5,", None), ("gc1;od=rtx4090:5;", None),
    ("gc1;od=rtx4090:5;junk", None), ("gc1;od=rtx4090:5;\u00e9=1", None), ("gc2;od=rtx4090:1", None),
    ("gca1;e=110-1;b=2", None), ("", None), ("hello", None),
    ("gc1;od=" + ",".join(f"m{i:02d}aaaaaaaaaaaa:99999" for i in range(7)), None),
    (b"gc1;od=a4000:10", _A4000), (b"\xff\x00", None),
]
# What the corpus doesn't have and the three must still agree on.
MORE_TEXTS = [
    "gc1;od=rtx4090:1;ct=h100:1;ct=h200:1", "gc1;od=rtx4090:1;loc=uk;ct=h100:1", "gc1;od=rtx4090:+5",
    "gc1;od=rtx4090:5 ", "gc1;od=rtx4090:5;;ct=h100:1", "gc1;od=rtx4090:8;Loc=uk", "gc1;od=rtx4090:8;lo-c=uk",
    "gc1;od=rtx4090:8;=1", "gc1;od=rtx4090:1;a_b9=x:1", "gc1;od=rtx4090:1;empty=", "gc1;od=rtx4090:16;note=a=b;v2=1",
    "GC1;od=rtx4090:1", " gc1;od=rtx4090:1", "gc1", "gc1;od=rtx4090:1;x=" + "y" * 120, b"gc1;od=rtx4090:1\n",
    "7f52496745bad198462e3e411c4a42eb1278dc1adb300b556e1a34417a919d01",
]
WORKSPACE = Path(__file__).resolve().parents[3]


def test_the_auditors_corpus_reads_as_the_auditor_reads_it():
    assert len(CORPUS) == 32
    for text, stated in CORPUS:
        assert capacity.parse_commitment(text) == stated, text


@pytest.fixture(scope="module")
def auditor():
    """The independent auditor's own code, from its repo beside this one."""
    root = WORKSPACE / "greencompute-audit"
    if not (root / "audit" / "capacity.py").is_file():
        pytest.skip(f"{root} is not here")
    sys.path.insert(0, str(root))
    try:
        return SimpleNamespace(commitments=importlib.import_module("audit.commitments"),
                               capacity=importlib.import_module("audit.capacity"))
    finally:
        sys.path.remove(str(root))


@pytest.fixture(scope="module")
def miner_tool():
    """The miner's commit tool, one file with its own copy of the format."""
    path = WORKSPACE / "greencompute-node" / "tools" / "gc_commit.py"
    if not path.is_file():
        pytest.skip(f"{path} is not here")
    spec = importlib.util.spec_from_file_location("gc_commit_for_parity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_validator_and_the_auditor_read_every_text_the_same(auditor):
    for text in [text for text, _ in CORPUS] + MORE_TEXTS:
        assert capacity.parse_commitment(text) == auditor.commitments.parse_capacity(text), text
    # And write the same bytes for the same GPUs.
    for od, ct in (({"rtx5090": 8, "rtx4090": 16}, {"h100": 20}), ({"rtx4090": 1}, {}), ({}, {"h100": 99999}),
                   ({f"m{i}" + "a" * 14: 99999 for i in range(4)} | {"z" * 15: 99999}, {"a1": 9})):
        assert capacity.encode_commitment(od, ct) == auditor.commitments.encode_capacity(od, ct)
    assert (capacity.MAX_FIELD_BYTES, capacity.COMMITMENT_PREFIX, capacity.SUMMARY_PREFIX) == (
        auditor.commitments.MAX_BYTES, auditor.commitments.CAPACITY_PREFIX, auditor.commitments.AUDIT_PREFIX)
    # The codes on chain, and that "unlinked" has none.
    assert capacity._CODES == auditor.commitments.VERDICT_CODE


def test_the_validator_and_the_miners_tool_read_every_text_the_same(miner_tool):
    for text in [text for text, _ in CORPUS] + MORE_TEXTS:
        assert capacity.parse_commitment(text) == miner_tool.parse_capacity(text), text
    for od, ct in (({"rtx5090": 8, "rtx4090": 16}, {"h100": 20}), ({"rtx4090": 1}, {}), ({}, {"h100": 99999})):
        assert capacity.encode_commitment(od, ct) == miner_tool.encode_capacity(od, ct)


def test_which_field_is_the_commitment_is_the_auditors_choice_too(auditor):
    good, broken = b"gc1;od=rtx4090:16", b"gc1;od=rtx5090:8,rtx4090:16"
    digest = bytes.fromhex("7f" * 32)
    for fields in ([digest, good], [broken, good], [good, broken], [b"gc1;od=rtx4090:1\n", good],
                   [b"\xffgc1;od=rtx4090:1", good], [digest, b"gca1;e=110-1;b=2;155=nc:0"], [digest], [],
                   [b"hello", good], [b"gc1;", good]):
        theirs = auditor.commitments.Commitment(block=1, fields=tuple(fields)).capacity_text()
        assert capacity.capacity_text(fields) == theirs, fields


# --- a commitment's fields as clients decode them ---------------------------------------


def test_fields_are_read_however_the_client_decoded_them():
    digest = bytes.fromhex("7f52496745bad198462e3e411c4a42eb1278dc1adb300b556e1a34417a919d01")
    text = b"gc1;od=rtx4090:16"
    # The shape py-substrate-interface returns for a commitment's fields.
    assert capacity.decode_fields({"fields": [{"Raw32": "0x" + digest.hex()}]}) == [digest]
    # Two fields; the hash first.
    assert capacity.decode_fields({"fields": [{"Raw32": "0x" + digest.hex()}, {"Raw17": "0x" + text.hex()}]}) == [
        digest, text]
    # The same wrapped once more (how the call is composed), and payloads as tuples of numbers.
    assert capacity.decode_fields({"fields": [[{"Raw17": "0x" + text.hex()}]]}) == [text]
    assert capacity.decode_fields({"fields": [[{"Raw17": (tuple(text),)}]]}) == [text]
    assert capacity.decode_fields({"fields": [{"Raw17": list(text)}]}) == [text]
    assert capacity.decode_fields({"fields": [{"Raw17": text}]}) == [text]
    assert capacity.decode_fields({"fields": [{"Raw17": text.decode()}]}) == [text]
    assert capacity.decode_fields({"fields": [{"Sha256": "0x" + digest.hex()}]}) == [digest]
    # Nothing readable.
    assert capacity.decode_fields({"fields": [{"None": None}, {"Raw4": "0xzz"}, 7, "x"]}) == []
    assert capacity.decode_fields(None) == [] and capacity.decode_fields({}) == []
    assert capacity.commitment_in([digest, text]) == ("gc1;od=rtx4090:16", {"version": 1, "od": {"rtx4090": 16},
                                                                             "ct": {}})
    assert capacity.commitment_in([digest]) is None and capacity.commitment_in([]) is None


def test_the_first_field_that_starts_like_a_commitment_is_the_commitment():
    """Which field speaks for the hotkey is decided before the format is
    checked: the first printable ASCII field that starts with "gc1;". If
    that one is broken the hotkey has no commitment; a later, valid field
    doesn't stand in for it. The independent auditor reads it the same way
    (its `Commitment.capacity_text`), and compares the report with it."""
    good, broken = b"gc1;od=rtx4090:16", b"gc1;od=rtx5090:8,rtx4090:16"
    digest = bytes.fromhex("7f" * 32)
    assert capacity.capacity_text([digest, good]) == "gc1;od=rtx4090:16"
    assert capacity.capacity_text([broken, good]) == broken.decode()
    assert capacity.commitment_in([broken, good]) is None
    assert capacity.commitment_in([good, broken])[0] == "gc1;od=rtx4090:16"
    # A field that isn't printable ASCII isn't text at all: the next one is looked at.
    assert capacity.commitment_in([b"gc1;od=rtx4090:1\n", good])[0] == "gc1;od=rtx4090:16"
    assert capacity.commitment_in([b"\xffgc1;od=rtx4090:1", good])[0] == "gc1;od=rtx4090:16"
    # The validator's own fields (its hash, its result) are never capacity.
    assert capacity.capacity_text([digest, b"gca1;e=110-1;b=2;155=nc:0"]) is None


def test_commitments_of_a_netuid_from_a_query():
    class Scale:  # what query_map yields: objects with .value
        def __init__(self, value):
            self.value = value

    digest = "0x" + "ab" * 32
    rows = [
        (Scale(FARM_A), Scale({"deposit": 0, "block": 9_620_000,
                               "info": {"fields": [{"Raw17": "0x" + b"gc1;od=rtx4090:16".hex()}]}})),
        (VALIDATOR, {"deposit": 0, "block": 9_626_405, "info": {"fields": [{"Raw32": digest}]}}),
        (Scale([110, FARM_B]), Scale({"block": None, "info": {"fields": []}})),   # the full storage key
        (Scale(STRANGER), Scale("not a commitment")),
        (Scale(""), Scale({"block": 1, "info": {}})),
    ]
    assert chain_mod.commitments_from_query(rows) == {
        FARM_A: {"block": 9_620_000, "fields": [b"gc1;od=rtx4090:16"]},
        VALIDATOR: {"block": 9_626_405, "fields": [bytes.fromhex("ab" * 32)]},
        FARM_B: {"block": None, "fields": []},
    }
    assert chain_mod.commitments_from_query(None) == {}


# --- the validator's result on chain (gca1) --------------------------------------------


def _miner(uid, verdict, gpus):
    return {"uid": uid, "verdict": verdict, "verified_gpus": gpus}


def test_the_result_fits_one_field_when_it_can():
    miners = [_miner(202, "over", 14), _miner(155, "no_commitment", 0), _miner(201, "ok", 36),
              _miner(300, "unlinked", 0), _miner(None, "ok", 2)]
    parts = capacity.build_summary(EPOCH, BLOCK, miners)
    # By uid. Two kinds of miner can't be in the list and are only in the report: one with no
    # uid (it can't be named), and an unlinked one (there is no code for that verdict).
    assert parts == ["gca1;e=110-9626400;b=9626402;155=nc:0;201=ok:36;202=ov:14"]
    assert capacity.parse_summary(parts) == {"epoch_id": EPOCH, "block": BLOCK, "miners": {
        155: {"code": "nc", "verified_gpus": 0}, 201: {"code": "ok", "verified_gpus": 36},
        202: {"code": "ov", "verified_gpus": 14}}}
    # An unlinked miner with verified GPUs is still left out.
    assert capacity.build_summary(EPOCH, BLOCK, [_miner(155, "unlinked", 12), _miner(201, "ok", 36)]) == [
        "gca1;e=110-9626400;b=9626402;201=ok:36"]
    assert capacity.build_summary(EPOCH, BLOCK, []) == ["gca1;e=110-9626400;b=9626402"]


def test_a_long_result_continues_in_a_second_field_and_reads_as_one_text():
    miners = [_miner(uid, "ok", 1000 + uid) for uid in range(100, 116)]
    parts = capacity.build_summary(EPOCH, BLOCK, miners)
    assert len(parts) == 2 and all(len(p) <= 128 for p in parts)
    # Cut at a ";": the first ends with it, and the two one after the other are the whole text.
    assert parts[0].endswith(";") and not parts[1].startswith(";")
    whole = "".join(parts)
    assert whole == "gca1;e=110-9626400;b=9626402;" + ";".join(f"{uid}=ok:{1000 + uid}" for uid in range(100, 116))
    parsed = capacity.parse_summary([p.encode() for p in parts])
    assert sorted(parsed["miners"]) == list(range(100, 116)) and parsed["miners"][115]["verified_gpus"] == 1115
    # Read from a commitment's fields, after the hash.
    assert capacity.parse_summary([bytes.fromhex("ab" * 32), *[p.encode() for p in parts]])["block"] == BLOCK
    # Wherever the ";" it was cut at ended up, it reads the same.
    for first, second in ((parts[0], parts[1]), (parts[0].rstrip(";"), ";" + parts[1]),
                          (parts[0].rstrip(";"), parts[1])):
        assert capacity.parse_summary([first, second]) == parsed


def test_a_result_too_long_for_two_fields_is_written_as_counts():
    miners = ([_miner(uid, "ok", 10_000 + uid) for uid in range(100, 140)]
              + [_miner(200, "over", 5), _miner(201, "unlinked", 0), _miner(202, "no_commitment", 0),
                 _miner(None, "ok", 3)])
    parts = capacity.build_summary(EPOCH, BLOCK, miners)
    # n is every miner in the report; the three counts are the verdicts ok, over and
    # no_commitment. The unlinked one is in n alone.
    assert parts == ["gca1;e=110-9626400;b=9626402;n=44;ok=41;ov=1;nc=1"]
    assert capacity.parse_summary(parts) == {"epoch_id": EPOCH, "block": BLOCK,
                                             "counts": {"n": 44, "ok": 41, "ov": 1, "nc": 1}}
    assert capacity.parse_summary([bytes.fromhex("ab" * 32)]) is None and capacity.parse_summary([]) is None


# --- the audit, on its own ---------------------------------------------------------------


def _fields(text: str) -> list[bytes]:
    return [text.encode()]


COMMITMENTS = {
    FARM_A: {"block": 9_620_000, "fields": _fields("gc1;od=rtx4090:16;ct=h100:20")},
    FARM_B: {"block": 9_621_000, "fields": _fields("gc1;od=rtx5090:12;ct=l40s:6")},
    FARM_D: {"block": 9_622_000, "fields": _fields("gc1;od=a4000:2")},
    STRANGER: {"block": 9_623_000, "fields": _fields("gc1;od=rtx4090:100")},
    VALIDATOR: {"block": 9_626_405, "fields": [bytes.fromhex("7f" * 32)]},   # its audit hash: not capacity
}
EVIDENCE = {
    "providers": {FARM_A: "Farmer A", FARM_B: "Farmer B", FARM_D: "Farmer D"},
    "operators": {OPERATOR},
    "od": {FARM_A: {"rtx4090": 16}, FARM_B: {"rtx5090": 8}, FARM_D: {"a4000": 2},
           OPERATOR: {"rtx4090": 4, "rtx5090": 8}},
    "ct": {FARM_A: {"h100": 20}, FARM_B: {"l40s": 6}},
    "contract_rates": {"h100": 200.0},
    # What of `od` is on machines that reported in the last 15 minutes: one
    # of Farmer A's two machines has been silent for three days.
    "online_od": {FARM_A: {"rtx4090": 8}, FARM_B: {"rtx5090": 8}, FARM_D: {"a4000": 2},
                  OPERATOR: {"rtx4090": 4, "rtx5090": 8}},
    "online_known": True,
    # The hotkeys each miner's machines report under: every machine here is
    # run by the operator, the providers' included.
    "reporters": {FARM_A: [OPERATOR], FARM_B: [OPERATOR], FARM_D: [OPERATOR], OPERATOR: [OPERATOR]},
}


def _audit(commitments=COMMITMENTS, evidence=EVIDENCE, uids=UIDS):
    return capacity.audit_capacity(
        netuid=110, block=BLOCK, audited_at=NOW, commitments=commitments, uids=uids,
        providers=evidence["providers"], operators=evidence["operators"], evidence_od=evidence["od"],
        evidence_ct=evidence["ct"], prices=PRICES, contract_rates=evidence["contract_rates"])


SHARE_A, SHARE_B = 4640 / 5200, 560 / 5200   # plain divisions, never rounded


def test_each_commitment_is_checked_against_the_evidence():
    audit = _audit()
    assert {k: audit[k] for k in ("version", "netuid", "block", "audited_at", "weights_in_use")} == {
        "version": 1, "netuid": 110, "block": BLOCK, "audited_at": "2026-12-01T12:00:00+00:00",
        "weights_in_use": False}
    # One price per model, for both kinds, every one of them listed: the list prices; for H100,
    # which has none, what the contracts for it pay ($2.00 an hour) as whole cents; and 0 for a
    # verified model with neither (the L40S contract names no value, A4000 has no list price).
    assert audit["prices_cents_per_gpu_hour"] == {"a4000": 0, "h100": 200, "l40s": 0, "rtx4090": 40, "rtx5090": 70}
    assert all(isinstance(price, int) for price in audit["prices_cents_per_gpu_hour"].values())
    miners = {m["hotkey"]: m for m in audit["miners"]}
    # The validator's own commitment (a hash) is nobody's capacity. Every valid commitment on
    # chain is a miner in the list, the stranger's too.
    assert set(miners) == {FARM_A, FARM_B, FARM_D, OPERATOR, STRANGER}
    assert [m["hotkey"] for m in audit["miners"]] == sorted(miners)

    # Farmer A committed exactly what its machines and its contract show:
    # 16 x 0.40 + 20 x 2.00 = $46.40 an hour.
    a = miners[FARM_A]
    assert a == {
        "hotkey": FARM_A, "uid": 201, "provider": "Farmer A",
        # The block the commitment was written at (the storage value's own), not the audit's.
        "commitment": {"raw": "gc1;od=rtx4090:16;ct=h100:20", "block": 9_620_000},
        "committed": {"od": {"rtx4090": 16}, "ct": {"h100": 20}},
        "evidence": {"od": {"rtx4090": 16}, "ct": {"h100": 20}},
        "verified": {"od": {"rtx4090": 16}, "ct": {"h100": 20}},
        "over": {"od": {}, "ct": {}},
        "verdict": "ok", "verified_gpus": 36, "value_cents_per_hour": 4640, "share": SHARE_A,
    }
    # Farmer B committed 12 RTX 5090 with 8 listed: 8 verified, 4 over. Its L40S contract is
    # verified but has no price of any kind, so it adds nothing to the value.
    b = miners[FARM_B]
    assert (b["verdict"], b["verified"], b["over"]) == (
        "over", {"od": {"rtx5090": 8}, "ct": {"l40s": 6}}, {"od": {"rtx5090": 4}, "ct": {}})
    assert (b["verified_gpus"], b["value_cents_per_hour"], b["share"]) == (14, 560, SHARE_B)
    # Farmer D's hotkey isn't registered: it is audited, but has no uid and so no weight.
    d = miners[FARM_D]
    assert (d["uid"], d["verdict"], d["verified_gpus"], d["value_cents_per_hour"], d["share"]) == (
        None, "ok", 2, 0, 0.0)
    # The operator hotkey wrote nothing: its machines are evidence, nothing of it is verified. No
    # commitment is "no_commitment" whether or not the miner has a provider.
    o = miners[OPERATOR]
    assert (o["provider"], o["commitment"], o["verdict"], o["verified_gpus"]) == (None, None, "no_commitment", 0)
    assert o["evidence"] == {"od": {"rtx4090": 4, "rtx5090": 8}, "ct": {}}
    assert o["committed"] == o["verified"] == o["over"] == {"od": {}, "ct": {}}
    # A hotkey with no provider that did commit: "unlinked". We hold no evidence for a stranger,
    # so all of it is over.
    s = miners[STRANGER]
    assert (s["provider"], s["verdict"], s["evidence"], s["over"], s["verified_gpus"]) == (
        None, "unlinked", {"od": {}, "ct": {}}, {"od": {"rtx4090": 100}, "ct": {}}, 0)
    # No model at 0 anywhere: a model at 0 and a model left out mean the same, so it is left out.
    for m in audit["miners"]:
        for part in ("committed", "evidence", "verified", "over"):
            assert all(n > 0 for kind in ("od", "ct") for n in m[part][kind].values())

    # What weights by audited capacity would be: the registered miners with verified capacity.
    # Plain divisions: the auditor recomputes them to 1e-9 and rejects a rounded figure.
    assert audit["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    assert sum(audit["weights"].values()) == pytest.approx(1.0, abs=1e-12)
    assert sum(m["share"] for m in audit["miners"]) == pytest.approx(1.0, abs=1e-12)
    assert SHARE_A != round(SHARE_A, 6)
    # And what goes on chain: by uid, without the unlinked stranger and the unregistered Farmer D.
    assert capacity.build_summary(EPOCH, audit["block"], audit["miners"]) == [
        "gca1;e=110-9626400;b=9626402;155=nc:0;201=ok:36;202=ov:14"]
    assert capacity.has_commitment(audit)
    json.dumps(audit)  # it goes into the report as it is


def test_a_commitment_with_no_provider_is_unlinked_even_from_an_operator():
    """"Unlinked" is about the provider, not about the evidence: any
    commitment whose miner has no provider. The operator hotkey's machines
    are still its evidence, so what it committed is checked and counts; to
    be "ok" it needs a provider of its own."""
    commitments = {**COMMITMENTS, OPERATOR: {"block": 9_624_000, "fields": _fields("gc1;od=rtx4090:4,rtx5090:10")}}
    audit = _audit(commitments=commitments)
    o = next(m for m in audit["miners"] if m["hotkey"] == OPERATOR)
    assert (o["provider"], o["verdict"]) == (None, "unlinked")
    assert (o["verified"], o["over"]) == ({"od": {"rtx4090": 4, "rtx5090": 8}, "ct": {}},
                                          {"od": {"rtx5090": 2}, "ct": {}})
    assert (o["verified_gpus"], o["value_cents_per_hour"]) == (12, 4 * 40 + 8 * 70)
    assert audit["weights"] == {FARM_A: 4640 / 5920, FARM_B: 560 / 5920, OPERATOR: 720 / 5920}
    # No code for it on chain: it is not in the per-uid list.
    assert capacity.build_summary(EPOCH, BLOCK, audit["miners"]) == [
        "gca1;e=110-9626400;b=9626402;201=ok:36;202=ov:14"]
    # With a provider for its own machines, the same hotkey is judged like any other.
    evidence = {**EVIDENCE, "providers": {**EVIDENCE["providers"], OPERATOR: "Farmer Z"}}
    o = next(m for m in _audit(commitments=commitments, evidence=evidence)["miners"] if m["hotkey"] == OPERATOR)
    assert (o["provider"], o["verdict"]) == ("Farmer Z", "over")


def test_no_commitments_no_weights():
    audit = _audit(commitments={VALIDATOR: COMMITMENTS[VALIDATOR]})
    assert {m["verdict"] for m in audit["miners"]} == {"no_commitment"}
    assert [m["hotkey"] for m in audit["miners"]] == sorted([FARM_A, FARM_B, FARM_D, OPERATOR])
    assert audit["weights"] == {} and all(m["share"] == 0.0 for m in audit["miners"])
    assert not capacity.has_commitment(audit)
    assert _audit(commitments={}, evidence={"providers": {}, "operators": set(), "od": {}, "ct": {},
                                            "contract_rates": {}})["miners"] == []


def test_a_broken_commitment_from_a_provider_is_no_commitment():
    audit = _audit(commitments={FARM_A: {"block": 1, "fields": _fields("gc1;od=rtx5090:8,rtx4090:16")}})
    a = next(m for m in audit["miners"] if m["hotkey"] == FARM_A)
    assert (a["verdict"], a["commitment"]) == ("no_commitment", None)
    # From a stranger it is nothing at all.
    audit = _audit(commitments={STRANGER: {"block": 1, "fields": _fields("gc1;od=RTX4090:1")}})
    assert STRANGER not in {m["hotkey"] for m in audit["miners"]}


def test_one_price_per_model_for_both_kinds_and_a_list_price_wins():
    evidence = {"providers": {FARM_A: "Farmer A"}, "operators": set(), "od": {FARM_A: {"h100": 4}},
                "ct": {FARM_A: {"rtx5090": 10, "h100": 2}},
                "contract_rates": {"rtx5090": 999.0, "h100": 149.6, "l40s": 0.0, "h200": 311.2}}
    audit = _audit(commitments={FARM_A: {"block": 1, "fields": _fields("gc1;od=h100:4;ct=h100:2,rtx5090:10")}},
                   evidence=evidence)
    # RTX 5090 keeps its list price (70). H100 has none: the contracts' rate, as whole cents
    # (150), for the contract GPUs and the on-demand ones alike. A rate of nothing is no price.
    assert audit["prices_cents_per_gpu_hour"] == {"h100": 150, "h200": 311, "rtx4090": 40, "rtx5090": 70}
    assert audit["miners"][0]["value_cents_per_hour"] == 10 * 70 + (2 + 4) * 150
    assert audit["weights"] == {FARM_A: 1.0}


# --- the evidence, from the database ------------------------------------------------------


def _node(s, node_id, model, count, *, hotkey=OPERATOR, seen=NOW, farmer=None, hidden=False):
    s.add(NodeInventoryORM(node_id=node_id, hotkey=hotkey, payload={"gpu_model": model, "gpu_count": count},
                           observed_at=seen))
    if farmer is not None or hidden:
        s.add(NodeFarmerORM(node_id=node_id, farmer_id=farmer, hidden=hidden, updated_at=NOW))


# The whitelist is the validator's list of approved miner hotkeys (miner_whitelist
# table, admin-managed; GET /validator/v1/whitelisted-miners publishes the hotkeys and
# whether it is enforced). Machines reporting under other hotkeys are not evidence and
# are not scored. Each report still shows who
# was scored (scorecards, weight_snapshot), each miner's reports_as, and
# capacity_audit.incentive.in_use: true when that epoch's weights came from the audit,
# false when they came from the scorecards.


def seed(session_factory) -> None:
    """The network the audits above describe."""
    with session_scope(session_factory) as s:
        s.add(FarmerORM(farmer_id="fa", name="Acme Hosting", public_label="Farmer A", hotkey=FARM_A, terms={},
                        created_at=NOW))
        s.add(FarmerORM(farmer_id="fb", name="Borealis", public_label="Farmer B", hotkey=FARM_B, terms={},
                        created_at=NOW))
        s.add(FarmerORM(farmer_id="fc", name="No Key Ltd", public_label="Farmer C", hotkey=None, terms={},
                        created_at=NOW))
        s.add(FarmerORM(farmer_id="fd", name="Delta", public_label="Farmer D", hotkey=FARM_D, terms={},
                        created_at=NOW))
        s.add(MinerWhitelistORM(hotkey=OPERATOR, label="operator", approved_at=NOW))
        _node(s, "a1", "RTX 4090", 8, farmer="fa")
        _node(s, "a2", "rtx4090", 8, farmer="fa", seen=NOW - timedelta(days=3))
        _node(s, "b1", "RTX 5090", 8, farmer="fb")
        _node(s, "c1", "rtx4090", 4, farmer="fc")                 # its provider has no hotkey: the operator's
        _node(s, "d1", "A4000", 2, farmer="fd")
        _node(s, "u1", "rtx5090", 8)                              # nobody's: the operator's
        _node(s, "old", "rtx4090", 8, farmer="fa", seen=NOW - timedelta(days=45))   # silent too long
        _node(s, "hid", "rtx4090", 2, hidden=True)                # left out by staff
        _node(s, "x1", "rtx4090", 8, hotkey=ROGUE)                # reports under a hotkey that isn't ours
        s.add(ContractORM(contract_id="k1", name="Lab", farmer_id="fa", gpu_model="h100", gpu_count=20,
                          monthly_cents=2_920_000, starts_on=date(2026, 11, 1), created_at=NOW))
        s.add(ContractORM(contract_id="k2", name="Ended", farmer_id="fb", gpu_model="rtx5090", gpu_count=10,
                          monthly_cents=500_000, starts_on=date(2026, 9, 1), ends_on=date(2026, 11, 30),
                          created_at=NOW))
        s.add(ContractORM(contract_id="k3", name="No price", farmer_id="fb", gpu_model="L40S", gpu_count=6,
                          starts_on=date(2026, 12, 1), created_at=NOW))
        s.add(ContractORM(contract_id="k4", name="No hotkey", farmer_id="fc", gpu_model="h100", gpu_count=10,
                          starts_on=date(2026, 11, 1), created_at=NOW))
        s.add(ContractORM(contract_id="k5", name="Not yet", farmer_id="fa", gpu_model="h100", gpu_count=5,
                          starts_on=date(2027, 1, 1), created_at=NOW))
        s.add(ContractORM(contract_id="k6", name="Archived", farmer_id="fa", gpu_model="h100", gpu_count=7,
                          starts_on=date(2026, 11, 1), created_at=NOW, archived_at=NOW))
        s.add(ContractORM(contract_id="k7", name="No GPUs", farmer_id="fa", gpu_model="", gpu_count=0,
                          starts_on=date(2026, 11, 1), created_at=NOW))
        # A budget contract whose budget is used up is over, with no end date.
        s.add(ContractORM(contract_id="k8", name="Used up", farmer_id="fa", gpu_model="h100", gpu_count=9,
                          budget_cents=1_000_000, used_cents=1_000_000, starts_on=date(2026, 11, 1), created_at=NOW))


@pytest.fixture
def repo():
    repository = ValidatorRepository(database_url="sqlite:///:memory:", bootstrap=True)
    report._forget_cache()
    return repository


def test_the_evidence_is_the_listed_machines_and_the_active_contracts(repo):
    seed(repo.session_factory)
    evidence = capacity_evidence.load_evidence(repo.session_factory, now=NOW)
    assert evidence == EVIDENCE
    # Every listed GPU under a whitelisted hotkey is exactly one miner's.
    with session_scope(repo.session_factory) as s:
        listed = capacity_evidence.listed_machines(s, now=NOW)
    counted = sum(n for by_model in evidence["od"].values() for n in by_model.values())
    assert counted == sum(m["gpu_count"] for m in listed if m["hotkey"] != ROGUE) == 38
    # With the whitelist off, every reporting hotkey is an operator.
    open_evidence = capacity_evidence.load_evidence(repo.session_factory, now=NOW, whitelist_enabled=False)
    assert open_evidence["operators"] == {OPERATOR, ROGUE} and open_evidence["od"][ROGUE] == {"rtx4090": 8}
    # A contract counts from its first day to its last.
    later = capacity_evidence.load_evidence(repo.session_factory, now=datetime(2027, 1, 2, tzinfo=UTC))
    assert later["ct"][FARM_A] == {"h100": 25}
    # A budget contract counts while some of its budget is left.
    with session_scope(repo.session_factory) as s:
        s.get(ContractORM, "k8").used_cents = 999_999
    assert capacity_evidence.load_evidence(repo.session_factory, now=NOW)["ct"][FARM_A] == {"h100": 29}


def test_online_is_the_machines_that_reported_in_time(repo):
    """The weights count a GPU on demand only while its machine reports.
    Listed is the slow rule (30 days, the public report's); online is the
    fast one (15 minutes by default)."""
    seed(repo.session_factory)
    load = capacity_evidence.load_evidence
    # A shorter limit: exactly at it a machine is online, a second later it is not.
    at_limit = load(repo.session_factory, now=NOW + timedelta(seconds=300), online_within_seconds=300)
    assert at_limit["online_od"] == EVIDENCE["online_od"] and at_limit["online_known"] is True
    # Nothing at all reported in time: that is us having been away, not
    # every machine at once. It is said, and the listed machines then count.
    silent = load(repo.session_factory, now=NOW + timedelta(seconds=301), online_within_seconds=300)
    assert silent["online_od"] == {} and silent["online_known"] is False and silent["od"] == EVIDENCE["od"]
    # One machine reports again: the others are known to be offline.
    with session_scope(repo.session_factory) as s:
        s.get(NodeInventoryORM, "b1").observed_at = NOW + timedelta(seconds=290)
    one = load(repo.session_factory, now=NOW + timedelta(seconds=301), online_within_seconds=300)
    assert one["online_od"] == {FARM_B: {"rtx5090": 8}} and one["online_known"] is True
    # A network with no machines listed has nothing to be unsure about.
    empty = ValidatorRepository(database_url="sqlite:///:memory:", bootstrap=True)
    assert load(empty.session_factory, now=NOW)["online_known"] is True


def test_a_report_dated_ahead_of_our_clock_is_not_online(repo):
    """The time a machine reported is the one it sent. One dated years
    ahead would be "within 15 minutes" for ever: a clock more than five
    minutes ahead of ours is not believed."""
    seed(repo.session_factory)
    load = capacity_evidence.load_evidence

    def b1_dated(ahead):
        with session_scope(repo.session_factory) as s:
            s.get(NodeInventoryORM, "b1").observed_at = NOW + ahead
        return load(repo.session_factory, now=NOW)

    assert capacity_evidence.CLOCK_AHEAD_SECONDS == 300
    assert b1_dated(timedelta(seconds=300))["online_od"] == EVIDENCE["online_od"]     # a clock a little fast
    for ahead in (timedelta(seconds=301), timedelta(days=3650)):
        evidence = b1_dated(ahead)
        assert FARM_B not in evidence["online_od"] and evidence["online_known"] is True
        assert evidence["od"] == EVIDENCE["od"]                                       # still listed


def test_listed_means_what_the_network_report_means(repo):
    """One rule, in two services: the validator's evidence and the gateway's
    report must list the same machines, whatever the setting says."""
    seed(repo.session_factory)
    sf = repo.session_factory

    def both(now):
        with session_scope(sf) as s:
            mine = {(m["node_id"], m["gpu_model"], m["gpu_count"], m["farmer_id"])
                    for m in capacity_evidence.listed_machines(s, now=now)}
        theirs = {(m["node_id"], m["gpu_model"], m["gpu_count"], m["farmer_id"])
                  for m in report.machines(sf, now=now) if m["listed"]}
        return mine, theirs

    mine, theirs = both(NOW)
    assert mine == theirs and {m[0] for m in mine} == {"a1", "a2", "b1", "c1", "d1", "u1", "x1"}
    report.update_settings(sf, {"listed_within_days": 2})   # a2, three days silent, drops out of both
    mine, theirs = both(NOW)
    assert mine == theirs and "a2" not in {m[0] for m in mine}
    report.update_settings(sf, {"listed_within_days": 60})  # and the one silent for 45 days comes back
    mine, theirs = both(NOW)
    assert mine == theirs and "old" in {m[0] for m in mine}
    # Exactly at the limit, and one second past it.
    report.update_settings(sf, {"listed_within_days": 3})
    for now in (NOW, NOW + timedelta(seconds=1)):
        mine, theirs = both(now)
        assert mine == theirs


# --- the validator: weights, the audit report, the anchor ---------------------------------


class FakeChain:
    netuid = 110
    wallet_path = None

    def __init__(self, commitments=None, *, fail_read=False, refuse_summary=False):
        self.commitments = COMMITMENTS if commitments is None else commitments
        self.fail_read = fail_read
        self.refuse_summary = refuse_summary
        self.reads = 0
        self.anchors: list[tuple[bytes, list[bytes]]] = []
        self.weights: list[tuple[list[int], list[float]]] = []

    def read_commitments(self):
        self.reads += 1
        if self.fail_read:
            raise ConnectionError("the chain didn't answer")
        return BLOCK, self.commitments

    def set_commitment(self, commitment_bytes, wallet_name="default", hotkey_name="default", extra_fields=None):
        self.anchors.append((commitment_bytes, list(extra_fields or [])))
        if extra_fields and self.refuse_summary:
            return None
        return f"0xtx{len(self.anchors)}"

    def set_weights(self, uids, weights, wallet_name="default", hotkey_name="default"):
        self.weights.append((list(uids), list(weights)))
        return ChainWeightCommit(netuid=110, tx_hash="0xw", uids=list(uids), weights=list(weights),
                                 committed_at=datetime.now(UTC))


@pytest.fixture
def svc(repo, monkeypatch):
    settings = validator_services.validator_settings
    for name, value in (("bittensor_enabled", True), ("bittensor_netuid", 110), ("bittensor_wallet_path", None),
                        ("whitelist_enabled", True), ("capacity_audit_enabled", True),
                        ("weights_from_capacity_audit", False)):
        monkeypatch.setattr(settings, name, value)
    service = ValidatorService(repository=repo)
    service._chain = FakeChain()
    service.metagraph.update([
        MetagraphEntry(netuid=110, uid=uid, hotkey=hotkey, coldkey="5Cold", synced_at=NOW)
        for hotkey, uid in UIDS.items()])
    seed(repo.session_factory)
    # The operator's machines as the validator scores them, with healthy probes.
    repo.upsert_capability(NodeCapability(hotkey=OPERATOR, node_id="a1", gpu_model="rtx4090", gpu_count=8,
                                          available_gpus=8, vram_gb_per_gpu=24, cpu_cores=32, memory_gb=128))
    for i in range(6):
        repo.add_result(ProbeResult(challenge_id=f"c{i}", hotkey=OPERATOR, node_id="a1", latency_ms=300.0,
                                    throughput=40.0, success=True,
                                    observed_at=datetime.now(UTC) - timedelta(hours=1)))
    return service


def _canonical_sha(report_json: dict) -> str:
    canonical = json.dumps(report_json, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_the_audit_is_in_the_signed_report_and_its_result_on_chain(svc):
    svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    assert svc._chain.reads == 0  # weights don't look at commitments
    audit_report = svc.generate_audit_report(epoch_id=EPOCH, start_block=9_626_040, end_block=9_626_400, netuid=110)
    audit = audit_report.report_json["capacity_audit"]
    assert svc._chain.reads == 1
    assert audit["block"] == BLOCK and audit["weights_in_use"] is False
    assert {m["hotkey"]: m["verdict"] for m in audit["miners"]} == {
        FARM_A: "ok", FARM_B: "over", FARM_D: "ok", OPERATOR: "no_commitment", STRANGER: "unlinked"}
    assert audit["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    # It is hashed with the rest of the report, and that hash is the first field on chain.
    assert audit_report.report_sha256 == _canonical_sha(audit_report.report_json)
    assert svc._chain.anchors == [(bytes.fromhex(audit_report.report_sha256),
                                   [b"gca1;e=110-9626400;b=9626402;155=nc:0;201=ok:36;202=ov:14"])]
    assert audit_report.chain_commitment_tx == "0xtx1"
    # Flag off: the weights are the scorecards' (here only OPERATOR is whitelisted and probed).
    assert audit_report.report_json["weight_snapshot"]["weights"].keys() == {OPERATOR}
    assert [uids for uids, _ in svc._chain.weights] == [[155]]
    # Stored, and what the public endpoint serves.
    validator_routes_service = validator_routes.service
    try:
        validator_routes.service = svc
        served = validator_routes.get_capacity_audit()
    finally:
        validator_routes.service = validator_routes_service
    assert (served["epoch_id"], served["report_sha256"], served["capacity_audit"]) == (
        EPOCH, audit_report.report_sha256, audit)
    # The same epoch asked again reads the chain no more.
    assert svc.capacity_audit_for_epoch(EPOCH, 110)["block"] == BLOCK and svc._chain.reads == 1


def _as_the_auditor_reads_the_chain(auditor, commitments: dict) -> dict:
    """Our fake chain's commitments as the auditor's own reader decodes them
    from storage values."""
    out = {}
    for hotkey, entry in commitments.items():
        value = {"deposit": 0, "block": entry["block"],
                 "info": {"fields": [{f"Raw{len(f)}": "0x" + bytes(f).hex()} for f in entry["fields"]]}}
        out[hotkey] = auditor.commitments.decode_commitment(value)
    return out


def _auditors_verdict(auditor, report_json: dict, commitments: dict, anchor: tuple[bytes, list[bytes]]):
    digest, extra = anchor
    mine = auditor.commitments.decode_commitment({"deposit": 0, "block": BLOCK + 3, "info": {"fields": [
        {f"Raw{len(f)}": "0x" + bytes(f).hex()} for f in (digest, *extra)]}})
    assert mine.hash_hex() == digest.hex()  # the hash is still found, text beside it or not
    return auditor.capacity.verify_capacity_audit(
        report_json, chain_commitments=_as_the_auditor_reads_the_chain(auditor, commitments),
        anchor_texts=mine.texts(), netuid=110)


def test_the_independent_auditor_accepts_the_report_and_what_is_on_chain(svc, auditor):
    """The auditor recomputes everything in `capacity_audit` from the
    report's own figures, compares the commitments with the chain and the
    `gca1` text with the report, and rejects a report that differs. Its own
    code, run on what this validator publishes."""
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=9_626_040, end_block=9_626_400, netuid=110)
    check = _auditors_verdict(auditor, out.report_json, COMMITMENTS, svc._chain.anchors[-1])
    assert check.problems == [] and check.ok
    assert check.chain_checked and check.onchain_result_checked and check.miners == 5
    assert check.weights == out.report_json["capacity_audit"]["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}

    # It would not accept the report otherwise: each of these is one of the choices it pins.
    def tampered(change):
        report_json = json.loads(json.dumps(out.report_json))
        change(report_json["capacity_audit"])
        return _auditors_verdict(auditor, report_json, COMMITMENTS, svc._chain.anchors[-1]).problems

    def miner(audit, hotkey):
        return next(m for m in audit["miners"] if m["hotkey"] == hotkey)

    for name, change in {
        "a rounded share": lambda a: miner(a, FARM_A).update(share=round(SHARE_A, 6)),
        "a rounded weight": lambda a: a["weights"].update({FARM_A: round(SHARE_A, 6)}),
        "a verified model with no price listed": lambda a: a["prices_cents_per_gpu_hour"].pop("h100"),
        "a stranger's commitment called over": lambda a: miner(a, STRANGER).update(verdict="over"),
        "no commitment called unlinked": lambda a: miner(a, OPERATOR).update(verdict="unlinked"),
        "the audit's block as the commitment's": lambda a: miner(a, FARM_A)["commitment"].update(block=BLOCK),
        "a commitment on chain left out": lambda a: a["miners"].remove(miner(a, STRANGER)),
        "a commitment the chain doesn't have": lambda a: miner(a, OPERATOR).update(
            commitment={"raw": "gc1;od=rtx4090:4", "block": 1}),
    }.items():
        assert tampered(change), name

    # A model at 0 and a model left out are the same to it (we leave them out).
    report_json = json.loads(json.dumps(out.report_json))
    next(m for m in report_json["capacity_audit"]["miners"] if m["hotkey"] == FARM_A)["over"]["od"]["rtx4090"] = 0
    assert _auditors_verdict(auditor, report_json, COMMITMENTS, svc._chain.anchors[-1]).problems == []


def test_the_operators_own_miner_is_judged_like_any_provider(svc, auditor):
    """The hotkey machines report under is Green Compute's own miner: it is
    in the audit under our name, and what it commits is checked against the
    machines that are not a provider's (4 RTX 4090 and 8 RTX 5090 here)."""
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    mine = next(m for m in out.report_json["capacity_audit"]["miners"] if m["hotkey"] == OPERATOR)
    assert (mine["provider"], mine["verdict"]) == ("Green Compute", "no_commitment")
    # It commits two RTX 5090 more than report to the network: over, and only what is there is verified.
    commitments = {**COMMITMENTS, OPERATOR: {"block": 9_624_000, "fields": _fields("gc1;od=rtx4090:4,rtx5090:10")}}
    svc._chain = FakeChain(commitments)
    svc._capacity_audits.clear()
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    mine = next(m for m in out.report_json["capacity_audit"]["miners"] if m["hotkey"] == OPERATOR)
    assert (mine["provider"], mine["verdict"], mine["verified_gpus"]) == ("Green Compute", "over", 12)
    assert mine["over"] == {"od": {"rtx5090": 2}, "ct": {}} or mine["over"] == {"od": {"rtx5090": 2}}
    assert svc._chain.anchors[-1][1] == [b"gca1;e=110-9626400;b=9626402;155=ov:12;201=ok:36;202=ov:14"]
    check = _auditors_verdict(auditor, out.report_json, commitments, svc._chain.anchors[-1])
    assert check.problems == [] and check.onchain_result_checked
    assert set(check.weights) == {FARM_A, FARM_B, OPERATOR}


@pytest.mark.parametrize("providers, fields_on_chain", [(16, 2), (40, 1)])
def test_the_auditor_accepts_the_long_and_the_short_form_on_chain(auditor, providers, fields_on_chain):
    """Many miners: the text runs on into a second field, then becomes
    counts. Both say what the report says, as the auditor reads them."""
    keys = [_key(f"Provider{i}") for i in range(providers)]
    stranger, silent = _key("ManyStranger"), _key("ManySilent")
    commitments = {hotkey: {"block": 9_000_000 + i, "fields": _fields("gc1;od=rtx4090:1000")}
                   for i, hotkey in enumerate(keys)}
    commitments[stranger] = {"block": 9_100_000, "fields": _fields("gc1;ct=h100:5")}
    audit = capacity.audit_capacity(
        netuid=110, block=BLOCK, audited_at=NOW, commitments=commitments,
        uids={**{hotkey: 1000 + i for i, hotkey in enumerate(keys)}, stranger: 3000, silent: 3001},
        providers={**{hotkey: f"Farmer {i}" for i, hotkey in enumerate(keys)}, silent: "Farmer Silent"},
        operators=set(),
        # Every third one has fewer machines than it committed.
        evidence_od={hotkey: {"rtx4090": 1000 if i % 3 else 600} for i, hotkey in enumerate(keys)},
        evidence_ct={}, prices=PRICES)
    parts = capacity.build_summary(EPOCH, BLOCK, audit["miners"])
    assert len(parts) == fields_on_chain and all(len(part) <= 128 for part in parts)
    if fields_on_chain == 1:
        over = len([i for i in range(providers) if i % 3 == 0])
        assert parts == [f"gca1;e={EPOCH};b={BLOCK};n={providers + 2};ok={providers - over};ov={over};nc=1"]
    report_json = {"epoch_id": EPOCH, "capacity_audit": audit}
    check = _auditors_verdict(auditor, report_json, commitments,
                              (bytes.fromhex("ab" * 32), [part.encode() for part in parts]))
    assert check.problems == [] and check.onchain_result_checked and check.miners == providers + 2


def test_before_any_commitment_only_the_hash_is_anchored(svc):
    svc._chain = FakeChain({VALIDATOR: COMMITMENTS[VALIDATOR]})
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    audit = out.report_json["capacity_audit"]
    assert {m["verdict"] for m in audit["miners"]} == {"no_commitment"} and audit["weights"] == {}
    # No text field until a miner has written something: the anchor is what it always was.
    assert svc._chain.anchors == [(bytes.fromhex(out.report_sha256), [])]


def test_a_chain_that_cannot_be_read_never_stops_the_report_or_the_anchor(svc):
    svc._chain = FakeChain(fail_read=True)
    svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    assert "capacity_audit" not in out.report_json
    assert out.report_sha256 == _canonical_sha(out.report_json)
    assert svc._chain.anchors == [(bytes.fromhex(out.report_sha256), [])] and out.chain_commitment_tx == "0xtx1"
    assert [uids for uids, _ in svc._chain.weights] == [[155]]
    # Asked once for the epoch, not again and again.
    assert svc._chain.reads == 1
    with pytest.raises(HTTPException) as missing:
        saved = validator_routes.service
        try:
            validator_routes.service = svc
            validator_routes.get_capacity_audit()
        finally:
            validator_routes.service = saved
    assert missing.value.status_code == 404


def test_a_broken_database_read_never_stops_the_report(svc, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("no such table")

    monkeypatch.setattr(capacity_evidence, "load_evidence", boom)
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    assert "capacity_audit" not in out.report_json and svc._chain.anchors[0][1] == []


def test_a_summary_the_chain_refuses_falls_back_to_the_hash_alone(svc):
    svc._chain = FakeChain(refuse_summary=True)
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    digest = bytes.fromhex(out.report_sha256)
    assert [fields != [] for _, fields in svc._chain.anchors] == [True, False]
    assert all(first == digest for first, _ in svc._chain.anchors)
    assert out.chain_commitment_tx == "0xtx2" and "capacity_audit" in out.report_json


def test_switched_off_nothing_is_read_and_the_report_is_as_before(svc, monkeypatch):
    monkeypatch.setattr(validator_services.validator_settings, "capacity_audit_enabled", False)
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    assert svc._chain.reads == 0 and "capacity_audit" not in out.report_json
    assert set(out.report_json) == {"epoch_id", "netuid", "epoch_start_block", "epoch_end_block", "generated_at",
                                    "probes", "scorecards", "weight_snapshot"}
    assert svc._chain.anchors == [(bytes.fromhex(out.report_sha256), [])]


def test_with_the_flag_off_weights_are_exactly_what_they_were(svc, monkeypatch):
    """The line this work must not cross: weights by audited capacity are a
    dry run until GREENCOMPUTE_WEIGHTS_FROM_CAPACITY_AUDIT is turned on. Publish once with the whole
    feature switched off, once with it on and an audit in hand that would
    send everything to Farmer A: the snapshot and the set_weights call are
    byte for byte the same, and no commitment is read for them."""
    settings = validator_services.validator_settings
    monkeypatch.setattr(settings, "capacity_audit_enabled", False)
    before = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)

    monkeypatch.setattr(settings, "capacity_audit_enabled", True)
    svc._capacity_audits["110-9626760"] = {"weights": {FARM_A: 1.0}, "miners": [], "block": BLOCK,
                                           "incentive": {"weights": {FARM_A: 1.0}, "miners": [], "in_use": False}}
    after = svc.publish_weight_snapshot(netuid=110, epoch_id="110-9626760")

    assert settings.weights_from_capacity_audit is False
    as_bytes = lambda weights: json.dumps(weights, sort_keys=True).encode()  # noqa: E731
    assert as_bytes(before.weights) == as_bytes(after.weights) and set(before.weights) == {OPERATOR}
    assert before.weights[OPERATOR] == svc.repository.list_scorecards()[OPERATOR].final_score
    assert len(svc._chain.weights) == 2 and svc._chain.weights[0] == svc._chain.weights[1]
    assert svc._chain.weights[0] == ([155], [before.weights[OPERATOR]])
    assert svc._chain.reads == 0 and svc._capacity_weights_used == set()
    out = svc.generate_audit_report(epoch_id="110-9626760", start_block=1, end_block=2, netuid=110)
    assert out.report_json["capacity_audit"]["weights_in_use"] is False
    assert out.report_json["capacity_audit"]["incentive"]["in_use"] is False


def test_with_the_flag_on_weights_follow_the_audit(svc, monkeypatch):
    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    assert snapshot.weights == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    assert [sorted(zip(uids, weights)) for uids, weights in svc._chain.weights] == [
        [(201, SHARE_A), (202, SHARE_B)]]
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    # The weights set are `incentive.weights`. `weights_in_use` is of the
    # weights by plain capacity, which are never set any more.
    assert out.report_json["capacity_audit"]["incentive"]["in_use"] is True
    assert out.report_json["capacity_audit"]["weights_in_use"] is False
    assert out.report_json["capacity_audit"]["incentive"]["weights"] == snapshot.weights
    assert out.report_json["weight_snapshot"]["weights"] == snapshot.weights
    assert svc._chain.reads == 1  # one reading of the chain for the weights and the report
    # The scorecards are still computed and kept: the audit trail of the old formula goes on.
    assert [row["hotkey"] for row in out.report_json["scorecards"]] == [OPERATOR]


def test_with_the_flag_on_and_no_audited_capacity_the_scorecards_stand(svc, monkeypatch):
    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    # Nobody has committed anything: the audit has no weights to give.
    svc._chain = FakeChain({})
    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    assert set(snapshot.weights) == {OPERATOR} and [uids for uids, _ in svc._chain.weights] == [[155]]
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=1, end_block=2, netuid=110)
    assert out.report_json["capacity_audit"]["weights_in_use"] is False
    assert out.report_json["capacity_audit"]["incentive"]["in_use"] is False
    # A publish by hand (no epoch) reads the chain afresh and follows it when it can.
    svc._chain = FakeChain()
    snapshot = svc.publish_weight_snapshot(netuid=110)
    assert snapshot.weights == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    # The audit switched off, or no chain at all: there is no audit to wait for. The scorecards.
    monkeypatch.setattr(validator_services.validator_settings, "capacity_audit_enabled", False)
    assert set(svc.publish_weight_snapshot(netuid=110, epoch_id="110-9627120").weights) == {OPERATOR}


def test_only_the_last_few_epochs_are_kept_in_memory(svc):
    for n in range(12):
        svc.capacity_audit_for_epoch(f"110-{n}", 110)
    assert len(svc._capacity_audits) == 8 and "110-11" in svc._capacity_audits and "110-0" not in svc._capacity_audits


def test_the_latest_capacity_audit_is_the_newest_report_that_has_one(svc):
    def save(end_block, audit):
        from greencompute_protocol import AuditReport

        body = {"epoch_id": f"110-{end_block}", **({"capacity_audit": audit} if audit else {})}
        svc.repository.save_audit_report(AuditReport(
            epoch_id=f"110-{end_block}", netuid=110, epoch_start_block=end_block - 360, epoch_end_block=end_block,
            report_json=body, report_sha256="ab" * 32, signature="", signer_hotkey=VALIDATOR, created_at=NOW))

    assert svc.repository.latest_capacity_audit() is None
    save(360, {"block": 361, "miners": []})
    save(720, {"block": 721, "miners": []})
    save(1080, None)  # an epoch whose audit couldn't be made: the one before still stands
    assert svc.repository.latest_capacity_audit().epoch_id == "110-720"
    assert svc.repository.latest_capacity_audit(netuid=16) is None
    for end_block in range(1440, 1440 + 360 * 6, 360):
        save(end_block, None)
    assert svc.repository.latest_capacity_audit() is None  # only the last few are looked at


# --- writing and reading the commitment on chain -------------------------------------------


class FakeReceipt:
    extrinsic_hash = "0xfeed"

    def __init__(self, ok=True):
        self.is_success = ok
        self.error_message = None if ok else {"name": "TooManyFieldsInCommitmentInfo"}


class FakeSubstrate:
    calls: list[dict] = []
    receipt_ok = True
    rows: list = []
    closed = 0

    def __init__(self, **_kwargs):
        pass

    def compose_call(self, call_module, call_function, call_params):
        FakeSubstrate.calls.append({"module": call_module, "function": call_function, "params": call_params})
        return "call"

    def create_signed_extrinsic(self, call, keypair):
        return "extrinsic"

    def submit_extrinsic(self, extrinsic, wait_for_inclusion=True):
        return FakeReceipt(FakeSubstrate.receipt_ok)

    def get_chain_finalised_head(self):
        return "0xhead"

    def get_block_number(self, _hash):
        return BLOCK

    def query_map(self, module, storage, params, block_hash=None, page_size=100):
        assert (module, storage, params, block_hash) == ("Commitments", "CommitmentOf", [110], "0xhead")
        return FakeSubstrate.rows

    def close(self):
        FakeSubstrate.closed += 1


@pytest.fixture
def chain(monkeypatch):
    FakeSubstrate.calls, FakeSubstrate.receipt_ok, FakeSubstrate.rows, FakeSubstrate.closed = [], True, [], 0
    monkeypatch.setattr(chain_mod, "SubstrateInterface", FakeSubstrate)
    return chain_mod.BittensorChainClient(network="finney", netuid=110, wallet_path=None)


def test_the_hash_alone_is_anchored_exactly_as_before(chain):
    digest = bytes.fromhex("ab" * 32)
    assert chain.set_commitment(digest) == "0xfeed"
    assert FakeSubstrate.calls == [{"module": "Commitments", "function": "set_commitment", "params": {
        "netuid": 110, "info": {"fields": [[{"Raw32": "0x" + "ab" * 32}]]}}}]
    # Without extra fields the chain's verdict on the extrinsic isn't looked at, as before.
    FakeSubstrate.receipt_ok = False
    assert chain.set_commitment(digest, extra_fields=[]) == "0xfeed"


def test_the_result_is_written_as_fields_after_the_hash(chain):
    digest = bytes.fromhex("ab" * 32)
    first, second = b"gca1;e=110-9626400;b=9626402;155=nc:0;", b"201=ok:36"
    assert chain.set_commitment(digest, extra_fields=[first, second]) == "0xfeed"
    # One list inside the list, the hash first, each text field tagged with its exact length.
    assert FakeSubstrate.calls[-1]["params"] == {"netuid": 110, "info": {"fields": [[
        {"Raw32": "0x" + "ab" * 32}, {f"Raw{len(first)}": "0x" + first.hex()},
        {f"Raw{len(second)}": "0x" + second.hex()}]]}}
    # Refused by the chain: the caller is told, so it can anchor the hash alone.
    FakeSubstrate.receipt_ok = False
    assert chain.set_commitment(digest, extra_fields=[first]) is None
    # More than the pallet takes is never sent.
    for bad in ([b"a", b"b", b"c"], [b"x" * 129]):
        with pytest.raises(ValueError):
            chain.set_commitment(digest, extra_fields=bad)
    with pytest.raises(ValueError):
        chain.set_commitment(b"x" * 129)


def test_commitments_are_read_at_one_finalized_block(chain):
    FakeSubstrate.rows = [(FARM_A, {"deposit": 0, "block": 9_620_000,
                                    "info": {"fields": [{"Raw17": "0x" + b"gc1;od=rtx4090:16".hex()}]}})]
    assert chain.read_commitments() == (BLOCK, {FARM_A: {"block": 9_620_000, "fields": [b"gc1;od=rtx4090:16"]}})
    assert FakeSubstrate.closed == 1


# --- the gateway: a provider's hotkey, and what the public report shows -------------------


def test_a_provider_has_a_miner_hotkey_of_its_own(repo):
    sf = repo.session_factory
    acme = report.create_farmer(sf, name="Acme", hotkey=f"  {FARM_A} ")
    assert acme["hotkey"] == FARM_A
    plain = report.create_farmer(sf, name="Plain")
    assert plain["hotkey"] is None
    # A hotkey is one provider's.
    with pytest.raises(report.ReportError, match="already Farmer A's"):
        report.create_farmer(sf, name="Copycat", hotkey=FARM_A)
    with pytest.raises(report.ReportError, match="already Farmer A's"):
        report.update_farmer(sf, plain["farmer_id"], {"hotkey": FARM_A})
    # It must be a Bittensor address.
    for bad in ("not-an-address", "0x" + "ab" * 20, 12):
        with pytest.raises(report.ReportError, match="Bittensor address"):
            report.update_farmer(sf, plain["farmer_id"], {"hotkey": bad})
    assert report.update_farmer(sf, plain["farmer_id"], {"hotkey": FARM_B})["hotkey"] == FARM_B
    # Saving its own hotkey again is fine; empty takes it off, and then another may have it.
    assert report.update_farmer(sf, acme["farmer_id"], {"hotkey": FARM_A, "notes": "x"})["hotkey"] == FARM_A
    assert report.update_farmer(sf, acme["farmer_id"], {"hotkey": ""})["hotkey"] is None
    assert report.update_farmer(sf, acme["farmer_id"], {"hotkey": None})["hotkey"] is None
    assert report.update_farmer(sf, plain["farmer_id"], {"hotkey": FARM_A})["hotkey"] == FARM_A
    assert {f["name"]: f["hotkey"] for f in report.list_farmers(sf)} == {"Acme": None, "Plain": FARM_A}


def _store(sf, end_block, audit, *, netuid=110):
    with session_scope(sf) as s:
        body = {"epoch_id": f"{netuid}-{end_block}", **({"capacity_audit": audit} if audit else {})}
        s.add(AuditReportORM(epoch_id=f"{netuid}-{end_block}", netuid=netuid, epoch_start_block=end_block - 360,
                             epoch_end_block=end_block, report_json=body, report_sha256="cd" * 32,
                             signature="", signer_hotkey=VALIDATOR, chain_commitment_tx="0xtx", created_at=NOW))


def test_the_public_report_shows_what_is_on_chain_and_the_verdicts(repo, monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_GAMMA_SERVICE_HOTKEYS", OPERATOR)
    sf = repo.session_factory
    seed(sf)
    settings = report.update_settings(sf, {"published": True})
    # Before any audit, and while no miner has committed, the report has no such part.
    public = report.capacity_part(report.build(sf, now=NOW), settings)
    assert set(public) == {"generated_at", "netuid", "published", "gpus", "revenue_published"}
    _store(sf, 9_626_040, _audit(commitments={}))
    assert "on_chain" not in report.build(sf, now=NOW)
    assert report.build(sf, admin=True, now=NOW)["capacity_audit"]["epoch_id"] == "110-9626040"

    # As the validator makes it: the operator's own miner is in it under our name.
    as_published = {**EVIDENCE, "providers": {**EVIDENCE["providers"], OPERATOR: capacity.OPERATOR_LABEL}}
    _store(sf, 9_626_400, _audit(evidence=as_published))
    _store(sf, 9_626_760, None)                      # a later epoch with no audit: the last one stands
    _store(sf, 9_999_000, _audit(commitments={}), netuid=16)   # another subnet's is not ours
    # Farmer A's hotkey is on the validator's whitelist; the others are not.
    from greencompute_validator.infrastructure.repository import MinerWhitelistEntry
    repo.add_whitelist_entry(MinerWhitelistEntry(hotkey=FARM_A, label="staff only", approved_at=NOW))
    built = report.build(sf, now=NOW)
    public = report.capacity_part(built, settings)
    on_chain = public["on_chain"]
    assert {k: on_chain[k] for k in ("epoch_id", "report_sha256", "validator_hotkey", "audited_block",
                                     "audited_at")} == {
        "epoch_id": "110-9626400", "report_sha256": "cd" * 32, "validator_hotkey": VALIDATOR,
        "audited_block": BLOCK, "audited_at": "2026-12-01T12:00:00+00:00"}
    miners = {m["hotkey"]: m for m in on_chain["miners"]}
    assert miners[FARM_A] == {
        "provider": "Farmer A", "hotkey": FARM_A, "uid": 201,
        "committed": {"od": {"rtx4090": 16}, "ct": {"h100": 20}},
        "verified": {"od": {"rtx4090": 16}, "ct": {"h100": 20}},
        "verdict": "ok", "commitment_block": 9_620_000, "whitelisted": True}
    assert miners[FARM_B]["whitelisted"] is False and miners[OPERATOR]["whitelisted"] is True  # seeded
    assert (miners[FARM_B]["verdict"], miners[FARM_B]["committed"]["od"], miners[FARM_B]["verified"]["od"]) == (
        "over", {"rtx5090": 12}, {"rtx5090": 8})
    assert (miners[OPERATOR]["verdict"], miners[OPERATOR]["commitment_block"], miners[OPERATOR]["provider"]) == (
        "no_commitment", None, "Green Compute")
    # A hotkey we know nothing of can write any figure on chain: it is counted, not given a row.
    assert STRANGER not in miners and on_chain["unlinked"] == 1
    # Only what the chain and the audit say: never the evidence (our machines and contracts), a
    # provider's name, a value or a weight. The operator's 12 GPUs are evidence, and are not there.
    text = json.dumps(on_chain)
    for private in ("evidence", "Acme", "Borealis", "value_cents", "share", "weights", '"over":', "raw",
                    "staff only"):
        assert private not in text, private
    assert set(miners[OPERATOR]) == {"provider", "hotkey", "uid", "committed", "verified", "verdict",
                                     "commitment_block", "whitelisted"}
    # The committed numbers are exact whatever the GPU numbers elsewhere are (bands, here).
    assert built["gpus"]["detail"] == "bands"
    # The revenue page has none of it.
    assert "on_chain" not in report.revenue_part(built, settings)
    # Staff get the whole audit, the evidence included.
    staff = report.build(sf, admin=True, now=NOW)
    assert "on_chain" not in staff and staff["capacity_audit"]["validator_hotkey"] == VALIDATOR
    assert staff["capacity_audit"]["audit"]["miners"][0]["evidence"] is not None


def test_the_migration_adds_a_nullable_unique_hotkey():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "alembic/versions/20261201_0089_farmers_hotkey.py").read_text()
    assert 'down_revision = "20261201_0088"' in source and 'revision = "20261201_0089"' in source
    assert "nullable=True" in source and "unique=True" in source
    column = FarmerORM.__table__.c.hotkey
    assert column.nullable and column.unique


# --- the incentive: the weights that follow the audit ----------------------------------------
#
# Contract miners have no machine a validator can probe. One rule for both
# kinds of miner: verified GPUs at list price; on demand, only on machines
# that are online, times the share of the epoch's probes the miner passed.

W1, W2, W3, W4, W5 = (_key(f"Wallet{n}") for n in range(1, 6))
WALLET_UIDS = {W1: 11, W2: 12, W3: 13, W4: 14, W5: 15}
WALLET_OD = {W1: {"rtx4090": 8, "rtx5090": 8}, W2: {"rtx5090": 8}, W3: {"rtx5090": 8}}
WALLET_CT = {W4: {"rtx5090": 32}, W5: {"rtx4090": 16}}


def _five_wallets(commitments=None, uids=WALLET_UIDS):
    """Five miners: three on demand (one with an RTX 4090 and an RTX 5090
    machine, two with an RTX 5090 machine each) and two under private
    contract."""
    said = {W1: "gc1;od=rtx4090:8,rtx5090:8", W2: "gc1;od=rtx5090:8", W3: "gc1;od=rtx5090:8",
            W4: "gc1;ct=rtx5090:32", W5: "gc1;ct=rtx4090:16", **(commitments or {})}
    return capacity.audit_capacity(
        netuid=110, block=BLOCK, audited_at=NOW,
        commitments={hotkey: {"block": 9_640_000, "fields": _fields(text)} for hotkey, text in said.items()},
        uids=uids, providers={w: f"Miner {n}" for n, w in enumerate((W1, W2, W3, W4, W5), 1)}, operators=set(),
        evidence_od=WALLET_OD, evidence_ct=WALLET_CT, prices=PRICES)


def _weights(audit=None, **kw):
    kw.setdefault("online_od", WALLET_OD)
    return capacity.incentive(audit or _five_wallets(), **kw)


def test_contract_miners_earn_by_the_gpus_under_contract():
    """Everything online, every probe passed: each miner's weight is its GPUs
    at list price. The two contract miners, who have no machine a validator
    can probe and got nothing from the scorecards, hold most of it."""
    out = _weights()
    total = 880 + 560 + 560 + 2240 + 640
    assert out["weights"] == {W1: 880 / total, W2: 560 / total, W3: 560 / total, W4: 2240 / total,
                              W5: 640 / total}
    assert sum(out["weights"].values()) == pytest.approx(1.0)
    assert out["weights"][W4] + out["weights"][W5] == pytest.approx(0.5902, abs=1e-4)
    assert (out["version"], out["in_use"], out["online_known"]) == (1, False, True)
    assert out["rules"] == {"on_demand_factor": 1.0, "online_within_seconds": 900}
    by = {m["hotkey"]: m for m in out["miners"]}
    assert [m["hotkey"] for m in out["miners"]] == [m["hotkey"] for m in _five_wallets()["miners"]]
    assert by[W1] == {"hotkey": W1, "uid": 11, "online": {"rtx4090": 8, "rtx5090": 8}, "reports_as": [W1],
                      "probes": {"sent": 0, "passed": 0}, "quality": 1.0,
                      "counted": {"od": {"rtx4090": 8, "rtx5090": 8}, "ct": {}}, "value_cents_per_hour": 880.0}
    assert by[W4]["counted"] == {"od": {}, "ct": {"rtx5090": 32}} and by[W4]["value_cents_per_hour"] == 2240
    # With nothing offline and nothing failed, these are the weights by plain capacity.
    assert out["weights"] == _five_wallets()["weights"]


def test_a_machine_that_stopped_reporting_earns_nothing():
    # Miner 2's only machine is silent, and so is Miner 1's RTX 4090 machine.
    out = _weights(online_od={W1: {"rtx5090": 8}, W3: {"rtx5090": 8}})
    by = {m["hotkey"]: m for m in out["miners"]}
    assert by[W2]["counted"] == {"od": {}, "ct": {}} and by[W2]["value_cents_per_hour"] == 0
    assert by[W1]["counted"]["od"] == {"rtx5090": 8} and by[W1]["value_cents_per_hour"] == 560
    total = 560 + 560 + 2240 + 640
    assert out["weights"] == {W1: 560 / total, W3: 560 / total, W4: 2240 / total, W5: 640 / total}
    # The audit itself is unmoved: the machine is still listed, the verdict still ok.
    assert {m["hotkey"]: m["verdict"] for m in _five_wallets()["miners"]}[W2] == "ok"
    # Online beyond what was committed counts for nothing more.
    audit = _five_wallets({W2: "gc1;od=rtx5090:4"})
    assert {m["hotkey"]: m for m in _weights(audit)["miners"]}[W2]["counted"]["od"] == {"rtx5090": 4}


def test_when_nothing_reported_it_is_our_outage_and_nobody_loses_weight():
    out = _weights(online_od={}, online_known=False)
    assert out["online_known"] is False and out["weights"] == _weights()["weights"]
    assert {m["hotkey"]: m["online"] for m in out["miners"]}[W1] == {"rtx4090": 8, "rtx5090": 8}


def test_failed_probes_take_their_share_of_on_demand_weight_away():
    # Miner 1 passed 9 of its 10 probes; Miner 2 none of 4; Miner 3 was not probed.
    out = _weights(probes={W1: {"sent": 10, "passed": 9}, W2: {"sent": 4, "passed": 0},
                           W4: {"sent": 3, "passed": 0}})
    by = {m["hotkey"]: m for m in out["miners"]}
    assert (by[W1]["quality"], by[W1]["value_cents_per_hour"]) == (0.9, 880 * 0.9)
    assert (by[W2]["quality"], by[W2]["value_cents_per_hour"]) == (0.0, 0.0) and W2 not in out["weights"]
    assert (by[W3]["quality"], by[W3]["probes"]) == (1.0, {"sent": 0, "passed": 0})   # probes only take away
    # A contract miner has nothing to probe: its GPUs count as they are.
    assert by[W4]["value_cents_per_hour"] == 2240
    total = 880 * 0.9 + 560 + 2240 + 640
    assert out["weights"][W1] == 880 * 0.9 / total and out["weights"][W4] == 2240 / total


def test_a_miners_probes_are_those_of_the_hotkeys_its_machines_report_under():
    """A probe is recorded under the hotkey the machine reports under. A
    provider whose machines the operator runs has no probes under its own
    hotkey: without this its on-demand GPUs would never lose anything."""
    operator = _key("TheOperator")
    probes = {operator: {"sent": 4, "passed": 3}, W3: {"sent": 2, "passed": 2}}
    out = _weights(probes=probes, reporters={W1: [operator], W2: [operator], W3: [W3, operator]})
    by = {m["hotkey"]: m for m in out["miners"]}
    assert by[W1]["reports_as"] == [operator] and by[W1]["probes"] == {"sent": 4, "passed": 3}
    assert (by[W1]["quality"], by[W1]["value_cents_per_hour"]) == (0.75, 880 * 0.75)
    assert by[W2]["value_cents_per_hour"] == 560 * 0.75
    # Machines under two hotkeys: the probes of both, added up.
    assert by[W3]["reports_as"] == sorted([W3, operator]) and by[W3]["probes"] == {"sent": 6, "passed": 5}
    # A contract miner has no machine with us: it reports under nobody but itself.
    assert by[W4]["reports_as"] == [W4] and by[W4]["probes"] == {"sent": 0, "passed": 0}
    # Not said: every miner under its own hotkey.
    assert {m["hotkey"]: m["probes"]["sent"] for m in _weights(probes=probes)["miners"]}[W1] == 0


def test_the_owner_can_make_a_gpu_on_demand_count_for_more_or_less():
    double = _weights(on_demand_factor=2)
    total = 2 * (880 + 560 + 560) + 2240 + 640
    assert double["weights"][W1] == 1760 / total and double["weights"][W4] == 2240 / total
    assert double["rules"]["on_demand_factor"] == 2.0
    none = _weights(on_demand_factor=0)
    assert none["weights"] == {W4: 2240 / 2880, W5: 640 / 2880}
    # Anything but a number from 0 up makes no weights at all (infinity would make them all NaN).
    for factor in (float("inf"), float("nan"), -1):
        with pytest.raises(ValueError, match="on_demand_factor"):
            _weights(on_demand_factor=factor)


def test_only_registered_miners_with_something_counted_have_weight():
    # Miner 5's hotkey isn't registered yet: it is in the list, with no weight.
    out = _weights(_five_wallets(uids={w: u for w, u in WALLET_UIDS.items() if w != W5}))
    by = {m["hotkey"]: m for m in out["miners"]}
    assert by[W5]["uid"] is None and by[W5]["value_cents_per_hour"] == 640 and W5 not in out["weights"]
    assert sum(out["weights"].values()) == pytest.approx(1.0)
    # A contract miner that commits more than the contracts on file say: only what is on file counts.
    over = _weights(_five_wallets({W4: "gc1;ct=rtx5090:500"}))
    assert {m["hotkey"]: m for m in over["miners"]}[W4]["counted"]["ct"] == {"rtx5090": 32}
    # Nobody committed: nothing to count, no weights (the scorecards then stand).
    nobody = capacity.audit_capacity(netuid=110, block=BLOCK, audited_at=NOW, commitments={}, uids=WALLET_UIDS,
                                     providers={W1: "Miner 1"}, operators=set(), evidence_od=WALLET_OD,
                                     evidence_ct=WALLET_CT, prices=PRICES)
    assert capacity.incentive(nobody, online_od=WALLET_OD)["weights"] == {}


_probe_ids = itertools.count(1)


def _probe(hotkey, *, success=True, kind="inference_verification", results=None, challenge_id=None, void=None):
    answer = {"hotkey": hotkey, "success": success, "latency_ms": 300.0}
    return {"challenge": {"challenge_id": challenge_id or f"c{next(_probe_ids)}", "hotkey": hotkey, "node_id": "n",
                          "kind": kind, "payload": {"model_id": "m", **({"void": void} if void else {})}},
            "results": [answer] if results is None else results}


def test_probes_are_counted_from_the_reports_own_list():
    probes = [
        _probe(W1), _probe(W1), _probe(W1, success=False),
        _probe(W2, success=False),
        _probe(W3, kind="latency"),                                   # not the validator's canary
        _probe(W3, results=[]),                                       # asked, never answered: not counted
        _probe(W3, results=[{"hotkey": W1, "success": True}]),        # an answer for somebody else
        _probe(W3, results=[{"hotkey": W3, "success": False}, {"hotkey": W3, "success": True}]),   # the first one
        _probe(W3, results=[{"hotkey": W3, "success": "yes"}]),       # only `true` is a pass
        {"challenge": None, "results": []}, "junk",
    ]
    assert capacity.probe_counts(probes) == {W1: {"sent": 3, "passed": 2}, W2: {"sent": 1, "passed": 0},
                                             W3: {"sent": 2, "passed": 0}}
    assert capacity.probe_counts(None) == {} and capacity.probe_counts([]) == {}
    assert capacity.probe_counts("junk") == {}


def test_a_void_probe_and_one_listed_twice_count_for_nobody(auditor):
    failed = _probe(W1, success=False)
    probes = [_probe(W1), failed, dict(failed),                       # the failed one, listed a second time
              _probe(W1, success=False, void="the model is still loading"),
              _probe(W2, void="the validator could not reach its gateway")]
    assert capacity.probe_counts(probes) == {W1: {"sent": 2, "passed": 1}}
    assert auditor.capacity.probe_counts(probes) == capacity.probe_counts(probes)
    # A challenge without an id can't be told from another: each counts.
    anonymous = [_probe(W1), _probe(W1)]
    for item in anonymous:
        del item["challenge"]["challenge_id"]
    assert capacity.probe_counts(anonymous) == auditor.capacity.probe_counts(anonymous) == {
        W1: {"sent": 2, "passed": 2}}


def test_the_auditor_counts_probes_the_same(auditor):
    probes = [_probe(W1), _probe(W1, success=False), _probe(W2, kind="latency"), _probe(W3, results=[]),
              _probe(W3, results=[{"hotkey": W3, "success": False}, {"hotkey": W3, "success": True}]), "junk"]
    assert auditor.capacity.probe_counts(probes) == capacity.probe_counts(probes)
    assert auditor.capacity.PROBE_KIND == capacity.PROBE_KIND
    assert auditor.capacity.probe_counts("junk") == {}


def _reports_now(svc, *node_ids):
    """These machines reported just now (the seed's last report is days ago)."""
    with session_scope(svc.repository.session_factory) as s:
        for node_id in node_ids:
            s.get(NodeInventoryORM, node_id).observed_at = datetime.now(UTC)


def _canary(svc, hotkey, *, success, challenge_id):
    from greencompute_protocol import ProbeChallenge

    svc.repository.save_challenge(ProbeChallenge(challenge_id=challenge_id, hotkey=hotkey, node_id="n",
                                                 kind="inference_verification", payload={"model_id": "m"}))
    svc.repository.add_result(ProbeResult(challenge_id=challenge_id, hotkey=hotkey, node_id="n", latency_ms=300.0,
                                          throughput=40.0, success=success))


def test_the_weights_count_what_the_report_publishes_and_the_auditor_recomputes_them(svc, auditor, monkeypatch):
    """Flag on. Farmer A has one machine online of its two; Farmer B's
    machine is online. The operator runs both, so they report, and are
    probed, under the operator's hotkey: it passed 3 of 4 probes. The
    weights set on chain are the report's `incentive.weights`, the probes
    they counted are the report's own list, and the independent auditor,
    from the report alone, arrives at the same weights."""
    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    _reports_now(svc, "a1", "b1")
    for n, passed in enumerate((True, True, True, False)):
        _canary(svc, OPERATOR, success=passed, challenge_id=f"probe-a{n}")
    # A question the validator could not put to the miner: recorded, void, nobody's failure.
    _canary(svc, OPERATOR, success=False, challenge_id="probe-b0")
    svc.repository.void_challenge("probe-b0", "the model is still loading")

    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    # A probe that lands after the weights were set is the next epoch's.
    _canary(svc, OPERATOR, success=False, challenge_id="probe-late")
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=9_626_040, end_block=9_626_400, netuid=110)
    audit = out.report_json["capacity_audit"]
    incentive = audit["incentive"]

    # Farmer A: 8 RTX 4090 online at 40, three probes of four; its 20 H100 under contract at 200.
    # Farmer B: 8 RTX 5090 online at 70, the same probes. (Its L40S contract has no price: it counts for 0.)
    value_a, value_b = 8 * 40 * 0.75 + 20 * 200, 8 * 70 * 0.75
    assert snapshot.weights == incentive["weights"] == {FARM_A: value_a / (value_a + value_b),
                                                         FARM_B: value_b / (value_a + value_b)}
    assert [sorted(zip(uids, weights)) for uids, weights in svc._chain.weights] == [
        sorted(((201, snapshot.weights[FARM_A]), (202, snapshot.weights[FARM_B])))]
    assert incentive["in_use"] is True and incentive["online_known"] is True and audit["weights_in_use"] is False
    by = {m["hotkey"]: m for m in incentive["miners"]}
    assert by[FARM_A]["probes"] == {"sent": 4, "passed": 3} and by[FARM_A]["online"] == {"rtx4090": 8}
    assert by[FARM_A]["reports_as"] == by[FARM_B]["reports_as"] == [OPERATOR] and by[FARM_B]["quality"] == 0.75
    assert out.report_json["probes"][4]["challenge"]["payload"]["void"] == "the model is still loading"
    assert by[FARM_A]["counted"] == {"od": {"rtx4090": 8}, "ct": {"h100": 20}}
    assert by[OPERATOR]["online"] == {} and by[OPERATOR]["value_cents_per_hour"] == 0
    assert [p["challenge"]["challenge_id"] for p in out.report_json["probes"]] == [
        "probe-a0", "probe-a1", "probe-a2", "probe-a3", "probe-b0"]
    # The weights by plain capacity are still there, as they always were, for auditors that read only those.
    assert audit["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}

    check = _auditors_verdict(auditor, out.report_json, COMMITMENTS, svc._chain.anchors[-1])
    assert check.problems == [] and check.incentive_present and check.incentive_in_use
    assert check.incentive_weights == snapshot.weights and check.weights_in_use is False

    def tampered(change):
        report_json = json.loads(json.dumps(out.report_json))
        change(report_json)
        return _auditors_verdict(auditor, report_json, COMMITMENTS, svc._chain.anchors[-1]).problems

    def stated(report_json, hotkey):
        return next(m for m in report_json["capacity_audit"]["incentive"]["miners"] if m["hotkey"] == hotkey)

    for name, change in {
        "a probe result flipped": lambda r: r["probes"][3]["results"][0].update(success=True),
        "a failed probe left out": lambda r: r["probes"].pop(3),
        "a better quality": lambda r: stated(r, FARM_A).update(quality=1.0),
        "the void probe counted": lambda r: r["probes"][4]["challenge"]["payload"].pop("void"),
        "a failed probe called void": lambda r: r["probes"][3]["challenge"]["payload"].update(void="our fault"),
        "said to report under another hotkey": lambda r: stated(r, FARM_A).update(reports_as=[FARM_A]),
        "more GPUs online than listed": lambda r: stated(r, FARM_B)["online"].update(rtx5090=12),
        "an offline machine counted": lambda r: stated(r, FARM_A)["counted"]["od"].update(rtx4090=16),
        "a rounded weight": lambda r: r["capacity_audit"]["incentive"]["weights"].update(
            {FARM_A: round(snapshot.weights[FARM_A], 6)}),
        "a miner left out": lambda r: r["capacity_audit"]["incentive"]["miners"].pop(),
        "another factor than the one stated": lambda r: stated(r, FARM_B).update(value_cents_per_hour=1120),
        "a version it doesn't know": lambda r: r["capacity_audit"]["incentive"].update(version=2),
        "no word on whether it is in use": lambda r: r["capacity_audit"]["incentive"].pop("in_use"),
    }.items():
        assert tampered(change), name
    # The factor is part of the report: with another one stated, other values follow.
    assert tampered(lambda r: r["capacity_audit"]["incentive"]["rules"].update(on_demand_factor=2))


def test_with_the_flag_off_the_incentive_is_a_dry_run(svc, auditor):
    _reports_now(svc, "a1", "a2", "b1")
    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    out = svc.generate_audit_report(epoch_id=EPOCH, start_block=9_626_040, end_block=9_626_400, netuid=110)
    incentive = out.report_json["capacity_audit"]["incentive"]
    assert set(snapshot.weights) == {OPERATOR} and [uids for uids, _ in svc._chain.weights] == [[155]]
    assert incentive["in_use"] is False and incentive["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    check = _auditors_verdict(auditor, out.report_json, COMMITMENTS, svc._chain.anchors[-1])
    assert check.problems == [] and check.incentive_present and not check.incentive_in_use
    # A report from before this section is checked exactly as before.
    older = json.loads(json.dumps(out.report_json))
    del older["capacity_audit"]["incentive"]
    check = _auditors_verdict(auditor, older, COMMITMENTS, svc._chain.anchors[-1])
    assert check.problems == [] and not check.incentive_present and check.incentive_weights == {}


def test_every_miner_and_model_gets_its_turn_at_the_canary(svc, monkeypatch):
    """It used to pick by the current minute modulo the number of pairs:
    with a tick every 5 minutes and 5 pairs, one pair was probed for ever."""
    from greencompute_protocol import FluxState

    pairs = [(W1, "a"), (W1, "b"), (W2, "a"), (W3, "a"), (W3, "b")]
    for hotkey in (W1, W2, W3):
        svc._flux_states[(hotkey, "n")] = FluxState(
            hotkey=hotkey, node_id="n", total_gpus=8,
            inference_assignments={model: [0] for h, model in pairs if h == hotkey} | {"idle": []})
    asked = []
    monkeypatch.setattr(svc, "run_inference_canary", lambda hotkey, model_id: asked.append((hotkey, model_id)))
    for _ in range(10):
        svc.run_attestation_tick()
    assert asked == sorted(pairs) * 2


NEXT_EPOCH = "110-9626760"


def _close_epoch(svc, epoch_id, end_block):
    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=epoch_id)
    out = svc.generate_audit_report(epoch_id=epoch_id, start_block=end_block - 360, end_block=end_block, netuid=110)
    return snapshot, out.report_json


def _nothing_published(svc):
    with session_scope(svc.repository.session_factory) as s:
        return s.query(WeightSnapshotORM).count() == 0 and svc._chain.weights == []


def test_an_audit_that_cannot_be_made_sets_no_weights_and_is_tried_again(svc, monkeypatch):
    """Flag on, and the chain doesn't answer. Falling back to the
    scorecards would hand that whole epoch to whoever they favour (one
    hotkey, today). Nothing is published: the weights on chain stay as they
    are, and the worker tries the epoch again at its next check."""
    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    good_chain, svc._chain = svc._chain, FakeChain(fail_read=True)
    for _ in range(3):   # every try reads the chain again: a failure is not remembered
        with pytest.raises(validator_services.CapacityAuditUnavailable):
            svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    assert svc._chain.reads == 3 and _nothing_published(svc) and svc._capacity_weights_used == set()
    # By hand too, and the route says so instead of failing without a word.
    with pytest.raises(validator_services.CapacityAuditUnavailable):
        svc.publish_weight_snapshot(netuid=110)
    monkeypatch.setattr(validator_routes, "service", svc)
    monkeypatch.setattr(validator_routes, "require_admin_api_key", lambda *a, **k: None)
    with pytest.raises(HTTPException) as refused:
        validator_routes.publish_weights(netuid=110, authorization=None, x_api_key=None)
    assert refused.value.status_code == 503 and _nothing_published(svc)

    # The chain answers: the same epoch closes, with its own audit.
    svc._chain = good_chain
    snapshot, report_json = _close_epoch(svc, EPOCH, 9_626_400)
    assert snapshot.weights == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    assert report_json["capacity_audit"]["incentive"]["in_use"] is True
    assert report_json["weight_snapshot"]["weights"] == snapshot.weights


def test_with_the_flag_off_an_epoch_without_an_audit_is_exactly_as_before(svc):
    svc._chain = FakeChain(fail_read=True)
    snapshot, report_json = _close_epoch(svc, EPOCH, 9_626_400)
    assert set(snapshot.weights) == {OPERATOR} and "capacity_audit" not in report_json
    assert [uids for uids, _ in svc._chain.weights] == [[155]] and svc._chain.reads == 1


def test_probes_that_cannot_be_read_leave_the_epoch_without_an_audit(svc, monkeypatch):
    """The audit counts the report's own probes: without them there is no
    audit. Flag off, weights don't read it at all. Flag on, no weights are
    set and the epoch is tried again (it used to escape as a bare error)."""
    def broken(now=None):
        raise RuntimeError("the database is away")

    working = svc._probe_records
    monkeypatch.setattr(svc, "_probe_records", broken)
    snapshot = svc.publish_weight_snapshot(netuid=110, epoch_id=EPOCH)
    assert set(snapshot.weights) == {OPERATOR} and svc._capacity_audits == {} and svc._chain.reads == 0
    assert svc.capacity_audit_for_epoch(EPOCH, 110) is None and svc._chain.reads == 0

    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    with pytest.raises(validator_services.CapacityAuditUnavailable):
        svc.publish_weight_snapshot(netuid=110, epoch_id=NEXT_EPOCH)
    assert NEXT_EPOCH not in svc._capacity_audits and svc._capacity_weights_used == set()
    monkeypatch.setattr(svc, "_probe_records", working)
    assert svc.publish_weight_snapshot(netuid=110, epoch_id=NEXT_EPOCH).weights == {FARM_A: SHARE_A, FARM_B: SHARE_B}


def test_weights_that_cannot_be_made_leave_the_audit_standing(svc, auditor, monkeypatch):
    """The audit and the weights that follow it are made apart: when the
    weights can't be (a factor that is no number, say), the audit is still
    in the report and on chain, as it was before there were such weights."""
    monkeypatch.setattr(validator_services.validator_settings, "capacity_on_demand_factor", float("inf"))
    snapshot, report_json = _close_epoch(svc, EPOCH, 9_626_400)
    audit = report_json["capacity_audit"]
    assert "incentive" not in audit and audit["weights"] == {FARM_A: SHARE_A, FARM_B: SHARE_B}
    assert set(snapshot.weights) == {OPERATOR}
    check = _auditors_verdict(auditor, report_json, COMMITMENTS, svc._chain.anchors[-1])
    assert check.problems == [] and not check.incentive_present
    # With the flag on there are no weights to follow: none are set until it is put right.
    monkeypatch.setattr(validator_services.validator_settings, "weights_from_capacity_audit", True)
    with pytest.raises(validator_services.CapacityAuditUnavailable):
        svc.publish_weight_snapshot(netuid=110, epoch_id=NEXT_EPOCH)


def test_a_miner_cannot_answer_the_canary_itself(svc):
    """The canary's answer is the validator's own observation. The route
    miners post probe results to used to take one for a canary too, if it
    got there before the validator's: a miner marking its own exam."""
    from greencompute_protocol import ProbeChallenge

    svc.repository.save_challenge(ProbeChallenge(challenge_id="canary-1", hotkey=OPERATOR, node_id="a1",
                                                 kind="inference_verification", payload={"model_id": "m"}))
    mine = ProbeResult(challenge_id="canary-1", hotkey=OPERATOR, node_id="a1", latency_ms=1.0, throughput=999.0,
                       success=True)
    with pytest.raises(validator_services.InvalidProbeResultError, match="answered by the validator"):
        svc.submit_probe_result(mine)
    assert svc.repository.get_result("canary-1", OPERATOR) is None
    # Any other kind of probe is the miner's to answer, as before.
    svc.repository.save_challenge(ProbeChallenge(challenge_id="latency-1", hotkey=OPERATOR, node_id="a1",
                                                 kind="latency", payload={}))
    svc.submit_probe_result(mine.model_copy(update={"challenge_id": "latency-1"}))
    assert svc.repository.get_result("latency-1", OPERATOR) is not None


def test_a_question_the_validator_could_not_ask_is_void(svc, monkeypatch):
    """The canary goes through our own gateway. When the question never
    reached a model the miner had ready, the failure is not the miner's:
    the probe is recorded as it always was (the scorecards read it as
    before) and marked void, and the weights that follow the audit leave it
    out. When the gateway took the question and the miner's side failed, it
    counts."""
    import io
    import urllib.error
    import urllib.request

    settings = validator_services.validator_settings
    monkeypatch.setattr(settings, "gateway_url", "http://gateway.test")
    monkeypatch.setattr(settings, "inference_canary_api_key", "canary-key")

    def http(code):
        return urllib.error.HTTPError("http://gateway.test", code, "no", {}, io.BytesIO(b"{}"))

    def asked(outcome):
        def urlopen(req, timeout=None):
            raise outcome
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        result = svc.run_inference_canary(OPERATOR, "qwen")
        challenge = svc.repository.get_challenge(result.challenge_id)
        assert result.success is False and result.readiness_failures == 1    # recorded as it always was
        return challenge.payload.get("void")

    assert asked(http(409)) == "the model is still loading"
    assert asked(http(404)) == "the gateway does not know the model"
    assert asked(http(401)) == asked(http(403)) == "the gateway refused the validator's key"
    assert asked(http(429)) == "the gateway rate-limited the validator"
    assert asked(http(402)) == "the validator's account has no credit"
    for unreachable in (ConnectionRefusedError(111, "refused"), ConnectionResetError(104, "reset"),
                        __import__("socket").gaierror(-2, "no such host")):
        assert asked(urllib.error.URLError(unreachable)) == "the validator could not reach its gateway"
    assert asked(ConnectionResetError(104, "reset")) == "the validator could not reach its gateway"
    assert asked(http(500)) == "the gateway failed on its own"
    # A 503 that says the model is at capacity: it is working, on customers' requests.
    from greencompute_gateway.domain.routing import ModelUnavailableError
    from greencompute_gateway.infrastructure.inference_client import InferenceBusyError
    from greencompute_gateway.transport.routes import _inference_failure

    def gateway_answer(exc):
        failure = _inference_failure(exc)
        body = json.dumps({"detail": failure.detail, "error": {"code": failure.error_code}}).encode()
        return urllib.error.HTTPError("http://gateway.test", failure.status_code, "no", {}, io.BytesIO(body))

    busy = gateway_answer(InferenceBusyError("busy", status_code=503))
    assert busy.code == 503 and asked(busy) == "the model is at capacity with customers' requests"
    # The miner's own: no replica can serve, the model failed or took too long.
    down = gateway_answer(ModelUnavailableError("no replica of qwen can serve right now"))
    assert down.code == 503 and asked(down) is None
    for theirs in (http(503), http(502), http(504), TimeoutError("timed out"),
                   urllib.error.URLError(TimeoutError("timed out"))):
        assert asked(theirs) is None
    for junk in (None, b"", b"not json", b"[]", b'{"detail": 5}', b'{"detail": {"message": 5}}'):
        assert ValidatorService._model_at_capacity(junk) is False
    # No gateway address or key to ask with: void as well.
    monkeypatch.setattr(settings, "inference_canary_api_key", None)
    result = svc.run_inference_canary(OPERATOR, "qwen")
    assert svc.repository.get_challenge(result.challenge_id).payload["void"].startswith("the validator has no")

    # The report lists them all; the count for the weights is the six that were the miner's.
    counts = capacity.probe_counts(svc._probe_records())
    assert counts == {OPERATOR: {"sent": 6, "passed": 0}}


def test_a_contract_miners_gpus_under_contract_are_its_contract_evidence(repo):
    """A contract miner keeps bare metal for the platform's contract
    customers. Staff set its GPUs under contract on its provider record
    (`terms.contract_gpus`); they are its contract evidence, beside any
    customer contract linked to it, and never touch the contracts (revenue)."""
    seed(repo.session_factory)
    sf = repo.session_factory
    miner = report.create_farmer(sf, name="Contract miner W4", hotkey=W4,
                                 terms={"contract_gpus": {"RTX 5090": 240}})
    assert miner["terms"]["contract_gpus"] == {"rtx5090": 240}
    evidence = capacity_evidence.load_evidence(sf, now=NOW)
    assert evidence["ct"][W4] == {"rtx5090": 240} and evidence["providers"][W4] == miner["public_label"]
    assert evidence["ct"][FARM_A] == EVIDENCE["ct"][FARM_A] and evidence["contract_rates"] == EVIDENCE["contract_rates"]
    # Payment terms left out keep their value; GPUs can be changed on their own.
    report.update_farmer(sf, miner["farmer_id"], {"terms": {"contract_gpus": {"rtx5090": 200}}})
    assert capacity_evidence.load_evidence(sf, now=NOW)["ct"][W4] == {"rtx5090": 200}
    for bad in ({"contract_gpus": {"rtx5090": -1}}, {"contract_gpus": {"rtx5090": True}},
                {"contract_gpus": [240]}, {"contract_gpus": {"": 3}}):
        with pytest.raises(report.ReportError):
            report.update_farmer(sf, miner["farmer_id"], {"terms": bad})
    # A customer contract the miner serves runs on those GPUs: the larger of the two, never the sum.
    signed = report.create_contract(sf, {"name": "Served", "farmer_id": miner["farmer_id"], "gpu_model": "rtx5090",
                                         "gpu_count": 150, "monthly_usd": 1000, "starts_on": "2026-11-01"})
    assert capacity_evidence.load_evidence(sf, now=NOW)["ct"][W4] == {"rtx5090": 200}
    report.update_contract(sf, signed["contract_id"], {"gpu_count": 260})
    assert capacity_evidence.load_evidence(sf, now=NOW)["ct"][W4] == {"rtx5090": 260}
    report.update_contract(sf, signed["contract_id"], {"archived": True})
    # Archived: no longer evidence.
    report.update_farmer(sf, miner["farmer_id"], {"archived": True})
    assert W4 not in capacity_evidence.load_evidence(sf, now=NOW)["ct"]
