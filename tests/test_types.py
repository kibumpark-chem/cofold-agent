"""Shared models: tool results, provenance, residue ranges, chain specs."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from cofold_agent.errors import ErrorCode, InvalidInputError, MissingDependencyError
from cofold_agent.runmode import RunMode, default_run_mode
from cofold_agent.types import (
    ChainKind,
    ChainSpec,
    Provenance,
    ResidueRange,
    TargetSpec,
    ToolResult,
    TypedError,
    canonical_hash,
    parse_ranges,
    total_length,
)


class _Payload(BaseModel):
    value: int


def _prov(**kw) -> Provenance:
    base = dict(tool="t", version="0", run_mode=RunMode.REPLAY, inputs_hash="abc")
    base.update(kw)
    return Provenance(**base)


# --------------------------------------------------------------------------- ToolResult
def test_success_and_failure_shapes():
    ok = ToolResult[_Payload].success(_Payload(value=1), _prov())
    assert ok.ok and ok.data.value == 1 and ok.error is None

    bad = ToolResult[_Payload].failure(
        MissingDependencyError("mafft is not installed", program="mafft"), _prov()
    )
    assert not bad.ok
    assert bad.data is None
    assert bad.error.code is ErrorCode.MISSING_DEPENDENCY
    assert bad.error.details == {"program": "mafft"}


def test_inconsistent_results_are_impossible_to_build():
    with pytest.raises(ValidationError):
        ToolResult[_Payload](ok=True, data=None, provenance=_prov())
    with pytest.raises(ValidationError):
        ToolResult[_Payload](ok=False, provenance=_prov())
    with pytest.raises(ValidationError):
        ToolResult[_Payload](
            ok=True,
            data=_Payload(value=1),
            error=TypedError(code=ErrorCode.NOT_FOUND, message="x"),
            provenance=_prov(),
        )


def test_an_unexpected_exception_still_becomes_a_typed_error():
    err = TypedError.from_exception(ValueError("boom"))
    assert err.code is ErrorCode.INVALID_INPUT
    assert "boom" in err.message
    assert err.details["exception_type"] == "ValueError"


def test_results_round_trip_through_json():
    ok = ToolResult[_Payload].success(_Payload(value=7), _prov(artifacts=("/w/a.json",)))
    again = ToolResult[_Payload].model_validate_json(ok.model_dump_json())
    assert again.data.value == 7
    assert again.provenance.artifacts == ("/w/a.json",)
    assert again.provenance.run_mode is RunMode.REPLAY


# --------------------------------------------------------------------------- hashing
def test_canonical_hash_is_stable_and_order_independent():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})
    assert len(canonical_hash({"a": 1})) == 16


def test_canonical_hash_accepts_models():
    assert canonical_hash(_Payload(value=1)) == canonical_hash({"value": 1})


# --------------------------------------------------------------------------- ranges
def test_parses_alphapulldown_style_chop_spec():
    ranges = parse_ranges("1-120:180-310")
    assert [(r.start, r.end) for r in ranges] == [(1, 120), (180, 310)]
    assert total_length(ranges) == 120 + 131


@pytest.mark.parametrize("spec", ["1-120,180-310", " 1 - 120 : 180 - 310 "])
def test_comma_separator_and_whitespace_are_accepted(spec: str):
    assert [(r.start, r.end) for r in parse_ranges(spec)] == [(1, 120), (180, 310)]


def test_single_residue_is_a_range_of_one():
    (only,) = parse_ranges("55")
    assert (only.start, only.end, only.length) == (55, 55, 1)


def test_indices0_is_the_zero_based_slice():
    assert list(ResidueRange(start=3, end=5).indices0()) == [2, 3, 4]


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "   ",
        "abc",
        "0-10",  # numbering is 1-based
        "10-3",  # descending
        "1-50:40-90",  # overlapping would duplicate residues in the fragment
        "100-200:1-50",  # out of order
    ],
)
def test_malformed_or_overlapping_specs_are_refused(spec: str):
    with pytest.raises(InvalidInputError):
        parse_ranges(spec)


def test_adjacent_ranges_are_fine():
    assert total_length(parse_ranges("1-10:11-20")) == 20


# --------------------------------------------------------------------------- chains
def test_protein_chain_requires_a_sequence():
    with pytest.raises(ValidationError):
        ChainSpec(kind=ChainKind.PROTEIN, label="A")


def test_ligand_needs_exactly_one_of_ccd_or_smiles():
    assert ChainSpec(kind=ChainKind.LIGAND, label="atp", ccd_codes=("ATP",))
    assert ChainSpec(kind=ChainKind.LIGAND, label="x", smiles="CCO")
    with pytest.raises(ValidationError):
        ChainSpec(kind=ChainKind.LIGAND, label="x")
    with pytest.raises(ValidationError):
        ChainSpec(kind=ChainKind.LIGAND, label="x", ccd_codes=("ATP",), smiles="CCO")


def test_a_polymer_cannot_carry_ligand_fields():
    with pytest.raises(ValidationError):
        ChainSpec(kind=ChainKind.PROTEIN, label="A", sequence="MKT", smiles="CCO")


def test_kind_properties_drive_msa_decisions():
    assert ChainKind.PROTEIN.has_msa and ChainKind.RNA.has_msa
    assert not ChainKind.DNA.has_msa
    assert not ChainKind.LIGAND.has_msa
    assert ChainKind.DNA.is_polymer and not ChainKind.LIGAND.is_polymer


def test_target_rejects_duplicate_labels_and_emptiness():
    a = ChainSpec(kind=ChainKind.PROTEIN, label="A", sequence="MKT")
    with pytest.raises(ValidationError):
        TargetSpec(name="t", chains=())
    with pytest.raises(ValidationError):
        TargetSpec(name="t", chains=(a, a))


def test_polymer_chains_filters_ligands():
    target = TargetSpec(
        name="t",
        chains=(
            ChainSpec(kind=ChainKind.PROTEIN, label="A", sequence="MKT"),
            ChainSpec(kind=ChainKind.LIGAND, label="mg", ccd_codes=("MG",)),
        ),
    )
    assert [c.label for c in target.polymer_chains] == ["A"]


# --------------------------------------------------------------------------- run mode
def test_run_mode_capabilities():
    assert RunMode.LIVE.may_submit and RunMode.RECORD.may_submit
    assert not RunMode.DRY_RUN.may_submit and not RunMode.REPLAY.may_submit
    assert RunMode.REPLAY.is_offline and RunMode.DRY_RUN.is_offline


def test_default_run_mode_is_the_safe_one(monkeypatch):
    monkeypatch.delenv("COFOLD_RUN_MODE", raising=False)
    assert default_run_mode() is RunMode.DRY_RUN
    monkeypatch.setenv("COFOLD_RUN_MODE", "live")
    assert default_run_mode() is RunMode.LIVE
    monkeypatch.setenv("COFOLD_RUN_MODE", "turbo")
    with pytest.raises(ValueError, match="not a run mode"):
        default_run_mode()
