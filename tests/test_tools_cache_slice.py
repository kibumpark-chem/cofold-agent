"""`cache_and_slice_features`, and the tool wrapper it runs inside."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import Af3Fasta, CachedChain, Template, cache_key
from cofold_agent.errors import ErrorCode
from cofold_agent.msa.a3m import parse_a3m
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import TOOL_REGISTRY, ToolContext, run_tool
from cofold_agent.types import ChainKind

PARENT = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"  # 30 residues


@pytest.fixture
def external_cache(tmp_path: Path) -> Path:
    """An af3fasta cache we may read but must not write to."""
    cache = tmp_path / "external" / "_pipeline" / "msa_cache"
    cache.mkdir(parents=True)
    unpaired = parse_a3m(
        f">query\n{PARENT}\n"
        f">hit_plain\n{PARENT[:10]}-{PARENT[11:]}\n"
        f">hit_insert\n{PARENT[:5]}xy{PARENT[5:]}\n"
    )
    paired = parse_a3m(f">query\n{PARENT}\n>sp|P1|A_HUMAN x\n{PARENT[:-1]}-\n")
    chain = CachedChain(
        key=cache_key(ChainKind.PROTEIN, PARENT),
        kind=ChainKind.PROTEIN,
        sequence=PARENT,
        label="PARENT",
        unpaired_msa=unpaired,
        paired_msa=paired,
        templates=(
            Template(
                mmcif="data_A\n",
                query_indices=tuple(range(0, 12)),
                template_indices=tuple(range(100, 112)),
            ),
            Template(
                mmcif="data_B\n",
                query_indices=(25, 26, 27, 28, 29),
                template_indices=(5, 6, 7, 8, 9),
            ),
        ),
    )
    Af3Fasta.write_cache_entry(cache, chain)
    return cache


@pytest.fixture
def context(tmp_path: Path, external_cache: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work", [external_cache])
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


def slice_call(context: ToolContext, external_cache: Path, **kwargs):
    payload = {"cache_dir": str(external_cache), "sequence": PARENT, **kwargs}
    return run_tool("cache_and_slice_features", payload, context)


# ------------------------------------------------------------------------ indexing
def test_indexing_reports_the_parent_without_slicing(context, external_cache):
    result = slice_call(context, external_cache)
    assert result.ok, result.error
    data = result.data
    assert data.sliced is False
    assert data.cache_hit is True
    assert data.sequence == PARENT
    assert data.unpaired_depth == 3 and data.paired_depth == 2
    assert data.n_templates == 2
    assert data.residue_map == tuple(range(1, 31))


def test_a_chain_absent_from_the_cache_is_a_typed_not_found(context, external_cache):
    result = slice_call(context, external_cache, sequence="MMMMMMMMMM")
    assert not result.ok
    assert result.error.code is ErrorCode.NOT_FOUND


# ------------------------------------------------------------------------- slicing
def test_slicing_keeps_sequence_msa_and_templates_consistent(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30")
    assert result.ok, result.error
    data = result.data

    expected = PARENT[0:12] + PARENT[25:30]
    assert data.sequence == expected
    assert data.n_residues == 17
    assert data.residue_map == tuple(list(range(1, 13)) + list(range(26, 31)))
    assert data.cache_key == cache_key(ChainKind.PROTEIN, expected)

    entry = Af3Fasta.read_cache_entry(context.fragment_cache, data.cache_key)
    assert entry.sequence == expected
    assert entry.unpaired_msa.n_columns == 17
    assert {row.n_columns for row in entry.unpaired_msa.rows} == {17}
    assert entry.paired_msa.n_columns == 17


def test_template_indices_are_renumbered_into_the_fragment(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30")
    entry = Af3Fasta.read_cache_entry(context.fragment_cache, result.data.cache_key)
    first, second = entry.templates
    assert first.query_indices == tuple(range(12))
    assert first.template_indices == tuple(range(100, 112))
    # Parent columns 25-29 become fragment columns 12-16.
    assert second.query_indices == (12, 13, 14, 15, 16)
    assert second.template_indices == (5, 6, 7, 8, 9)


def test_a_template_outside_the_fragment_is_dropped_and_reported(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12")
    data = result.data
    assert data.n_parent_templates == 2
    assert data.n_templates == 1, "the 26-30 template has nothing left"
    assert data.dropped_templates == 1
    assert data.dropped_template_reasons


def test_templates_can_be_excluded_entirely(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30", include_templates=False)
    assert result.data.n_templates == 0


def test_paired_msa_can_be_excluded(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30", include_paired=False)
    assert result.data.paired_depth == 0
    entry = Af3Fasta.read_cache_entry(context.fragment_cache, result.data.cache_key)
    assert entry.paired_msa is None


# ------------------------------------------------------------- over-cropping guardrail
@pytest.mark.parametrize("ranges", ["1-2", "1-9"])
def test_chops_below_the_absolute_floor_are_refused(context, external_cache, ranges: str):
    result = slice_call(context, external_cache, ranges=ranges)
    assert not result.ok
    assert result.error.code is ErrorCode.INVALID_INPUT
    assert "below the floor" in result.error.message


def test_the_absolute_floor_can_be_lowered_for_a_peptide(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-5", min_kept_residues=5)
    assert result.ok, result.error
    assert result.data.n_residues == 5


def test_a_small_fraction_warns_but_is_allowed(context, external_cache):
    # 10 of 30 residues is 33%; force the warning threshold instead.
    result = slice_call(context, external_cache, ranges="1-10", warn_kept_fraction=0.5)
    assert result.ok, result.error
    assert result.data.kept_fraction == pytest.approx(10 / 30)
    assert result.data.warnings
    assert "only 10 residues remain" in result.data.warnings[0]
    assert "BSA, contacts, cLIA, iLIS" in result.data.warnings[0]


def test_a_small_domain_of_a_large_protein_is_not_blocked(context, external_cache):
    # The point of not hard-refusing on fraction: 5% of a 3,000-residue protein
    # is 150 residues, which would block an ordinary domain or a SLiM screen.
    # Here 10 of 30 is 33%, clear of the warning threshold and never a refusal.
    result = slice_call(context, external_cache, ranges="1-10")
    assert result.ok, result.error
    assert result.data.n_residues == 10
    assert result.data.kept_fraction == pytest.approx(1 / 3)


def test_a_generous_chop_warns_about_nothing(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-25")
    assert result.ok and result.data.warnings == ()


def test_a_chop_past_the_end_is_refused(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:200-300")
    assert not result.ok
    assert "runs to residue 300" in result.error.message


# ------------------------------------------------------------------ cache behaviour
def test_the_second_identical_slice_is_a_cache_hit(context, external_cache):
    first = slice_call(context, external_cache, ranges="1-12:26-30")
    assert first.data.cache_hit is False
    second = slice_call(context, external_cache, ranges="1-12:26-30")
    assert second.data.cache_hit is True
    assert second.data.cache_key == first.data.cache_key


def test_the_fragment_cache_is_recognisable_to_af3(context, external_cache):
    slice_call(context, external_cache, ranges="1-12:26-30")
    assert Af3Fasta.is_cache_dir(context.fragment_cache), "af3 --msa-from relies on this"


def test_the_external_cache_is_never_written_to(context, external_cache):
    before = sorted(p.relative_to(external_cache) for p in external_cache.rglob("*"))
    slice_call(context, external_cache, ranges="1-12:26-30")
    after = sorted(p.relative_to(external_cache) for p in external_cache.rglob("*"))
    assert before == after


def test_sidecars_live_in_the_workspace_not_the_external_cache(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30")
    provenance = result.data.provenance_path
    assert provenance.is_file()
    assert context.workspace.contains(provenance)
    assert external_cache not in provenance.parents

    stored = json.loads(provenance.read_text())
    assert stored["parent_cache_key"] == cache_key(ChainKind.PROTEIN, PARENT)
    assert stored["residue_map"] == list(result.data.residue_map)
    assert stored["ranges"] == "1-12:26-30"


def test_writing_the_entry_can_be_suppressed(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30", write_cache_entry=False)
    assert result.ok
    assert result.data.entry_dir is None
    assert not Af3Fasta.has_entry(context.fragment_cache, result.data.cache_key)


# ------------------------------------------------------------------- tool plumbing
def test_the_tool_is_registered_with_schemas():
    spec = TOOL_REGISTRY["cache_and_slice_features"]
    described = spec.describe()
    assert described["input_schema"]["type"] == "object"
    assert "summary" in described


def test_invalid_input_comes_back_as_a_typed_result_not_an_exception(context, external_cache):
    result = run_tool("cache_and_slice_features", {"cache_dir": str(external_cache)}, context)
    assert not result.ok
    assert result.error.code is ErrorCode.INVALID_INPUT
    assert result.error.details["errors"]


def test_giving_both_identifiers_is_refused(context, external_cache):
    result = slice_call(context, external_cache, cache_key="protein_" + "a" * 20)
    assert not result.ok
    assert "exactly one" in json.dumps(result.error.details)


def test_provenance_records_mode_and_timing(context, external_cache):
    result = slice_call(context, external_cache, ranges="1-12:26-30")
    assert result.provenance.tool == "cache_and_slice_features"
    assert result.provenance.run_mode is RunMode.DRY_RUN
    assert result.provenance.duration_s >= 0


def test_unknown_tool_names_raise_rather_than_return(context):
    from cofold_agent.errors import InvalidInputError

    with pytest.raises(InvalidInputError, match="unknown tool"):
        run_tool("no_such_tool", {}, context)


def test_a_path_outside_the_workspace_is_refused(context, tmp_path: Path):
    result = run_tool(
        "cache_and_slice_features",
        {"cache_dir": str(tmp_path / "elsewhere"), "sequence": PARENT},
        context,
    )
    assert not result.ok
    assert result.error.code is ErrorCode.PATH_ESCAPE
