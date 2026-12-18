"""`inspect_target_and_msa`: the diagnosis a planner reasons from."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import Af3Fasta, CachedChain, cache_key
from cofold_agent.msa.a3m import A3mMsa, A3mRow
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import ToolContext, run_tool
from cofold_agent.tools.inspect_msa import STATS_FILE, bucket_for
from cofold_agent.types import ChainKind, ChainSpec, DiagnosticCode, Severity, TargetSpec

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def chain_sequence(seed: int, length: int = 60) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def alignment(query: str, headers: list[str], *, diverse: bool = True, seed: int = 0) -> A3mMsa:
    rng = random.Random(seed)
    rows = [A3mRow(header="query", sequence=query)]
    for index, header in enumerate(headers):
        if diverse:
            body = "".join(rng.choice(ALPHABET) for _ in query)
        else:
            body = query[:-1] + ALPHABET[index % len(ALPHABET)]
        rows.append(A3mRow(header=header, sequence=body))
    return A3mMsa(rows)


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    path = tmp_path / "external_cache"
    path.mkdir()
    return path


@pytest.fixture
def context(tmp_path: Path, cache: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work", [cache])
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


def store(cache: Path, sequence: str, msa: A3mMsa, label: str = "chain") -> str:
    key = cache_key(ChainKind.PROTEIN, sequence)
    Af3Fasta.write_cache_entry(
        cache,
        CachedChain(
            key=key, kind=ChainKind.PROTEIN, sequence=sequence, label=label, unpaired_msa=msa
        ),
    )
    return key


def protein(label: str, sequence: str, copies: int = 1) -> ChainSpec:
    return ChainSpec(kind=ChainKind.PROTEIN, label=label, sequence=sequence, copies=copies)


def inspect(context: ToolContext, chains: list[ChainSpec], cache: Path | None = None, **kw):
    payload = {
        "target": TargetSpec(name="t", chains=tuple(chains)).model_dump(mode="json"),
        **({"cache_dir": str(cache)} if cache else {}),
        **kw,
    }
    return run_tool("inspect_target_and_msa", payload, context)


# --------------------------------------------------------------------------- basics
def test_reports_sizes_without_a_cache(context):
    a, b = chain_sequence(1), chain_sequence(2, 40)
    result = inspect(context, [protein("A", a), protein("B", b, copies=2)])
    assert result.ok, result.error
    data = result.data
    assert data.total_tokens == 60 + 2 * 40
    assert data.af3_bucket == bucket_for(data.total_tokens)
    assert [c.label for c in data.chains] == ["A", "B"]
    assert data.n_cached_chains == 0
    assert data.n_uncached_chains == 2


def test_uncached_chains_still_get_their_key(context):
    sequence = chain_sequence(1)
    result = inspect(context, [protein("A", sequence)])
    report = result.data.chains[0]
    assert report.cache_key == cache_key(ChainKind.PROTEIN, sequence)
    assert report.cached is False
    assert report.statistics is None


def test_cached_chains_are_summarised(context, cache):
    sequence = chain_sequence(1)
    store(cache, sequence, alignment(sequence, [f"sp|P{i}|X{i}_HUMAN x" for i in range(30)]))
    result = inspect(context, [protein("A", sequence)], cache)
    report = result.data.chains[0]
    assert report.cached
    assert report.statistics.depth == 31
    assert result.data.n_cached_chains == 1


def test_ligands_and_dna_are_counted_but_not_searched(context):
    result = inspect(
        context,
        [
            protein("A", chain_sequence(1)),
            ChainSpec(kind=ChainKind.LIGAND, label="atp", ccd_codes=("ATP",)),
            ChainSpec(kind=ChainKind.DNA, label="site", sequence="ACGTACGT"),
        ],
    )
    by_label = {c.label: c for c in result.data.chains}
    assert by_label["atp"].cache_key is None
    assert by_label["site"].cache_key is None, "AF3 searches no MSA for DNA"
    assert by_label["site"].tokens == 8


# ---------------------------------------------------------------------- statistics
def test_statistics_are_cached_in_the_workspace_sidecar(context, cache):
    sequence = chain_sequence(1)
    key = store(cache, sequence, alignment(sequence, [f"h{i}" for i in range(20)]))

    first = inspect(context, [protein("A", sequence)], cache)
    assert first.data.chains[0].statistics_from_cache is False
    sidecar = context.sidecar_dir(key) / STATS_FILE
    assert sidecar.is_file()
    assert context.workspace.contains(sidecar)
    assert cache not in sidecar.parents, "the external cache stays untouched"

    second = inspect(context, [protein("A", sequence)], cache)
    assert second.data.chains[0].statistics_from_cache is True

    again = inspect(context, [protein("A", sequence)], cache, recompute_stats=True)
    assert again.data.chains[0].statistics_from_cache is False


def test_coverage_profile_is_off_by_default(context, cache):
    sequence = chain_sequence(1)
    store(cache, sequence, alignment(sequence, [f"h{i}" for i in range(5)]))
    off = inspect(context, [protein("A", sequence)], cache)
    assert off.data.chains[0].statistics.coverage_profile == ()
    on = inspect(context, [protein("A", sequence)], cache, coverage_profile=True)
    assert len(on.data.chains[0].statistics.coverage_profile) == 60


# --------------------------------------------------------------------- diagnostics
def codes(result) -> set[DiagnosticCode]:
    return {d.code for d in result.data.diagnostics}


def test_a_redundant_alignment_is_flagged_shallow(context, cache):
    sequence = chain_sequence(1)
    store(cache, sequence, alignment(sequence, [f"h{i}" for i in range(40)], diverse=False))
    result = inspect(context, [protein("A", sequence)], cache)
    assert DiagnosticCode.SHALLOW_MSA in codes(result)
    finding = next(d for d in result.data.diagnostics if d.code is DiagnosticCode.SHALLOW_MSA)
    assert finding.chain == "A"
    assert "Depth is not effective depth" in finding.message


def test_a_deep_diverse_alignment_is_not_flagged_shallow(context, cache):
    sequence = chain_sequence(1)
    store(cache, sequence, alignment(sequence, [f"h{i}" for i in range(80)]))
    assert DiagnosticCode.SHALLOW_MSA not in codes(
        inspect(context, [protein("A", sequence)], cache)
    )


def test_several_hits_from_one_organism_raise_paralog_ambiguity(context, cache):
    sequence = chain_sequence(1)
    headers = [f"sp|P{i}|A{i}_HUMAN x" for i in range(4)] + [
        f"sp|Q{i}|B{i}_YEAST x" for i in range(4)
    ]
    store(cache, sequence, alignment(sequence, headers))
    result = inspect(context, [protein("A", sequence)], cache)
    assert DiagnosticCode.PARALOG_AMBIGUITY in codes(result)


def test_paralog_evidence_is_downgraded_when_taxonomy_is_mostly_missing(context, cache):
    sequence = chain_sequence(1)
    headers = ["sp|P1|A_HUMAN x", "sp|P2|B_HUMAN x"] + [f"ERR100{i}_{i}999" for i in range(20)]
    store(cache, sequence, alignment(sequence, headers))
    result = inspect(context, [protein("A", sequence)], cache)
    finding = next(d for d in result.data.diagnostics if d.code is DiagnosticCode.PARALOG_AMBIGUITY)
    assert finding.severity is Severity.INFO
    assert "weak evidence" in finding.message


def test_a_fragmented_alignment_is_flagged(context, cache):
    sequence = chain_sequence(1)
    rows = [A3mRow(header="query", sequence=sequence)]
    rows += [A3mRow(header=f"frag{i}", sequence=sequence[:10] + "-" * 50) for i in range(10)]
    store(cache, sequence, A3mMsa(rows))
    assert DiagnosticCode.FRAGMENTED_MSA in codes(inspect(context, [protein("A", sequence)], cache))


def test_a_low_coverage_terminal_run_is_offered_as_a_tail(context, cache):
    sequence = chain_sequence(1)
    rows = [A3mRow(header="query", sequence=sequence)]
    rows += [A3mRow(header=f"h{i}", sequence="-" * 15 + sequence[15:]) for i in range(10)]
    store(cache, sequence, A3mMsa(rows))
    result = inspect(context, [protein("A", sequence)], cache)
    assert DiagnosticCode.DISORDERED_TAIL in codes(result)
    tail = result.data.chains[0].low_coverage_tails[0]
    assert (tail.start, tail.end) == (1, 15)


def test_shared_chains_are_reported_as_a_reuse_opportunity(context, cache):
    sequence = chain_sequence(1)
    other = chain_sequence(2)
    result = inspect(context, [protein("A", sequence), protein("B", sequence), protein("C", other)])
    assert DiagnosticCode.SHARED_MONOMER_REUSE in codes(result)
    assert result.data.shared_chain_keys == (cache_key(ChainKind.PROTEIN, sequence),)


def test_chains_with_nothing_in_common_are_not_reported_as_shared(context):
    result = inspect(context, [protein("A", chain_sequence(1)), protein("B", chain_sequence(2))])
    assert result.data.shared_chain_keys == ()
    assert DiagnosticCode.SHARED_MONOMER_REUSE not in codes(result)


def test_little_species_overlap_between_two_chains_is_flagged(context, cache):
    a, b = chain_sequence(1), chain_sequence(2)
    store(cache, a, alignment(a, [f"sp|P{i}|A{i}_HUMAN x" for i in range(10)]))
    store(cache, b, alignment(b, [f"sp|Q{i}|B{i}_YEAST x" for i in range(10)]))
    result = inspect(context, [protein("A", a), protein("B", b)], cache)
    assert DiagnosticCode.DEEP_MSA_LOW_SPECIES_OVERLAP in codes(result)
    assert result.data.chains[0].species_overlap == {"B": 0}


def test_an_oversized_complex_is_flagged(context):
    big = chain_sequence(3, 3000)
    result = inspect(context, [protein("A", big), protein("B", big, copies=1)])
    assert DiagnosticCode.OVERSIZED_COMPLEX in codes(result)


@pytest.mark.parametrize("tokens, bucket", [(76, 256), (1024, 1024), (1025, 1280), (6000, 6000)])
def test_bucket_matches_af3s_compiled_sizes(tokens: int, bucket: int):
    assert bucket_for(tokens) == bucket
