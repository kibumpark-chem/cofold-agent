"""End-to-end smoke test against a real, completed af3fasta results folder.

Everything else in this suite runs on synthetic fixtures. This one checks the
claims that only real data can settle:

* our cache keys are the ones the pipeline actually wrote;
* a slice of a real multi-megabyte alignment stays rectangular and is readable
  by ``jobs/assemble.py``, the code that will consume it on the GPU node;
* ``af3 check`` plans a run from our workspace cache and reports the chains as
  reused rather than queued for search;
* the external cache is left byte-identical.

Skipped unless pointed at a results folder, so the default suite stays
hermetic::

    COFOLD_SMOKE_RESULTS_DIR=/path/to/af3_results \\
    COFOLD_SMOKE_AF3_REPO=/path/to/alphafold3-from-fasta \\
    uv run pytest tests/test_smoke_af3fasta.py -v

It submits nothing: ``af3 check`` plans and exits.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import Af3Fasta, cache_key
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.scoring.confidences import read_confidences
from cofold_agent.structure.cif import parse_cif
from cofold_agent.tools import ToolContext, run_tool

RESULTS_ENV = "COFOLD_SMOKE_RESULTS_DIR"
REPO_ENV = "COFOLD_SMOKE_AF3_REPO"

pytestmark = pytest.mark.skipif(
    not os.environ.get(RESULTS_ENV),
    reason=f"set {RESULTS_ENV} (and optionally {REPO_ENV}) to run the real-data smoke test",
)


@pytest.fixture(scope="module")
def results_dir() -> Path:
    path = Path(os.environ[RESULTS_ENV]).expanduser().resolve()
    if not Af3Fasta.results_cache_dir(path).is_dir():
        pytest.skip(f"{path} has no _pipeline/msa_cache")
    return path


@pytest.fixture(scope="module")
def external_cache(results_dir: Path) -> Path:
    return Af3Fasta.results_cache_dir(results_dir)


@pytest.fixture(scope="module")
def af3_repo() -> Path | None:
    raw = os.environ.get(REPO_ENV)
    return Path(raw).expanduser().resolve() if raw else None


@pytest.fixture
def context(tmp_path: Path, external_cache: Path, results_dir: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work", [external_cache, results_dir])
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


def _cache_signature(cache: Path) -> list[tuple[str, int, int]]:
    return sorted(
        (str(p.relative_to(cache)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in cache.rglob("*")
    )


def _two_chains(external_cache: Path) -> tuple[str, str]:
    """Keys of the two longest cached protein chains."""
    entries = [e for e in Af3Fasta.list_entries(external_cache) if e.complete]
    if len(entries) < 2:
        pytest.skip("need at least two finished cache entries")
    entries.sort(key=lambda e: -e.sequence_length)
    return entries[0].key, entries[1].key


def test_our_cache_keys_are_the_ones_the_pipeline_wrote(external_cache: Path):
    checked = 0
    for entry in Af3Fasta.list_entries(external_cache):
        if not entry.complete:
            continue
        chain = Af3Fasta.read_cache_entry(external_cache, entry.key, load_msas=False)
        assert cache_key(chain.kind, chain.sequence) == entry.key
        checked += 1
    assert checked, "no finished entries to check"


def test_slicing_a_real_alignment_survives_assemble(
    context: ToolContext, external_cache: Path, af3_repo: Path | None
):
    key, _ = _two_chains(external_cache)
    parent = Af3Fasta.read_cache_entry(external_cache, key, load_msas=False)
    length = len(parent.sequence)
    if length < 60:
        pytest.skip("chain too short to chop meaningfully")

    head = length // 3
    tail_start = length - length // 4 + 1
    ranges = f"1-{head}:{tail_start}-{length}"

    before = _cache_signature(external_cache)
    result = run_tool(
        "cache_and_slice_features",
        {"cache_dir": str(external_cache), "cache_key": key, "ranges": ranges},
        context,
    )
    assert result.ok, result.error
    data = result.data

    assert data.n_residues == head + (length - tail_start + 1)
    assert data.cache_key == cache_key(parent.kind, data.sequence)
    assert len(data.residue_map) == data.n_residues

    fragment = Af3Fasta.read_cache_entry(context.fragment_cache, data.cache_key)
    if fragment.unpaired_msa is not None:
        assert fragment.unpaired_msa.n_columns == data.n_residues
        widths = {row.n_columns for row in fragment.unpaired_msa.rows}
        assert widths == {data.n_residues}, "a real alignment stayed rectangular"
    for template in fragment.templates:
        assert template.n_mapped >= 5, "no near-empty template was emitted"
        assert max(template.query_indices) < data.n_residues, "renumbered into the fragment"

    assert _cache_signature(external_cache) == before, "the external cache was written to"

    if af3_repo is None:
        pytest.skip(f"set {REPO_ENV} to exercise jobs/assemble.py")
    sys.path.insert(0, str(af3_repo))
    sys.path.insert(0, str(af3_repo / "jobs"))
    try:
        from assemble import cached_chain
    except ImportError:  # pragma: no cover - depends on the checkout
        pytest.skip("jobs/assemble.py is not importable from this checkout")
    body = cached_chain(str(context.fragment_cache), parent.kind.value, data.sequence)
    assert body["sequence"] == data.sequence
    # assemble fills any of these three it finds missing, and exits if it cannot.
    assert {"unpairedMsa", "pairedMsa", "templates"} <= set(body)


def test_af3_check_plans_from_our_cache_without_submitting(
    context: ToolContext, external_cache: Path, results_dir: Path, af3_repo: Path | None
):
    if af3_repo is None:
        pytest.skip(f"set {REPO_ENV} to run af3 check")
    launcher = af3_repo / "af3"
    if not launcher.is_file():
        pytest.skip("no af3 launcher in the checkout")

    key, other_key = _two_chains(external_cache)
    parent = Af3Fasta.read_cache_entry(external_cache, key, load_msas=False)
    partner = Af3Fasta.read_cache_entry(external_cache, other_key, load_msas=False)
    length = len(parent.sequence)
    ranges = f"1-{length // 3}:{length - length // 4 + 1}-{length}"

    result = run_tool(
        "cache_and_slice_features",
        {"cache_dir": str(external_cache), "cache_key": key, "ranges": ranges},
        context,
    )
    assert result.ok, result.error

    fasta = context.workspace.resolve("pair.fasta")
    fasta.write_text(
        f">fragment\n{result.data.sequence}\n>{partner.label or 'partner'}\n{partner.sequence}\n"
    )
    out_dir = context.workspace.resolve("af3_results_dryrun")

    completed = subprocess.run(
        [
            str(launcher),
            "check",
            str(fasta),
            "--out",
            str(out_dir),
            "--msa-from",
            str(context.fragment_cache),
            "--msa-from",
            str(results_dir),
        ],
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "PYTHONPATH": str(af3_repo)},
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]

    stdout = completed.stdout
    assert "MSA: reuse" in stdout, "af3 did not recognise our fragment cache"
    assert "0 to search" in stdout, f"af3 would still search:\n{stdout}"
    assert "nothing was submitted" in stdout
    assert not out_dir.exists(), "check must not create the results folder"


# --------------------------------------------------------------- scoring real output
def _finished_prediction(results_dir: Path) -> tuple[Path, Path, Path]:
    """A completed prediction's model, confidences and summary, or skip."""
    for model in sorted(results_dir.glob("*/*_model.cif")):
        stem = model.name[: -len("_model.cif")]
        confidences = model.parent / f"{stem}_confidences.json"
        summary = model.parent / f"{stem}_summary_confidences.json"
        if confidences.is_file() and summary.is_file():
            return model, confidences, summary
    pytest.skip(f"no finished prediction with confidences under {results_dir}")


def test_scoring_parses_real_af3_output_end_to_end(context: ToolContext, results_dir: Path):
    model, confidences, summary = _finished_prediction(results_dir)
    workspace = context.workspace.with_read_root(results_dir)
    scoring_context = ToolContext(
        workspace=workspace, run_mode=context.run_mode, config=context.config
    )

    structure = parse_cif(model)
    confidence_data = read_confidences(confidences)

    # The token arrays must line up with the structure, or every PAE lookup is
    # off by however many tokens the mismatch is.
    atoms = structure.map_tokens(confidence_data.token_chain_ids, confidence_data.token_res_ids)
    unmatched = int((atoms < 0).sum())
    assert unmatched == 0, f"{unmatched} of {len(atoms)} tokens found no atom"
    assert set(confidence_data.chains) <= set(structure.chains)

    chains = list(confidence_data.chains)
    assert len(chains) >= 2, "need a complex to score an interface"
    pair = (chains[0], chains[1])

    result = run_tool(
        "score_complex_interface",
        {
            "structure": str(model),
            "confidences": str(confidences),
            "summary": str(summary),
            "chain_pairs": [list(pair)],
            "sasa_points": 200,
            "max_physics_atoms": 40000,
        },
        scoring_context,
    )
    assert result.ok, result.error
    report = result.data
    scores = report.pair(*pair)
    assert scores is not None

    # Global numbers come straight from AF3's own summary.
    assert report.global_scores.ptm is not None
    assert report.global_scores.iptm is not None
    assert 0.0 <= report.global_scores.mean_plddt <= 100.0

    # Every score is a real number in range, not NaN and not missing.
    for name in ("ipsae", "ipsae_forward", "ipsae_reverse", "lis", "clis", "ilis"):
        value = getattr(scores, name)
        assert value is not None, f"{name} was not computed"
        assert 0.0 <= value <= 1.0, f"{name} out of range: {value}"
        assert value == value, f"{name} is NaN"

    assert scores.ipsae == max(scores.ipsae_forward, scores.ipsae_reverse)
    assert scores.n_contacts is not None and scores.n_contacts >= 0
    assert scores.buried_area_A2 is not None and scores.buried_area_A2 >= 0.0
    assert scores.iptm is not None, "chain-pair ipTM came from the summary file"

    # The honesty rules hold on real data too.
    assert scores.n_hbonds is None
    assert any("n_hbonds" in reason for reason in scores.unavailable)
    assert report.provenance.pae_cutoff == 10.0, "AF3 convention"
    assert report.provenance.protein_min_d0 == 2.0
    assert report.provenance.structure_source == str(model)


def test_real_contacting_chains_agree_across_metrics(context: ToolContext, results_dir: Path):
    """A genuinely packed interface should satisfy every metric at once."""
    model, confidences, summary = _finished_prediction(results_dir)
    workspace = context.workspace.with_read_root(results_dir)
    scoring_context = ToolContext(workspace=workspace, run_mode=context.run_mode)

    confidence_data = read_confidences(confidences)
    chains = list(confidence_data.chains)[:4]
    pairs = [[a, b] for i, a in enumerate(chains) for b in chains[i + 1 :]]

    result = run_tool(
        "score_complex_interface",
        {
            "structure": str(model),
            "confidences": str(confidences),
            "summary": str(summary),
            "chain_pairs": pairs,
            "sasa_points": 100,
            "max_physics_atoms": 40000,
        },
        scoring_context,
    )
    assert result.ok, result.error

    # Some pairs in a ring-shaped complex are neighbours and some merely graze:
    # one observed pair has atoms close enough to bury area while its closest
    # Cb-Cb distance is still ~13 A. So the claim under test is agreement in the
    # direction that is actually implied -- a residue-level contact must show up
    # in every other measurement -- plus the existence of at least one real one.
    packed = [p for p in result.data.pairs if p.clia and p.clia > 0]
    assert packed, "none of the first four chains formed a residue-level interface"
    for scores in packed:
        assert scores.n_contacts > 0, f"{scores.chains}: cLIA without atomic contacts"
        assert scores.buried_area_A2 > 0.0, f"{scores.chains}: cLIA but no buried area"
        assert scores.ilis > 0.0, f"{scores.chains}: cLIA but iLIS is zero"
        assert scores.lis > 0.0, f"{scores.chains}: cLIA but LIS is zero"

    # And the converse direction is reported honestly rather than forced: a pair
    # with no Cb contact reports cLIA 0 and iLIS 0 even when its PAE looks good.
    grazing = [p for p in result.data.pairs if not p.clia]
    for scores in grazing:
        assert scores.ilis == 0.0, f"{scores.chains}: iLIS without any contact"


# ----------------------------------------------- the whole Layer 1 chain, end to end
def test_run_af3_job_builds_and_plans_from_real_cached_chains(
    context: ToolContext, external_cache: Path, results_dir: Path, af3_repo: Path | None
):
    """cache -> AF3 JSON -> `af3 check`, through the registered tool."""
    if af3_repo is None or not (af3_repo / "af3").is_file():
        pytest.skip(f"set {REPO_ENV} to a checkout with an af3 launcher")

    entries = [e for e in Af3Fasta.list_entries(external_cache) if e.complete][:2]
    if len(entries) < 2:
        pytest.skip("need two finished cache entries")
    chains = [
        Af3Fasta.read_cache_entry(external_cache, entry.key, load_msas=False) for entry in entries
    ]

    from cofold_agent.config import ClusterPaths

    workspace = context.workspace.with_read_root(results_dir)
    local = ToolContext(
        workspace=workspace,
        run_mode=context.run_mode,
        config=context.config.model_copy(
            update={"paths": ClusterPaths(af3_repo=af3_repo, workspace=workspace.root)}
        ),
    )

    target = {
        "name": "smoke_pair",
        "chains": [
            {"kind": "protein", "label": chain.label or f"c{i}", "sequence": chain.sequence}
            for i, chain in enumerate(chains)
        ],
    }
    result = run_tool(
        "run_af3_job",
        {
            "target": target,
            "intervention": "smoke",
            "out_dir": "af3_runs",
            "dry_run": True,
            "msa_from": [str(results_dir)],
        },
        local,
    )
    assert result.ok, result.error
    data = result.data

    # The name is the agreed pattern, so a later attempt cannot collide.
    target_part, intervention, digest = data.prediction_name.split("__")
    assert intervention == "smoke" and len(digest) == 8

    document = json.loads(Path(data.af3_json).read_text())
    assert document["dialect"] == "alphafold3"
    assert len(document["sequences"]) == 2

    # af3 planned it without submitting, and recognised both chains as searched.
    assert data.exit_code == 0, data.stderr_tail
    assert data.plan.tokens and data.plan.tokens > 0
    assert data.plan.msa_to_search == 0, f"af3 would still search:\n{data.plan.raw}"
    assert data.plan.tier


def test_perturbation_of_a_real_alignment_stays_valid(context: ToolContext, external_cache: Path):
    """AFsample3 masking and the depth ladder, on a real multi-thousand-row MSA."""
    entries = [e for e in Af3Fasta.list_entries(external_cache) if e.complete]
    if not entries:
        pytest.skip("no finished cache entries")
    key = entries[0].key

    result = run_tool(
        "perturb_msa_afsample3",
        {
            "cache_dir": str(external_cache),
            "cache_key": key,
            "mode": "column_mask",
            "mask_fraction": 0.4,
            "seed": 3,
        },
        context,
    )
    assert result.ok, result.error
    variant = result.data.variants[0]

    from cofold_agent.msa.a3m import parse_a3m

    original = Af3Fasta.read_cache_entry(external_cache, key).unpaired_msa
    masked = parse_a3m(Path(variant.a3m_path).read_text())

    # Rectangular, same shape, query untouched -- the three things AF3 checks.
    masked.validate()
    assert masked.depth == original.depth
    assert masked.n_columns == original.n_columns
    assert masked.rows[0].sequence == original.rows[0].sequence
    assert variant.masked_fraction_actual == pytest.approx(0.4, abs=0.02)
    assert any("X" in row.projection for row in masked.hits)
