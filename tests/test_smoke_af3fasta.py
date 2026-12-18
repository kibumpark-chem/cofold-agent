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

import os
import subprocess
import sys
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import Af3Fasta, cache_key
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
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
