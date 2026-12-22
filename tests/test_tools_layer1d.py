"""Phase 1d tools: perturbation, AF3 input building, monitoring, steering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import (
    MAX_PREDICTION_NAME,
    Af3Fasta,
    CachedChain,
    af3_safe_name,
    cache_key,
)
from cofold_agent.errors import ErrorCode
from cofold_agent.msa.a3m import A3mMsa, A3mRow, parse_a3m
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import ToolContext, run_tool
from cofold_agent.tools.run_af3 import (
    assert_assemble_invariant,
    build_prediction_name,
    chain_id_for,
)
from cofold_agent.types import ChainKind, ChainSpec, TargetSpec

QUERY = "ACDEFGHIKLMNPQRSTVWY"


def alignment(n_hits: int = 30, seed: int = 0) -> A3mMsa:
    import random

    rng = random.Random(seed)
    rows = [A3mRow(header="query", sequence=QUERY)]
    for index in range(n_hits):
        body = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY-") for _ in QUERY)
        rows.append(A3mRow(header=f"sp|P{index}|X{index}_HUMAN x", sequence=body))
    return A3mMsa(rows)


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    path = tmp_path / "cache"
    path.mkdir()
    Af3Fasta.write_cache_entry(
        path,
        CachedChain(
            key=cache_key(ChainKind.PROTEIN, QUERY),
            kind=ChainKind.PROTEIN,
            sequence=QUERY,
            label="TEST",
            unpaired_msa=alignment(),
        ),
    )
    return path


@pytest.fixture
def context(tmp_path: Path, cache: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work", [cache])
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


# ========================================================== perturb_msa_afsample3
def perturb(context: ToolContext, cache: Path, **kwargs):
    payload = {
        "cache_dir": str(cache),
        "cache_key": cache_key(ChainKind.PROTEIN, QUERY),
        "seed": 7,
        **kwargs,
    }
    return run_tool("perturb_msa_afsample3", payload, context)


def test_column_masking_writes_x_and_leaves_the_query_alone(context, cache):
    result = perturb(context, cache, mode="column_mask", mask_fraction=0.4)
    assert result.ok, result.error
    variant = result.data.variants[0]

    masked = parse_a3m(Path(variant.a3m_path).read_text())
    assert masked.rows[0].sequence == QUERY, "row 0 is the untouched query"
    assert any("X" in row.projection for row in masked.hits)
    assert variant.masked_fraction_actual == pytest.approx(0.4, abs=0.05)
    assert result.data.query_preserved


def test_masking_keeps_the_alignment_rectangular(context, cache):
    result = perturb(context, cache, mode="column_mask")
    masked = parse_a3m(Path(result.data.variants[0].a3m_path).read_text())
    masked.validate()
    assert {row.n_columns for row in masked.rows} == {len(QUERY)}
    assert masked.depth == alignment().depth, "masking changes residues, not rows"


def test_masking_never_writes_a_gap_where_a_residue_was(context, cache):
    result = perturb(context, cache, mode="column_mask", mask_fraction=1.0)
    masked = parse_a3m(Path(result.data.variants[0].a3m_path).read_text())
    original = alignment()
    for before, after in zip(original.hits, masked.hits, strict=True):
        for old, new in zip(before.projection, after.projection, strict=True):
            if old == "-":
                assert new == "-", "an existing gap stays a gap"
            else:
                assert new == "X", "a residue becomes unknown, not absent"


def test_the_depth_ladder_produces_the_requested_rungs(context, cache):
    result = perturb(context, cache, mode="depth_ladder", max_ali_ladder=[16, 8, 4])
    depths = sorted(v.depth for v in result.data.variants)
    assert depths == [4, 8, 16]
    assert all(v.intervention.startswith("depth") for v in result.data.variants)


def test_a_ladder_rung_deeper_than_the_alignment_is_skipped_with_a_warning(context, cache):
    result = perturb(context, cache, mode="depth_ladder", max_ali_ladder=[512, 8])
    assert [v.depth for v in result.data.variants] == [8]
    assert any("not below" in w for w in result.data.warnings)


def test_cluster_selection_groups_hits(context, cache):
    result = perturb(context, cache, mode="cluster_select", cluster_identity=0.3, max_clusters=3)
    assert result.ok, result.error
    assert result.data.variants
    assert all(v.cluster_size for v in result.data.variants)


def test_perturbation_is_reproducible_from_the_seed(context, cache):
    first = perturb(context, cache, mode="column_mask", seed=11)
    second = perturb(context, cache, mode="column_mask", seed=11)
    third = perturb(context, cache, mode="column_mask", seed=12)
    read = lambda r: Path(r.data.variants[0].a3m_path).read_text()  # noqa: E731
    assert read(first) == read(second)
    assert read(first) != read(third)


def test_the_fan_out_is_capped(context, cache):
    # A full ladder times replicates is a lot of GPU time for one planner step.
    result = perturb(context, cache, mode="combined", n_replicates=5, max_variants=3)
    assert len(result.data.variants) == 3
    assert result.data.truncated_to_max
    assert any("max_variants" in w for w in result.data.warnings)


def test_variants_are_written_as_reusable_cache_entries(context, cache):
    result = perturb(context, cache, mode="column_mask")
    variant = result.data.variants[0]
    root = context.workspace.root / "msa_variant_caches" / variant.name
    assert Af3Fasta.is_cache_dir(root)
    assert Af3Fasta.has_entry(root, variant.cache_key)


def test_perturbing_an_absent_entry_is_a_typed_error(context, cache):
    result = perturb(context, cache, cache_key="protein_" + "a" * 20)
    assert not result.ok
    assert result.error.code is ErrorCode.NOT_FOUND


# ==================================================================== run_af3_job
def protein(label: str, sequence: str) -> ChainSpec:
    return ChainSpec(kind=ChainKind.PROTEIN, label=label, sequence=sequence)


def test_prediction_names_follow_the_agreed_pattern():
    # The separator is `-`, not `__`: af3 collapses runs of underscores when it
    # sanitises a name, so `__` fields silently became `_` on disk and the
    # prediction could not be found again. `-` survives untouched.
    name = build_prediction_name("Rli1 Ctr86", "orthopair", {"a": 1})
    target, intervention, digest = name.split("-")
    assert target == "Rli1_Ctr86", "made filesystem-safe"
    assert intervention == "orthopair"
    assert len(digest) == 8


def test_identical_inputs_give_the_same_name_and_different_ones_do_not():
    first = build_prediction_name("t", "default", {"seeds": 1})
    assert first == build_prediction_name("t", "default", {"seeds": 1})
    assert first != build_prediction_name("t", "default", {"seeds": 2})
    assert first != build_prediction_name("t", "mask40", {"seeds": 1})


@pytest.mark.parametrize("index, expected", [(0, "A"), (25, "Z"), (26, "AA"), (27, "BA")])
def test_chain_ids_follow_the_af3_convention(index: int, expected: str):
    assert chain_id_for(index) == expected


def test_the_assemble_invariant_is_enforced():
    # jobs/assemble.py fills any missing field from the cache and exits if the
    # chain is not there -- after the job has been queued and scheduled.
    complete = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACD",
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
    }
    assert_assemble_invariant(complete)

    for missing in ("unpairedMsa", "pairedMsa", "templates"):
        broken = json.loads(json.dumps(complete))
        del broken["sequences"][0]["protein"][missing]
        with pytest.raises(Exception, match=missing):
            assert_assemble_invariant(broken)


def test_a_pipeline_sourced_chain_correctly_carries_none_of_them():
    # Omitting all three is how a chain asks the pipeline to search or reuse,
    # which is what makes monomer caching work at all. It must not be an error.
    assert_assemble_invariant({"sequences": [{"protein": {"id": "A", "sequence": "ACD"}}]})


def test_a_path_field_counts_as_supplying_that_channel():
    document = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACD",
                    "unpairedMsaPath": "/x.a3m",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
    }
    assert_assemble_invariant(document)


def test_extra_af3_flags_fail_loudly_rather_than_being_ignored(context, tmp_path):
    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_af3_job",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "runs",
            "extra_af3_flags": ["--resolve_msa_overlaps=false"],
        },
        context,
    )
    assert not result.ok
    assert result.error.code is ErrorCode.NOT_IMPLEMENTED
    assert "upstream-patches" in result.error.message


def test_custom_msas_are_row_align_verified(context, cache, tmp_path):
    # Two chains with custom alignments of different depth: the invariant must
    # catch it here, because AF3 would silently read mispaired rows.
    shallow = tmp_path / "shallow.a3m"
    shallow.write_text(">query\n" + QUERY + "\n>h\n" + "A" * len(QUERY) + "\n")
    deep = tmp_path / "deep.a3m"
    deep.write_text(
        ">query\n" + QUERY + "\n" + "".join(f">h{i}\n{'C' * len(QUERY)}\n" for i in range(3))
    )
    workspace = Workspace(context.workspace.root, [*context.workspace.read_roots, tmp_path])
    local = ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN, config=context.config)

    target = TargetSpec(name="t", chains=(protein("A", QUERY), protein("B", QUERY)))
    result = run_tool(
        "run_af3_job",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "runs",
            "msa_sources": {
                "A": {"kind": "a3m", "unpaired_a3m": str(shallow)},
                "B": {"kind": "a3m", "unpaired_a3m": str(deep)},
            },
        },
        local,
    )
    assert not result.ok
    assert result.error.code is ErrorCode.INVARIANT_VIOLATION
    assert "depth" in result.error.message


def test_single_sequence_mode_sets_all_three_fields_empty(context):
    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_af3_job",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "runs",
            "msa_sources": {"A": {"kind": "none"}},
        },
        context,
    )
    # af3 itself is not installed in the test environment, so the CLI call
    # fails; the JSON it built is still written and is what matters here.
    document = (
        json.loads(result.data.af3_json.read_text())
        if result.ok
        else json.loads((context.workspace.root / "runs").glob("*.json").__next__().read_text())
    )
    body = document["sequences"][0]["protein"]
    assert body["unpairedMsa"] == "" and body["pairedMsa"] == "" and body["templates"] == []


# =============================================================== monitor_slurm_job
def make_results_folder(
    root: Path, name: str, *, status: str, message: str, metrics: dict | None = None, log: str = ""
) -> Path:
    pipeline = root / "_pipeline"
    for sub in ("state", "metrics", "logs"):
        (pipeline / sub).mkdir(parents=True, exist_ok=True)
    (pipeline / "state" / f"{name}.json").write_text(
        json.dumps({"name": name, "gpu_job": "999", "tier": "standard"})
    )
    (pipeline / "state" / f"{name}.status").write_text(f"{status}\t1700000000\t{message}\n")
    if metrics is not None:
        (pipeline / "metrics" / f"{name}.json").write_text(json.dumps(metrics))
    if log:
        (pipeline / "logs" / f"{name}_999.log").write_text(log)
    return root


def test_a_finished_prediction_is_reported_from_its_metrics(tmp_path):
    out = make_results_folder(
        tmp_path / "res",
        "pred",
        status="DONE",
        message="finished",
        metrics={"ranking_score": 0.82, "iptm": 0.77, "model": "best_models/pred.cif"},
    )
    workspace = Workspace(tmp_path / "w", [out])
    workspace.root.mkdir(parents=True, exist_ok=True)
    context = ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)

    result = run_tool("monitor_slurm_job", {"out_dir": str(out)}, context)
    assert result.ok, result.error
    status = result.data.predictions[0]
    assert status.state == "DONE"
    assert status.ranking_score == 0.82
    assert result.data.n_done == 1
    assert not result.data.scheduler_queried, "no scheduler call was needed"


def test_a_failure_is_classified_from_the_log(tmp_path):
    out = make_results_folder(
        tmp_path / "res",
        "pred",
        status="FAILED",
        message="AlphaFold 3 stopped",
        log="jax RESOURCE_EXHAUSTED: Out of memory while trying to allocate",
    )
    workspace = Workspace(tmp_path / "w", [out])
    workspace.root.mkdir(parents=True, exist_ok=True)
    context = ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)

    result = run_tool("monitor_slurm_job", {"out_dir": str(out)}, context)
    status = result.data.predictions[0]
    assert status.state == "FAILED"
    assert status.failure.value == "OOM"
    assert status.suggested_recovery.value == "ESCALATE_GPU_TIER"
    assert "RESOURCE_EXHAUSTED" in status.log_tail


def test_replay_mode_never_touches_the_scheduler(tmp_path):
    out = make_results_folder(tmp_path / "res", "p", status="RUNNING", message="on GPU")
    workspace = Workspace(tmp_path / "w", [out])
    workspace.root.mkdir(parents=True, exist_ok=True)
    context = ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)
    result = run_tool("monitor_slurm_job", {"out_dir": str(out)}, context)
    assert not result.data.scheduler_queried
    assert "does not touch the scheduler" in result.data.rate_limit_note


def test_a_folder_that_is_not_a_results_folder_is_a_typed_error(tmp_path):
    workspace = Workspace(tmp_path / "w")
    workspace.root.mkdir(parents=True, exist_ok=True)
    context = ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)
    result = run_tool("monitor_slurm_job", {"out_dir": str(workspace.root)}, context)
    assert not result.ok
    assert result.error.code is ErrorCode.NOT_FOUND


# ============================================================== run_steered_cofold
def test_probing_reports_availability_without_running(context):
    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_steered_cofold",
        {"target": target.model_dump(mode="json"), "out_dir": "steer", "probe_only": True},
        context,
    )
    assert result.ok, result.error
    assert result.data.backend == "boltz_potentials"
    assert not result.data.ran


def test_an_unimplemented_backend_says_so_with_a_hint(context):
    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    for backend in ("boltz_fk", "af3_red", "af3_guided"):
        result = run_tool(
            "run_steered_cofold",
            {
                "target": target.model_dump(mode="json"),
                "out_dir": "steer",
                "backend": backend,
                "probe_only": True,
            },
            context,
        )
        assert result.ok
        assert not result.data.availability.available
        assert result.data.availability.install_hint


def test_an_unknown_backend_names_the_registered_ones(context):
    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_steered_cofold",
        {"target": target.model_dump(mode="json"), "out_dir": "s", "backend": "magic"},
        context,
    )
    assert not result.ok
    assert result.error.code is ErrorCode.MISSING_DEPENDENCY
    assert "boltz_potentials" in result.error.message


def test_boltz_input_is_built_with_constraints(context, monkeypatch):
    from cofold_agent.tools import steered

    monkeypatch.setattr(
        steered.BoltzPotentials,
        "available",
        lambda self: steered.AvailabilityReport(backend=self.name, available=True, version="x"),
    )
    target = TargetSpec(name="t", chains=(protein("A", QUERY), protein("B", QUERY)))
    result = run_tool(
        "run_steered_cofold",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "steer",
            "contact_constraints": [
                {"chain_a": "A", "residue_a": 5, "chain_b": "B", "residue_b": 9}
            ],
            "dry_run": True,
        },
        context,
    )
    assert result.ok, result.error
    text = Path(result.data.input_path).read_text()
    assert "constraints:" in text and "contact:" in text
    assert "[A, 5]" in text and "[B, 9]" in text
    assert not result.data.ran, "dry run prepares input but does not sample"


# ============================================ --msa-from on a cold sweep
def test_is_msa_source_matches_what_af3_accepts(tmp_path: Path, cache: Path):
    # The three forms af3fasta.msa_reuse._scan accepts, and the one state that
    # broke the first live run: a cache directory that exists but is empty.
    assert Af3Fasta.is_msa_source(cache), "a populated cache is a source"

    fresh = tmp_path / "fresh_cache"
    fresh.mkdir()
    assert not Af3Fasta.is_msa_source(fresh), "an empty cache is not"

    results = tmp_path / "results"
    (results / "_pipeline").mkdir(parents=True)
    assert Af3Fasta.is_msa_source(results), "a results folder is"

    with_json = tmp_path / "outputs"
    with_json.mkdir()
    (with_json / "NAME_data.json").write_text("{}")
    assert Af3Fasta.is_msa_source(with_json), "an AF3 output folder is"

    assert not Af3Fasta.is_msa_source(tmp_path / "absent")


def test_is_msa_source_searches_the_same_depth_as_af3(tmp_path: Path):
    # The boundary was checked against af3fasta.msa_reuse._scan itself at every
    # depth from one to six, and agrees at each. It matters in both directions:
    # reaching further would pass a path af3 then rejects, reaching less far
    # would drop a cache that would have worked.
    reachable = tmp_path / "reach" / "l0" / "l1" / "l2"
    reachable.mkdir(parents=True)
    (reachable / "NAME_data.json").write_text("{}")
    assert Af3Fasta.is_msa_source(tmp_path / "reach"), "three directories down is inspected"

    beyond = tmp_path / "beyond" / "l0" / "l1" / "l2" / "l3"
    beyond.mkdir(parents=True)
    (beyond / "NAME_data.json").write_text("{}")
    assert not Af3Fasta.is_msa_source(tmp_path / "beyond"), "four is past af3's reach"


def _record_argv(monkeypatch) -> list[list[str]]:
    """Capture what would have been handed to af3, and report a clean exit."""
    import subprocess

    seen: list[list[str]] = []

    def fake(self, args, *, timeout_s=900, extra_env=None):
        seen.append(list(args))
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(Af3Fasta, "run_cli", fake)
    return seen


def test_an_empty_cache_is_left_off_the_command_on_the_first_run(tmp_path, monkeypatch):
    # Run 1 of a cold sweep: the shared cache has been created but nothing has
    # been searched yet. af3 rejects an unusable --msa-from outright, so
    # passing it would fail the one run that cannot possibly benefit from it.
    empty = tmp_path / "msa_cache"
    empty.mkdir()
    workspace = Workspace(tmp_path / "work", [empty])
    workspace.root.mkdir(parents=True, exist_ok=True)
    local = ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)
    seen = _record_argv(monkeypatch)

    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_af3_job",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "runs",
            "msa_from": [str(empty)],
        },
        local,
    )
    assert result.ok, result.error
    assert "--msa-from" not in seen[0]
    assert result.data.skipped_msa_from == (str(empty.resolve()),)


def test_the_same_cache_is_passed_once_it_holds_an_entry(tmp_path, cache, monkeypatch):
    # Run 2: the first search has landed, so the directory is now worth
    # offering and the flag comes back by itself.
    workspace = Workspace(tmp_path / "work", [cache])
    workspace.root.mkdir(parents=True, exist_ok=True)
    local = ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)
    seen = _record_argv(monkeypatch)

    target = TargetSpec(name="t", chains=(protein("A", QUERY),))
    result = run_tool(
        "run_af3_job",
        {
            "target": target.model_dump(mode="json"),
            "out_dir": "runs",
            "msa_from": [str(cache)],
        },
        local,
    )
    assert result.ok, result.error
    assert "--msa-from" in seen[0]
    assert str(cache.resolve()) in seen[0]
    assert result.data.skipped_msa_from == ()


# ================================================ the name af3 actually uses
def test_af3_safe_name_mirrors_the_upstream_rule():
    # Checked case by case against af3fasta.common.sanitise_name: runs of
    # underscores collapse, unsafe characters become underscores, leading and
    # trailing punctuation goes, and the result is capped at 80.
    assert af3_safe_name("calmodulin_mlck_peptide__default__42473e87") == (
        "calmodulin_mlck_peptide_default_42473e87"
    )
    assert af3_safe_name("a  b") == "a_b"
    assert af3_safe_name("__x__") == "x"
    assert af3_safe_name("w/e:9") == "w_e_9"
    assert af3_safe_name("") == "prediction"
    assert af3_safe_name("...---___") == "prediction"
    assert af3_safe_name("x" * 120) == "x" * 80
    assert af3_safe_name("rli1_dom34-trim_tails-abc") == "rli1_dom34-trim_tails-abc"


def test_a_built_prediction_name_is_what_af3_will_call_it():
    # The smoke-test bug, pinned. We submitted
    # `calmodulin_mlck_peptide__default__42473e87`; af3 collapsed it to single
    # underscores and wrote every status file, metrics file and output
    # directory under that name, while the executor polled for the name it had
    # asked for until the wall clock ran out. A name af3 rewrites is a
    # prediction that can never be found again.
    name = build_prediction_name("calmodulin_mlck_peptide", "default", {"seeds": 3})
    assert af3_safe_name(name) == name, "af3 would rename this prediction"
    assert "__" not in name
    assert name.count("-") >= 2, "the three fields stay separable"


@pytest.mark.parametrize(
    ("target", "intervention"),
    [
        ("calmodulin_mlck_peptide", "default"),
        ("x" * 120, "perturb_msa" * 10),
        ("weird/name:here", "trim tails"),
        ("__leading", "trailing__"),
        ("a.b.c", "d-e-f"),
    ],
)
def test_every_built_name_survives_af3_untouched(target, intervention):
    name = build_prediction_name(target, intervention, {"x": 1})
    assert af3_safe_name(name) == name
    assert len(name) <= MAX_PREDICTION_NAME


def test_two_interventions_on_one_target_stay_distinguishable():
    payload = {"seeds": 3}
    default = build_prediction_name("hba_male", "default", payload)
    trimmed = build_prediction_name("hba_male", "trim_tails", payload)
    assert default != trimmed
    assert default.startswith("hba_male-default-")
    assert trimmed.startswith("hba_male-trim_tails-")


def context_with(repo):
    """A cluster config pointing orthopair_repo at a throwaway checkout."""
    from cofold_agent.config import AgentPolicy, ClusterConfig, ClusterPaths, SchedulerPolicy

    return ClusterConfig(
        paths=ClusterPaths(orthopair_repo=repo),
        scheduler=SchedulerPolicy(),
        agent=AgentPolicy(),
    )


# ================================ OrthoPairMSA: what the probe has to catch
def test_the_dependency_probe_checks_python_packages_not_just_programs(tmp_path, monkeypatch):
    # The first live ortholog curation got past this probe and then died inside
    # the subprocess on `from ete3 import NCBITaxa`, surfacing a traceback
    # where a typed MissingDependency belonged. Programs on PATH were never the
    # whole story.
    from cofold_agent.tools import orthopair_msa

    repo = tmp_path / "OrthoPairMSA"
    (repo / "src" / "phylomsa").mkdir(parents=True)
    monkeypatch.setattr(orthopair_msa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(orthopair_msa, "REQUIRED_MODULES", ("ete3", "definitely_not_installed"))

    missing = orthopair_msa.check_dependencies(repo)
    assert "python package definitely_not_installed" in missing
    assert not any("mafft" in m for m in missing), "the programs were all present"


def test_the_probe_runs_the_import_check_in_the_configured_interpreter(tmp_path, monkeypatch):
    # With a separate environment for OrthoPairMSA, checking this process's own
    # imports would answer the wrong question in both directions.
    import subprocess
    import sys

    from cofold_agent.tools import orthopair_msa

    repo = tmp_path / "OrthoPairMSA"
    (repo / "src" / "phylomsa").mkdir(parents=True)
    monkeypatch.setattr(orthopair_msa.shutil, "which", lambda name: f"/usr/bin/{name}")
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="ete3 pandas\n", stderr="")

    monkeypatch.setattr(orthopair_msa.subprocess, "run", fake_run)
    other = tmp_path / "envs" / "cofold-msa" / "bin" / "python"
    missing = orthopair_msa.check_dependencies(repo, interpreter=other)

    assert seen and seen[0][0] == str(other), "the probe asked the wrong interpreter"
    assert "python package ete3" in missing
    assert "python package pandas" in missing
    assert str(other) != sys.executable


def test_an_unrunnable_interpreter_is_reported_rather_than_assumed_fine(tmp_path, monkeypatch):
    from cofold_agent.tools import orthopair_msa

    repo = tmp_path / "OrthoPairMSA"
    (repo / "src" / "phylomsa").mkdir(parents=True)
    monkeypatch.setattr(orthopair_msa.shutil, "which", lambda name: f"/usr/bin/{name}")
    missing = orthopair_msa.check_dependencies(
        repo, interpreter=tmp_path / "no" / "such" / "python"
    )
    assert any("cannot run" in m for m in missing)


def test_every_phylomsa_step_is_handed_the_same_file_stem(tmp_path, monkeypatch):
    # The bug this pins cost two live sweeps. `get_data.py` writes
    # `{uniprot_id}_interpro.tsv`; the next step was handed the chain *label*
    # and looked for `{label}_interpro.tsv`. With a label set -- which the
    # executor always sets -- the two steps looked past each other and
    # ortholog curation never produced an alignment.
    import subprocess

    from cofold_agent.tools import orthopair_msa

    repo = tmp_path / "OrthoPairMSA"
    (repo / "src" / "phylomsa").mkdir(parents=True)
    (repo / "scripts").mkdir()
    workspace = Workspace(tmp_path / "work", [repo])
    workspace.root.mkdir(parents=True, exist_ok=True)
    local = ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN, config=context_with(repo))

    monkeypatch.setattr(orthopair_msa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(orthopair_msa, "REQUIRED_MODULES", ())
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        argv = [str(a) for a in argv]
        seen.append(argv)
        # Let get_data through so the next step is actually reached; stop at
        # create_filtered_fasta, which is where the mismatch used to surface.
        failed = any("create_filtered_fasta.py" in part for part in argv)
        return subprocess.CompletedProcess(
            argv, 1 if failed else 0, stdout="", stderr="stopped by the test"
        )

    monkeypatch.setattr(orthopair_msa.subprocess, "run", fake_run)
    monkeypatch.setattr(orthopair_msa, "_run", lambda argv, *a, **k: fake_run(argv))

    run_tool(
        "run_orthopair_msa",
        {
            "chain_a": {"uniprot_id": "Q03195", "label": "RLI1", "sequence": QUERY},
            "chain_b": {"uniprot_id": "P25355", "label": "CTR86", "sequence": QUERY},
            "out_dir": "ortho",
        },
        local,
    )

    get_data = next(a for a in seen if any("get_data.py" in part for part in a))
    assert "Q03195" in get_data, "get_data is called with the accession"
    assert "RLI1" not in get_data

    argv = next(a for a in seen if any("create_filtered_fasta.py" in part for part in a))
    assert argv[argv.index("--protein1_id") + 1] == "Q03195", (
        "the step that reads get_data's files must be given the same identifier"
    )
    assert argv[argv.index("--protein2_id") + 1] == "P25355"
    assert "RLI1" not in argv and "CTR86" not in argv, "labels never name a file"


def test_the_file_stem_is_the_accession_and_the_name_is_the_label():
    from cofold_agent.tools.orthopair_msa import ProteinInput

    labelled = ProteinInput(uniprot_id="Q03195", label="RLI1", sequence="MA")
    assert labelled.stem == "Q03195", "files are named after the accession"
    assert labelled.name == "RLI1", "people and a3m keys use the label"

    bare = ProteinInput(uniprot_id="P25355", sequence="MA")
    assert bare.stem == bare.name == "P25355"

    no_accession = ProteinInput(label="CUSTOM", sequence="MA", interpro_ids=("IPR000001",))
    assert no_accession.stem == "CUSTOM", "without an accession the label has to serve"
