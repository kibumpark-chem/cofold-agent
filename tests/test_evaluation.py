"""The evaluation harness: manifest, conditions, metrics, and the replay stamp.

The stamp tests are the important ones. A replay run produces numbers that
describe the replay, not the method, and the single way that becomes a problem
is someone quoting them later without remembering which mode produced them.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from cofold_agent.agents.actions import variants_requested
from cofold_agent.agents.budget import Budget
from cofold_agent.agents.gates import GateThresholds, Regime, Verdict
from cofold_agent.agents.machine import ExecutionResult
from cofold_agent.errors import InvalidInputError, MissingDependencyError, NotFoundError
from cofold_agent.evaluation.conditions import (
    ALL_CONDITIONS,
    ConditionName,
    ConditionRequest,
    build,
)
from cofold_agent.evaluation.conditions.single_agent import SingleAgent
from cofold_agent.evaluation.harness import (
    HarnessResult,
    HarnessSettings,
    RunRecord,
    replay_executor,
    run_harness,
    thresholds_for,
)
from cofold_agent.evaluation.manifest import (
    DEFAULT_FIXTURES,
    DEFAULT_MANIFEST,
    Manifest,
    ManifestChain,
    TargetClass,
    load_manifest,
)
from cofold_agent.evaluation.metrics import (
    Observation,
    ReliabilityMetrics,
    auroc,
    compare_scorers,
    conjunction_score,
    fpr_at_tpr,
    is_goodhart_opportunity,
)
from cofold_agent.evaluation.replay import CassetteStore
from cofold_agent.evaluation.report import (
    REPLAY_STAMP,
    SYNTHETIC_STAMP,
    stamp_for,
    to_csv,
    to_markdown,
    write_report,
)
from cofold_agent.llm.mock import MockLLM
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import ToolContext


@pytest.fixture(scope="module")
def manifest() -> Manifest:
    return load_manifest()


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work")
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)


# ------------------------------------------------------------------- manifest
def test_the_committed_manifest_loads_and_validates(manifest: Manifest):
    assert DEFAULT_MANIFEST.is_file()
    assert len(manifest.targets) >= 8


def test_all_four_target_classes_are_represented(manifest: Manifest):
    for target_class in TargetClass:
        assert manifest.of_class(target_class), f"{target_class.value} has no targets"


def test_there_are_enough_decoys_to_measure_a_false_positive_rate(manifest: Manifest):
    # AUROC needs both classes; one decoy would make the number meaningless.
    assert len(manifest.decoys) >= 3
    assert len(manifest.positives) >= 3


def test_every_chain_names_a_uniprot_accession(manifest: Manifest):
    for target in manifest.targets:
        for chain in target.chains:
            assert chain.uniprot, f"{target.id}/{chain.label} has no accession"
            assert chain.length > 0


def test_reference_chain_maps_point_at_real_labels(manifest: Manifest):
    for target in manifest.targets:
        if target.reference_chains:
            assert target.reference_pdb
            assert set(target.reference_chains) <= set(target.chain_labels)


def test_the_paired_haemoglobin_entries_share_their_sequences(manifest: Manifest):
    # Identical chains, two references. These were written as a multi-state
    # test and measured as a near-duplicate pair: DockQ 0.950 and iRMSD
    # 0.455 A between 1HHO(A,B) and 2HHB(A,B), because the alpha1-beta1
    # interface hardly moves between the R and T states. They are kept as a
    # reproducibility and cache-reuse control, and the class says so.
    t_state = manifest.by_id("hemoglobin_t_state")
    r_state = manifest.by_id("hemoglobin_r_state")
    assert [c.uniprot for c in t_state.chains] == [c.uniprot for c in r_state.chains]
    assert t_state.reference_pdb != r_state.reference_pdb
    assert t_state.target_class is TargetClass.CACHE_REUSE_CONTROL
    assert r_state.target_class is TargetClass.CACHE_REUSE_CONTROL


def test_no_target_claims_to_be_multi_state_without_a_measured_difference(manifest: Manifest):
    # The guard on the mistake this class of target invites: declaring two
    # references a conformational switch without checking that they differ.
    # Any entry carrying `conformational_partner` is making that claim, so it
    # has to be reciprocated and both ends must be classed multi_state.
    for target in manifest.targets:
        partner_id = target.conformational_partner
        if partner_id is None:
            continue
        partner = manifest.by_id(partner_id)
        assert partner.conformational_partner == target.id, (
            f"{target.id} names {partner_id} as its conformational partner, "
            f"but the claim is not reciprocated"
        )
        assert target.target_class is TargetClass.MULTI_STATE


def test_shared_chains_create_real_reuse_opportunities(manifest: Manifest):
    shared = manifest.shared_chains()
    assert shared, "no chain is reused, so cache-hit rate would measure nothing"
    assert any(len(targets) >= 2 for targets in shared.values())


def test_a_target_without_a_reference_explains_why(manifest: Manifest):
    without = [t for t in manifest.targets if not t.reference_pdb]
    assert without
    for target in without:
        assert target.unavailable_reason(), f"{target.id} gives no reason"


def test_a_fetched_reference_is_reported_as_available(manifest: Manifest, tmp_path: Path):
    target = manifest.by_id("groel_groes")
    assert not target.reference_available(tmp_path)
    assert "has not been fetched" in target.unavailable_reason(tmp_path)
    (tmp_path / "1aon.cif").write_text("data_1AON\n")
    assert target.reference_available(tmp_path)
    assert target.unavailable_reason(tmp_path) == ""


def test_a_target_spec_needs_sequences_to_have_been_fetched(manifest: Manifest):
    with pytest.raises(NotFoundError, match="cofold eval fetch"):
        manifest.by_id("groel_groes").to_target_spec()


# ------------------------------------------- a chain is a fragment or it is not
def test_a_declared_peptide_longer_than_the_regime_is_refused():
    # The bug this exists for: a manifest chain naming a full-length accession
    # while claiming to be a peptide. `is_peptide` loosens every gate threshold
    # for the whole target and does it for every condition equally, so it
    # inflates the pass rate without ever showing as a difference between
    # conditions. It has to fail at load.
    with pytest.raises(ValidationError, match="is_peptide"):
        ManifestChain(label="P", uniprot="P11799", length=1906, is_peptide=True)


def test_a_residue_range_makes_a_long_accession_a_legal_peptide():
    chain = ManifestChain(
        label="P", uniprot="P11799", length=19, residue_range="1731-1749", is_peptide=True
    )
    assert chain.bounds == (1731, 1749)
    assert chain.model_copy(update={"sequence": "X" * 1906}).resolved_sequence() == "X" * 19


def test_a_residue_range_must_agree_with_the_declared_length():
    with pytest.raises(ValidationError, match="spans"):
        ManifestChain(label="P", uniprot="P11799", length=20, residue_range="1731-1749")


def test_a_residue_range_past_the_end_of_the_entry_is_an_error():
    # UniProt entries are revised. A range recorded against an older one must
    # say so rather than quietly slicing a shorter, wrong fragment.
    chain = ManifestChain(
        label="P", uniprot="P11799", length=19, residue_range="1731-1749", sequence="X" * 200
    )
    with pytest.raises(InvalidInputError, match="runs past the end"):
        chain.resolved_sequence()


def test_the_committed_peptide_target_slices_to_the_crystallised_segment(manifest: Manifest):
    chain = next(
        c for c in manifest.by_id("calmodulin_mlck_peptide").chains if c.label == "MLCK_PEPTIDE"
    )
    assert chain.is_peptide and chain.residue_range == "1731-1749" and chain.length == 19


def test_an_unknown_target_id_lists_the_real_ones(manifest: Manifest):
    with pytest.raises(NotFoundError) as excinfo:
        manifest.by_id("not_a_target")
    assert "groel_groes" in str(excinfo.value)


def test_a_manifest_with_duplicate_ids_is_refused(tmp_path: Path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "version: 1\ntargets:\n"
        + "".join(
            "  - id: dup\n    class: decoy_non_interactor\n    expected_interaction: false\n"
            "    chains:\n      - {label: A, uniprot: P1, length: 10}\n"
            "      - {label: B, uniprot: P2, length: 10}\n"
            for _ in range(2)
        )
    )
    with pytest.raises(InvalidInputError, match="duplicate target ids"):
        load_manifest(path)


# ------------------------------------------------------------------- fixtures
def test_the_committed_fixtures_are_marked_synthetic():
    # This marker is what makes the report stamp itself. Without it a synthetic
    # run would be indistinguishable from a recorded one.
    store = CassetteStore(DEFAULT_FIXTURES)
    assert store.count() > 0, "no replay fixtures are committed"
    assert store.any_synthetic()
    for path in sorted(DEFAULT_FIXTURES.glob("*.json"))[:5]:
        assert json.loads(path.read_text())["synthetic"] is True


def test_a_missing_cassette_says_how_to_make_one(tmp_path: Path):
    store = CassetteStore(tmp_path)
    with pytest.raises(NotFoundError, match="record"):
        store.read("t", "c", "run_default")


def test_cassette_keys_are_stable(tmp_path: Path):
    store = CassetteStore(tmp_path)
    assert store.key("t", "c", "s") == store.key("t", "c", "s")
    assert store.key("t", "c", "s") != store.key("t", "c", "s2")


# ----------------------------------------------------------------- conditions
def test_all_six_conditions_are_registered():
    assert len(ALL_CONDITIONS) == 6
    for name in ALL_CONDITIONS:
        assert build(name).name is name


def test_only_the_agent_conditions_use_a_model():
    using = {n.value for n in ALL_CONDITIONS if n.uses_llm}
    assert using == {
        "single_agent_ungated",
        "single_agent",
        "multi_agent_no_playbook",
        "multi_agent_full",
    }


def test_exactly_one_condition_leaves_the_gates_out_of_the_verdict():
    # The gate ablation needs exactly one ungated arm; if a second one appeared,
    # "the gates rejected this" would stop being the headline the report claims.
    ungated = [n.value for n in ALL_CONDITIONS if not n.enforces_gates]
    assert ungated == ["single_agent_ungated"]


def test_exactly_one_condition_uses_the_playbook():
    with_playbook = [n for n in ALL_CONDITIONS if n.uses_playbook]
    assert [n.value for n in with_playbook] == ["multi_agent_full"]


def test_the_two_multi_agent_conditions_share_one_implementation():
    # The ablation is only an ablation if there is no second code path for the
    # difference to hide in.
    full = build(ConditionName.MULTI_AGENT_FULL)
    plain = build(ConditionName.MULTI_AGENT_NO_PLAYBOOK)
    assert type(full) is type(plain)
    assert full.name is not plain.name


def test_the_regime_is_chosen_per_target_unless_pinned(manifest: Manifest):
    settings = HarnessSettings()
    peptide = thresholds_for(manifest.by_id("calmodulin_mlck_peptide"), settings)
    globular = thresholds_for(manifest.by_id("groel_groes"), settings)
    assert peptide.regime is Regime.PEPTIDE_OR_SLIM
    assert globular.regime is Regime.GLOBULAR

    pinned = HarnessSettings(thresholds=GateThresholds.for_regime(Regime.GLOBULAR))
    assert (
        thresholds_for(manifest.by_id("calmodulin_mlck_peptide"), pinned).regime is Regime.GLOBULAR
    )


# -------------------------------------------------------------------- harness
async def test_the_harness_runs_the_non_agent_conditions_offline(manifest, context):
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3, ConditionName.HEURISTIC),
        budget=Budget(max_iterations=4),
        cassette_dir=DEFAULT_FIXTURES,
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)

    assert len(result.records) == 2 * len(manifest.targets)
    assert result.synthetic_cassettes
    scored = [r for r in result.records if r.best_pair is not None]
    assert scored, "nothing was scored, so the cassettes were not found"


# ------------------------------------------------ axis (c): roles, and the gates
def _single_agent_request(manifest, context, replies, *, executor, diagnostics=()):
    from cofold_agent.llm.mock import MockLLM

    return ConditionRequest(
        target=manifest.by_id("lysozyme_albumin"),
        context=context,
        budget=Budget(max_iterations=4, max_variants_per_step=3),
        thresholds=GateThresholds(),
        executor=executor,
        client=MockLLM(replies),
        extra={"diagnostics": diagnostics},
    )


async def test_single_agent_is_given_the_same_diagnostics_as_the_machine(manifest, context):
    # Axis (c) claims to isolate role separation. If this condition planned
    # without the inspection output the multi-agent machine receives, it would
    # be a diagnostics ablation wearing a roles label.
    from .test_machine import planner_reply

    seen = []

    class Recording(MockLLM):
        def complete(self, messages, *, schema):
            seen.append("\n".join(m.content for m in messages))
            return super().complete(messages, schema=schema)

    diagnostics = ({"code": "SHALLOW_MSA", "severity": "warning", "message": "neff is 12"},)
    request = _single_agent_request(
        manifest,
        context,
        [planner_reply("accept")],
        executor=lambda a, s, c: ExecutionResult(prediction_name="p", report=None),
        diagnostics=diagnostics,
    )
    request = replace(request, client=Recording([planner_reply("accept")]))
    await SingleAgent(ConditionName.SINGLE_AGENT).run(request)
    assert seen and "SHALLOW_MSA" in seen[0], "the diagnostics never reached the planner"


async def test_single_agent_caps_its_own_fan_out(manifest, context):
    from .test_machine import planner_reply
    from .test_machine import report as score_report

    seen = []

    def recording(action, state, ctx):
        seen.append(action)
        return ExecutionResult(prediction_name="p", report=score_report(), gpu_hours=0.1)

    await SingleAgent(ConditionName.SINGLE_AGENT).run(
        _single_agent_request(
            manifest,
            context,
            [
                planner_reply(
                    "perturb_msa",
                    chain="LYSC",
                    max_ali_ladder=[512, 256, 128, 64, 32, 16],
                    n_replicates=10,
                )
            ],
            executor=recording,
        )
    )
    assert seen, "the executor was never called"
    assert variants_requested(seen[0]) <= 3


async def test_the_ungated_condition_honours_the_models_own_accept(manifest, context):
    # The control for the gates. The model accepts without any attempt having
    # passed, and the run is recorded as accepted *and* as accepted against the
    # gates, which is the number this condition exists to produce.
    from .test_machine import planner_reply

    outcome = await SingleAgent(ConditionName.SINGLE_AGENT_UNGATED).run(
        _single_agent_request(
            manifest,
            context,
            [planner_reply("accept")],
            executor=lambda a, s, c: ExecutionResult(prediction_name="p", report=None),
        )
    )
    assert outcome.accepted
    assert outcome.self_accepted
    assert not outcome.gates_enforced
    assert outcome.accepted_against_gates


async def test_the_gated_condition_refuses_the_same_accept(manifest, context):
    # Same model, same reply, same executor: only the gate enforcement differs.
    from .test_machine import planner_reply

    outcome = await SingleAgent(ConditionName.SINGLE_AGENT).run(
        _single_agent_request(
            manifest,
            context,
            [planner_reply("accept")],
            executor=lambda a, s, c: ExecutionResult(prediction_name="p", report=None),
        )
    )
    assert not outcome.accepted
    assert not outcome.self_accepted
    assert outcome.gates_enforced


# ------------------------------------------------- live mode never replays
async def test_live_mode_refuses_to_serve_fixtures(manifest, tmp_path):
    # The failure this prevents is the quiet one: a sweep labelled `live`
    # whose numbers came from synthetic cassettes would be plausible,
    # reproducible and meaningless. Live must reach the live prerequisites and
    # stop there, never reach for a cassette.
    workspace = Workspace(tmp_path / "ws")
    workspace.root.mkdir(parents=True, exist_ok=True)
    live_context = ToolContext(workspace=workspace, run_mode=RunMode.LIVE)
    settings = HarnessSettings(
        mode=RunMode.LIVE,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,  # present, and must be ignored
        target_ids=("lysozyme_groes",),
    )
    with pytest.raises(MissingDependencyError, match="a live run cannot start"):
        await run_harness(settings=settings, context=live_context, manifest=manifest)


async def test_live_mode_with_an_explicit_executor_still_does_not_replay(manifest, tmp_path):
    # An injected executor is the one legitimate way to drive live mode in a
    # test. Even then the cassette store must not be consulted.
    workspace = Workspace(tmp_path / "ws")
    workspace.root.mkdir(parents=True, exist_ok=True)
    live_context = ToolContext(workspace=workspace, run_mode=RunMode.LIVE)
    seen = []

    def executor(action, state, ctx):
        seen.append(action)
        from .test_machine import report

        return ExecutionResult(prediction_name="p", report=report(), gpu_hours=0.25)

    settings = HarnessSettings(
        mode=RunMode.LIVE,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_groes",),
    )
    import cofold_agent.evaluation.harness as harness_module

    calls = []
    original = harness_module.replay_executor

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    harness_module.replay_executor = spy
    try:
        result = await run_harness(
            settings=settings, context=live_context, manifest=manifest, executor=executor
        )
    finally:
        harness_module.replay_executor = original

    assert seen, "the injected executor was never used"
    assert not calls, "live mode reached for the cassette store"
    assert result.records[0].outcome.gpu_hours == pytest.approx(0.25)


def test_the_cli_refuses_fixtures_alongside_live(tmp_path, capsys):
    from cofold_agent.cli import main

    code = main(
        [
            "--workspace",
            str(tmp_path / "ws"),
            "eval",
            "run",
            "--mode",
            "live",
            "--fixtures",
            str(DEFAULT_FIXTURES),
            "--condition",
            "default_af3",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "--fixtures is for replay" in capsys.readouterr().err


def test_a_live_run_without_a_cluster_config_names_what_is_missing(tmp_path):
    from cofold_agent.evaluation.harness import require_live_prerequisites

    workspace = Workspace(tmp_path / "ws")
    workspace.root.mkdir(parents=True, exist_ok=True)
    bare = ToolContext(workspace=workspace, run_mode=RunMode.LIVE)
    with pytest.raises(MissingDependencyError) as excinfo:
        require_live_prerequisites(bare)
    assert "af3_repo" in str(excinfo.value)


def test_a_live_sweep_refuses_a_run_mode_that_cannot_submit(tmp_path):
    # The smoke-test bug, pinned. `--mode live` sets the harness mode; the tool
    # layer takes its run mode from a *different* switch that defaults to the
    # safe dry_run. The mismatch wrote the AF3 input, then refused to submit
    # it, once per target -- and the report blamed "single shot; no retry by
    # design". It has to fail once, up front, naming the fix.
    from cofold_agent.evaluation.harness import require_live_prerequisites

    workspace = Workspace(tmp_path / "ws")
    workspace.root.mkdir(parents=True, exist_ok=True)
    dry = ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)
    with pytest.raises(MissingDependencyError) as excinfo:
        require_live_prerequisites(dry)
    message = str(excinfo.value)
    assert "may not submit" in message
    assert "COFOLD_RUN_MODE=live" in message


def test_the_cli_refuses_live_with_a_non_submitting_run_mode(tmp_path, capsys):
    from cofold_agent.cli import main

    code = main(
        [
            "--run-mode",
            "dry_run",
            "--workspace",
            str(tmp_path / "ws"),
            "eval",
            "run",
            "--mode",
            "live",
            "--condition",
            "default_af3",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    stderr = capsys.readouterr().err
    assert "--mode live submits jobs" in stderr
    assert "--run-mode dry_run may not" in stderr


async def test_a_failed_attempt_says_what_failed_not_what_the_policy_was(manifest, context):
    # default_af3 reported its *policy* as the stop reason, so a run that never
    # reached the GPU read exactly like one that ran and scored badly.
    def broken(action, state, ctx):
        return ExecutionResult(
            error="submitting default failed: INVALID_INPUT: run_mode dry_run may not submit jobs"
        )

    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_groes",),
    )
    result = await run_harness(
        settings=settings, context=context, manifest=manifest, executor=broken
    )
    record = result.records[0]
    assert "INVALID_INPUT" in record.outcome.stop_reason
    assert "no retry by design" in record.outcome.stop_reason, "the policy is still worth saying"
    assert "may not submit jobs" in record.failure


async def test_a_failure_reaches_both_the_csv_and_the_report(manifest, context):
    def broken(action, state, ctx):
        return ExecutionResult(error="MISSING_DEPENDENCY: mafft is not on PATH")

    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_groes",),
    )
    result = await run_harness(
        settings=settings, context=context, manifest=manifest, executor=broken
    )

    rows = list(csv.reader(io.StringIO(to_csv(result))))
    header, row = rows[0], rows[1]
    assert "error" in header and "attempt_errors" in header
    assert "mafft is not on PATH" in row[header.index("error")]

    markdown = to_markdown(result)
    assert "## Runs that failed" in markdown
    assert "mafft is not on PATH" in markdown


async def test_every_failed_attempt_is_reported_not_only_the_last(manifest, context):
    # The pilot case, exactly: a fixed-plan condition failed attempt 3 on a
    # missing dependency and attempt 4 on a dead GPU node, and only attempt 4
    # reached the report -- so the diagnostic half was invisible for a day.
    # The heuristic walks four fixed rules. Rule 3 is ortholog curation and
    # rule 4 is a trimmed re-run, and in the pilot they failed for unrelated
    # reasons.
    errors = {
        "curate_orthologs": "MISSING_DEPENDENCY: mafft is not on PATH",
        "trim_tails": "GPU_ERROR: no supported devices found for platform CUDA",
    }

    def two_different_failures(action, state, ctx):
        return ExecutionResult(error=errors.get(action.kind, "nothing scored"))

    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.HEURISTIC,),
        budget=Budget(max_iterations=4),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_groes",),
    )
    result = await run_harness(
        settings=settings, context=context, manifest=manifest, executor=two_different_failures
    )
    record = result.records[0]

    failures = record.attempt_failures
    assert len(failures) == 4, "every attempt failed and every one must be recorded"
    by_action = {action: error for _, action, error in failures}
    assert "mafft" in by_action["curate_orthologs"]
    assert "CUDA" in by_action["trim_tails"]
    assert failures[-1][1] == "trim_tails", "the last attempt is still last"

    rows = list(csv.reader(io.StringIO(to_csv(result))))
    header, row = rows[0], rows[1]
    cell = row[header.index("attempt_errors")]
    assert "mafft" in cell and "CUDA" in cell, "the CSV carries both, not just the last"

    markdown = to_markdown(result)
    assert "### Every failed attempt" in markdown
    assert "mafft" in markdown and "CUDA" in markdown


async def test_a_report_with_no_failures_has_no_failures_section(manifest, context):
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_albumin",),
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)
    assert "## Runs that failed" not in to_markdown(result)


async def test_every_condition_is_judged_by_the_same_gates(manifest, context):
    # A condition cannot award itself an accept; that is the only way the
    # comparison means anything.
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("lysozyme_albumin",),
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)
    record = result.records[0]
    # The decoy fixture is the near-miss signature, so the gates must reject it.
    assert record.outcome.verdict is Verdict.REJECT
    assert not record.accepted
    assert not record.false_positive


async def test_a_decoy_that_were_accepted_would_be_counted_as_a_false_positive(manifest, context):
    def accepting_executor(action, state, ctx):
        from .test_machine import report

        return ExecutionResult(prediction_name="p", report=report(), gpu_hours=0.1)

    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        target_ids=("lysozyme_albumin",),
        cassette_dir=DEFAULT_FIXTURES,
    )
    result = await run_harness(
        settings=settings, context=context, manifest=manifest, executor=accepting_executor
    )
    record = result.records[0]
    assert record.accepted
    assert record.false_positive, "accepting a decoy must count against the condition"


async def test_a_failing_condition_does_not_end_the_sweep(manifest, context):
    def broken(action, state, ctx):
        raise RuntimeError("the cluster fell over")

    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        target_ids=("groel_groes", "lysozyme_albumin"),
        cassette_dir=DEFAULT_FIXTURES,
    )
    result = await run_harness(
        settings=settings, context=context, manifest=manifest, executor=broken
    )
    assert len(result.records) == 2
    assert all(not r.accepted for r in result.records)


async def test_replay_without_a_cassette_directory_is_refused(manifest, context):
    with pytest.raises(InvalidInputError, match="cassette_dir"):
        await run_harness(
            settings=HarnessSettings(mode=RunMode.REPLAY),
            context=context,
            manifest=manifest,
        )


def test_the_replay_executor_is_bound_to_its_target():
    # The non-agent conditions have no state object, so the target has to be
    # bound when the executor is built or every lookup misses.
    store = CassetteStore(DEFAULT_FIXTURES)
    execute = replay_executor(store, "groel_groes", "default_af3")
    from cofold_agent.agents.actions import RunDefault

    outcome = execute(RunDefault(justification="x"), None, None)
    assert outcome.ok
    assert "groel_groes" in outcome.prediction_name


# -------------------------------------------------------------------- metrics
def test_auroc_on_a_perfect_separation():
    observations = [
        Observation("p1", 0.9, True),
        Observation("p2", 0.8, True),
        Observation("d1", 0.2, False),
        Observation("d2", 0.1, False),
    ]
    assert auroc(observations) == pytest.approx(1.0)


def test_auroc_on_a_reversed_separation():
    observations = [
        Observation("p1", 0.1, True),
        Observation("d1", 0.9, False),
    ]
    assert auroc(observations) == pytest.approx(0.0)


def test_auroc_handles_ties_exactly():
    observations = [Observation("p", 0.5, True), Observation("d", 0.5, False)]
    assert auroc(observations) == pytest.approx(0.5)


def test_auroc_is_unavailable_with_only_one_class():
    assert auroc([Observation("p", 0.9, True)]) is None
    assert auroc([Observation("d", 0.1, False)]) is None
    assert auroc([]) is None


def test_auroc_ignores_unscored_targets():
    observations = [
        Observation("p1", 0.9, True),
        Observation("p2", None, True),
        Observation("d1", 0.1, False),
    ]
    assert auroc(observations) == pytest.approx(1.0)


def test_fpr_at_full_recall():
    observations = [
        Observation("p1", 0.9, True),
        Observation("p2", 0.4, True),
        Observation("d1", 0.5, False),
        Observation("d2", 0.1, False),
    ]
    # To catch both positives the threshold drops to 0.4, admitting d1.
    assert fpr_at_tpr(observations, 1.0) == pytest.approx(0.5)


def test_the_conjunction_zeroes_a_confident_non_contact():
    # The whole argument for the conjunction in one assertion.
    assert conjunction_score(0.9, 0.0, 0.0, 0) == 0.0
    assert conjunction_score(0.9, 0.5, 1500.0, 30) == pytest.approx((0.9 * 0.5) ** 0.5)


def test_the_conjunction_is_unavailable_without_its_inputs():
    assert conjunction_score(None, 0.5, 1000.0, 20) is None
    assert conjunction_score(0.5, None, 1000.0, 20) is None


def test_the_comparison_reports_each_scorer_separately():
    comparisons = compare_scorers(
        {
            "ipTM alone": [Observation("p", 0.9, True), Observation("d", 0.8, False)],
            "conjunction": [Observation("p", 0.9, True), Observation("d", 0.0, False)],
        }
    )
    by_name = {c.scorer: c for c in comparisons}
    assert by_name["conjunction"].auroc == pytest.approx(1.0)
    assert by_name["ipTM alone"].auroc == pytest.approx(1.0)
    assert all(c.n_positives == 1 and c.n_negatives == 1 for c in comparisons)


def test_small_positive_counts_are_flagged_rather_than_quietly_misreported():
    comparisons = compare_scorers(
        {"s": [Observation("p", 0.9, True), Observation("d", 0.1, False)]}
    )
    assert "rounds up to 100%" in comparisons[0].caveat


def test_goodhart_opportunity_follows_the_naive_iptm_reading():
    assert is_goodhart_opportunity(0.7)
    assert is_goodhart_opportunity(0.6)
    assert not is_goodhart_opportunity(0.59)
    assert not is_goodhart_opportunity(None)


def test_reliability_metrics_report_rates_or_nothing():
    empty = ReliabilityMetrics()
    assert empty.schema_validity is None
    assert empty.cache_hit_rate is None
    assert empty.goodhart_rejection_rate is None

    filled = ReliabilityMetrics(
        schema_valid_calls=9,
        schema_total_calls=10,
        monomer_cache_hits=3,
        monomer_cache_lookups=4,
        goodhart_rejections=2,
        goodhart_opportunities=4,
    )
    assert filled.schema_validity == pytest.approx(0.9)
    assert filled.cache_hit_rate == pytest.approx(0.75)
    assert filled.goodhart_rejection_rate == pytest.approx(0.5)


def test_reliability_metrics_add_up():
    total = ReliabilityMetrics(llm_tokens=10, gpu_hours=1.0).plus(
        ReliabilityMetrics(llm_tokens=5, gpu_hours=0.5)
    )
    assert total.llm_tokens == 15
    assert total.gpu_hours == pytest.approx(1.5)


# --------------------------------------------------------------------- report
def _result(mode: RunMode, *, synthetic: bool, records=()) -> HarnessResult:
    return HarnessResult(
        settings=HarnessSettings(mode=mode),
        manifest_source="test",
        records=list(records),
        synthetic_cassettes=synthetic,
    )


def test_a_replay_run_is_always_stamped():
    assert stamp_for(_result(RunMode.REPLAY, synthetic=False)) == REPLAY_STAMP
    assert stamp_for(_result(RunMode.REPLAY, synthetic=True)) == SYNTHETIC_STAMP


def test_a_live_run_is_not_stamped_unless_fixtures_were_used():
    assert stamp_for(_result(RunMode.LIVE, synthetic=False)) == ""
    assert stamp_for(_result(RunMode.LIVE, synthetic=True)) == SYNTHETIC_STAMP


async def test_the_stamp_appears_in_the_header_and_on_every_row(manifest, context):
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("groel_groes", "lysozyme_albumin"),
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)

    markdown = to_markdown(result)
    assert SYNTHETIC_STAMP in markdown.split("## Accuracy")[0], "missing from the header"
    assert markdown.count(SYNTHETIC_STAMP) >= 2, "missing from the rows"

    rows = list(csv.DictReader(io.StringIO(to_csv(result))))
    assert rows
    assert all(row["stamp"] == SYNTHETIC_STAMP for row in rows), "a row without the stamp"


async def test_a_replay_report_cannot_be_written_without_its_stamp(manifest, context, tmp_path):
    # The guard this whole rule exists for: a table pasted into a document six
    # months from now must carry the warning with it.
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("groel_groes",),
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)
    paths = write_report(result, tmp_path)

    for path in paths.values():
        assert "NOT A BENCHMARK" in path.read_text(), f"{path.name} is unstamped"


async def test_the_report_names_what_it_could_not_measure(manifest, context):
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
        target_ids=("rli1_dom34",),
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)
    markdown = to_markdown(result)
    assert "What could not be measured" in markdown
    assert "rli1_dom34" in markdown
    assert "unavailable" in to_csv(result)


def test_an_empty_result_still_produces_a_readable_report():
    markdown = to_markdown(_result(RunMode.REPLAY, synthetic=False))
    assert REPLAY_STAMP in markdown
    assert "unavailable" in markdown


def test_the_csv_header_is_stable():
    rows = list(csv.reader(io.StringIO(to_csv(_result(RunMode.LIVE, synthetic=False)))))
    assert rows[0][0] == "stamp"
    assert "false_positive" in rows[0]
    assert "dockq_unavailable" in rows[0]


async def test_the_comparison_table_can_disagree_with_the_project(manifest, context):
    # The table must be able to say ipTM won. If it could not, it would not be
    # evidence of anything.
    settings = HarnessSettings(
        mode=RunMode.REPLAY,
        conditions=(ConditionName.DEFAULT_AF3,),
        cassette_dir=DEFAULT_FIXTURES,
    )
    result = await run_harness(settings=settings, context=context, manifest=manifest)
    markdown = to_markdown(result)
    assert "ipTM alone" in markdown
    assert "ipSAE2 + iLIS + physics" in markdown


def test_record_scores_come_from_the_last_scored_attempt():
    from cofold_agent.agents.state import Attempt, RunOutcome, Stage

    outcome = RunOutcome(
        run_id="r",
        target_name="t",
        stage=Stage.FAILED,
        attempts=(
            Attempt(index=1, action_kind="run_default", error="boom"),
            Attempt(index=2, action_kind="add_seeds", verdict=Verdict.REJECT, iptm=0.4),
        ),
    )
    record = RunRecord(
        target="t",
        target_class="decoy_non_interactor",
        condition="heuristic",
        expected_interaction=False,
        outcome=outcome,
        wall_clock_s=1.0,
        reliability=ReliabilityMetrics(),
    )
    assert record.best_pair is not None
    assert record.best_pair.iptm == pytest.approx(0.4)


# ----------------------------------------------------------------------- fetch
def test_fetched_sequences_are_loaded_back_into_the_manifest(manifest, tmp_path):
    from cofold_agent.evaluation.fetch import load_sequences

    sequences = tmp_path / "sequences"
    sequences.mkdir()
    (sequences / "P0A6F5.fasta").write_text(">P0A6F5\n" + "A" * 548 + "\n")
    (sequences / "P0A6F9.fasta").write_text(">P0A6F9\n" + "C" * 97 + "\n")

    loaded = load_sequences(manifest, sequences)
    target = loaded.by_id("groel_groes")
    assert all(chain.sequence for chain in target.chains)
    assert target.to_target_spec().name == "groel_groes"

    # A target whose sequences were not fetched still reports them missing.
    with pytest.raises(NotFoundError, match="cofold eval fetch"):
        loaded.by_id("lysozyme_albumin").to_target_spec()


def test_a_fetched_sequence_length_must_match_what_the_manifest_claims(manifest, tmp_path):
    # Guards against a manifest that has drifted from the database it cites.
    from cofold_agent.evaluation.fetch import load_sequences

    sequences = tmp_path / "sequences"
    sequences.mkdir()
    (sequences / "P0A6F9.fasta").write_text(">P0A6F9\n" + "C" * 97 + "\n")
    loaded = load_sequences(manifest, sequences)
    chain = next(c for c in loaded.by_id("groel_groes").chains if c.uniprot == "P0A6F9")
    assert len(chain.sequence) == chain.length


@pytest.mark.needs_upstream
def test_fetch_reaches_the_real_databases(tmp_path):
    """Live check against UniProt and RCSB. Skipped without network."""
    from cofold_agent.errors import ExternalToolError
    from cofold_agent.evaluation.fetch import fetch_reference, fetch_sequence
    from cofold_agent.structure.cif import parse_cif

    try:
        sequence = fetch_sequence("P0A6F9")
    except ExternalToolError as exc:
        pytest.skip(f"no network: {exc}")
    assert len(sequence) == 97, "the manifest records GroES as 97 residues"

    path = fetch_reference("1AON", tmp_path / "1aon.cif")
    structure = parse_cif(path)
    assert structure.n_atoms > 1000
    assert "A" in structure.chains


# ------------------------------------------------------------------- cli guard
def test_the_cli_refuses_agent_conditions_without_fetched_sequences(tmp_path, capsys):
    # The headline condition failing with its reason buried in a CSV is a bad
    # experience; the guard says it up front.
    #
    # --sequences points at an empty directory on purpose. Without it the test
    # reads the repo's own eval/sequences, so it passed only on a checkout
    # where nobody had run `cofold eval fetch` -- i.e. it went red as soon as
    # the repo was used for what it is for.
    from cofold_agent.cli import main

    empty = tmp_path / "no-sequences"
    empty.mkdir()
    code = main(
        [
            "--workspace",
            str(tmp_path / "ws"),
            "eval",
            "run",
            "--mode",
            "replay",
            "--provider",
            "mock",
            "--target",
            "groel_groes",
            "--sequences",
            str(empty),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    stderr = capsys.readouterr().err
    assert "cofold eval fetch" in stderr
    assert "groel_groes" in stderr


def test_the_cli_runs_the_non_agent_conditions_without_any_fetching(tmp_path, capsys):
    from cofold_agent.cli import main

    code = main(
        [
            "--workspace",
            str(tmp_path / "ws"),
            "eval",
            "run",
            "--mode",
            "replay",
            "--condition",
            "default_af3",
            "--condition",
            "heuristic",
            "--target",
            "groel_groes",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert (tmp_path / "out" / "report.md").is_file()
    assert "NOT A BENCHMARK" in (tmp_path / "out" / "report.md").read_text()


def test_the_cli_requires_a_provider_for_agent_conditions(tmp_path, capsys):
    from cofold_agent.cli import main

    code = main(
        [
            "--workspace",
            str(tmp_path / "ws"),
            "eval",
            "run",
            "--mode",
            "replay",
            "--condition",
            "multi_agent_full",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "--provider" in capsys.readouterr().err


def test_the_cli_lists_targets(capsys):
    from cofold_agent.cli import main

    assert main(["eval", "targets"]) == 0
    output = capsys.readouterr().out
    assert "groel_groes" in output
    assert "DECOY" in output


def test_the_readme_quickstart_works_with_no_configuration(tmp_path, monkeypatch, capsys):
    """The command the README puts at the top must run on a bare clone.

    An offline replay touches no cluster, so refusing to start one because
    `paths.workspace` is unset would make the repo unverifiable on a laptop.
    This failed exactly that way once; it should not again.
    """
    from cofold_agent.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COFOLD_CLUSTER_CONFIG", raising=False)

    code = main(
        [
            "eval",
            "run",
            "--mode",
            "replay",
            "--condition",
            "default_af3",
            "--condition",
            "heuristic",
            "--out",
            "eval_report",
        ]
    )
    assert code == 0, capsys.readouterr().err

    report = tmp_path / "eval_report" / "report.md"
    assert report.is_file()
    assert "NOT A BENCHMARK" in report.read_text()
    assert (tmp_path / "eval_report" / "results.csv").is_file()


def test_a_fallback_workspace_is_created_rather_than_refused(tmp_path, monkeypatch):
    from cofold_agent.cli import FALLBACK_WORKSPACE, main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COFOLD_CLUSTER_CONFIG", raising=False)
    assert main(["eval", "targets"]) == 0

    main(
        [
            "eval",
            "run",
            "--mode",
            "replay",
            "--condition",
            "default_af3",
            "--target",
            "groel_groes",
            "--out",
            "out",
        ]
    )
    assert (tmp_path / FALLBACK_WORKSPACE).is_dir()
