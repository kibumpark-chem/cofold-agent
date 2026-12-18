"""The evaluation harness: manifest, conditions, metrics, and the replay stamp.

The stamp tests are the important ones. A replay run produces numbers that
describe the replay, not the method, and the single way that becomes a problem
is someone quoting them later without remembering which mode produced them.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from cofold_agent.agents.budget import Budget
from cofold_agent.agents.gates import GateThresholds, Regime, Verdict
from cofold_agent.agents.machine import ExecutionResult
from cofold_agent.errors import InvalidInputError, NotFoundError
from cofold_agent.evaluation.conditions import ALL_CONDITIONS, ConditionName, build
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


def test_the_multi_state_pair_shares_its_sequences(manifest: Manifest):
    # Two conformational states of the same complex: identical chains, two
    # references. A method blind to one of them is blind to the biology.
    t_state = manifest.by_id("hemoglobin_t_state")
    r_state = manifest.by_id("hemoglobin_r_state")
    assert [c.uniprot for c in t_state.chains] == [c.uniprot for c in r_state.chains]
    assert t_state.reference_pdb != r_state.reference_pdb
    assert t_state.conformational_partner == r_state.id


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
def test_all_five_conditions_are_registered():
    assert len(ALL_CONDITIONS) == 5
    for name in ALL_CONDITIONS:
        assert build(name).name is name


def test_only_the_agent_conditions_use_a_model():
    using = {n.value for n in ALL_CONDITIONS if n.uses_llm}
    assert using == {"single_agent", "multi_agent_no_playbook", "multi_agent_full"}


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
    from cofold_agent.cli import main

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
