"""`LiveExecutor` against stubbed tools, an injected clock and no cluster.

The point of this file is that the live path — submission, polling, failure
classification, multi-variant selection, residue-map forwarding, budget
accounting — is decided here rather than discovered during a sweep. Every tool
call is a stub, the clock and the sleep are fakes, and the whole file runs in
milliseconds with no Slurm, no GPU and no network.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from cofold_agent.agents.actions import (
    Accept,
    AddCofactorOrIon,
    AddSeeds,
    CurateOrthologs,
    PerturbMsa,
    RunDefault,
    SliceDomains,
    Steer,
    TrimTails,
)
from cofold_agent.errors import ErrorCode
from cofold_agent.evaluation.live import LiveExecutor
from cofold_agent.evaluation.manifest import load_manifest
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import ToolContext

from .test_gates import good_pair
from .test_machine import report

PREDICTION = "calmodulin_mlck_peptide__default__abc12345"


# --------------------------------------------------------------------- doubles
class FakeClock:
    """A clock that only moves when something sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def ok(data) -> SimpleNamespace:
    return SimpleNamespace(ok=True, data=data, error=None)


def failed(code: ErrorCode, message: str) -> SimpleNamespace:
    return SimpleNamespace(ok=False, data=None, error=SimpleNamespace(code=code, message=message))


def status(
    state: str,
    *,
    failure: str | None = None,
    detail: str = "",
    has_metrics: bool = False,
    name: str = PREDICTION,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        state=state,
        detail=detail,
        failure=SimpleNamespace(value=failure) if failure else None,
        has_metrics=has_metrics,
    )


def monitor(*states: SimpleNamespace) -> SimpleNamespace:
    """A monitor_slurm_job answer: a ToolResult wrapping a MonitorOut."""
    return ok(SimpleNamespace(predictions=list(states), seconds_until_next_query=0.0))


class Tools:
    """A scripted tool layer. Records every call, answers from a table."""

    def __init__(self, **answers) -> None:
        self.answers = answers
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, name: str, payload: dict, context) -> SimpleNamespace:
        self.calls.append((name, payload))
        answer = self.answers.get(name)
        if callable(answer):
            return answer(payload, len([c for c in self.calls if c[0] == name]))
        if isinstance(answer, list):
            index = len([c for c in self.calls if c[0] == name]) - 1
            return answer[min(index, len(answer) - 1)]
        if answer is None:
            raise AssertionError(f"the executor called {name}, which this test did not script")
        return answer

    def payloads(self, name: str) -> list[dict]:
        return [payload for called, payload in self.calls if called == name]

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def write_outputs(out_dir: Path, name: str = PREDICTION, *, seeds: int = 0) -> None:
    """The files a finished prediction leaves behind."""
    directory = out_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}_model.cif").write_text("data_x\n")
    (directory / f"{name}_confidences.json").write_text("{}")
    (directory / f"{name}_summary_confidences.json").write_text("{}")
    if seeds:
        rows = ["seed,sample,ranking_score"]
        for seed in range(1, seeds + 1):
            for sample in range(2):
                rows.append(f"{seed},{sample},{0.5 + 0.1 * sample}")
                sub = directory / f"seed-{seed}_sample-{sample}"
                sub.mkdir(exist_ok=True)
                stem = f"{name}_seed-{seed}_sample-{sample}"
                (sub / f"{stem}_model.cif").write_text("data_x\n")
        (directory / f"{name}_ranking_scores.csv").write_text("\n".join(rows) + "\n")


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "ws")
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.LIVE)


@pytest.fixture
def manifest():
    return load_manifest()


def executor(context, manifest, tools, out_dir, clock, **kwargs) -> LiveExecutor:
    from cofold_agent.evaluation.fetch import load_sequences

    target = load_sequences(manifest).by_id(kwargs.pop("target_id", "calmodulin_mlck_peptide"))
    return LiveExecutor(
        context=context,
        target=target,
        out_dir=out_dir,
        shared_cache_dir=kwargs.pop("shared_cache_dir", out_dir / "cache"),
        tool=tools,
        sleep=clock.sleep,
        clock=clock,
        poll_interval_s=180.0,
        score_seeds=kwargs.pop("score_seeds", False),
        **kwargs,
    )


def submitted(
    name: str = PREDICTION,
    chains=("CALM1", "MLCK_PEPTIDE"),
    *,
    was_submitted: bool = True,
    exit_code: int = 0,
    stderr_tail: str = "",
    stdout_tail: str = "",
) -> SimpleNamespace:
    """A run_af3_job answer, shaped like the real RunAF3Out."""
    return ok(
        SimpleNamespace(
            prediction_name=name,
            chain_ids={label: chr(ord("A") + i) for i, label in enumerate(chains)},
            submitted=was_submitted,
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            stdout_tail=stdout_tail,
        )
    )


# ------------------------------------------------------------------ happy path
async def test_run_default_submits_waits_and_scores(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(status("QUEUED")),
            monitor(status("RUNNING")),
            monitor(status("DONE")),
        ],
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )

    assert result.ok
    assert result.prediction_name == PREDICTION
    assert tools.names().count("monitor_slurm_job") == 3
    assert tools.payloads("run_af3_job")[0]["dry_run"] is False


async def test_the_wait_loop_sleeps_at_the_configured_cadence(context, manifest, tmp_path):
    # The shared-infrastructure rule is a cadence, not a suggestion: the loop
    # must never poll faster than the cluster config allows, and must never
    # busy-wait.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(status("QUEUED")),
            monitor(status("QUEUED")),
            monitor(status("DONE")),
        ],
        score_complex_interface=ok(report()),
    )
    await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )
    assert clock.slept == [180.0, 180.0]


async def test_gpu_hours_are_measured_from_running_not_from_submission(context, manifest, tmp_path):
    # Queue time is not GPU time. A run that waits two hours and computes for
    # one must bill one, or the budget stops meaning anything on a busy cluster.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(status("QUEUED")),
            monitor(status("QUEUED")),
            monitor(status("RUNNING")),
            monitor(status("DONE")),
        ],
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )

    # Four polls, three sleeps of 180 s. Two of them were queue time and are
    # not billed. RUNNING was first seen at the third poll, so the job started
    # somewhere in the interval before it: billing from the earlier end of that
    # interval over-counts by at most one poll, which is the safe direction for
    # a cap. 360 s, not the 540 s of wall clock and not an unbounded 180 s.
    assert clock.now == pytest.approx(540.0)
    assert result.gpu_hours == pytest.approx(360.0 / 3600.0)


# --------------------------------------------------------------------- failure
async def test_an_oom_comes_back_classified_and_does_not_raise(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(status("RUNNING")),
            monitor(status("FAILED", failure="OOM", detail="ran out of GPU memory")),
        ],
    )
    result = await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )

    assert not result.ok
    assert "OOM" in result.error
    assert "ran out of GPU memory" in result.error
    assert "score_complex_interface" not in tools.names(), "a failed run must not be scored"
    assert result.gpu_hours > 0, "the GPU time it burned before dying still counts"


async def test_a_prediction_that_never_finishes_stops_at_the_wall_clock(
    context, manifest, tmp_path
):
    clock = FakeClock()
    out = tmp_path / "runs"
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("RUNNING")),
    )
    result = await executor(context, manifest, tools, out, clock, max_wait_s=600.0)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "TIMEOUT" in result.error


async def test_a_submission_failure_is_a_result_not_an_exception(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools(run_af3_job=failed(ErrorCode.EXTERNAL_TOOL_FAILED, "sbatch refused the job"))
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "sbatch refused the job" in result.error


async def test_a_finished_prediction_with_no_model_file_says_so(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "nothing scorable" in result.error


async def test_a_job_the_pipeline_refused_is_not_polled_for(context, manifest, tmp_path):
    # `run_af3_job` reports a non-zero exit as data, not as a failed tool call:
    # the tool ran, the pipeline refused. Without noticing, the executor would
    # poll for hours for a job that was never queued.
    clock = FakeClock()
    tools = Tools(
        run_af3_job=submitted(
            was_submitted=False, exit_code=1, stderr_tail="error: no such GPU tier 'turbo'"
        )
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "was not submitted" in result.error
    assert "no such GPU tier" in result.error
    assert "monitor_slurm_job" not in tools.names()
    assert clock.slept == []


async def test_a_refusal_printed_to_stdout_is_reported(context, manifest, tmp_path):
    # The pilot's lost targets. af3 puts "Cannot place these predictions" and
    # the QOS advice on stdout and writes nothing to stderr, so reporting only
    # stderr reduced a clear explanation to "af3 exited 1" -- and three
    # targets looked like an unexplained crash for a day.
    clock = FakeClock()
    tools = Tools(
        run_af3_job=submitted(
            was_submitted=False,
            exit_code=1,
            stdout_tail=(
                "Cannot place these predictions:\n"
                "  rli1_ctr86-default-ef610c59: no free slot in tier mig\n"
                "Wait for your running jobs to finish, or submit fewer predictions at once."
            ),
        )
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "Cannot place these predictions" in result.error
    assert "Wait for your running jobs to finish" in result.error
    assert "monitor_slurm_job" not in tools.names()


async def test_a_prediction_not_yet_on_disk_is_waited_for_not_failed(context, manifest, tmp_path):
    # The pipeline writes _pipeline/ and the first status file after the
    # submitting command returns, and on a shared filesystem that lags. Giving
    # up on the first poll would turn a race into a failed run.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(),  # results folder exists but holds nothing yet
            monitor(),
            monitor(status("RUNNING")),
            monitor(status("DONE")),
        ],
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )
    assert result.ok, result.error


async def test_a_prediction_that_never_appears_gives_up_with_a_reason(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools(run_af3_job=submitted(), monitor_slurm_job=monitor())
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "has not appeared in the results folder" in result.error
    # Bounded: the grace period is polls, not forever.
    assert len(clock.slept) == 3


async def test_unknown_with_no_status_file_is_not_a_live_job(context, manifest, tmp_path):
    # The two-hour bug. `monitor_slurm_job` answers for every name it is asked
    # about, so a prediction that exists nowhere still comes back -- as UNKNOWN
    # with no status file. Treating that as a real state meant polling until
    # the wall clock expired instead of failing in minutes with a usable
    # message, which is exactly what hid an af3 rename.
    clock = FakeClock()
    tools = Tools(run_af3_job=submitted(), monitor_slurm_job=monitor(status("UNKNOWN")))
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "has not appeared in the results folder" in result.error
    assert len(clock.slept) == 3, "bounded by the grace period, not by the wall clock"
    assert result.gpu_hours == 0.0, "a prediction never seen used no GPU"


async def test_a_job_stuck_in_the_queue_is_not_billed_for_gpu_time(context, manifest, tmp_path):
    # It sat in the queue for the whole wall clock. Queue time is not GPU time,
    # and inventing a cost to go with a mystery is worse than reporting zero.
    clock = FakeClock()
    tools = Tools(run_af3_job=submitted(), monitor_slurm_job=monitor(status("QUEUED")))
    result = await executor(context, manifest, tools, tmp_path / "runs", clock, max_wait_s=600.0)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert "TIMEOUT" in result.error
    assert result.gpu_hours == 0.0


async def test_a_job_seen_running_then_stuck_is_billed_from_when_it_started(
    context, manifest, tmp_path
):
    clock = FakeClock()
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[monitor(status("QUEUED")), monitor(status("RUNNING"))],
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock, max_wait_s=600.0)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok and "TIMEOUT" in result.error
    assert result.gpu_hours > 0.0, "it was running; that time is real"


async def test_a_cancelled_queue_entry_is_not_billed(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("CANCELLED", failure="CANCELLED")),
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        RunDefault(justification="x"), None, context
    )
    assert not result.ok
    assert result.gpu_hours == 0.0


async def test_a_prediction_done_between_polls_is_still_billed(context, manifest, tmp_path):
    # Never caught RUNNING, but DONE means it reached a GPU.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=[
            monitor(status("QUEUED")),
            monitor(status("DONE", has_metrics=True)),
        ],
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        RunDefault(justification="x"), None, context
    )
    assert result.ok
    assert result.gpu_hours > 0.0


# ------------------------------------------------------------- cache sharing
def test_the_sweeps_own_cache_is_preferred_once_af3_has_written_to_it(context, manifest, tmp_path):
    # The reuse question, settled. af3 writes searched MSAs into the results
    # folder's own _pipeline/msa_cache and looks there first, so every run
    # sharing an output directory reuses the ones before it with no flag. The
    # configured shared cache is a head start from elsewhere, not where this
    # sweep's own work lands -- reading only from it would fail all sweep long,
    # because af3 never writes there.
    from cofold_agent.adapters.af3fasta import Af3Fasta

    out = tmp_path / "runs"
    shared = tmp_path / "shared"
    shared.mkdir()
    ex = executor(context, manifest, Tools(), out, FakeClock(), shared_cache_dir=shared)

    # Run 1: nothing searched yet, so the shared cache is all there is.
    assert ex.cache_for_reading() == shared

    # Run 2: af3 has populated the results folder's own cache.
    working = Af3Fasta.results_cache_dir(out)
    (working / ("protein_" + "0" * 20)).mkdir(parents=True)
    assert ex.cache_for_reading() == working


def test_with_no_shared_cache_a_cold_sweep_says_so_rather_than_guessing(
    context, manifest, tmp_path
):
    ex = executor(context, manifest, Tools(), tmp_path / "runs", FakeClock(), shared_cache_dir=None)
    assert ex.cache_for_reading() is None
    result = asyncio.run(ex(PerturbMsa(justification="x", chain="CALM1"), None, context))
    assert not result.ok
    assert "nothing has been searched" in result.error


# ----------------------------------------------------------------- slice/trim
async def test_slicing_threads_the_residue_map_into_scoring(context, manifest, tmp_path):
    # A fragment is numbered 1..N, which means nothing outside this run. The
    # map back to parent numbering has to reach the scorer or every interface
    # residue in the report is unusable.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        cache_and_slice_features=ok(
            SimpleNamespace(
                sequence="MADQLTEEQI",
                residue_map=[11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                n_residues=10,
            )
        ),
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        SliceDomains(justification="x", ranges={"CALM1": "11-20"}), None, context
    )
    assert result.ok
    scored = tools.payloads("score_complex_interface")[0]
    assert scored["residue_maps"] == {"A": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]}
    assert result.cropped_chains == {"CALM1": 10}


async def test_trim_tails_uses_the_same_path_as_slicing(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        cache_and_slice_features=ok(
            SimpleNamespace(sequence="MADQ", residue_map=[1, 2, 3, 4], n_residues=4)
        ),
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        TrimTails(justification="x", trim={"CALM1": "1-4"}), None, context
    )
    assert result.ok
    assert tools.payloads("run_af3_job")[0]["intervention"] == "trim_tails"


async def test_a_slice_naming_no_real_chain_is_refused(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools()
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        SliceDomains(justification="x", ranges={"NOT_A_CHAIN": "1-10"}), None, context
    )
    assert not result.ok
    assert "matched a chain" in result.error


# ------------------------------------------------------------------ orthologs
async def test_a_missing_ortholog_dependency_is_reported_not_raised(context, manifest, tmp_path):
    # mafft is not installed everywhere. The planner needs to read this and
    # pick something else; the sweep must not end.
    clock = FakeClock()
    tools = Tools(
        run_orthopair_msa=failed(
            ErrorCode.MISSING_DEPENDENCY, "OrthoPairMSA cannot run here: missing mafft, cd-hit"
        )
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        CurateOrthologs(justification="x", chain_a="CALM1", chain_b="MLCK_PEPTIDE"), None, context
    )
    assert not result.ok
    assert "MISSING_DEPENDENCY" in result.error
    assert "mafft" in result.error
    assert "run_af3_job" not in tools.names(), "nothing should be submitted without the MSA"


async def test_curated_msas_are_handed_to_af3_as_unpaired_a3m(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_orthopair_msa=ok(
            SimpleNamespace(a3m_paths={"CALM1": out / "a.a3m", "MLCK_PEPTIDE": out / "b.a3m"})
        ),
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock)(
        CurateOrthologs(justification="x", chain_a="CALM1", chain_b="MLCK_PEPTIDE"), None, context
    )
    assert result.ok
    sources = tools.payloads("run_af3_job")[0]["msa_sources"]
    assert sources["CALM1"]["kind"] == "a3m"
    assert set(sources) == {"CALM1", "MLCK_PEPTIDE"}


async def test_curating_an_unknown_chain_is_refused(context, manifest, tmp_path):
    clock = FakeClock()
    result = await executor(context, manifest, Tools(), tmp_path / "runs", clock)(
        CurateOrthologs(justification="x", chain_a="CALM1", chain_b="NOPE"), None, context
    )
    assert not result.ok and "no such chain" in result.error


# ----------------------------------------------------------------- perturbation
async def test_every_perturbation_variant_is_run_scored_and_billed(context, manifest, tmp_path):
    # Reporting only the winner's cost would understate the step by the number
    # of variants it ran, which is exactly the overspend the budget exists for.
    clock = FakeClock()
    out = tmp_path / "runs"
    names = [f"{PREDICTION}_v{i}" for i in range(3)]
    for name in names:
        write_outputs(out, name)

    scores = [ok(report(good_pair(ipsae=v))) for v in (0.30, 0.71, 0.55)]
    tools = Tools(
        perturb_msa_afsample3=ok(
            SimpleNamespace(
                variants=[SimpleNamespace(a3m_path=out / f"v{i}.a3m") for i in range(3)]
            )
        ),
        run_af3_job=[submitted(name) for name in names],
        monitor_slurm_job=lambda payload, n: monitor(
            SimpleNamespace(
                name=payload["prediction_names"][0], state="DONE", detail="", failure=None
            )
        ),
        score_complex_interface=scores,
    )
    result = await executor(context, manifest, tools, out, clock)(
        PerturbMsa(justification="x", chain="CALM1", max_ali_ladder=(512, 256, 128)),
        None,
        context,
    )

    assert result.n_variants == 3
    assert len(tools.payloads("run_af3_job")) == 3
    # The best ipSAE2 wins, not the first or the last.
    assert result.report.pairs[0].ipsae == pytest.approx(0.71)
    assert result.prediction_name == names[1]


async def test_a_perturbation_whose_variants_all_fail_reports_the_whole_cost(
    context, manifest, tmp_path
):
    clock = FakeClock()
    out = tmp_path / "runs"
    tools = Tools(
        perturb_msa_afsample3=ok(
            SimpleNamespace(variants=[SimpleNamespace(a3m_path=out / "v0.a3m")] * 2)
        ),
        run_af3_job=submitted(),
        monitor_slurm_job=lambda payload, n: monitor(
            status("FAILED", failure="OOM", detail="out of memory")
        ),
    )
    result = await executor(context, manifest, tools, out, clock)(
        PerturbMsa(justification="x", chain="CALM1", max_ali_ladder=(512, 256)), None, context
    )
    assert not result.ok
    assert "all 2 perturbation variants failed" in result.error
    assert result.n_variants == 2


# ------------------------------------------------------------- other actions
async def test_add_seeds_passes_the_seed_count_through(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    await executor(context, manifest, tools, out, clock)(
        AddSeeds(justification="x", seeds=7), None, context
    )
    assert tools.payloads("run_af3_job")[0]["seeds"] == 7


async def test_a_cofactor_becomes_a_ligand_chain(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    await executor(context, manifest, tools, out, clock)(
        AddCofactorOrIon(justification="x", ccd_code="CA", copies=4, evidence="EF hands"),
        None,
        context,
    )
    chains = tools.payloads("run_af3_job")[0]["target"]["chains"]
    ligand = chains[-1]
    assert ligand["kind"] == "ligand" and ligand["ccd_codes"] == ["CA"] and ligand["copies"] == 4


async def test_a_cofactor_with_neither_code_nor_smiles_is_refused(context, manifest, tmp_path):
    clock = FakeClock()
    result = await executor(context, manifest, Tools(), tmp_path / "runs", clock)(
        AddCofactorOrIon(justification="x", evidence="a hunch"), None, context
    )
    assert not result.ok and "CCD code or a SMILES" in result.error


async def test_an_absent_steering_backend_reports_why(context, manifest, tmp_path):
    clock = FakeClock()
    tools = Tools(
        run_steered_cofold=ok(
            SimpleNamespace(
                ran=False,
                structures=[],
                confidences=[],
                availability=SimpleNamespace(reason="boltz is not installed"),
            )
        )
    )
    result = await executor(context, manifest, tools, tmp_path / "runs", clock)(
        Steer(justification="x"), None, context
    )
    assert not result.ok
    assert "boltz is not installed" in result.error


async def test_a_decision_action_is_not_something_to_run(context, manifest, tmp_path):
    clock = FakeClock()
    result = await executor(context, manifest, Tools(), tmp_path / "runs", clock)(
        Accept(justification="looks done"), None, context
    )
    assert not result.ok and "a decision" in result.error


# ----------------------------------------------------------------- seed scoring
async def test_one_model_per_seed_is_scored_for_the_consensus_gate(context, manifest, tmp_path):
    # Five samples from one seed are not five independent observations, so the
    # gate gets the best sample of each seed and nothing more.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out, seeds=3)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock, score_seeds=True)(
        RunDefault(justification="x"), None, context
    )
    assert result.ok
    assert len(result.seeds) == 3
    assert [o.seed for o in result.seeds] == [1, 2, 3]
    # One top-level score plus one per seed; never one per sample.
    assert len(tools.payloads("score_complex_interface")) == 4


# ------------------------------------------------------------- reference/DockQ
async def test_a_fetched_reference_is_handed_to_the_scorer_with_a_chain_map(
    context, manifest, tmp_path
):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    references = tmp_path / "refs"
    references.mkdir()
    (references / "1cdl.cif").write_text("data_1CDL\n")
    # References live outside the workspace, so the run has to be allowed to
    # read them. Without this the sandbox refuses the path and the whole score
    # is lost -- not just DockQ.
    readable = ToolContext(
        workspace=context.workspace.with_read_root(references),
        run_mode=context.run_mode,
        config=context.config,
    )
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    await executor(readable, manifest, tools, out, clock, references_dir=references)(
        RunDefault(justification="x"), None, readable
    )
    scored = tools.payloads("score_complex_interface")[0]
    assert scored["reference"].endswith("1cdl.cif")
    assert scored["chain_map"] == {"A": "A", "B": "E"}


async def test_a_reference_outside_the_sandbox_costs_dockq_not_the_whole_score(
    context, manifest, tmp_path
):
    # smoke_05: every file af3 wrote was exactly where the executor looked, and
    # the run still reported "produced nothing scorable" -- because the
    # reference mmCIF lives in the repo, outside the workspace, so the scorer
    # was refused before it read anything. The model's own numbers are still
    # worth having; the report explains the missing DockQ.
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    outside = tmp_path / "unreachable"
    outside.mkdir()
    (outside / "1cdl.cif").write_text("data_1CDL\n")
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    result = await executor(context, manifest, tools, out, clock, references_dir=outside)(
        RunDefault(justification="x"), None, context
    )
    assert result.ok, "the score survives an unreadable reference"
    assert "reference" not in tools.payloads("score_complex_interface")[0]


async def test_no_reference_means_no_dockq_request(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    await executor(context, manifest, tools, out, clock, references_dir=tmp_path / "absent")(
        RunDefault(justification="x"), None, context
    )
    assert "reference" not in tools.payloads("score_complex_interface")[0]


# ------------------------------------------------------------------- gpu tier
async def test_the_forced_gpu_tier_reaches_every_submission(context, manifest, tmp_path):
    clock = FakeClock()
    out = tmp_path / "runs"
    write_outputs(out)
    tools = Tools(
        run_af3_job=submitted(),
        monitor_slurm_job=monitor(status("DONE")),
        score_complex_interface=ok(report()),
    )
    await executor(context, manifest, tools, out, clock, gpu_tier="full")(
        RunDefault(justification="x"), None, context
    )
    assert tools.payloads("run_af3_job")[0]["gpu_tier"] == "full"
