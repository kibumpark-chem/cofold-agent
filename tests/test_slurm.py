"""Scheduler access: the rate limit, and classifying what went wrong.

The clock is injected, so the rate limit is tested exactly and the suite never
sleeps.
"""

from __future__ import annotations

import subprocess

import pytest

from cofold_agent.config import ClusterConfig, SchedulerPolicy
from cofold_agent.slurm.classify import (
    FailureMode,
    RecoveryAction,
    classify_failure,
    classify_log,
)
from cofold_agent.slurm.poller import JobState, SlurmPoller, parse_state


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def fake_runner(queue_lines: list[str], calls: list[list[str]]):
    def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[0] == "squeue":
            return subprocess.CompletedProcess(argv, 0, "\n".join(queue_lines), "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    return run


QUEUE = ["123|gpu|RUNNING|af3_x|None", "124|gpu|PENDING|af3_y|Priority"]


# ----------------------------------------------------------------------- rate limit
def test_the_first_query_is_allowed_immediately():
    calls: list[list[str]] = []
    poller = SlurmPoller(min_interval_s=60, clock=FakeClock(), runner=fake_runner(QUEUE, calls))
    result = poller.poll()
    assert result.queried
    assert set(result.jobs) == {"123", "124"}
    assert len(calls) == 1


def test_a_second_query_inside_the_interval_is_served_from_cache():
    clock = FakeClock()
    calls: list[list[str]] = []
    poller = SlurmPoller(min_interval_s=60, clock=clock, runner=fake_runner(QUEUE, calls))
    poller.poll()

    clock.advance(30)
    again = poller.poll()
    assert not again.queried
    assert again.from_cache
    assert again.jobs.keys() == {"123", "124"}, "the cached answer is still returned"
    assert again.seconds_until_next_query == pytest.approx(30)
    assert "cached answer" in again.note
    assert len(calls) == 1, "the scheduler was not touched again"


def test_a_query_is_allowed_once_the_interval_has_passed():
    clock = FakeClock()
    calls: list[list[str]] = []
    poller = SlurmPoller(min_interval_s=60, clock=clock, runner=fake_runner(QUEUE, calls))
    poller.poll()
    clock.advance(60)
    assert poller.may_query()
    assert poller.poll().queried
    assert len(calls) == 2


def test_the_interval_comes_from_the_cluster_config():
    config = ClusterConfig(scheduler=SchedulerPolicy(min_poll_interval_s=180))
    poller = SlurmPoller.from_config(config, clock=FakeClock(), runner=fake_runner([], []))
    assert poller.min_interval_s == 180

    poller.poll()
    assert poller.seconds_until_allowed() == pytest.approx(180)


@pytest.mark.parametrize("elapsed, allowed", [(0, False), (59, False), (60, True), (600, True)])
def test_seconds_until_allowed_tracks_the_clock(elapsed: float, allowed: bool):
    clock = FakeClock()
    poller = SlurmPoller(min_interval_s=60, clock=clock, runner=fake_runner([], []))
    poller.poll()
    clock.advance(elapsed)
    assert poller.may_query() is allowed


def test_force_overrides_the_limit_but_must_be_asked_for():
    clock = FakeClock()
    calls: list[list[str]] = []
    poller = SlurmPoller(min_interval_s=60, clock=clock, runner=fake_runner(QUEUE, calls))
    poller.poll()
    clock.advance(1)
    assert not poller.poll().queried
    assert poller.poll(force=True).queried
    assert len(calls) == 2


def test_the_poller_never_sleeps():
    # The contract: callers come back later, they do not block here. If this
    # ever started sleeping, an agent loop would stall rather than yield.
    # Checked on the parsed syntax tree so the module's own prose about not
    # sleeping cannot satisfy or break the test.
    import ast
    import inspect

    import cofold_agent.slurm.poller as module

    tree = ast.parse(inspect.getsource(module))
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert "sleep" not in called


def test_accounting_is_queried_only_for_the_jobs_asked_about():
    calls: list[list[str]] = []
    poller = SlurmPoller(min_interval_s=60, clock=FakeClock(), runner=fake_runner(QUEUE, calls))
    poller.poll(["555_0", "555_1", "556"])
    sacct = [c for c in calls if c[0] == "sacct"]
    assert len(sacct) == 1
    assert "555,556" in sacct[0], "array tasks collapse to their base job"


# -------------------------------------------------------------------- state parsing
@pytest.mark.parametrize(
    "text, expected",
    [
        ("RUNNING", JobState.RUNNING),
        ("PENDING", JobState.PENDING),
        ("R", JobState.RUNNING),
        ("PD", JobState.PENDING),
        ("CANCELLED by 12345", JobState.CANCELLED),
        ("OUT_OF_MEMORY", JobState.OUT_OF_MEMORY),
        ("NODE_FAIL", JobState.FAILED),
        ("", JobState.UNKNOWN),
        ("WHAT_IS_THIS", JobState.UNKNOWN),
    ],
)
def test_state_parsing(text: str, expected: JobState):
    assert parse_state(text) is expected


def test_state_categories():
    assert JobState.RUNNING.is_live and JobState.PENDING.is_live
    assert not JobState.COMPLETED.is_live
    assert JobState.OUT_OF_MEMORY.is_failure and JobState.TIMEOUT.is_failure
    assert not JobState.COMPLETED.is_failure


# ------------------------------------------------------------------ classification
@pytest.mark.parametrize(
    "log, expected",
    [
        (
            "jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory",
            FailureMode.OOM,
        ),
        ("slurmstepd: error: Detected 1 oom-kill event", FailureMode.OOM),
        ("CUDA_ERROR_OUT_OF_MEMORY", FailureMode.OOM),
        ("JOB 123 CANCELLED AT ... DUE TO TIME LIMIT", FailureMode.TIMEOUT),
        ("RuntimeError: CUDA error: device-side assert", FailureMode.GPU_ERROR),
        ("pydantic.ValidationError: 3 validation errors", FailureMode.SCHEMA_ERROR),
        ("Invalid shape all strings must have the same number", FailureMode.SCHEMA_ERROR),
        ("MSA search result missing for protein chain MKTAY", FailureMode.MSA_MISSING),
        ("srun: error: NODE_FAIL", FailureMode.NODE_FAIL),
        ("", FailureMode.UNKNOWN),
        ("everything went fine", FailureMode.UNKNOWN),
    ],
)
def test_log_classification(log: str, expected: FailureMode):
    assert classify_log(log) is expected


def test_the_log_outranks_the_scheduler_state():
    # Slurm reports FAILED for an out-of-memory run whose log says exactly
    # that, and the distinction decides whether a retry is worth any GPU time.
    mode, recovery = classify_failure("FAILED", "RESOURCE_EXHAUSTED: Out of memory")
    assert mode is FailureMode.OOM
    assert recovery is RecoveryAction.ESCALATE_GPU_TIER


def test_the_scheduler_state_is_used_when_the_log_says_nothing():
    mode, recovery = classify_failure("OUT_OF_MEMORY", "nothing useful here")
    assert mode is FailureMode.OOM
    assert recovery is RecoveryAction.ESCALATE_GPU_TIER


def test_the_status_message_is_consulted_too():
    mode, _ = classify_failure(None, None, "ran out of GPU memory on tier small")
    assert mode is FailureMode.OOM


def test_an_unrecognised_failure_asks_a_human_rather_than_guessing():
    mode, recovery = classify_failure("FAILED", "something nobody anticipated")
    assert mode is FailureMode.UNKNOWN
    assert recovery is RecoveryAction.ASK_HUMAN


def test_a_schema_error_rebuilds_rather_than_resubmits():
    # Resubmitting a rejected input unchanged fails again, forever, which is how
    # an autonomous agent burns an allocation.
    _, recovery = classify_failure("FAILED", "ValidationError: bad dialect")
    assert recovery is RecoveryAction.REBUILD_INPUT
    assert not FailureMode.SCHEMA_ERROR.is_retryable


@pytest.mark.parametrize(
    "mode, retryable",
    [
        (FailureMode.PREEMPTED, True),
        (FailureMode.NODE_FAIL, True),
        (FailureMode.GPU_ERROR, True),
        (FailureMode.OOM, False),
        (FailureMode.SCHEMA_ERROR, False),
    ],
)
def test_retryability(mode: FailureMode, retryable: bool):
    assert mode.is_retryable is retryable
