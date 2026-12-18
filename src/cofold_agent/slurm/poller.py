"""Rate-limited scheduler access.

A shared scheduler is shared infrastructure, and an agent that can loop is
exactly the thing that turns a status check into a denial of service. So every
query goes through one object that enforces a minimum interval, taken from the
cluster config rather than hardcoded, because sites differ — 60 s is the
default here and some ask for 180 s.

Three properties matter:

* **There is no polling loop in this package.** The poller never sleeps and
  never retries. When a caller asks too soon it is told so, with the cached
  answer and the time remaining, and the state machine goes away and comes back.
* **Most questions never reach the scheduler.** Job state is written to files
  by the pipeline itself, so reading those files answers most of them for free;
  the scheduler is consulted only for what the files cannot say.
* **The clock is injectable**, so the rate limit can be tested exactly, at full
  speed, without a test suite that sleeps.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from ..config import DEFAULT_MIN_POLL_INTERVAL_S, ClusterConfig
from ..errors import SchedulerError

Clock = Callable[[], float]


class JobState(str, Enum):
    """Scheduler state, normalised across squeue and sacct spellings."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    PREEMPTED = "PREEMPTED"
    UNKNOWN = "UNKNOWN"

    @property
    def is_live(self) -> bool:
        return self in (JobState.PENDING, JobState.RUNNING)

    @property
    def is_failure(self) -> bool:
        return self in (
            JobState.FAILED,
            JobState.TIMEOUT,
            JobState.OUT_OF_MEMORY,
            JobState.CANCELLED,
        )


_STATE_ALIASES = {
    "PD": JobState.PENDING,
    "R": JobState.RUNNING,
    "CG": JobState.RUNNING,
    "CD": JobState.COMPLETED,
    "F": JobState.FAILED,
    "TO": JobState.TIMEOUT,
    "CA": JobState.CANCELLED,
    "OOM": JobState.OUT_OF_MEMORY,
    "PR": JobState.PREEMPTED,
    "NODE_FAIL": JobState.FAILED,
    "BOOT_FAIL": JobState.FAILED,
    "DEADLINE": JobState.TIMEOUT,
}


def parse_state(text: str) -> JobState:
    """Normalise one scheduler state string. ``CANCELLED by 1234`` included."""
    token = (text or "").strip().split()[0].upper() if (text or "").strip() else ""
    if not token:
        return JobState.UNKNOWN
    try:
        return JobState(token)
    except ValueError:
        return _STATE_ALIASES.get(token, JobState.UNKNOWN)


@dataclass(frozen=True, slots=True)
class JobInfo:
    job_id: str
    state: JobState
    partition: str = ""
    name: str = ""
    reason: str = ""
    exit_code: str = ""


@dataclass(frozen=True, slots=True)
class PollResult:
    """What a query returned, and whether it actually reached the scheduler."""

    jobs: dict[str, JobInfo]
    queried: bool
    """False when the rate limit served a cached answer instead."""
    seconds_since_last_query: float
    seconds_until_next_query: float
    from_cache: bool = False
    note: str = ""


@dataclass
class SlurmPoller:
    """Serialises and rate-limits every scheduler query this package makes.

    Args:
        min_interval_s: Seconds between queries. From the cluster config.
        clock: Monotonic time source. Injectable so the rate limit is testable
            without sleeping.
        runner: Runs an argv list. Injectable so tests need no scheduler.
    """

    min_interval_s: float = DEFAULT_MIN_POLL_INTERVAL_S
    clock: Clock = time.monotonic
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None
    _last_query: float | None = field(default=None, init=False, repr=False)
    _cache: dict[str, JobInfo] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_config(cls, config: ClusterConfig, **kwargs) -> SlurmPoller:
        return cls(min_interval_s=config.scheduler.min_poll_interval_s, **kwargs)

    # ------------------------------------------------------------------ timing
    @property
    def available(self) -> bool:
        if self.runner is not None:
            return True
        return shutil.which("squeue") is not None

    def seconds_since_last_query(self) -> float:
        if self._last_query is None:
            return float("inf")
        return self.clock() - self._last_query

    def seconds_until_allowed(self) -> float:
        """How long until another query is permitted. ``0.0`` when it is now."""
        if self._last_query is None:
            return 0.0
        return max(0.0, self.min_interval_s - (self.clock() - self._last_query))

    def may_query(self) -> bool:
        return self.seconds_until_allowed() <= 0.0

    # ------------------------------------------------------------------ queries
    def _run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        if self.runner is not None:
            return self.runner(argv)
        try:
            return subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
        except FileNotFoundError:
            raise SchedulerError(f"{argv[0]} not found on PATH", program=argv[0]) from None
        except subprocess.TimeoutExpired:
            raise SchedulerError(f"{argv[0]} did not respond within 120s") from None

    def poll(self, job_ids: list[str] | None = None, *, force: bool = False) -> PollResult:
        """Current state of the user's jobs, subject to the rate limit.

        Returns the cached answer rather than waiting when called too soon;
        the caller is expected to come back later, not to sleep here.
        """
        waiting = self.seconds_until_allowed()
        if waiting > 0 and not force:
            return PollResult(
                jobs=dict(self._cache),
                queried=False,
                seconds_since_last_query=self.seconds_since_last_query(),
                seconds_until_next_query=waiting,
                from_cache=True,
                note=(
                    f"the scheduler was queried {self.seconds_since_last_query():.0f}s ago; "
                    f"the configured minimum interval is {self.min_interval_s:.0f}s, so this "
                    f"is the cached answer. Next query allowed in {waiting:.0f}s."
                ),
            )

        jobs = self._query_queue()
        finished = self._query_accounting(job_ids) if job_ids else {}
        for job_id, info in finished.items():
            jobs.setdefault(job_id, info)

        self._last_query = self.clock()
        self._cache = jobs
        return PollResult(
            jobs=dict(jobs),
            queried=True,
            seconds_since_last_query=0.0,
            seconds_until_next_query=self.min_interval_s,
        )

    def _query_queue(self) -> dict[str, JobInfo]:
        completed = self._run(["squeue", "-h", "-r", "--me", "-o", "%i|%P|%T|%j|%r"])
        if completed.returncode != 0:
            raise SchedulerError(f"squeue failed: {completed.stderr.strip()[:300]}")
        jobs: dict[str, JobInfo] = {}
        for line in completed.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 5:
                jobs[parts[0]] = JobInfo(
                    job_id=parts[0],
                    state=parse_state(parts[2]),
                    partition=parts[1],
                    name=parts[3],
                    reason=parts[4],
                )
        return jobs

    def _query_accounting(self, job_ids: list[str]) -> dict[str, JobInfo]:
        wanted = sorted({str(j).split("_")[0] for j in job_ids if j})
        if not wanted:
            return {}
        completed = self._run(
            ["sacct", "-n", "-P", "-X", "-j", ",".join(wanted), "-o", "JobID,State,ExitCode"]
        )
        if completed.returncode != 0:
            return {}
        jobs: dict[str, JobInfo] = {}
        for line in completed.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                jobs[parts[0]] = JobInfo(
                    job_id=parts[0],
                    state=parse_state(parts[1]),
                    exit_code=parts[2] if len(parts) > 2 else "",
                )
        return jobs
