"""Turning a failed job into something the Executor can act on.

A scheduler state says a job failed; it does not say why, and the useful
distinctions live in the log. Out of memory means retry on a bigger GPU — which
the pipeline already does by itself. A timeout means ask for more time. A
schema error means the input was wrong and retrying it unchanged will fail
again, forever, which is the failure mode an autonomous agent is most likely to
turn into wasted allocation.

Classification is deliberately conservative: a log that matches nothing becomes
``UNKNOWN`` with no recovery suggested, rather than a guess that sends the job
back to the queue.
"""

from __future__ import annotations

import re
from enum import Enum


class FailureMode(str, Enum):
    OOM = "OOM"
    """Ran out of GPU or host memory."""
    TIMEOUT = "TIMEOUT"
    GPU_ERROR = "GPU_ERROR"
    """CUDA/driver trouble, usually a bad node rather than a bad job."""
    SCHEMA_ERROR = "SCHEMA_ERROR"
    """The input was rejected. Retrying unchanged cannot help."""
    MSA_MISSING = "MSA_MISSING"
    """A cache entry the job needed was absent."""
    CANCELLED = "CANCELLED"
    PREEMPTED = "PREEMPTED"
    NODE_FAIL = "NODE_FAIL"
    UNKNOWN = "UNKNOWN"

    @property
    def is_retryable(self) -> bool:
        """Whether retrying the same job unchanged could succeed."""
        return self in (FailureMode.PREEMPTED, FailureMode.NODE_FAIL, FailureMode.GPU_ERROR)


class RecoveryAction(str, Enum):
    ESCALATE_GPU_TIER = "ESCALATE_GPU_TIER"
    INCREASE_TIME_LIMIT = "INCREASE_TIME_LIMIT"
    RESUBMIT_UNCHANGED = "RESUBMIT_UNCHANGED"
    REBUILD_INPUT = "REBUILD_INPUT"
    RERUN_MSA_SEARCH = "RERUN_MSA_SEARCH"
    ASK_HUMAN = "ASK_HUMAN"
    NONE = "NONE"


RECOVERY: dict[FailureMode, RecoveryAction] = {
    FailureMode.OOM: RecoveryAction.ESCALATE_GPU_TIER,
    FailureMode.TIMEOUT: RecoveryAction.INCREASE_TIME_LIMIT,
    FailureMode.GPU_ERROR: RecoveryAction.RESUBMIT_UNCHANGED,
    FailureMode.NODE_FAIL: RecoveryAction.RESUBMIT_UNCHANGED,
    FailureMode.PREEMPTED: RecoveryAction.RESUBMIT_UNCHANGED,
    FailureMode.SCHEMA_ERROR: RecoveryAction.REBUILD_INPUT,
    FailureMode.MSA_MISSING: RecoveryAction.RERUN_MSA_SEARCH,
    FailureMode.CANCELLED: RecoveryAction.NONE,
    FailureMode.UNKNOWN: RecoveryAction.ASK_HUMAN,
}

# Ordered: the first match wins, so the specific patterns precede the generic.
_PATTERNS: tuple[tuple[FailureMode, re.Pattern[str]], ...] = (
    (
        FailureMode.OOM,
        re.compile(
            r"RESOURCE_EXHAUSTED|out of (?:GPU |host |CPU |device )?memory|OutOfMemory"
            r"|CUDA_ERROR_OUT_OF_MEMORY|Unable to allocate|oom-kill|Killed process"
            r"|exceeded memory limit|memory limit exceeded",
            re.IGNORECASE,
        ),
    ),
    (
        FailureMode.MSA_MISSING,
        re.compile(
            r"MSA search result missing|cache entry .* does not contain|no data\.json",
            re.IGNORECASE,
        ),
    ),
    (
        FailureMode.SCHEMA_ERROR,
        re.compile(
            r"ValidationError|Invalid shape|not valid JSON|unknown entry type"
            r"|must have the same number|dialect|JSONDecodeError|KeyError"
            r"|Unknown residues in MSA",
            re.IGNORECASE,
        ),
    ),
    (
        FailureMode.GPU_ERROR,
        re.compile(
            r"CUDA error|cuDNN|no CUDA-capable device|NVIDIA driver|XLA_ERROR"
            r"|failed to initialize|device ordinal",
            re.IGNORECASE,
        ),
    ),
    (
        FailureMode.TIMEOUT,
        re.compile(r"DUE TO TIME LIMIT|TIMEOUT|time limit exceeded", re.IGNORECASE),
    ),
    (
        FailureMode.PREEMPTED,
        re.compile(r"PREEMPT|requeued", re.IGNORECASE),
    ),
    (
        FailureMode.NODE_FAIL,
        re.compile(r"NODE_FAIL|node failure|BOOT_FAIL", re.IGNORECASE),
    ),
)


def classify_log(text: str | None) -> FailureMode:
    """Classify from log text. ``UNKNOWN`` when nothing matches."""
    if not text:
        return FailureMode.UNKNOWN
    for mode, pattern in _PATTERNS:
        if pattern.search(text):
            return mode
    return FailureMode.UNKNOWN


def classify_failure(
    scheduler_state: str | None = None,
    log_tail: str | None = None,
    status_message: str | None = None,
) -> tuple[FailureMode, RecoveryAction]:
    """Classify a failure from whatever evidence exists.

    The log is read first because it is more specific: the scheduler reports
    ``FAILED`` for an out-of-memory run whose log says exactly that, and the
    distinction is what decides whether a retry is worth any GPU time.
    """
    from_log = classify_log(log_tail)
    if from_log is not FailureMode.UNKNOWN:
        return from_log, RECOVERY[from_log]

    from_status = classify_log(status_message)
    if from_status is not FailureMode.UNKNOWN:
        return from_status, RECOVERY[from_status]

    state = (scheduler_state or "").strip().upper()
    for mode, matches in (
        (FailureMode.OOM, state.startswith("OUT_OF_ME")),
        (FailureMode.TIMEOUT, state.startswith("TIMEOUT") or state.startswith("DEADLINE")),
        (FailureMode.CANCELLED, state.startswith("CANCELLED")),
        (FailureMode.PREEMPTED, state.startswith("PREEMPT")),
        (FailureMode.NODE_FAIL, state.startswith(("NODE_FAIL", "BOOT_FAIL"))),
    ):
        if matches:
            return mode, RECOVERY[mode]

    return FailureMode.UNKNOWN, RECOVERY[FailureMode.UNKNOWN]
