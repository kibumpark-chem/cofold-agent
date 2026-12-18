"""``monitor_slurm_job`` — job state, cheaply, and what to do about a failure.

Most of what a caller wants is already on disk: the pipeline writes a status
file and a metrics file per prediction, so a finished or running job can be
reported without touching the scheduler at all. The scheduler is consulted only
for what those files cannot say — whether a job that stopped writing is still
queued — and that query goes through the rate limiter.

When the rate limit says no, the tool returns what it knows with
``scheduler_queried=False`` and the seconds remaining, rather than sleeping.
Nothing in this package loops on a scheduler.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..errors import NotFoundError
from ..slurm.classify import FailureMode, RecoveryAction, classify_failure
from ..slurm.poller import JobState, SlurmPoller
from . import ToolContext, register

PIPELINE_DIR = "_pipeline"
MAX_LOG_TAIL_LINES = 500

PredictionState = Literal[
    "QUEUED", "WAITING", "RUNNING", "DONE", "FAILED", "STOPPED", "CANCELLED", "UNKNOWN"
]


class MonitorIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    out_dir: Path
    prediction_names: tuple[str, ...] | None = None
    """``None`` reports every prediction in the folder."""
    job_ids: tuple[str, ...] = ()
    log_tail_lines: int = Field(default=200, ge=1, le=MAX_LOG_TAIL_LINES)
    allow_scheduler_query: bool = True
    include_log_tail: bool = True


class PredictionStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    state: PredictionState
    detail: str = ""
    failure: FailureMode | None = None
    suggested_recovery: RecoveryAction | None = None
    gpu_job: str | None = None
    scheduler_state: JobState | None = None
    tier: str | None = None
    escalated_from: str | None = None
    log_path: Path | None = None
    log_tail: str | None = None
    has_metrics: bool = False
    ranking_score: float | None = None
    iptm: float | None = None


class MonitorOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    out_dir: Path
    predictions: tuple[PredictionStatus, ...]
    scheduler_queried: bool = False
    scheduler_available: bool = False
    seconds_since_last_query: float = 0.0
    seconds_until_next_query: float = 0.0
    rate_limit_note: str = ""
    n_done: int = 0
    n_failed: int = 0
    n_running: int = 0


def _read_json(path: Path) -> dict | None:
    import json

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _read_status(path: Path) -> tuple[str, float, str] | None:
    """The pipeline's ``STATE<TAB>epoch<TAB>message`` file."""
    try:
        parts = path.read_text().strip().split("\t", 2)
        return parts[0], float(parts[1]), parts[2] if len(parts) > 2 else ""
    except (OSError, ValueError, IndexError):
        return None


def _tail(path: Path, lines: int) -> str:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def _latest_log(logs_dir: Path, name: str) -> Path | None:
    candidates = sorted(
        logs_dir.glob(f"{name}_*.log"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return candidates[0] if candidates else None


@register(
    "monitor_slurm_job",
    MonitorIn,
    MonitorOut,
    "Report prediction status from the pipeline's own files, classify any failure, "
    "and query the scheduler only when the configured rate limit allows.",
)
def monitor_slurm_job(payload: MonitorIn, context: ToolContext) -> MonitorOut:
    out_dir = context.workspace.resolve_readable(payload.out_dir)
    pipeline = out_dir / PIPELINE_DIR
    if not pipeline.is_dir():
        raise NotFoundError(
            f"{out_dir} is not an af3 results folder (no {PIPELINE_DIR}/)",
            path=str(out_dir),
        )

    state_dir = pipeline / "state"
    metrics_dir = pipeline / "metrics"
    logs_dir = pipeline / "logs"

    names = payload.prediction_names
    if names is None:
        names = tuple(sorted(p.stem for p in state_dir.glob("*.json")))

    records = {name: _read_json(state_dir / f"{name}.json") or {} for name in names}
    wanted_jobs = {
        str(record.get("gpu_job")) for record in records.values() if record.get("gpu_job")
    } | set(payload.job_ids)

    poller = SlurmPoller.from_config(context.config)
    scheduler_jobs = {}
    queried = False
    note = ""
    since = until = 0.0

    if payload.allow_scheduler_query and poller.available and context.run_mode.may_submit:
        result = poller.poll(sorted(wanted_jobs))
        scheduler_jobs = result.jobs
        queried = result.queried
        note = result.note
        since, until = result.seconds_since_last_query, result.seconds_until_next_query
    elif not poller.available:
        note = "no scheduler on this machine; status comes from the pipeline's own files"
    elif not context.run_mode.may_submit:
        note = (
            f"run mode {context.run_mode.value} does not touch the scheduler; status comes "
            f"from the pipeline's own files"
        )
    else:
        note = "scheduler query was not requested"

    statuses: list[PredictionStatus] = []
    for name in names:
        record = records.get(name) or {}
        metrics = _read_json(metrics_dir / f"{name}.json")
        status = _read_status(state_dir / f"{name}.status")
        job_id = str(record["gpu_job"]) if record.get("gpu_job") else None
        job = scheduler_jobs.get(job_id) if job_id else None
        log_path = _latest_log(logs_dir, name) if logs_dir.is_dir() else None
        log_tail = (
            _tail(log_path, payload.log_tail_lines)
            if (log_path and payload.include_log_tail)
            else None
        )

        state: PredictionState
        failure = recovery = None
        detail = status[2] if status else ""

        if metrics:
            state = "DONE"
            detail = (
                f"ranking {metrics.get('ranking_score')}  ipTM {metrics.get('iptm')}  "
                f"-> {metrics.get('model')}"
            )
        elif status and status[0] == "FAILED":
            state = "FAILED"
            failure, recovery = classify_failure(job.state.value if job else None, log_tail, detail)
        elif status and status[0] == "CANCELLED":
            state, failure = "CANCELLED", FailureMode.CANCELLED
            recovery = RecoveryAction.NONE
        elif job is not None and job.state.is_live:
            state = "RUNNING" if job.state is JobState.RUNNING else "QUEUED"
            detail = detail or f"{job.state.value.lower()} in {job.partition} ({job.reason})"
        elif job is not None and job.state.is_failure:
            state = "FAILED"
            failure, recovery = classify_failure(job.state.value, log_tail, detail)
        elif status and status[0] == "RUNNING":
            state = "STOPPED" if queried else "RUNNING"
            if state == "STOPPED":
                detail = (
                    "the pipeline last reported this as running, but the scheduler no "
                    "longer knows the job; rerun the same command to continue"
                )
                failure, recovery = classify_failure(None, log_tail, detail)
        elif status:
            state = "WAITING" if status[0] == "QUEUED" else "UNKNOWN"
        else:
            state = "UNKNOWN"
            detail = detail or "no status file has been written yet"

        statuses.append(
            PredictionStatus(
                name=name,
                state=state,
                detail=detail,
                failure=failure,
                suggested_recovery=recovery,
                gpu_job=job_id,
                scheduler_state=job.state if job else None,
                tier=record.get("tier"),
                escalated_from=record.get("escalated_from"),
                log_path=log_path,
                log_tail=log_tail,
                has_metrics=metrics is not None,
                ranking_score=(metrics or {}).get("ranking_score"),
                iptm=(metrics or {}).get("iptm"),
            )
        )

    return MonitorOut(
        out_dir=out_dir,
        predictions=tuple(statuses),
        scheduler_queried=queried,
        scheduler_available=poller.available,
        seconds_since_last_query=since,
        seconds_until_next_query=until,
        rate_limit_note=note,
        n_done=sum(1 for s in statuses if s.state == "DONE"),
        n_failed=sum(1 for s in statuses if s.state in ("FAILED", "STOPPED")),
        n_running=sum(1 for s in statuses if s.state == "RUNNING"),
    )
