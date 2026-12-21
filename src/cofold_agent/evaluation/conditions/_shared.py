"""Shared machinery: judging a result exactly as the agent conditions do."""

from __future__ import annotations

from ...agents.gates import GateInput, Verdict, evaluate
from ...agents.machine import ExecutionResult
from ...agents.state import Attempt, RunOutcome, Stage
from . import ConditionRequest


def judge(request: ConditionRequest, outcome: ExecutionResult, index: int) -> Attempt:
    """Score one execution through the same gates every condition is judged by."""
    if not outcome.ok:
        return Attempt(
            index=index,
            action_kind="run_default",
            error=outcome.error or "the executor returned no scores",
            gate_failures=(outcome.error or "execution failed",),
        )

    report = outcome.report
    results = evaluate(
        report,
        GateInput(
            thresholds=request.thresholds,
            chain_lengths={c.label: c.length for c in request.target.chains},
            cropped_chains=outcome.cropped_chains or {},
            seeds=outcome.seeds,
            current_iptm=report.global_scores.iptm,
            global_has_clash=report.global_scores.has_clash,
        ),
    )
    best = max(results, key=lambda r: r.accepted) if results else None
    pair = report.pairs[0] if report.pairs else None
    return Attempt(
        index=index,
        action_kind="run_default",
        prediction_name=outcome.prediction_name,
        verdict=Verdict.ACCEPT if best and best.accepted else Verdict.REJECT,
        gate_failures=best.failures if best else ("nothing was scored",),
        gate_flags=tuple(f.value for f in (best.flags if best else ())),
        iptm=pair.iptm if pair else None,
        ipsae=pair.ipsae if pair else None,
        ilis=pair.ilis if pair else None,
        clia=pair.clia if pair else None,
        buried_area_A2=pair.buried_area_A2 if pair else None,
        n_clashes=pair.n_clashes if pair else None,
        contact_persistence=pair.contact_persistence if pair else None,
        n_persistent_contacts=pair.n_persistent_contacts if pair else None,
        dockq=pair.dockq if pair else None,
        irmsd=pair.irmsd if pair else None,
    )


def finish(
    request: ConditionRequest,
    name: str,
    attempts: list[Attempt],
    *,
    gpu_hours: float = 0.0,
    stop_reason: str = "",
    used_playbook: bool = False,
    self_accepted: bool = False,
) -> RunOutcome:
    """Assemble the outcome. ``self_accepted`` is the ungated control's verdict.

    Note what does *not* change when it is set: every attempt still carries the
    gate verdict, the flags and the scores `judge` computed. Only who gets the
    last word changes, so the report can count the accepts a code-enforced
    verdict would have refused.
    """
    by_gates = any(a.verdict is Verdict.ACCEPT for a in attempts)
    # A condition that ends with a failed attempt says what failed. The old
    # text described the *policy* ("single shot; no retry by design") and hid
    # the typed error underneath it, so a run that never reached the GPU was
    # indistinguishable in the report from one that ran and scored badly.
    failure = next((a.error for a in reversed(attempts) if a.error), "")
    if failure and not by_gates:
        stop_reason = f"{stop_reason}; failed: {failure}" if stop_reason else f"failed: {failure}"
    return RunOutcome(
        run_id=f"{request.target.id}__{name}",
        target_name=request.target.id,
        stage=Stage.ACCEPTED if (by_gates or self_accepted) else Stage.FAILED,
        verdict=attempts[-1].verdict if attempts else None,
        attempts=tuple(attempts),
        iterations=len(attempts),
        gpu_hours=gpu_hours,
        stop_reason=stop_reason,
        used_playbook=used_playbook,
        gates_enforced=not self_accepted,
        self_accepted=self_accepted,
        provider=request.client.provider if request.client else "none",
        model=request.client.model if request.client else "",
    )
