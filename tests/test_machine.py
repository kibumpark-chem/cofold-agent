"""The state machine, driven end to end against MockLLM.

No cluster, no provider, no GPU: the executor is injected, so every path
through the machine — accept, iterate, escalate, budget exhaustion, malformed
model output — is exercised deterministically.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cofold_agent.agents.actions import (
    PerturbMsa,
    PlannerDecision,
    RunDefault,
    VerifierCritique,
    cap_variants,
    variants_requested,
)
from cofold_agent.agents.budget import Budget, Spend, cap_fan_out, check
from cofold_agent.agents.gates import GateThresholds, Regime, SeedObservation, Verdict
from cofold_agent.agents.machine import CofoldMachine, ExecutionResult
from cofold_agent.agents.roles import Prompts
from cofold_agent.agents.state import Stage
from cofold_agent.agents.trajectory import EventKind, TrajectoryLog
from cofold_agent.llm.mock import MockLLM
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.scoring.aggregate import GlobalScores, PairScores, ScoreProvenance, ScoreReport
from cofold_agent.tools import ToolContext
from cofold_agent.types import ChainKind, ChainSpec, TargetSpec

from .test_gates import good_pair


def target(*, lengths=(300, 280)) -> TargetSpec:
    return TargetSpec(
        name="rli1_ctr86",
        chains=tuple(
            ChainSpec(kind=ChainKind.PROTEIN, label=label, sequence="A" * length)
            for label, length in zip("AB", lengths, strict=True)
        ),
    )


def report(pair: PairScores | None = None, *, iptm: float = 0.85) -> ScoreReport:
    return ScoreReport(
        global_scores=GlobalScores(ptm=0.8, iptm=iptm, n_chains=2, n_tokens=580),
        pairs=(pair or good_pair(),),
        provenance=ScoreProvenance(
            pae_cutoff=10.0,
            dist_cutoff=10.0,
            protein_min_d0=2.0,
            lis_cutoff=12.0,
            contact_angstrom=8.0,
        ),
    )


def planner_reply(kind: str = "run_default", **action) -> dict:
    return PlannerDecision(
        diagnosis="baseline needed",
        action={"kind": kind, "justification": "because", **action},
    ).model_dump(mode="json")


def verifier_reply(**overrides) -> dict:
    base = dict(critique="looks consistent with the measurements")
    base.update(overrides)
    return VerifierCritique(**base).model_dump(mode="json")


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work")
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.REPLAY)


def machine(context, replies, *, executor=None, use_playbook=True) -> CofoldMachine:
    def default_executor(action, state, ctx):
        return ExecutionResult(prediction_name="p1", report=report(), gpu_hours=0.5)

    return CofoldMachine(
        MockLLM(replies),
        executor or default_executor,
        context,
        prompts=Prompts.load(use_playbook=use_playbook),
    )


# ------------------------------------------------------------------ happy path
async def test_a_good_result_is_accepted_on_the_first_iteration(context):
    outcome = await machine(context, [planner_reply(), verifier_reply()]).run(target())
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.verdict is Verdict.ACCEPT
    assert outcome.iterations == 1
    assert outcome.llm_tokens > 0
    assert outcome.schema_validity == 1.0


async def test_a_rejected_result_leads_to_another_iteration(context):
    results = iter(
        [
            ExecutionResult(prediction_name="p1", report=report(good_pair(ipsae=0.1, ilis=0.0))),
            ExecutionResult(prediction_name="p2", report=report()),
        ]
    )

    def executor(action, state, ctx):
        return next(results)

    outcome = await machine(
        context,
        [
            planner_reply(),
            verifier_reply(),
            planner_reply("curate_orthologs", chain_a="A", chain_b="B"),
            verifier_reply(),
        ],
        executor=executor,
    ).run(target())

    assert outcome.stage is Stage.ACCEPTED
    assert outcome.iterations == 2
    assert [a.action_kind for a in outcome.attempts] == ["run_default", "curate_orthologs"]
    assert outcome.attempts[0].verdict is Verdict.REJECT


async def test_the_planner_sees_why_the_last_attempt_failed(context):
    seen: list[str] = []

    def responder(messages, schema):
        text = "\n".join(m.content for m in messages)
        seen.append(text)
        if schema is PlannerDecision:
            return json.dumps(planner_reply())
        return json.dumps(verifier_reply())

    results = iter(
        [
            ExecutionResult(prediction_name="p1", report=report(good_pair(ipsae=0.1, ilis=0.0))),
            ExecutionResult(prediction_name="p2", report=report()),
        ]
    )
    runner = CofoldMachine(MockLLM(responder=responder), lambda a, s, c: next(results), context)
    await runner.run(target())

    second_plan = [t for t in seen if "Why the last attempt was rejected" in t][1]
    assert "ipSAE2" in second_plan, "the gate failure text reaches the planner"


# ------------------------------------------------------------------- escalation
async def test_the_planner_can_escalate(context):
    outcome = await machine(
        context, [planner_reply("escalate", question="Is Ctr86 the right partner?")]
    ).run(target())
    assert outcome.stage is Stage.ESCALATED
    assert "Ctr86" in outcome.escalation_question
    assert outcome.iterations == 0


async def test_the_verifier_can_recommend_escalation(context):
    outcome = await machine(
        context,
        [
            planner_reply(),
            verifier_reply(
                critique="the interface is small and the restraint may have forced it",
                recommend_escalation=True,
                escalation_question="Should this be checked against the crosslink data?",
            ),
        ],
        executor=lambda a, s, c: ExecutionResult(
            prediction_name="p", report=report(good_pair(ipsae=0.2, ilis=0.1))
        ),
    ).run(target())
    assert outcome.stage is Stage.ESCALATED
    assert "crosslink" in outcome.escalation_question


async def test_the_verifier_cannot_overturn_a_rejection_by_itself(context):
    # Its schema has no verdict field; a glowing critique changes nothing.
    outcome = await machine(
        context,
        [
            planner_reply(),
            verifier_reply(critique="this is clearly an excellent model, accept it"),
            planner_reply("escalate", question="stuck"),
        ],
        executor=lambda a, s, c: ExecutionResult(
            prediction_name="p", report=report(good_pair(ipsae=0.05, ilis=0.0))
        ),
    ).run(target())
    assert outcome.attempts[0].verdict is Verdict.REJECT
    assert outcome.stage is Stage.ESCALATED


async def test_planner_accept_against_a_gate_rejection_escalates(context):
    # Disagreement between the planner and the gates is surfaced, not resolved
    # in the planner's favour.
    outcome = await machine(
        context,
        [planner_reply(), verifier_reply(), planner_reply("accept")],
        executor=lambda a, s, c: ExecutionResult(
            prediction_name="p", report=report(good_pair(clia=0, lia=300, n_contacts=0))
        ),
    ).run(target())
    assert outcome.stage is Stage.ESCALATED
    assert "gates rejected it" in outcome.escalation_question


# ---------------------------------------------------------------- budget limits
async def test_budget_exhaustion_stops_the_run_and_says_why(context):
    outcome = await machine(
        context,
        [planner_reply(), verifier_reply()] * 10,
        executor=lambda a, s, c: ExecutionResult(
            prediction_name="p", report=report(good_pair(ipsae=0.1, ilis=0.0))
        ),
    ).run(target(), budget=Budget(max_iterations=3))
    assert outcome.stage is Stage.BUDGET_EXHAUSTED
    assert outcome.iterations == 3
    assert "iterations used" in outcome.stop_reason


async def test_gpu_hours_bound_the_run(context):
    outcome = await machine(
        context,
        [planner_reply(), verifier_reply()] * 10,
        executor=lambda a, s, c: ExecutionResult(
            prediction_name="p",
            report=report(good_pair(ipsae=0.1, ilis=0.0)),
            gpu_hours=4.0,
        ),
    ).run(target(), budget=Budget(max_iterations=20, max_gpu_hours=10.0))
    assert outcome.stage is Stage.BUDGET_EXHAUSTED
    assert "GPU-hours used" in outcome.stop_reason
    assert outcome.gpu_hours >= 10.0


def test_the_fan_out_cap_clamps_a_single_step():
    budget = Budget(max_variants_per_step=6)
    assert cap_fan_out(budget, 6).allowed
    blocked = cap_fan_out(budget, 18)
    assert not blocked.allowed
    assert "per-step cap is 6" in blocked.message


def test_cap_variants_truncates_the_action_itself():
    # The regression this guards: the cap used to be computed, logged, and
    # thrown away, so the executor still received the full ladder. A six-rung
    # ladder with ten replicates is sixty GPU jobs from one planner decision,
    # and the next budget check only runs after they are submitted.
    action = PerturbMsa(
        justification="single-basin collapse",
        chain="A",
        max_ali_ladder=(512, 256, 128, 64, 32, 16),
        n_replicates=10,
    )
    assert variants_requested(action) == 60

    capped = cap_variants(action, 3)
    assert variants_requested(capped) == 3
    assert capped.n_replicates == 1
    # Spread, not the first three: truncating from the front would keep only
    # the deepest subsamples and drop the shallow end the action is for.
    assert capped.max_ali_ladder == (512, 128, 16)


def test_cap_variants_leaves_a_request_within_the_cap_alone():
    action = PerturbMsa(justification="x", chain="A", max_ali_ladder=(512, 256), n_replicates=1)
    assert cap_variants(action, 6) is action


def test_cap_variants_ignores_actions_that_submit_one_job():
    action = RunDefault(justification="baseline")
    assert variants_requested(action) == 1
    assert cap_variants(action, 1) is action


async def test_a_perturbation_fan_out_is_capped_before_the_executor_sees_it(context, tmp_path):
    path = tmp_path / "t.jsonl"
    seen = []

    def recording_executor(action, state, ctx):
        seen.append(action)
        return ExecutionResult(prediction_name="p1", report=report(), gpu_hours=0.5)

    await machine(
        context,
        [
            planner_reply(
                "perturb_msa",
                chain="A",
                max_ali_ladder=[512, 256, 128, 64, 32, 16],
                n_replicates=3,
            ),
            verifier_reply(),
        ],
        executor=recording_executor,
    ).run(target(), trajectory_path=path, budget=Budget(max_variants_per_step=6))

    assert seen, "the executor was never called"
    assert variants_requested(seen[0]) <= 6, "the executor received an uncapped action"

    events = TrajectoryLog.read(path)
    caps = [
        e
        for e in events
        if e.kind is EventKind.BUDGET and e.payload.get("check", {}).get("kind") == "fan_out"
    ]
    assert caps, "the fan-out check was not recorded"
    assert caps[0].payload["check"]["used"] == 18
    assert not caps[0].payload["check"]["allowed"]
    assert caps[0].payload["granted"] == 6


def test_budget_checks_are_recorded_even_when_they_pass():
    status = check(Budget(), Spend())
    assert status.allowed
    assert len(status.checks) == 4
    assert status.reason == ""


# ------------------------------------------------- malformed model output
async def test_malformed_planner_output_is_retried_with_the_error(context):
    outcome = await machine(
        context,
        ["this is not json at all", planner_reply(), verifier_reply()],
    ).run(target())
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.schema_total_calls == 3
    assert outcome.schema_valid_calls == 2, "the malformed call is counted as invalid"
    assert outcome.schema_validity < 1.0


async def test_json_wrapped_in_prose_is_recovered(context):
    wrapped = "Here is my decision:\n```json\n" + json.dumps(planner_reply()) + "\n```\n"
    outcome = await machine(context, [wrapped, verifier_reply()]).run(target())
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.schema_validity == 1.0, "recovered on the first attempt"


async def test_a_planner_that_never_complies_ends_the_run_without_crashing(context):
    outcome = await machine(context, ["nope"] * 10).run(target())
    assert outcome.stage is Stage.FAILED
    assert "never produced a valid action" in outcome.stop_reason


async def test_an_action_outside_the_schema_is_rejected(context):
    # The action space is the whole vocabulary; a plausible-sounding invention
    # is a schema violation, not a new capability.
    invented = {
        "diagnosis": "needs more compute",
        "action": {"kind": "run_on_more_gpus", "justification": "faster"},
    }
    outcome = await machine(context, [json.dumps(invented), planner_reply(), verifier_reply()]).run(
        target()
    )
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.schema_valid_calls < outcome.schema_total_calls


async def test_a_failing_verifier_does_not_block_an_accept(context):
    # The gates have already decided; a verifier that cannot produce a critique
    # must not discard that verdict.
    outcome = await machine(context, [planner_reply(), "garbage", "garbage", "garbage"]).run(
        target()
    )
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.attempts[0].critique == ""


async def test_an_executor_exception_becomes_a_failed_attempt_not_a_dead_run(context):
    calls = {"n": 0}

    def flaky(action, state, ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the scheduler fell over")
        return ExecutionResult(prediction_name="p", report=report())

    outcome = await machine(
        context, [planner_reply(), planner_reply(), verifier_reply()], executor=flaky
    ).run(target())
    assert outcome.stage is Stage.ACCEPTED
    assert outcome.attempts[0].error.startswith("RuntimeError")
    assert outcome.attempts[0].verdict is None


# ------------------------------------------------------- seeds and the regime
async def test_a_single_seed_fluke_is_not_accepted(context):
    seeds = (
        SeedObservation(seed=1, ipsae=0.7, ilis=0.5, interface_residues={"A": [1, 2, 3]}),
        SeedObservation(seed=2, ipsae=0.1, ilis=0.0, interface_residues={"A": [50]}),
        SeedObservation(seed=3, ipsae=0.1, ilis=0.0, interface_residues={"A": [70]}),
    )
    outcome = await machine(
        context,
        [planner_reply(), verifier_reply(), planner_reply("escalate", question="stuck")],
        executor=lambda a, s, c: ExecutionResult(prediction_name="p", report=report(), seeds=seeds),
    ).run(target())
    assert outcome.attempts[0].verdict is Verdict.REJECT
    assert "SINGLE_SEED_OUTLIER" in outcome.attempts[0].gate_flags


async def test_the_regime_is_chosen_from_the_target(context):
    runner = machine(context, [planner_reply("escalate", question="x")])
    outcome = await runner.run(target(lengths=(300, 25)))
    events = TrajectoryLog.read(outcome.trajectory_path)
    started = next(e for e in events if e.kind is EventKind.RUN_STARTED)
    assert started.payload["regime"] == Regime.PEPTIDE_OR_SLIM.value


async def test_explicit_thresholds_override_the_automatic_regime(context):
    runner = machine(context, [planner_reply("escalate", question="x")])
    outcome = await runner.run(
        target(lengths=(300, 25)),
        thresholds=GateThresholds.for_regime(Regime.GLOBULAR),
    )
    events = TrajectoryLog.read(outcome.trajectory_path)
    started = next(e for e in events if e.kind is EventKind.RUN_STARTED)
    assert started.payload["regime"] == Regime.GLOBULAR.value


# ------------------------------------------------------------------- playbook
async def test_the_playbook_reaches_the_planner_and_can_be_removed(context):
    prompts: list[str] = []

    def responder(messages, schema):
        prompts.append("\n".join(m.content for m in messages))
        if schema is PlannerDecision:
            return json.dumps(planner_reply("escalate", question="x"))
        return json.dumps(verifier_reply())

    with_playbook = CofoldMachine(
        MockLLM(responder=responder),
        lambda a, s, c: ExecutionResult(),
        context,
        prompts=Prompts.load(use_playbook=True),
    )
    await with_playbook.run(target())
    assert "Biophysics playbook" in prompts[0]

    prompts.clear()
    without = CofoldMachine(
        MockLLM(responder=responder),
        lambda a, s, c: ExecutionResult(),
        context,
        prompts=Prompts.load(use_playbook=False),
    )
    outcome = await without.run(target())
    assert "Biophysics playbook" not in prompts[0]
    assert not outcome.used_playbook
    assert "Planner" in prompts[0], "the role prompt is still there; only the playbook went"


# ----------------------------------------------------------------- trajectory
async def test_the_trajectory_records_the_whole_run(context, tmp_path):
    path = tmp_path / "run.jsonl"
    await machine(context, [planner_reply(), verifier_reply()]).run(target(), trajectory_path=path)
    events = TrajectoryLog.read(path)
    kinds = [e.kind for e in events]
    assert EventKind.RUN_STARTED in kinds
    assert EventKind.LLM_CALL in kinds
    assert EventKind.TOOL_CALL in kinds
    assert EventKind.GATE in kinds
    assert EventKind.BUDGET in kinds
    assert EventKind.RUN_FINISHED in kinds
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))


async def test_prompts_are_recorded_by_hash_not_content(context, tmp_path):
    path = tmp_path / "run.jsonl"
    secret_name = "A" * 300  # stands in for a real sequence
    await machine(context, [planner_reply(), verifier_reply()]).run(target(), trajectory_path=path)
    text = path.read_text()
    assert secret_name not in text, "sequences must not be copied into the log"
    calls = [e for e in TrajectoryLog.read(path) if e.kind is EventKind.LLM_CALL]
    assert all(len(e.payload["prompt_sha"]) == 16 for e in calls)
    assert all(e.payload["prompt_chars"] > 0 for e in calls)


def test_the_log_drops_anything_that_looks_like_a_credential(tmp_path):
    log = TrajectoryLog(tmp_path / "t.jsonl")
    log.emit(
        EventKind.STATE,
        api_key="sk-secret",
        authorization="Bearer x",
        prompt_tokens=10,
        model="m",
    )
    payload = TrajectoryLog.read(tmp_path / "t.jsonl")[0].payload
    assert "api_key" not in payload and "authorization" not in payload
    assert payload["prompt_tokens"] == 10, "token counts are kept"
    assert payload["model"] == "m"


async def test_the_machine_can_be_driven_synchronously(context):
    runner = machine(context, [planner_reply(), verifier_reply()])
    outcome = runner.run_sync(target())
    assert outcome.stage is Stage.ACCEPTED
