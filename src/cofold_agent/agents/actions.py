"""The action space. The only thing a planner is allowed to emit.

A discriminated union, not free text and never a command line. A planner
proposes one of these; anything else is a schema violation, counted as such in
the evaluation rather than retried into existence. The model chooses *what* to
try; the executor decides how, and the sandbox decides where.

Each action carries a ``justification``, because the trajectory has to be
reviewable by someone who was not there. A plan that cannot be explained is not
a plan, and in an ablation the justifications are the evidence of whether the
playbook changed the reasoning or only the wording.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..msa.rowalign import StackMode
from ..types import ChainKind


class _Action(BaseModel):
    model_config = ConfigDict(frozen=True)

    justification: str = Field(
        min_length=1,
        description="Why this is the next step, in terms of the evidence seen so far.",
    )
    expected_effect: str = ""
    """What should change if the diagnosis is right. Makes a wrong guess visible."""


class RunDefault(_Action):
    """Predict as-is, with the pipeline's own MSAs. The baseline every run needs."""

    kind: Literal["run_default"] = "run_default"
    seeds: int = Field(default=1, ge=1, le=20)
    samples: int = Field(default=5, ge=1, le=50)


class SliceDomains(_Action):
    """Predict named residue ranges instead of whole chains.

    For pulldowns, fragment screens, and complexes too large to fold whole.
    Guarded: an aggressive crop that improves the score is the reward-hacking
    pattern, and the gates check for it.
    """

    kind: Literal["slice_domains"] = "slice_domains"
    ranges: dict[str, str] = Field(
        description="Chain label to a chop spec such as '1-120:180-310'.", min_length=1
    )


class TrimTails(_Action):
    """Remove low-coverage, low-pLDDT terminal regions.

    Disordered tails add tokens and noise without adding interface. Trimming
    them is cheap; trimming into the interface is the failure mode.
    """

    kind: Literal["trim_tails"] = "trim_tails"
    trim: dict[str, str] = Field(description="Chain label to the range to KEEP.")


class CurateOrthologs(_Action):
    """Rebuild the paired MSA by species with OrthoPairMSA.

    For when depth is high but the pairing is wrong: a paralogous family gives
    a deep alignment whose rows pair the wrong orthologs, and the prediction is
    confidently wrong with it.
    """

    kind: Literal["curate_orthologs"] = "curate_orthologs"
    chain_a: str
    chain_b: str
    source: Literal["eggnog", "orthodb", "interpro"] = "eggnog"
    append_unpaired_depth: StackMode = StackMode.BLOCK_DIAGONAL


class PerturbMsa(_Action):
    """AFsample3-style masking, depth subsampling or cluster selection.

    For single-basin collapse: the model is confident and consistent because
    the MSA speaks with one voice, not because the answer is right.
    """

    kind: Literal["perturb_msa"] = "perturb_msa"
    chain: str
    mode: Literal["column_mask", "depth_ladder", "cluster_select", "combined"] = "combined"
    mask_fraction: float = Field(default=0.40, ge=0.0, le=1.0)
    max_ali_ladder: tuple[int, ...] = (512, 256, 128, 64, 32, 16)
    n_replicates: int = Field(default=1, ge=1, le=10)
    seed: int = 0


class AddCofactorOrIon(_Action):
    """Add a structural cofactor, metal or nucleotide.

    Some complexes will not assemble without the thing that holds them
    together. A zinc site, a bound nucleotide or a heme is part of the
    structure, and omitting it is a modelling error that no amount of MSA work
    will fix.
    """

    kind: Literal["add_cofactor_or_ion"] = "add_cofactor_or_ion"
    ccd_code: str | None = None
    smiles: str | None = None
    copies: int = Field(default=1, ge=1, le=20)
    label: str = "cofactor"
    evidence: str = Field(
        min_length=1,
        description="Why this cofactor belongs: a homolog structure, a paper, a motif.",
    )

    @property
    def chain_kind(self) -> ChainKind:
        return ChainKind.LIGAND


class Steer(_Action):
    """Escalate to a steered sampler with physics potentials or restraints.

    For clashes, interpenetration, or a known experimental restraint the
    unguided model ignores.
    """

    kind: Literal["steer"] = "steer"
    backend: str = "boltz_potentials"
    contacts: tuple[tuple[str, int, str, int], ...] = ()
    """(chain, residue, chain, residue) pairs to pull together."""


class AddSeeds(_Action):
    """Sample more, to tell a real signal from a lucky one."""

    kind: Literal["add_seeds"] = "add_seeds"
    seeds: int = Field(default=3, ge=2, le=20)
    samples: int = Field(default=5, ge=1, le=50)


class Accept(_Action):
    """Declare the current result good. Advisory only.

    The gates decide acceptance; this records that the planner thought it was
    done, which is worth knowing when the gates disagree.
    """

    kind: Literal["accept"] = "accept"


class Escalate(_Action):
    """Hand back to a human, with what was tried and why it stopped."""

    kind: Literal["escalate"] = "escalate"
    question: str = Field(min_length=1, description="The specific thing a human needs to decide.")


Action = Annotated[
    RunDefault
    | SliceDomains
    | TrimTails
    | CurateOrthologs
    | PerturbMsa
    | AddCofactorOrIon
    | Steer
    | AddSeeds
    | Accept
    | Escalate,
    Field(discriminator="kind"),
]

ACTION_TYPES: tuple[type[_Action], ...] = (
    RunDefault,
    SliceDomains,
    TrimTails,
    CurateOrthologs,
    PerturbMsa,
    AddCofactorOrIon,
    Steer,
    AddSeeds,
    Accept,
    Escalate,
)


def variants_requested(action: Action) -> int:
    """How many predictions one step of this action would submit."""
    if isinstance(action, PerturbMsa):
        return max(1, len(action.max_ali_ladder)) * action.n_replicates
    return 1


def _spread(values: tuple[int, ...], keep: int) -> tuple[int, ...]:
    """``keep`` rungs spanning the ladder, endpoints included.

    Truncating to the first *n* would keep only the deepest subsamples and drop
    the shallow end, which is where MSA perturbation does most of its work. An
    evenly spaced subset keeps the ladder's range, which is what the action was
    for.
    """
    if keep >= len(values):
        return values
    if keep <= 1:
        return (values[0],)
    step = (len(values) - 1) / (keep - 1)
    return tuple(values[round(index * step)] for index in range(keep))


def cap_variants(action: Action, max_variants: int) -> Action:
    """The same action, trimmed so one step submits at most ``max_variants`` jobs.

    This rewrites the action itself rather than recording an intention, because
    the executor is handed the action and nothing downstream re-reads the cap.
    Replicates are the first thing dropped: they repeat a depth, where a rung
    adds one.
    """
    if max_variants < 1:
        raise ValueError("max_variants must be at least 1")
    if not isinstance(action, PerturbMsa) or variants_requested(action) <= max_variants:
        return action
    ladder = action.max_ali_ladder or (0,)
    return action.model_copy(
        update={"n_replicates": 1, "max_ali_ladder": _spread(tuple(ladder), max_variants)}
    )


ACTION_KINDS: tuple[str, ...] = tuple(
    action.model_fields["kind"].default for action in ACTION_TYPES
)


class PlannerDecision(BaseModel):
    """What a planner returns: a diagnosis and exactly one action."""

    model_config = ConfigDict(frozen=True)

    diagnosis: str = Field(
        min_length=1, description="The failure mode you believe you are looking at."
    )
    confidence: Literal["low", "medium", "high"] = "medium"
    action: Action
    rejected_alternatives: tuple[str, ...] = ()
    """Cheaper options considered and why they were not chosen."""


class VerifierCritique(BaseModel):
    """What a verifier returns. The verdict itself is not its to decide."""

    model_config = ConfigDict(frozen=True)

    critique: str = Field(min_length=1)
    suspected_artifact: str = ""
    """Any Goodharting the model suspects, beyond what the gates measured."""
    recommend_escalation: bool = False
    escalation_question: str = ""
