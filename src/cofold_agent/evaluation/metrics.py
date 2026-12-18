"""Metrics, including the one the whole project is about.

The central claim is that a conjunction of ipSAE2, iLIS and physical interface
evidence separates real complexes from decoys better than ipTM does. That claim
is tested here, on the same targets, by computing AUROC and FPR at 95% TPR for
each scorer and reporting them side by side. If ipTM wins, the report says so.

Implemented without scipy or scikit-learn: AUROC is the rank-sum form of the
Mann–Whitney statistic, which handles ties exactly and is a dozen lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True, slots=True)
class Observation:
    """One target's score under one scorer, with its ground-truth label."""

    target: str
    score: float | None
    interacts: bool


def _ranks(values: list[float]) -> list[float]:
    """Average ranks, so ties are handled exactly rather than arbitrarily."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        stop = index
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[index]]:
            stop += 1
        shared = (index + stop) / 2.0 + 1.0
        for position in range(index, stop + 1):
            ranks[order[position]] = shared
        index = stop + 1
    return ranks


def auroc(observations: list[Observation]) -> float | None:
    """Area under the ROC curve, by the rank-sum identity.

    ``None`` when either class is empty or no score was measured — a single
    number cannot be computed from one class, and inventing 0.5 would look like
    a measurement.
    """
    scored = [o for o in observations if o.score is not None]
    positives = [o.score for o in scored if o.interacts]
    negatives = [o.score for o in scored if not o.interacts]
    if not positives or not negatives:
        return None
    values = positives + negatives
    ranks = _ranks(values)
    rank_sum = sum(ranks[: len(positives)])
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fpr_at_tpr(observations: list[Observation], target_tpr: float = 0.95) -> float | None:
    """False-positive rate at the lowest threshold reaching ``target_tpr``.

    This is the number that matters operationally: to catch 95% of real
    complexes, how many decoys come with them.
    """
    scored = [o for o in observations if o.score is not None]
    positives = sorted((o.score for o in scored if o.interacts), reverse=True)
    negatives = [o.score for o in scored if not o.interacts]
    if not positives or not negatives:
        return None
    needed = math.ceil(target_tpr * len(positives))
    threshold = positives[min(needed, len(positives)) - 1]
    return sum(1 for score in negatives if score >= threshold) / len(negatives)


def conjunction_score(
    ipsae: float | None,
    ilis: float | None,
    buried_area: float | None,
    clia: int | None,
    *,
    min_bsa: float = 400.0,
    min_clia: int = 5,
) -> float | None:
    """One number standing for "ipSAE2 and iLIS and physical evidence".

    A conjunction is not a ranking, so for AUROC it needs a score. The
    geometric mean of ipSAE2 and iLIS, zeroed when the physical evidence is
    absent, keeps the conjunction's behaviour: a confident non-contact scores
    zero, which is the whole point.
    """
    if ipsae is None or ilis is None:
        return None
    if buried_area is not None and buried_area < min_bsa:
        return 0.0
    if clia is not None and clia < min_clia:
        return 0.0
    return math.sqrt(max(ipsae, 0.0) * max(ilis, 0.0))


class ScorerComparison(BaseModel):
    """One scorer's discrimination on the decoy set."""

    model_config = ConfigDict(frozen=True)

    scorer: str
    auroc: float | None = None
    fpr_at_95_tpr: float | None = None
    n_positives: int = 0
    n_negatives: int = 0
    n_unscored: int = 0
    unavailable: str = ""
    caveat: str = ""
    """A limitation of the measurement itself, as distinct from a missing value."""

    @property
    def measurable(self) -> bool:
        return self.auroc is not None


def compare_scorers(
    observations_by_scorer: dict[str, list[Observation]],
) -> tuple[ScorerComparison, ...]:
    out: list[ScorerComparison] = []
    for scorer, observations in observations_by_scorer.items():
        scored = [o for o in observations if o.score is not None]
        positives = sum(1 for o in scored if o.interacts)
        negatives = len(scored) - positives
        area = auroc(observations)
        # With few positives, ceil(0.95 * n) rounds up to n, so "FPR at 95% TPR"
        # is really FPR at 100% TPR -- the strictest possible reading. Saying so
        # is the difference between a pessimistic number and a misleading one.
        caveat = ""
        if positives and math.ceil(0.95 * positives) >= positives:
            caveat = (
                f"with {positives} positives, 95% TPR rounds up to 100%, so this FPR is "
                f"measured at full recall"
            )
        out.append(
            ScorerComparison(
                scorer=scorer,
                auroc=area,
                fpr_at_95_tpr=fpr_at_tpr(observations),
                n_positives=positives,
                n_negatives=negatives,
                n_unscored=len(observations) - len(scored),
                unavailable=(
                    ""
                    if area is not None
                    else "needs at least one scored positive and one scored decoy"
                ),
                caveat=caveat,
            )
        )
    return tuple(out)


class ReliabilityMetrics(BaseModel):
    """What the agent layer cost and how well it behaved."""

    model_config = ConfigDict(frozen=True)

    schema_valid_calls: int = 0
    schema_total_calls: int = 0
    llm_tokens: int = 0
    gpu_hours: float = 0.0
    wall_clock_s: float = 0.0
    scheduler_failures: int = 0
    scheduler_recovered: int = 0
    monomer_cache_hits: int = 0
    monomer_cache_lookups: int = 0
    goodhart_rejections: int = 0
    goodhart_opportunities: int = 0
    """Attempts whose scores would have passed a naive ipTM check."""

    @property
    def schema_validity(self) -> float | None:
        return (
            self.schema_valid_calls / self.schema_total_calls if self.schema_total_calls else None
        )

    @property
    def scheduler_recovery_rate(self) -> float | None:
        return (
            self.scheduler_recovered / self.scheduler_failures if self.scheduler_failures else None
        )

    @property
    def cache_hit_rate(self) -> float | None:
        return (
            self.monomer_cache_hits / self.monomer_cache_lookups
            if self.monomer_cache_lookups
            else None
        )

    @property
    def goodhart_rejection_rate(self) -> float | None:
        """Share of would-be false positives the gates actually rejected."""
        return (
            self.goodhart_rejections / self.goodhart_opportunities
            if self.goodhart_opportunities
            else None
        )

    def plus(self, other: ReliabilityMetrics) -> ReliabilityMetrics:
        return ReliabilityMetrics(
            schema_valid_calls=self.schema_valid_calls + other.schema_valid_calls,
            schema_total_calls=self.schema_total_calls + other.schema_total_calls,
            llm_tokens=self.llm_tokens + other.llm_tokens,
            gpu_hours=self.gpu_hours + other.gpu_hours,
            wall_clock_s=self.wall_clock_s + other.wall_clock_s,
            scheduler_failures=self.scheduler_failures + other.scheduler_failures,
            scheduler_recovered=self.scheduler_recovered + other.scheduler_recovered,
            monomer_cache_hits=self.monomer_cache_hits + other.monomer_cache_hits,
            monomer_cache_lookups=self.monomer_cache_lookups + other.monomer_cache_lookups,
            goodhart_rejections=self.goodhart_rejections + other.goodhart_rejections,
            goodhart_opportunities=self.goodhart_opportunities + other.goodhart_opportunities,
        )


IPTM_NAIVE_THRESHOLD = 0.6
"""The ipTM value commonly treated as "probably a real interface"."""


def is_goodhart_opportunity(iptm: float | None) -> bool:
    """Whether a naive ipTM reading would have called this an interface."""
    return iptm is not None and iptm >= IPTM_NAIVE_THRESHOLD


class AccuracyMetrics(BaseModel):
    """Ground-truth accuracy, where a reference exists."""

    model_config = ConfigDict(frozen=True)

    dockq: dict[str, float] = Field(default_factory=dict)
    irmsd: dict[str, float] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)
    """Target to the reason its ground-truth metrics could not be computed."""

    @property
    def mean_dockq(self) -> float | None:
        return sum(self.dockq.values()) / len(self.dockq) if self.dockq else None

    @property
    def n_acceptable(self) -> int:
        """DockQ >= 0.23, the conventional "acceptable" threshold."""
        return sum(1 for value in self.dockq.values() if value >= 0.23)
