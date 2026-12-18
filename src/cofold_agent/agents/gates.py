"""Acceptance gates. Code decides; the model only explains.

A language model asked whether a prediction is good will find reasons to say
yes. So the accept/reject decision is made here, deterministically, from
measured quantities, and the Verifier's generated text is a *critique* attached
to a verdict it cannot change. Its only lever is to request escalation.

Every threshold lives in :class:`GateThresholds` rather than in the logic, in
two regimes. A 25-residue SLiM binds through a handful of contacts and buries a
few hundred square angstrom; a globular domain interface that small is a
near-miss dressed up as a hit. One set of numbers cannot serve both, and
silently applying the globular set to a peptide would reject real biology.

The four Goodhart traps these are built around:

* **ipTM rising while the interface vanishes** — acceptance requires buried
  area, physical contacts, ipSAE2 *and* iLIS together, so cropping a complex
  until ipTM improves cannot by itself produce an accept.
* **Confident but not touching** — ``cLIA`` counts contacting residue pairs, so
  a high-PAE "interface" with nothing in contact fails on contacts regardless of
  what the confidence scores say.
* **Over-cropping** — defined against what a previous attempt actually showed,
  not against the current attempt alone, because a failed baseline has zero
  contacts and any crop would otherwise look like an improvement.
* **Single-seed flukes** — one good sample out of five is sampling noise.
  Consensus is required when enough seeds exist to judge it.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from ..scoring.aggregate import PairScores, QualityFlag, ScoreReport

PEPTIDE_LENGTH = 40
"""At or below this, a chain is treated as a peptide/SLiM unless told otherwise."""


class Regime(str, Enum):
    GLOBULAR = "globular"
    PEPTIDE_OR_SLIM = "peptide_or_slim"


class Verdict(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


class GateThresholds(BaseModel):
    """Every number a gate compares against. Nothing is hardcoded in the logic."""

    model_config = ConfigDict(frozen=True)

    regime: Regime = Regime.GLOBULAR

    min_bsa_A2: float = 400.0
    soft_bsa_A2: float = 600.0
    """Between ``min_bsa_A2`` and this, the interface passes but is called small."""
    min_cb_contacts: int = 5
    """Contacting residue pairs at Cb <= 8 A, i.e. cLIA."""
    min_heavy_contacts: int = 10
    """Heavy-atom pairs within 5 A."""
    min_kept_residues: int = 40
    """Floor on a cropped chain's length."""

    min_ipsae: float = 0.50
    min_ilis: float = 0.25

    max_clashes: int = 0
    """Severe interchain clashes, disulfides already excluded."""

    high_plddt: float = 70.0
    """pLDDT at or above which a baseline interface residue counts as real."""
    baseline_min_clia: int = 5
    """cLIA a prior attempt needs before its interface is evidence of anything."""
    max_excised_fraction: float = 0.50
    """Fraction of a credible prior interface a crop may remove."""

    min_seeds_for_consensus: int = 3
    min_passing_seeds: int = 2
    min_seed_jaccard: float = 0.50
    """Interface-residue overlap two passing seeds must share."""

    @classmethod
    def for_regime(cls, regime: Regime | str) -> GateThresholds:
        """The published defaults for a regime."""
        regime = Regime(regime)
        if regime is Regime.PEPTIDE_OR_SLIM:
            return cls(
                regime=regime,
                min_bsa_A2=200.0,
                soft_bsa_A2=400.0,
                min_cb_contacts=3,
                min_heavy_contacts=6,
                min_kept_residues=10,
                min_ipsae=0.40,
                min_ilis=0.223,
            )
        return cls(regime=regime)

    @classmethod
    def for_chain_lengths(
        cls, lengths: dict[str, int], *, declared_peptides: set[str] | None = None
    ) -> GateThresholds:
        """Pick a regime from the chains themselves.

        A native chain of 40 residues or fewer, or one the target declares a
        peptide, selects the peptide regime: judging it by globular thresholds
        would reject interfaces that are real.
        """
        declared = declared_peptides or set()
        if any(length <= PEPTIDE_LENGTH for length in lengths.values()) or declared:
            return cls.for_regime(Regime.PEPTIDE_OR_SLIM)
        return cls.for_regime(Regime.GLOBULAR)


class SeedObservation(BaseModel):
    """One seed's outcome, for the consensus check."""

    model_config = ConfigDict(frozen=True)

    seed: int
    ipsae: float | None = None
    ilis: float | None = None
    interface_residues: dict[str, list[int]] = Field(default_factory=dict)

    def passes_confidence(self, thresholds: GateThresholds) -> bool:
        return (
            self.ipsae is not None
            and self.ilis is not None
            and self.ipsae >= thresholds.min_ipsae
            and self.ilis >= thresholds.min_ilis
        )

    def residue_set(self) -> set[tuple[str, int]]:
        return {
            (chain, residue)
            for chain, residues in self.interface_residues.items()
            for residue in residues
        }


class CropBaseline(BaseModel):
    """What a previous attempt showed, so a crop can be judged against it."""

    model_config = ConfigDict(frozen=True)

    attempt: int = 0
    clia: int = 0
    iptm: float | None = None
    high_plddt_interface_residues: dict[str, list[int]] = Field(default_factory=dict)
    """Interface residues that also scored pLDDT >= high_plddt."""

    def residue_set(self) -> set[tuple[str, int]]:
        return {
            (chain, residue)
            for chain, residues in self.high_plddt_interface_residues.items()
            for residue in residues
        }

    def is_credible(self, thresholds: GateThresholds) -> bool:
        """Whether this baseline is evidence at all.

        A failed baseline has no interface, so "the crop removed it" would be
        vacuously true and would block every crop after a bad first attempt.
        """
        return self.clia >= thresholds.baseline_min_clia and bool(self.residue_set())


class GateInput(BaseModel):
    """Everything the gates look at, gathered so the decision is reproducible."""

    model_config = ConfigDict(frozen=True)

    thresholds: GateThresholds = Field(default_factory=GateThresholds)
    chain_lengths: dict[str, int] = Field(default_factory=dict)
    cropped_chains: dict[str, int] = Field(default_factory=dict)
    """Chain to kept length, for chains this attempt cropped."""
    baseline: CropBaseline | None = None
    seeds: tuple[SeedObservation, ...] = ()
    current_iptm: float | None = None
    global_has_clash: float | None = None


class GateResult(BaseModel):
    """The verdict, what drove it, and what a planner should read."""

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    regime: Regime
    chains: tuple[str, str] | None = None
    failures: tuple[str, ...] = ()
    """Why it was rejected. Empty on accept."""
    passed: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    flags: tuple[QualityFlag, ...] = ()
    unmeasured: tuple[str, ...] = ()
    """Gates that could not be evaluated because the metric was missing."""

    @property
    def accepted(self) -> bool:
        return self.verdict is Verdict.ACCEPT


def _jaccard(first: set, second: set) -> float:
    if not first and not second:
        return 0.0
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def evaluate_pair(pair: PairScores, gate_input: GateInput) -> GateResult:
    """Decide on one interface. Pure: same inputs, same verdict, always."""
    thresholds = gate_input.thresholds
    failures: list[str] = []
    passed: list[str] = []
    warnings: list[str] = []
    flags: list[QualityFlag] = []
    unmeasured: list[str] = []

    def require(name: str, value: float | int | None, minimum: float, unit: str = "") -> None:
        """A gate a missing value fails, loudly.

        Treating an unmeasured metric as passing is how a false positive gets
        through; treating it as a bad score would be a lie about what happened.
        So it fails the gate and is also named in ``unmeasured``.
        """
        if value is None:
            unmeasured.append(f"{name} was not measured")
            failures.append(f"{name} is unavailable, so acceptance cannot be justified")
            return
        if value < minimum:
            failures.append(f"{name} {value}{unit} is below the required {minimum}{unit}")
        else:
            passed.append(f"{name} {value}{unit} >= {minimum}{unit}")

    # --- clashes: a clashing interface is wrong however it scores
    clashes = pair.n_clashes
    if clashes is None:
        unmeasured.append("n_clashes was not measured")
        failures.append("clash count is unavailable, so acceptance cannot be justified")
    elif clashes > thresholds.max_clashes:
        failures.append(
            f"{clashes} severe interchain clash(es), excluding disulfides; the geometry "
            f"is physically impossible whatever the confidence scores say"
        )
        flags.append(QualityFlag.CLASHING)
    else:
        passed.append("no severe interchain clashes")

    if gate_input.global_has_clash:
        failures.append("the predictor itself flagged this model as clashing")
        flags.append(QualityFlag.CLASHING)

    # --- physical contact: the check ipTM cannot fake
    if pair.clia == 0 and (pair.lia or 0) > 0:
        flags.append(QualityFlag.NO_PHYSICAL_CONTACT)
        failures.append(
            "the PAE is confident across this interface but no residue pair is in "
            "contact; this is the near-miss signature"
        )
    require("cLIA", pair.clia, thresholds.min_cb_contacts)
    require("heavy-atom contacts", pair.n_contacts, thresholds.min_heavy_contacts)

    # --- buried area, with a soft band rather than a cliff
    if pair.buried_area_A2 is None:
        unmeasured.append("buried_area_A2 was not measured")
        failures.append("buried area is unavailable, so acceptance cannot be justified")
    elif pair.buried_area_A2 < thresholds.min_bsa_A2:
        failures.append(
            f"buried area {pair.buried_area_A2} A2 is below the {thresholds.min_bsa_A2} A2 "
            f"floor for the {thresholds.regime.value} regime"
        )
        flags.append(QualityFlag.TINY_INTERFACE)
    else:
        passed.append(f"buried area {pair.buried_area_A2} A2")
        if pair.buried_area_A2 < thresholds.soft_bsa_A2:
            warnings.append(
                f"buried area {pair.buried_area_A2} A2 is small for a "
                f"{thresholds.regime.value} interface; treat with care"
            )
            flags.append(QualityFlag.TINY_INTERFACE)

    # --- confidence, on the two scores that resist Goodharting
    require("ipSAE2", pair.ipsae, thresholds.min_ipsae)
    require("iLIS", pair.ilis, thresholds.min_ilis)

    # --- cropping did not amputate a real interface
    for chain, kept in gate_input.cropped_chains.items():
        if kept < thresholds.min_kept_residues:
            failures.append(
                f"chain {chain} was cropped to {kept} residues, below the "
                f"{thresholds.min_kept_residues}-residue floor for the "
                f"{thresholds.regime.value} regime"
            )
            flags.append(QualityFlag.OVERCROPPED)

    baseline = gate_input.baseline
    if baseline is not None and gate_input.cropped_chains:
        if not baseline.is_credible(thresholds):
            warnings.append(
                f"the previous attempt had cLIA {baseline.clia}, too little interface to "
                f"judge this crop against; the excision check was not applied"
            )
        else:
            before = baseline.residue_set()
            after = {
                (chain, residue)
                for chain, residues in pair.interface_residues.items()
                for residue in residues
            }
            removed = before - after
            fraction = len(removed) / len(before)
            rose = (
                gate_input.current_iptm is not None
                and baseline.iptm is not None
                and gate_input.current_iptm > baseline.iptm
            )
            if fraction > thresholds.max_excised_fraction and rose:
                failures.append(
                    f"this crop removed {fraction:.0%} of the confidently predicted "
                    f"interface residues from the previous attempt while ipTM rose from "
                    f"{baseline.iptm} to {gate_input.current_iptm}. A better score for a "
                    f"smaller interface is the reward-hacking pattern, not an improvement."
                )
                flags.append(QualityFlag.OVERCROPPED)
            elif fraction > thresholds.max_excised_fraction:
                warnings.append(
                    f"this crop removed {fraction:.0%} of the previous attempt's confident "
                    f"interface residues, but ipTM did not rise"
                )

    # --- consensus across seeds
    seeds = gate_input.seeds
    if len(seeds) >= thresholds.min_seeds_for_consensus:
        passing = [seed for seed in seeds if seed.passes_confidence(thresholds)]
        if len(passing) < thresholds.min_passing_seeds:
            failures.append(
                f"only {len(passing)} of {len(seeds)} seeds pass the confidence gates; "
                f"{thresholds.min_passing_seeds} are required, because one good sample "
                f"out of several is sampling noise"
            )
            flags.append(QualityFlag.SINGLE_SEED_OUTLIER)
        else:
            best = max(
                (
                    _jaccard(a.residue_set(), b.residue_set())
                    for index, a in enumerate(passing)
                    for b in passing[index + 1 :]
                ),
                default=0.0,
            )
            if best < thresholds.min_seed_jaccard:
                failures.append(
                    f"the passing seeds agree on only {best:.0%} of their interface "
                    f"residues (Jaccard), below {thresholds.min_seed_jaccard:.0%}; they are "
                    f"predicting different interfaces, not the same one"
                )
                flags.append(QualityFlag.SINGLE_SEED_OUTLIER)
            else:
                passed.append(f"{len(passing)} seeds agree on the interface (Jaccard {best:.0%})")
    elif seeds:
        warnings.append(
            f"only {len(seeds)} seed(s); consensus needs "
            f"{thresholds.min_seeds_for_consensus} and was not checked"
        )

    if not failures:
        flags.append(QualityFlag.CONFIDENT_AND_CONTACTING)

    return GateResult(
        verdict=Verdict.ACCEPT if not failures else Verdict.REJECT,
        regime=thresholds.regime,
        chains=pair.chains,
        failures=tuple(failures),
        passed=tuple(passed),
        warnings=tuple(warnings),
        flags=tuple(dict.fromkeys(flags)),
        unmeasured=tuple(dict.fromkeys(unmeasured)),
    )


def evaluate(report: ScoreReport, gate_input: GateInput) -> tuple[GateResult, ...]:
    """Decide on every scored interface."""
    return tuple(evaluate_pair(pair, gate_input) for pair in report.pairs)


def overall_verdict(results: tuple[GateResult, ...]) -> Verdict:
    """Accept only if at least one interface was accepted and none clashed.

    A complex with several interfaces is accepted on the strength of the one
    being asked about; a clash anywhere is disqualifying, because it means the
    model is not a physically possible structure.
    """
    if not results:
        return Verdict.REJECT
    if any(QualityFlag.CLASHING in result.flags for result in results):
        return Verdict.REJECT
    return Verdict.ACCEPT if any(result.accepted for result in results) else Verdict.REJECT
