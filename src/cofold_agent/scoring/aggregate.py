"""Per-pair scores, resolved cutoffs, and the flags a gate reads.

Everything a Verifier needs about one interface in one object, with two
properties that matter more than the numbers:

* **No metric is ever silently absent.** Anything not computed is named in
  ``unavailable`` with the reason. A gate that cannot find ``ipsae`` must be
  able to tell "the interface scored badly" from "nobody measured it".
* **Cutoffs are resolved and recorded.** ipSAE at 10 Å and ipSAE at 15 Å are
  different numbers; :class:`ScoreProvenance` carries the values used and
  whether they came from the caller or from the predictor default, so two rows
  of a table are never compared across different settings by accident.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from ..types import Predictor

# Defaults by predictor. IPSAE2 scores protein and nucleic units at PAE <= 10 A;
# the original ipSAE used 15 A for AF2-multimer and 10 A for AF3.
PREDICTOR_DEFAULTS: dict[str, tuple[float, float]] = {
    "af3": (10.0, 10.0),
    "boltz": (10.0, 10.0),
    "af2": (15.0, 15.0),
}


class QualityFlag(str, Enum):
    """Structural findings a gate can act on."""

    CLASHING = "CLASHING"
    NO_PHYSICAL_CONTACT = "NO_PHYSICAL_CONTACT"
    """PAE is confident across the interface but nothing is touching."""
    TINY_INTERFACE = "TINY_INTERFACE"
    CONFIDENT_AND_CONTACTING = "CONFIDENT_AND_CONTACTING"
    LARGE_DIRECTIONAL_ASYMMETRY = "LARGE_DIRECTIONAL_ASYMMETRY"
    """ipSAE differs sharply by direction; one chain is placed on the other but
    not the reverse."""
    OVERCROPPED = "OVERCROPPED"
    """A crop removed a previously credible interface while the score improved."""
    SINGLE_SEED_OUTLIER = "SINGLE_SEED_OUTLIER"
    """One sample looks good and its siblings do not."""
    MISSING_CONTACT_GEOMETRY = "MISSING_CONTACT_GEOMETRY"
    """Residues had neither Cb nor Ca, so the contact map is incomplete."""


class ScoreProvenance(BaseModel):
    """Which implementation produced what, under which settings."""

    model_config = ConfigDict(frozen=True)

    predictor: Predictor = "af3"
    pae_cutoff: float
    dist_cutoff: float
    protein_min_d0: float
    lis_cutoff: float
    contact_angstrom: float
    interface_plddt_threshold: float = 70.0
    cutoff_source: str = "predictor_default"
    """``explicit`` when the caller set the cutoffs, otherwise the default used."""
    sasa_points: int | None = None
    implementations: dict[str, str] = Field(default_factory=dict)
    cross_checked: dict[str, str] = Field(default_factory=dict)
    """Metric to reference checked against, or an explicit "not cross-checked"."""
    structure_source: str | None = None
    confidences_source: str | None = None


class PairScores(BaseModel):
    """Every score for one chain pair."""

    model_config = ConfigDict(frozen=True)

    chains: tuple[str, str]

    # AF3's own numbers
    iptm: float | None = None
    pae_min: float | None = None

    # ipSAE, both directions
    ipsae: float | None = None
    """The better direction."""
    ipsae_forward: float | None = None
    ipsae_reverse: float | None = None
    ipsae_asymmetry: float | None = None
    ipsae_d0chn: float | None = None
    d0_res: float | None = None
    d0_chn: float | None = None
    n0_res: int | None = None
    n_pae_filtered: int = 0

    # LIS family
    lis: float | None = None
    clis: float | None = None
    ilis: float | None = None
    lia: int | None = None
    clia: int | None = None

    # physics
    buried_area_A2: float | None = None
    interface_area_A2: float | None = None
    n_contacts: int | None = None
    n_clashes: int | None = None
    n_polar_contacts: int | None = None
    n_disulfides: int | None = None
    contact_persistence: float | None = None
    """Mean fraction of models in which each inter-chain residue pair recurs.

    AlphaORACLE's ``avg_n_models``. Distinct from the multi-seed Jaccard gate,
    which compares interface residue *sets*: two models can use the same
    residues and pair them differently, which set overlap scores as perfect
    agreement and this does not.
    """
    n_persistent_contacts: int | None = None
    """Residue pairs in contact in *every* model compared."""
    n_union_contacts: int | None = None
    """Residue pairs in contact in at least one model."""
    n_hbonds: int | None = None
    """Left ``None`` on purpose: see `unavailable`."""

    # ground truth
    dockq: float | None = None
    irmsd: float | None = None
    lrmsd: float | None = None
    fnat: float | None = None

    interface_residues: dict[str, list[int]] = Field(default_factory=dict)
    """Contacting residues per chain, in parent numbering when a residue map was given."""
    high_plddt_interface_residues: dict[str, list[int]] = Field(default_factory=dict)
    """The subset whose residue-mean pLDDT clears `interface_plddt_threshold`.

    This is what the over-cropping gate compares against: a crop that removes
    residues the model was never confident about is not evidence of anything."""
    mean_interface_plddt: float | None = None

    flags: tuple[QualityFlag, ...] = ()
    unavailable: tuple[str, ...] = ()


class GlobalScores(BaseModel):
    """Model-level numbers, straight from the predictor."""

    model_config = ConfigDict(frozen=True)

    ptm: float | None = None
    iptm: float | None = None
    ranking_score: float | None = None
    has_clash: float | None = None
    fraction_disordered: float | None = None
    mean_plddt: float | None = None
    n_chains: int = 0
    n_tokens: int = 0


class ScoreReport(BaseModel):
    """What ``score_complex_interface`` returns."""

    model_config = ConfigDict(frozen=True)

    global_scores: GlobalScores
    pairs: tuple[PairScores, ...]
    flags: tuple[QualityFlag, ...] = ()
    provenance: ScoreProvenance
    unavailable: tuple[str, ...] = ()

    def pair(self, first: str, second: str) -> PairScores | None:
        for scores in self.pairs:
            if set(scores.chains) == {first, second}:
                return scores
        return None


def resolve_cutoffs(
    predictor: Predictor,
    pae_cutoff: float | None,
    dist_cutoff: float | None,
) -> tuple[float, float, str]:
    """Fill unset cutoffs from the predictor's convention, and say which was used."""
    default_pae, default_dist = PREDICTOR_DEFAULTS.get(predictor, PREDICTOR_DEFAULTS["af3"])
    explicit = pae_cutoff is not None or dist_cutoff is not None
    return (
        default_pae if pae_cutoff is None else pae_cutoff,
        default_dist if dist_cutoff is None else dist_cutoff,
        "explicit" if explicit else f"predictor_default:{predictor}",
    )
