"""LIS / cLIS / iLIS and the interaction-area counts (AFM-LIS).

The failure these catch is the confident-looking near miss: an interface with
low PAE between two chains that are not actually touching. PAE alone cannot see
that, because it is a prediction *about* the model, not a measurement *of* it.

For a chain pair, over the interchain PAE submatrix:

* **LIA** — how many token pairs have ``PAE < cutoff`` (default 12 Å). Strict,
  matching upstream's ``mask = pae_matrix < pae_cutoff``.
* **LIS** — the mean of ``(cutoff - PAE) / cutoff`` over those pairs, so a pair
  at PAE 0 contributes 1 and one at the cutoff contributes 0.
* **cLIA** — how many of those pairs are also in *physical contact*,
  ``Cβ < 8 Å`` (Cα for glycine, which has no Cβ). Strict, as upstream.
* **cLIS** — the same mean, restricted to those contacting pairs.
* **iLIS** — ``sqrt(LIS * cLIS)`` computed **per direction**, then averaged.
  Not ``sqrt(mean(LIS) * mean(cLIS))``: upstream emits one row per direction
  and averages the rows, and the two are not equal. Verified against
  AFM-LIS (flyark/AFM-LIS, ``lis_analysis_colabfold.py``).

The geometric mean is the point: a model can score well on LIS while cLIS is
zero, and ``sqrt`` of anything times zero is zero. High PAE confidence with no
contacts yields ``iLIS = 0``, which is exactly the verdict wanted.

Every score is ``0.0`` when nothing passes, never ``NaN`` — a gate comparing
against a threshold must not be silently defeated by a missing value. ``cLIA``
is reported alongside, so "zero because nothing was in contact" is
distinguishable from "zero because the PAE was bad".

The PAE matrix is asymmetric, so both directions are computed and the mean is
reported, with each direction kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import InvalidInputError

DEFAULT_LIS_CUTOFF = 12.0
DEFAULT_CONTACT_ANGSTROM = 8.0


@dataclass(frozen=True, slots=True)
class LisScores:
    """LIS family for one chain pair."""

    chains: tuple[str, str]
    lis: float
    clis: float
    ilis: float
    lia: int
    clia: int
    lis_forward: float
    lis_reverse: float
    clis_forward: float
    clis_reverse: float
    pae_cutoff: float
    contact_angstrom: float
    contacts_available: bool
    """False when no contact map was supplied: cLIS, cLIA and iLIS are then
    reported as 0 but mean "not measured", and the caller must mark them
    unavailable rather than treat them as a verdict."""

    @property
    def confident_but_not_touching(self) -> bool:
        """High PAE confidence with no physical contact — the near-miss signature."""
        return self.contacts_available and self.lia > 0 and self.clia == 0


def _transform(values: np.ndarray, cutoff: float) -> np.ndarray:
    return (cutoff - values) / cutoff


def _mean_or_zero(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def compute_lis(
    pae: np.ndarray,
    token_chain_ids: list[str] | tuple[str, ...],
    chain_a: str,
    chain_b: str,
    *,
    contact_map: np.ndarray | None = None,
    pae_cutoff: float = DEFAULT_LIS_CUTOFF,
    contact_angstrom: float = DEFAULT_CONTACT_ANGSTROM,
) -> LisScores:
    """LIS, cLIS, iLIS and the interaction-area counts for one chain pair.

    Args:
        pae: Token-indexed PAE matrix.
        token_chain_ids: Chain of each token.
        chain_a, chain_b: The pair to score.
        contact_map: Boolean ``(len(A), len(B))`` array, true where the two
            tokens are within ``contact_angstrom`` on Cβ (Cα for glycine).
            Without it the contact-dependent scores cannot be computed and are
            flagged, not guessed.
        pae_cutoff: The LIS cutoff, 12 Å in AFM-LIS.
        contact_angstrom: Recorded for provenance; the caller applies it when
            building ``contact_map``.
    """
    if pae_cutoff <= 0:
        raise InvalidInputError(f"pae_cutoff must be positive, got {pae_cutoff}")
    if chain_a == chain_b:
        raise InvalidInputError(f"LIS needs two different chains, got {chain_a!r} twice")

    chains = np.asarray(token_chain_ids, dtype=object)
    if pae.shape[0] != len(chains):
        raise InvalidInputError(
            f"PAE is {pae.shape[0]}x{pae.shape[1]} but there are {len(chains)} tokens"
        )
    index_a = np.flatnonzero(chains == chain_a)
    index_b = np.flatnonzero(chains == chain_b)
    for chain_id, index in ((chain_a, index_a), (chain_b, index_b)):
        if index.size == 0:
            raise InvalidInputError(f"chain {chain_id!r} has no tokens", chain=chain_id)

    forward = pae[np.ix_(index_a, index_b)]
    reverse = pae[np.ix_(index_b, index_a)]

    # Strict, matching upstream's `pae_matrix < pae_cutoff`. A pair sitting
    # exactly on the cutoff transforms to 0 and is excluded from both the
    # count and the mean. (ipSAE's cutoff is inclusive -- the two metrics
    # genuinely differ here, and each is matched to its own reference.)
    pass_forward = forward < pae_cutoff
    pass_reverse = reverse < pae_cutoff

    lis_forward = _mean_or_zero(_transform(forward[pass_forward], pae_cutoff))
    lis_reverse = _mean_or_zero(_transform(reverse[pass_reverse], pae_cutoff))
    lis = (lis_forward + lis_reverse) / 2.0
    lia = int(pass_forward.sum())

    contacts_available = contact_map is not None
    clis_forward = clis_reverse = 0.0
    clia = 0
    if contact_map is not None:
        contacts = np.asarray(contact_map, dtype=bool)
        if contacts.shape != forward.shape:
            raise InvalidInputError(
                f"contact_map is {contacts.shape} but the {chain_a}-{chain_b} PAE block is "
                f"{forward.shape}"
            )
        keep_forward = pass_forward & contacts
        keep_reverse = pass_reverse & contacts.T
        clis_forward = _mean_or_zero(_transform(forward[keep_forward], pae_cutoff))
        clis_reverse = _mean_or_zero(_transform(reverse[keep_reverse], pae_cutoff))
        clia = int(keep_forward.sum())

    clis = (clis_forward + clis_reverse) / 2.0
    # Per direction, then averaged -- the order upstream uses.
    ilis = float(
        (
            np.sqrt(max(lis_forward, 0.0) * max(clis_forward, 0.0))
            + np.sqrt(max(lis_reverse, 0.0) * max(clis_reverse, 0.0))
        )
        / 2.0
    )

    return LisScores(
        chains=(chain_a, chain_b),
        lis=lis,
        clis=clis,
        ilis=ilis,
        lia=lia,
        clia=clia,
        lis_forward=lis_forward,
        lis_reverse=lis_reverse,
        clis_forward=clis_forward,
        clis_reverse=clis_reverse,
        pae_cutoff=pae_cutoff,
        contact_angstrom=contact_angstrom,
        contacts_available=contacts_available,
    )
