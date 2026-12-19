"""ipSAE — a PAE-filtered, d0-scaled interface score.

ipSAE asks a sharper question than ipTM. ipTM is one number for a whole model,
so a large well-predicted chain can carry a small badly-predicted interface.
ipSAE instead aligns on one token at a time, keeps only the partner tokens whose
PAE passes a cutoff, and scales by a ``d0`` derived from *how many* passed — so
a small confident interface is not penalised for being small.

Definition implemented here, for a direction A→B:

1. For token *i* in chain A, let ``J(i) = { j in B : PAE[i, j] <= pae_cutoff }``
   and ``n0(i) = |J(i)|``.
2. ``d0(n) = max(1.24 * cbrt(n - 15) - 1.8, min_d0)`` — the TM-score length
   scaling, floored.
3. ``ipSAE_res(i) = mean over j in J(i) of 1 / (1 + (PAE[i, j] / d0)^2)``,
   and ``0`` when ``J(i)`` is empty.
4. ``ipSAE(A→B) = max over i of ipSAE_res(i)``.

Two ``d0`` conventions are reported, as upstream does: ``ipsae`` uses a
per-residue ``d0`` from ``n0(i)`` (``d0_res``), ``ipsae_d0chn`` uses one
``d0`` from the two chains' combined token count (``d0_chn``).

**Direction matters.** ``PAE[i, j]`` is the error in token *j* when the model is
aligned on token *i*, and that is not symmetric: a small domain docked onto a
large one often scores well in one direction and poorly in the other. Both
directions are returned, with ``max`` and the gap between them, rather than a
single averaged number that hides the asymmetry.

**Cutoff defaults are the caller's to set** and are recorded in provenance.
IPSAE2 scores protein and nucleic units at PAE ≤ 10 Å with a minimum protein
``d0`` of 2.0 Å (raised from 1.0 in v0.1.13); the original ipSAE used 15 Å for
AF2-multimer and 10 Å for AF3.

Implemented from the published definition, not copied. It is checked against
hand-computed matrices here, and against an installed upstream implementation
when there is one; ``ScoreProvenance`` says which of those actually happened,
so a number is never presented as validated when it has not been.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import InvalidInputError

DEFAULT_MIN_D0 = 2.0
"""IPSAE2 >= v0.1.13 default minimum protein d0 (was 1.0 in the original)."""


def compute_d0(n_residues: float | np.ndarray, min_d0: float = DEFAULT_MIN_D0):
    """TM-score ``d0`` for an alignment of ``n_residues``, floored at ``min_d0``.

    ``np.cbrt`` is used rather than ``** (1/3)`` so that ``n < 15`` stays real;
    those values fall below the floor anyway and are clamped.
    """
    value = 1.24 * np.cbrt(np.asarray(n_residues, dtype=np.float64) - 15.0) - 1.8
    return np.maximum(value, min_d0)


@dataclass(frozen=True, slots=True)
class DirectionalIpsae:
    """ipSAE for one direction: aligned on ``source``, scoring ``target``."""

    source_chain: str
    target_chain: str
    ipsae: float
    """Per-residue d0 convention (d0 from n0 of the best-scoring token)."""
    ipsae_d0chn: float
    """Single d0 from the two chains' combined token count."""
    n0_res: int
    """Tokens that passed the cutoff for the best-scoring token."""
    d0_res: float
    n0_chn: int
    d0_chn: float
    n_pairs_passing: int
    """Token pairs under the PAE cutoff across the whole direction."""
    best_token: int | None
    """Index, within the source chain, of the token that scored highest."""


@dataclass(frozen=True, slots=True)
class IpsaePair:
    """Both directions for one chain pair."""

    chains: tuple[str, str]
    forward: DirectionalIpsae
    reverse: DirectionalIpsae
    pae_cutoff: float
    min_d0: float

    @property
    def max(self) -> float:
        """The better direction — what a single-number summary should use."""
        return max(self.forward.ipsae, self.reverse.ipsae)

    @property
    def min(self) -> float:
        return min(self.forward.ipsae, self.reverse.ipsae)

    @property
    def asymmetry(self) -> float:
        """How differently the two directions score. Large means read both."""
        return abs(self.forward.ipsae - self.reverse.ipsae)

    @property
    def max_d0chn(self) -> float:
        return max(self.forward.ipsae_d0chn, self.reverse.ipsae_d0chn)

    @property
    def n_pairs_passing(self) -> int:
        return max(self.forward.n_pairs_passing, self.reverse.n_pairs_passing)


def _directional(
    pae: np.ndarray,
    source_index: np.ndarray,
    target_index: np.ndarray,
    source_chain: str,
    target_chain: str,
    pae_cutoff: float,
    min_d0: float,
) -> DirectionalIpsae:
    """ipSAE aligned on ``source_index`` rows, scoring ``target_index`` columns."""
    n_source, n_target = len(source_index), len(target_index)
    n0_chn = n_source + n_target
    d0_chn = float(compute_d0(n0_chn, min_d0))

    if n_source == 0 or n_target == 0:
        return DirectionalIpsae(
            source_chain=source_chain,
            target_chain=target_chain,
            ipsae=0.0,
            ipsae_d0chn=0.0,
            n0_res=0,
            d0_res=float(compute_d0(0, min_d0)),
            n0_chn=n0_chn,
            d0_chn=d0_chn,
            n_pairs_passing=0,
            best_token=None,
        )

    block = pae[np.ix_(source_index, target_index)]
    # Inclusive, matching ipsae2's `sub <= pae_cutoff`. Verified against
    # ipsae2 0.1.13: an exclusive test disagrees with upstream for every
    # token pair sitting exactly on the cutoff.
    passing = block <= pae_cutoff
    n0 = passing.sum(axis=1)

    # Per-residue d0: one scaling per source token, from its own n0.
    d0_res = compute_d0(n0, min_d0)
    scored_res = np.where(passing, 1.0 / (1.0 + (block / d0_res[:, None]) ** 2), 0.0)
    totals_res = scored_res.sum(axis=1)
    per_token_res = np.where(n0 > 0, totals_res / np.maximum(n0, 1), 0.0)

    # Chain-level d0: one scaling for the whole pair.
    scored_chn = np.where(passing, 1.0 / (1.0 + (block / d0_chn) ** 2), 0.0)
    totals_chn = scored_chn.sum(axis=1)
    per_token_chn = np.where(n0 > 0, totals_chn / np.maximum(n0, 1), 0.0)

    best = int(np.argmax(per_token_res))
    has_any = bool(passing.any())
    return DirectionalIpsae(
        source_chain=source_chain,
        target_chain=target_chain,
        ipsae=float(per_token_res[best]),
        ipsae_d0chn=float(per_token_chn.max()),
        n0_res=int(n0[best]),
        d0_res=float(d0_res[best]),
        n0_chn=n0_chn,
        d0_chn=d0_chn,
        n_pairs_passing=int(passing.sum()),
        best_token=best if has_any else None,
    )


def compute_ipsae(
    pae: np.ndarray,
    token_chain_ids: list[str] | tuple[str, ...],
    chain_a: str,
    chain_b: str,
    *,
    pae_cutoff: float = 10.0,
    min_d0: float = DEFAULT_MIN_D0,
) -> IpsaePair:
    """ipSAE in both directions for one chain pair.

    ``pae[i][j]`` is the error in token *j* given alignment on token *i*, so the
    A→B direction reads rows of A against columns of B.

    Returns zeros — never ``NaN`` — when no token pair passes the cutoff, which
    is the honest reading: nothing about the interface is confident.
    """
    if pae_cutoff <= 0:
        raise InvalidInputError(f"pae_cutoff must be positive, got {pae_cutoff}")
    if min_d0 <= 0:
        raise InvalidInputError(f"min_d0 must be positive, got {min_d0}")
    if chain_a == chain_b:
        raise InvalidInputError(f"ipSAE needs two different chains, got {chain_a!r} twice")

    chains = np.asarray(token_chain_ids, dtype=object)
    if pae.shape[0] != len(chains):
        raise InvalidInputError(
            f"PAE is {pae.shape[0]}x{pae.shape[1]} but there are {len(chains)} tokens"
        )
    index_a = np.flatnonzero(chains == chain_a)
    index_b = np.flatnonzero(chains == chain_b)
    for chain_id, index in ((chain_a, index_a), (chain_b, index_b)):
        if index.size == 0:
            raise InvalidInputError(
                f"chain {chain_id!r} has no tokens; present: {sorted(set(chains.tolist()))}",
                chain=chain_id,
            )

    return IpsaePair(
        chains=(chain_a, chain_b),
        forward=_directional(pae, index_a, index_b, chain_a, chain_b, pae_cutoff, min_d0),
        reverse=_directional(pae, index_b, index_a, chain_b, chain_a, pae_cutoff, min_d0),
        pae_cutoff=pae_cutoff,
        min_d0=min_d0,
    )
