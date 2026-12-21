"""Cross-model agreement about *which residues touch which*.

The multi-seed gate in :mod:`cofold_agent.agents.gates` already asks whether
independent seeds agree on the interface, by Jaccard overlap of the interface
*residue sets*. That misses a specific and common failure: two models can use
the same residues on both sides and still pair them differently — the same
helix docked one turn along, the same groove entered from the other end. Set
overlap calls that perfect agreement.

Contact persistence asks the finer question. It is the mean, over every
inter-chain residue *pair* seen in any model, of the fraction of models in
which that pair is in contact. A reproducible interface approaches 1.0; an
interface whose register wanders is well below it even when the residue sets
are identical.

The definition is AlphaORACLE's ``avg_n_models``
(https://github.com/anjali-nelliat/AlphaORACLE, ``utils/analyze_contacts.py``),
where it is one of only two structural features its classifier consumes. This
is a reimplementation in numpy against the structures already parsed here, not
a wrapper: the upstream code reads ``ranked_*.pdb`` with Biopython and hardcodes
chains B and C. A guarded test cross-checks the two implementations agree.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ..structure.cif import Structure
from .physics import _grid_pair_blocks

DEFAULT_CONTACT_ANGSTROM = 8.0
"""AlphaORACLE's cutoff: any atom pair within 8 A makes a residue contact."""


@dataclass(frozen=True, slots=True)
class ContactPersistence:
    """How reproducible an interface's residue pairings are across models."""

    persistence: float
    """Mean over unique contacts of the fraction of models containing them."""
    n_unique_contacts: int
    """Contacts seen in at least one model: the union, not the intersection."""
    n_models: int
    n_core_contacts: int
    """Contacts present in *every* model."""
    available: bool = True
    reason: str = ""

    @property
    def core_fraction(self) -> float:
        """Share of the union present in every model."""
        if not self.n_unique_contacts:
            return 0.0
        return self.n_core_contacts / self.n_unique_contacts


def residue_contacts(
    structure: Structure,
    chain_a: str,
    chain_b: str,
    *,
    cutoff: float = DEFAULT_CONTACT_ANGSTROM,
) -> set[tuple[int, int]]:
    """Inter-chain residue pairs with any atom pair within ``cutoff``.

    The test is ``<=``, matching the KD-tree search AlphaORACLE uses, where
    ``radius`` is inclusive. Elsewhere in this package contact tests are strict;
    the difference only matters for pairs sitting exactly on the cutoff, and
    matching the reference this metric is defined by matters more than internal
    consistency with a different metric's convention.
    """
    mask_a = np.asarray(structure.chain_ids) == chain_a
    mask_b = np.asarray(structure.chain_ids) == chain_b
    if not mask_a.any() or not mask_b.any():
        return set()

    coords = np.asarray(structure.coords, dtype=np.float64)
    res_ids = np.asarray(structure.res_ids)
    index_a = np.flatnonzero(mask_a)
    index_b = np.flatnonzero(mask_b)
    coords_a, coords_b = coords[index_a], coords[index_b]
    residues_a, residues_b = res_ids[index_a], res_ids[index_b]

    contacts: set[tuple[int, int]] = set()
    for rows, columns, distances in _grid_pair_blocks(coords_a, coords_b, cutoff):
        close = distances <= cutoff
        if not close.any():
            continue
        hit_rows, hit_columns = np.nonzero(close)
        pairs = zip(
            residues_a[rows[hit_rows]].tolist(),
            residues_b[columns[hit_columns]].tolist(),
            strict=True,
        )
        contacts.update(pairs)
    return contacts


def contact_persistence(
    structures: Sequence[Structure],
    chain_a: str,
    chain_b: str,
    *,
    cutoff: float = DEFAULT_CONTACT_ANGSTROM,
) -> ContactPersistence:
    """AlphaORACLE's ``avg_n_models`` over the given models.

    One model is not an error but it is not evidence either: with a single
    structure every contact is present in every model and the metric is 1.0 by
    construction, so it is reported as unavailable rather than as agreement.
    """
    models = list(structures)
    if len(models) < 2:
        return ContactPersistence(
            persistence=0.0,
            n_unique_contacts=0,
            n_models=len(models),
            n_core_contacts=0,
            available=False,
            reason=(
                "contact persistence compares models; with "
                f"{len(models)} there is nothing to compare"
            ),
        )

    counts: dict[tuple[int, int], int] = {}
    for structure in models:
        for contact in residue_contacts(structure, chain_a, chain_b, cutoff=cutoff):
            counts[contact] = counts.get(contact, 0) + 1

    if not counts:
        return ContactPersistence(
            persistence=0.0,
            n_unique_contacts=0,
            n_models=len(models),
            n_core_contacts=0,
            available=True,
            reason="no inter-chain contacts in any model",
        )

    total = sum(counts.values()) / len(models)
    return ContactPersistence(
        persistence=total / len(counts),
        n_unique_contacts=len(counts),
        n_models=len(models),
        n_core_contacts=sum(1 for n in counts.values() if n == len(models)),
    )


def persistence_from_contact_sets(
    contact_sets: Iterable[set[tuple[int, int]]],
) -> float:
    """The metric from pre-computed contact sets. Mostly for cross-checking."""
    sets = list(contact_sets)
    if not sets:
        return 0.0
    counts: dict[tuple[int, int], int] = {}
    for contacts in sets:
        for contact in contacts:
            counts[contact] = counts.get(contact, 0) + 1
    if not counts:
        return 0.0
    return (sum(counts.values()) / len(sets)) / len(counts)
