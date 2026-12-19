"""Physical interface measurements, and an explicit line around what cannot be measured.

The scores above this module are all predictions *about* a model. These are
measurements *of* it, which is what makes them able to contradict a confident
PAE.

**Buried surface area** uses Shrake–Rupley: each atom's sphere, expanded by a
1.4 Å probe, is sampled on a quasi-uniform point set and the fraction of points
not inside another atom's expanded sphere is its accessible area. It is a
numerical quadrature with a known convergence, not a proxy — an isolated atom
returns ``4πr²`` to within the sampling error, which the tests check. The point
count is recorded, because the answer depends on it.

``buried_area_A2`` is the total area lost by both partners on binding,
``SASA(A) + SASA(B) - SASA(AB)``. The number usually quoted as "interface area"
is half of that, and is reported separately rather than left to the reader to
guess which convention was used.

**Clashes** are heavy-atom pairs closer than a fraction of their van der Waals
sum. Interchain disulfides are real bonds, not clashes, so SG–SG pairs inside
bonding distance are excluded; so is any pair closer than a covalent bond would
be between atoms that are plausibly bonded across chains.

**Hydrogen bonds are not computed.** A real hydrogen bond needs donor–hydrogen–
acceptor geometry, and AF3 writes no hydrogens. A heavy-atom N/O distance count
is a different quantity, so it is reported under its own name,
``n_polar_contacts``, and ``n_hbonds`` is left unavailable with that reason.
Reporting the proxy as a hydrogen-bond count would make an interface look
better characterised than it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import InvalidInputError
from ..structure.cif import Residue, Structure

PROBE_RADIUS = 1.4
DEFAULT_SASA_POINTS = 960
_NEIGHBOUR_BLOCK = 64
"""Neighbours tested per vectorised comparison inside Shrake-Rupley."""
CLASH_OVERLAP_FACTOR = 0.63
"""A pair closer than this fraction of their vdW sum counts as clashing."""
DISULFIDE_MAX = 2.5
"""SG–SG within this is a disulfide bond, not a clash."""
COVALENT_MAX = 1.9
"""Below this, two heavy atoms are bonded rather than clashing."""
POLAR_CONTACT_MAX = 3.5
HEAVY_CONTACT_MAX = 5.0


def _sphere_points(count: int) -> np.ndarray:
    """Quasi-uniform points on the unit sphere (Fibonacci spiral)."""
    if count < 1:
        raise InvalidInputError("need at least one sampling point")
    index = np.arange(count, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / count)
    theta = np.pi * (1.0 + 5.0**0.5) * index
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


class _Grid:
    """Uniform-cell neighbour search; avoids an O(N^2) distance matrix."""

    def __init__(self, coords: np.ndarray, cell: float) -> None:
        self.cell = max(cell, 1e-6)
        self.coords = coords
        self.origin = coords.min(axis=0) if len(coords) else np.zeros(3)
        keys = self._keys(coords)
        self.buckets: dict[tuple[int, int, int], list[int]] = {}
        for index, key in enumerate(keys):
            self.buckets.setdefault(key, []).append(index)

    def _keys(self, coords: np.ndarray) -> list[tuple[int, int, int]]:
        scaled = np.floor((coords - self.origin) / self.cell).astype(np.int64)
        return [tuple(row) for row in scaled]

    def neighbours(self, point: np.ndarray) -> np.ndarray:
        base = np.floor((point - self.origin) / self.cell).astype(np.int64)
        found: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    found.extend(self.buckets.get((base[0] + dx, base[1] + dy, base[2] + dz), ()))
        return np.asarray(found, dtype=np.int64)


def shrake_rupley(
    coords: np.ndarray,
    radii: np.ndarray,
    *,
    probe: float = PROBE_RADIUS,
    n_points: int = DEFAULT_SASA_POINTS,
) -> np.ndarray:
    """Per-atom solvent-accessible surface area, in Å².

    Returns an array the length of ``coords``. An isolated atom returns
    ``4π(r + probe)²`` to within the sampling error.
    """
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise InvalidInputError(f"coords must be (N, 3), got {coords.shape}")
    if len(radii) != len(coords):
        raise InvalidInputError("coords and radii have different lengths")
    if len(coords) == 0:
        return np.zeros(0, dtype=np.float64)

    expanded = radii + probe
    sphere = _sphere_points(n_points)
    grid = _Grid(coords, cell=2.0 * float(expanded.max()))
    areas = np.zeros(len(coords), dtype=np.float64)
    unit_area = 4.0 * np.pi / n_points

    for index in range(len(coords)):
        radius = expanded[index]
        candidates = grid.neighbours(coords[index])
        candidates = candidates[candidates != index]
        if candidates.size:
            offsets = coords[candidates] - coords[index]
            distances = np.sqrt((offsets**2).sum(axis=1))
            close = candidates[distances < radius + expanded[candidates]]
        else:
            close = candidates

        if close.size == 0:
            areas[index] = unit_area * n_points * radius**2
            continue

        test = coords[index] + radius * sphere
        neighbour_coords = coords[close]
        neighbour_radii2 = expanded[close] ** 2
        buried = np.zeros(n_points, dtype=bool)
        # Neighbours are tested in blocks: one vectorised comparison per block
        # rather than per neighbour (which made numpy call overhead dominate),
        # while still stopping early once every point is buried.
        for start in range(0, len(close), _NEIGHBOUR_BLOCK):
            stop = min(start + _NEIGHBOUR_BLOCK, len(close))
            deltas = test[:, None, :] - neighbour_coords[None, start:stop, :]
            buried |= ((deltas**2).sum(axis=2) < neighbour_radii2[None, start:stop]).any(axis=1)
            if buried.all():
                break
        areas[index] = unit_area * int((~buried).sum()) * radius**2
    return areas


@dataclass(frozen=True, slots=True)
class InterfacePhysics:
    """What was measured about one interface, and what could not be."""

    chains: tuple[str, str]
    buried_area_A2: float
    """SASA(A) + SASA(B) - SASA(AB): area lost by both partners together."""
    interface_area_A2: float
    """Half of the above — the convention usually quoted as "interface area"."""
    n_contacts: int
    """Interchain heavy-atom pairs within 5 Å."""
    n_contact_residues_a: int
    n_contact_residues_b: int
    n_clashes: int
    n_polar_contacts: int
    """Interchain N/O pairs within 3.5 Å. NOT a hydrogen-bond count."""
    n_disulfides: int
    sasa_points: int
    n_sasa_atoms: int = 0
    """Atom-evaluations Shrake-Rupley performed, after probe-horizon pruning.

    Each side needs a bound and an unbound call, so the naive calculation costs
    about ``3 * n_pair_atoms``; this counts what pruning reduced that to."""
    n_pair_atoms: int = 0
    """Atoms in the two chains together, i.e. what a naive calculation costs."""
    sasa_skipped_no_contact: bool = False
    """True when the chains are far enough apart that BSA is exactly zero."""
    unavailable: tuple[str, ...] = ()
    """Metrics not computed here, each with its reason."""


def _influence_radius(radii: np.ndarray, probe: float) -> float:
    """Farthest distance at which one atom can still occlude another.

    Atom *j* can bury a test point on atom *i*'s expanded sphere only when
    ``d(i, j) < (r_i + probe) + (r_j + probe)``. The largest such distance in a
    set bounds every interaction in it.
    """
    return float(2.0 * (radii.max() + probe)) if radii.size else 0.0


def _cell_buckets(keys: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(index)
    return {key: np.asarray(value, dtype=np.int64) for key, value in buckets.items()}


def _grid_pair_blocks(coords_a: np.ndarray, coords_b: np.ndarray, cutoff: float):
    """Yield ``(rows, columns, distances)`` for A-B pairs that may be within `cutoff`.

    Only pairs inside the 27-cell neighbourhood are produced; a pair further
    apart than one cell cannot be within the cutoff, so nothing within it is
    missed. Callers still apply their own exact distance tests to each block.
    """
    if not len(coords_a) or not len(coords_b):
        return
    cell = max(cutoff, 1e-6)
    origin = np.minimum(coords_a.min(axis=0), coords_b.min(axis=0))
    keys_a = np.floor((coords_a - origin) / cell).astype(np.int64)
    keys_b = np.floor((coords_b - origin) / cell).astype(np.int64)
    pool = _cell_buckets(keys_b)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    for key, rows in _cell_buckets(keys_a).items():
        candidates = [
            pool[neighbour]
            for neighbour in ((key[0] + dx, key[1] + dy, key[2] + dz) for dx, dy, dz in offsets)
            if neighbour in pool
        ]
        if not candidates:
            continue
        columns = np.concatenate(candidates)
        deltas = coords_a[rows][:, None, :] - coords_b[columns][None, :, :]
        yield rows, columns, np.sqrt((deltas**2).sum(axis=2))


def _pairs_within(
    coords_a: np.ndarray,
    radii_a: np.ndarray,
    coords_b: np.ndarray,
    radii_b: np.ndarray,
    probe: float,
) -> np.ndarray:
    """Mask over A: atoms whose SASA any atom of B could change.

    The decision is the exact per-pair test ``d < r_i + r_j + 2*probe``. What
    the grid changes is only which pairs are worth testing: with cells the size
    of the largest possible interaction, a pair outside the 27-cell
    neighbourhood cannot satisfy it, so skipping those loses nothing. For two
    chains of a few thousand atoms this is roughly twenty times less arithmetic
    than comparing every pair.
    """
    affected = np.zeros(len(coords_a), dtype=bool)
    if not len(coords_a) or not len(coords_b):
        return affected

    horizon = (float(radii_a.max()) + probe) + (float(radii_b.max()) + probe)
    cell = max(horizon, 1e-6)
    origin = np.minimum(coords_a.min(axis=0), coords_b.min(axis=0))
    keys_a = np.floor((coords_a - origin) / cell).astype(np.int64)
    keys_b = np.floor((coords_b - origin) / cell).astype(np.int64)

    pool = _cell_buckets(keys_b)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    for key, rows in _cell_buckets(keys_a).items():
        candidates = [
            pool[neighbour]
            for neighbour in ((key[0] + dx, key[1] + dy, key[2] + dz) for dx, dy, dz in offsets)
            if neighbour in pool
        ]
        if not candidates:
            continue
        columns = np.concatenate(candidates)
        deltas = coords_a[rows][:, None, :] - coords_b[columns][None, :, :]
        distances = np.sqrt((deltas**2).sum(axis=2))
        threshold = (radii_a[rows][:, None] + probe) + (radii_b[columns][None, :] + probe)
        affected[rows] = (distances < threshold).any(axis=1)
    return affected


def _occluders(
    target_coords: np.ndarray,
    target_radii: np.ndarray,
    pool_coords: np.ndarray,
    pool_radii: np.ndarray,
    probe: float,
) -> np.ndarray:
    """Mask over the pool: every atom that could occlude any target atom."""
    return _pairs_within(pool_coords, pool_radii, target_coords, target_radii, probe)


def _subset_sasa(
    coords: np.ndarray,
    radii: np.ndarray,
    target: np.ndarray,
    context: np.ndarray,
    *,
    probe: float,
    n_points: int,
) -> float:
    """Total SASA of ``target`` atoms, computed inside ``context``.

    ``context`` must contain ``target`` and every atom that could occlude one,
    which is what makes this exactly equal to the full-system answer: an atom's
    accessible-point count depends on nothing else.
    """
    if not target.any():
        return 0.0
    keep = np.flatnonzero(context)
    areas = shrake_rupley(coords[keep], radii[keep], probe=probe, n_points=n_points)
    wanted = target[keep]
    return float(areas[wanted].sum())


def buried_area(
    coords_a: np.ndarray,
    radii_a: np.ndarray,
    coords_b: np.ndarray,
    radii_b: np.ndarray,
    *,
    probe: float = PROBE_RADIUS,
    n_points: int = DEFAULT_SASA_POINTS,
) -> tuple[float, int]:
    """``SASA(A) + SASA(B) - SASA(AB)``, computed only where it can be nonzero.

    Returns the buried area and the number of atom-evaluations Shrake-Rupley
    performed (each side needs a bound and an unbound pass, so the unpruned
    cost is about ``3 * (len(A) + len(B))``).

    Two exact short-cuts, neither an approximation:

    * An atom of A whose nearest B atom is beyond ``r_i + r_j + 2*probe``
      has the same accessible surface bound and unbound, so it cancels out of
      the difference. Chains with no such pair at all bury exactly zero and
      need no SASA call whatsoever.
    * For the atoms that do change, SASA is evaluated inside a context holding
      them and all their occluders. An atom's accessible-point count depends
      only on atoms that can reach it, so restricting the context changes
      nothing about the atoms being read.
    """
    affected_a = _pairs_within(coords_a, radii_a, coords_b, radii_b, probe)
    affected_b = _pairs_within(coords_b, radii_b, coords_a, radii_a, probe)
    if not affected_a.any() and not affected_b.any():
        return 0.0, 0

    coords_all = np.concatenate([coords_a, coords_b])
    radii_all = np.concatenate([radii_a, radii_b])
    n_a = len(coords_a)
    in_a = np.zeros(len(coords_all), dtype=bool)
    in_a[:n_a] = True

    total = 0.0
    evaluated = 0
    for affected, own_mask in ((affected_a, in_a), (affected_b, ~in_a)):
        if not affected.any():
            continue
        target = np.zeros(len(coords_all), dtype=bool)
        target[np.flatnonzero(own_mask)[np.flatnonzero(affected)]] = True

        target_coords = coords_all[target]
        target_radii = radii_all[target]

        # Unbound: the atom's own chain only. Bound: both chains.
        own = np.flatnonzero(own_mask)
        occluders_own = np.zeros(len(coords_all), dtype=bool)
        occluders_own[own] = _occluders(
            target_coords, target_radii, coords_all[own], radii_all[own], probe
        )
        context_unbound = target | occluders_own

        occluders_all = _occluders(target_coords, target_radii, coords_all, radii_all, probe)
        context_bound = target | occluders_all

        unbound = _subset_sasa(
            coords_all, radii_all, target, context_unbound, probe=probe, n_points=n_points
        )
        bound = _subset_sasa(
            coords_all, radii_all, target, context_bound, probe=probe, n_points=n_points
        )
        total += unbound - bound
        evaluated += int(context_unbound.sum()) + int(context_bound.sum())

    return total, evaluated


def _elements_are(structure: Structure, indices: np.ndarray, symbols: set[str]) -> np.ndarray:
    return np.array([str(structure.elements[i]).upper() in symbols for i in indices], dtype=bool)


def interface_physics(
    structure: Structure,
    chain_a: str,
    chain_b: str,
    *,
    contact_angstrom: float = HEAVY_CONTACT_MAX,
    sasa_points: int = DEFAULT_SASA_POINTS,
    max_atoms: int = 20000,
    compute_sasa: bool = True,
) -> InterfacePhysics:
    """Measure one interface.

    Args:
        max_atoms: Above this, buried area is reported as unavailable rather
            than left to run for minutes. Raise it deliberately.
        compute_sasa: Set false to skip the area calculation entirely.
    """
    mask_a = structure.atom_mask(chain_a)
    mask_b = structure.atom_mask(chain_b)
    if not mask_a.any() or not mask_b.any():
        missing = chain_a if not mask_a.any() else chain_b
        raise InvalidInputError(
            f"chain {missing!r} has no atoms; present: {list(structure.chains)}",
            chain=missing,
        )

    index_a = np.flatnonzero(mask_a)
    index_b = np.flatnonzero(mask_b)
    coords_a = structure.coords[index_a]
    coords_b = structure.coords[index_b]

    # Contacts, clashes and polar pairs all live inside a few Angstrom, so one
    # grid pass over that radius finds every pair any of them can involve. The
    # exact tests are then applied per block; a full N x M distance matrix for
    # two chains of this size would cost over a hundred megabytes and most of
    # the runtime for pairs that are nowhere near each other.
    search = max(
        contact_angstrom,
        POLAR_CONTACT_MAX,
        DISULFIDE_MAX,
        CLASH_OVERLAP_FACTOR * 2 * float(structure.vdw_radii.max()),
    )

    radii_a = structure.vdw_radii[index_a]
    radii_b = structure.vdw_radii[index_b]
    names_a = np.array([str(structure.atom_names[i]) for i in index_a], dtype=object)
    names_b = np.array([str(structure.atom_names[j]) for j in index_b], dtype=object)
    polar = {"N", "O"}
    polar_a = _elements_are(structure, index_a, polar)
    polar_b = _elements_are(structure, index_b, polar)

    n_contacts = 0
    n_clashes = 0
    n_polar = 0
    n_disulfides = 0
    contact_rows: set[int] = set()
    contact_columns: set[int] = set()

    for rows, columns, distances in _grid_pair_blocks(coords_a, coords_b, search):
        in_contact = distances <= contact_angstrom
        n_contacts += int(in_contact.sum())
        if in_contact.any():
            contact_rows.update(rows[in_contact.any(axis=1)].tolist())
            contact_columns.update(columns[in_contact.any(axis=0)].tolist())

        sg_pair = (names_a[rows] == "SG")[:, None] & (names_b[columns] == "SG")[None, :]
        disulfide = sg_pair & (distances <= DISULFIDE_MAX)
        n_disulfides += int(disulfide.sum())

        vdw_sum = radii_a[rows][:, None] + radii_b[columns][None, :]
        clashing = distances < CLASH_OVERLAP_FACTOR * vdw_sum
        # Genuine bonds are not clashes: an interchain disulfide is a bond, and
        # so is anything at covalent distance between atoms that can bond.
        bonded = disulfide | (sg_pair & (distances < COVALENT_MAX))
        n_clashes += int((clashing & ~bonded).sum())

        polar_pairs = (
            polar_a[rows][:, None] & polar_b[columns][None, :] & (distances <= POLAR_CONTACT_MAX)
        )
        n_polar += int(polar_pairs.sum())

    contact_residues_a = {
        (str(structure.chain_ids[index_a[i]]), int(structure.res_ids[index_a[i]]))
        for i in contact_rows
    }
    contact_residues_b = {
        (str(structure.chain_ids[index_b[j]]), int(structure.res_ids[index_b[j]]))
        for j in contact_columns
    }

    unavailable = [
        "n_hbonds: hydrogen bonds need donor-H-acceptor geometry and AF3 writes no "
        "hydrogens; n_polar_contacts reports heavy-atom N/O pairs within "
        f"{POLAR_CONTACT_MAX} A instead"
    ]

    buried = interface = 0.0
    n_atoms = len(index_a) + len(index_b)
    evaluated = 0
    skipped_no_contact = False
    if not compute_sasa:
        unavailable.append("buried_area_A2: SASA was not requested")
    elif n_atoms > max_atoms:
        unavailable.append(
            f"buried_area_A2: {n_atoms} atoms in this pair exceeds max_atoms={max_atoms}; "
            f"raise it to compute the area"
        )
    else:
        buried, evaluated = buried_area(coords_a, radii_a, coords_b, radii_b, n_points=sasa_points)
        interface = buried / 2.0
        skipped_no_contact = evaluated == 0

    return InterfacePhysics(
        chains=(chain_a, chain_b),
        buried_area_A2=round(buried, 2),
        interface_area_A2=round(interface, 2),
        n_contacts=n_contacts,
        n_contact_residues_a=len(contact_residues_a),
        n_contact_residues_b=len(contact_residues_b),
        n_clashes=n_clashes,
        n_polar_contacts=n_polar,
        n_disulfides=n_disulfides,
        sasa_points=sasa_points,
        n_sasa_atoms=evaluated,
        n_pair_atoms=n_atoms,
        sasa_skipped_no_contact=skipped_no_contact,
        unavailable=tuple(unavailable),
    )


def contact_map(
    structure: Structure,
    residues_a: list[Residue],
    residues_b: list[Residue],
    *,
    cutoff: float = 8.0,
) -> tuple[np.ndarray, list[Residue], list[Residue], list[Residue]]:
    """Boolean Cβ-contact map between two residue lists.

    Glycine has no Cβ, so its Cα stands in. Returns the map, the residues kept
    for each side, and the residues that had neither atom — reported, never
    silently treated as non-contacting.
    """
    coords_a, kept_a = structure.contact_atoms(residues_a)
    coords_b, kept_b = structure.contact_atoms(residues_b)
    dropped = structure.residues_without_representative(list(residues_a) + list(residues_b))
    if not len(kept_a) or not len(kept_b):
        return np.zeros((len(kept_a), len(kept_b)), dtype=bool), kept_a, kept_b, dropped
    deltas = coords_a[:, None, :] - coords_b[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=2))
    # Strict, matching AFM-LIS's `distmat < distance_threshold`.
    return distances < cutoff, kept_a, kept_b, dropped
