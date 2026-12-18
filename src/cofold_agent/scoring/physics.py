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
        for position in range(len(close)):
            delta = test - neighbour_coords[position]
            buried |= (delta**2).sum(axis=1) < neighbour_radii2[position]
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
    unavailable: tuple[str, ...] = ()
    """Metrics not computed here, each with its reason."""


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

    # Interchain heavy-atom distances. Chains are a few thousand atoms each, so
    # one blocked distance computation is affordable and exact.
    deltas = coords_a[:, None, :] - coords_b[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=2))

    in_contact = distances <= contact_angstrom
    n_contacts = int(in_contact.sum())
    contact_residues_a = {
        (str(structure.chain_ids[i]), int(structure.res_ids[i]))
        for i in index_a[in_contact.any(axis=1)]
    }
    contact_residues_b = {
        (str(structure.chain_ids[j]), int(structure.res_ids[j]))
        for j in index_b[in_contact.any(axis=0)]
    }

    # Disulfides: SG-SG inside bonding distance is a bond, not a clash.
    sulphur_a = np.array([str(structure.atom_names[i]) == "SG" for i in index_a], dtype=bool)
    sulphur_b = np.array([str(structure.atom_names[j]) == "SG" for j in index_b], dtype=bool)
    sg_pair = sulphur_a[:, None] & sulphur_b[None, :]
    disulfide = sg_pair & (distances <= DISULFIDE_MAX)
    n_disulfides = int(disulfide.sum())

    radii_a = structure.vdw_radii[index_a]
    radii_b = structure.vdw_radii[index_b]
    vdw_sum = radii_a[:, None] + radii_b[None, :]
    clashing = distances < CLASH_OVERLAP_FACTOR * vdw_sum
    # Exclude genuine bonds: disulfides, and anything at covalent distance.
    bonded = disulfide | (distances < COVALENT_MAX) & sg_pair
    clashing &= ~bonded
    n_clashes = int(clashing.sum())

    polar = {"N", "O"}
    polar_a = _elements_are(structure, index_a, polar)
    polar_b = _elements_are(structure, index_b, polar)
    polar_pairs = polar_a[:, None] & polar_b[None, :] & (distances <= POLAR_CONTACT_MAX)
    n_polar = int(polar_pairs.sum())

    unavailable = [
        "n_hbonds: hydrogen bonds need donor-H-acceptor geometry and AF3 writes no "
        "hydrogens; n_polar_contacts reports heavy-atom N/O pairs within "
        f"{POLAR_CONTACT_MAX} A instead"
    ]

    buried = interface = 0.0
    n_atoms = len(index_a) + len(index_b)
    if not compute_sasa:
        unavailable.append("buried_area_A2: SASA was not requested")
    elif n_atoms > max_atoms:
        unavailable.append(
            f"buried_area_A2: {n_atoms} atoms in this pair exceeds max_atoms={max_atoms}; "
            f"raise it to compute the area"
        )
    else:
        radii_pair = np.concatenate([radii_a, radii_b])
        coords_pair = np.concatenate([coords_a, coords_b])
        sasa_a = shrake_rupley(coords_a, radii_a, n_points=sasa_points).sum()
        sasa_b = shrake_rupley(coords_b, radii_b, n_points=sasa_points).sum()
        sasa_ab = shrake_rupley(coords_pair, radii_pair, n_points=sasa_points).sum()
        buried = float(sasa_a + sasa_b - sasa_ab)
        interface = buried / 2.0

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
    return distances <= cutoff, kept_a, kept_b, dropped
