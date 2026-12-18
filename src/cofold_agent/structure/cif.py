"""mmCIF reading, and the token bookkeeping AF3's confidences need.

Only the ``_atom_site`` loop is read, into parallel numpy arrays. That is all
the scoring needs, it avoids a heavyweight dependency on the critical path, and
it keeps the whole suite runnable with nothing installed.

**Residue representative atoms.** Contact definitions in the interface
literature are stated on Cβ. Glycine has none, so its Cα stands in — the
standard convention, and the one place a silent ``None`` would quietly shrink
every interface that happens to involve a glycine. A residue with neither is
reported, never treated as non-contacting.

**Tokens.** AF3's confidence arrays are indexed by *token*, not residue: a
polymer residue is one token, but a ligand or a modified residue contributes one
token *per atom*. :meth:`Structure.map_tokens` turns ``token_chain_ids`` and
``token_res_ids`` into one representative atom per token, taking atoms in file
order when several tokens share a residue. Scoring that assumed one token per
residue would mis-index the PAE matrix for any complex containing a ligand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import InvalidInputError, NotFoundError

ATOM_SITE = "_atom_site."

# Van der Waals radii (Angstrom), Bondi 1964 with the usual later refinements.
# Used for SASA and for the clash test; both record which set they used.
VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
    "MG": 1.73,
    "ZN": 1.39,
    "FE": 2.00,
    "CA": 2.31,
    "NA": 2.27,
    "K": 2.75,
    "MN": 2.05,
    "CU": 1.40,
    "CO": 2.00,
    "NI": 1.63,
    "B": 1.92,
}
DEFAULT_VDW = 1.70

STANDARD_AA = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)
NUCLEOTIDES = frozenset("A C G U DA DC DG DT".split())
WATER = frozenset(("HOH", "WAT", "DOD"))


@dataclass(frozen=True, slots=True)
class Residue:
    """One residue (or one ligand/ion group), as a span of the atom arrays."""

    chain_id: str
    res_id: int
    res_name: str
    start: int
    stop: int
    """Half-open atom index range."""

    @property
    def n_atoms(self) -> int:
        return self.stop - self.start

    @property
    def is_amino_acid(self) -> bool:
        return self.res_name in STANDARD_AA

    @property
    def is_nucleotide(self) -> bool:
        return self.res_name in NUCLEOTIDES

    @property
    def is_polymer(self) -> bool:
        return self.is_amino_acid or self.is_nucleotide

    @property
    def key(self) -> tuple[str, int]:
        return (self.chain_id, self.res_id)


class Structure:
    """Atoms of one model, in parallel arrays."""

    __slots__ = (
        "coords",
        "chain_ids",
        "res_ids",
        "res_names",
        "atom_names",
        "elements",
        "b_factors",
        "_residues",
        "_by_key",
        "_vdw",
        "source",
    )

    def __init__(
        self,
        coords: np.ndarray,
        chain_ids: np.ndarray,
        res_ids: np.ndarray,
        res_names: np.ndarray,
        atom_names: np.ndarray,
        elements: np.ndarray,
        b_factors: np.ndarray,
        source: Path | None = None,
    ) -> None:
        self.coords = np.ascontiguousarray(coords, dtype=np.float64)
        self.chain_ids = chain_ids
        self.res_ids = res_ids
        self.res_names = res_names
        self.atom_names = atom_names
        self.elements = elements
        self.b_factors = b_factors
        self.source = source
        self._residues: list[Residue] | None = None
        self._by_key: dict[tuple[str, int], list[Residue]] | None = None
        self._vdw: np.ndarray | None = None

    # ------------------------------------------------------------------ basics
    @property
    def n_atoms(self) -> int:
        return len(self.coords)

    @property
    def chains(self) -> tuple[str, ...]:
        """Chain ids in the order they first appear."""
        return tuple(dict.fromkeys(self.chain_ids.tolist()))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Structure(atoms={self.n_atoms}, chains={len(self.chains)})"

    def atom_mask(self, chain_id: str) -> np.ndarray:
        return self.chain_ids == chain_id

    @property
    def vdw_radii(self) -> np.ndarray:
        if self._vdw is None:
            self._vdw = np.array(
                [VDW_RADII.get(e.upper(), DEFAULT_VDW) for e in self.elements.tolist()],
                dtype=np.float64,
            )
        return self._vdw

    # ---------------------------------------------------------------- residues
    @property
    def residues(self) -> list[Residue]:
        """Residues in file order, grouped by consecutive (chain, res_id)."""
        if self._residues is None:
            found: list[Residue] = []
            start = 0
            chains = self.chain_ids.tolist()
            res_ids = self.res_ids.tolist()
            names = self.res_names.tolist()
            for index in range(1, self.n_atoms + 1):
                boundary = index == self.n_atoms or (
                    chains[index] != chains[start] or res_ids[index] != res_ids[start]
                )
                if boundary:
                    found.append(
                        Residue(
                            chain_id=chains[start],
                            res_id=res_ids[start],
                            res_name=names[start],
                            start=start,
                            stop=index,
                        )
                    )
                    start = index
            self._residues = found
        return self._residues

    def residues_of(self, chain_id: str) -> list[Residue]:
        return [r for r in self.residues if r.chain_id == chain_id]

    def _residue_index(self) -> dict[tuple[str, int], list[Residue]]:
        if self._by_key is None:
            index: dict[tuple[str, int], list[Residue]] = {}
            for residue in self.residues:
                index.setdefault(residue.key, []).append(residue)
            self._by_key = index
        return self._by_key

    def find_atom(self, residue: Residue, name: str) -> int | None:
        """Index of a named atom within a residue, or ``None``."""
        span = self.atom_names[residue.start : residue.stop]
        hits = np.flatnonzero(span == name)
        return int(residue.start + hits[0]) if hits.size else None

    # ----------------------------------------------------- contact representative
    def contact_atom(self, residue: Residue) -> int | None:
        """The atom a Cβ-based contact test should use for this residue.

        Cβ, falling back to Cα for glycine, which has no Cβ. For a non-polymer
        residue (ligand, ion) there is no such convention, so the caller is told
        ``None`` and should use the residue's atoms directly.
        """
        if not residue.is_polymer:
            return None
        beta = self.find_atom(residue, "CB")
        if beta is not None:
            return beta
        alpha = self.find_atom(residue, "CA")
        if alpha is not None:
            return alpha
        return None

    def contact_atoms(self, residues: Sequence[Residue]) -> tuple[np.ndarray, list[Residue]]:
        """Coordinates and residues for which a representative atom exists.

        Residues with neither Cβ nor Cα are dropped from the first two return
        values and are the caller's to report — never silently treated as
        non-contacting.
        """
        indices: list[int] = []
        kept: list[Residue] = []
        for residue in residues:
            atom = self.contact_atom(residue)
            if atom is not None:
                indices.append(atom)
                kept.append(residue)
        if not indices:
            return np.empty((0, 3), dtype=np.float64), []
        return self.coords[indices], kept

    def residue_plddt(self, residue: Residue) -> float | None:
        """Mean pLDDT over a residue's atoms.

        AF3 writes per-atom pLDDT into the mmCIF B-factor column — verified
        identical to the ``atom_plddts`` array of the confidences file — so this
        reads it from the structure alone rather than index-aligning two files,
        which would silently mis-assign if either ever reordered.
        """
        if residue.stop <= residue.start:
            return None
        values = self.b_factors[residue.start : residue.stop]
        return float(values.mean()) if values.size else None

    def residue_plddts(self, residues: Sequence[Residue]) -> dict[tuple[str, int], float]:
        out: dict[tuple[str, int], float] = {}
        for residue in residues:
            value = self.residue_plddt(residue)
            if value is not None:
                out[residue.key] = value
        return out

    def residues_without_representative(self, residues: Sequence[Residue]) -> list[Residue]:
        return [r for r in residues if r.is_polymer and self.contact_atom(r) is None]

    # ------------------------------------------------------------------- tokens
    def map_tokens(
        self, token_chain_ids: Sequence[str], token_res_ids: Sequence[int]
    ) -> np.ndarray:
        """One representative atom index per AF3 token (``-1`` where unmatched).

        A polymer residue is a single token and maps to its Cβ (Cα for glycine).
        A ligand or modified residue contributes one token per atom, so repeated
        ``(chain, res_id)`` pairs consume that residue's atoms in file order.
        """
        if len(token_chain_ids) != len(token_res_ids):
            raise InvalidInputError(
                f"token_chain_ids has {len(token_chain_ids)} entries but token_res_ids has "
                f"{len(token_res_ids)}"
            )
        index = self._residue_index()
        seen: dict[tuple[str, int], int] = {}
        out = np.full(len(token_chain_ids), -1, dtype=np.int64)

        for position, (chain_id, res_id) in enumerate(
            zip(token_chain_ids, token_res_ids, strict=True)
        ):
            key = (str(chain_id), int(res_id))
            residues = index.get(key)
            if not residues:
                continue
            occurrence = seen.get(key, 0)
            seen[key] = occurrence + 1
            residue = residues[0]

            if occurrence == 0 and residue.is_polymer:
                atom = self.contact_atom(residue)
                if atom is not None:
                    out[position] = atom
                continue

            # Atom-level tokens: take this residue's atoms in file order, across
            # however many Residue spans share the key.
            remaining = occurrence
            for candidate in residues:
                if remaining < candidate.n_atoms:
                    out[position] = candidate.start + remaining
                    break
                remaining -= candidate.n_atoms
        return out

    def token_chain_mask(self, token_chain_ids: Sequence[str], chain_id: str) -> np.ndarray:
        return np.array([str(c) == chain_id for c in token_chain_ids], dtype=bool)


# --------------------------------------------------------------------------- parsing


def _split_cif_row(line: str) -> list[str]:
    """Split one mmCIF data row, honouring single and double quotes."""
    fields: list[str] = []
    index = 0
    length = len(line)
    while index < length:
        while index < length and line[index] in " \t":
            index += 1
        if index >= length:
            break
        if line[index] in "'\"":
            quote = line[index]
            index += 1
            start = index
            while index < length and not (
                line[index] == quote and (index + 1 >= length or line[index + 1] in " \t")
            ):
                index += 1
            fields.append(line[start:index])
            index += 1
        else:
            start = index
            while index < length and line[index] not in " \t":
                index += 1
            fields.append(line[start:index])
    return fields


def parse_cif(path: str | Path, *, model: int | None = None) -> Structure:
    """Read the ``_atom_site`` loop of an mmCIF file.

    Args:
        path: The file to read.
        model: Keep only this ``pdbx_PDB_model_num``. Defaults to the first
            model present, so a multi-model file never silently superimposes.

    Hydrogens are kept if present; AF3 does not write them.
    """
    source = Path(path)
    try:
        text = source.read_text()
    except OSError as exc:
        raise NotFoundError(f"cannot read {source}: {exc}", path=str(source)) from None

    columns: list[str] = []
    rows: list[list[str]] = []
    in_header = False
    in_rows = False

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith(ATOM_SITE):
            columns.append(stripped[len(ATOM_SITE) :].split()[0])
            in_header, in_rows = True, False
            continue
        if in_header and not in_rows:
            if not stripped or stripped.startswith("#"):
                continue
            in_rows = True
        if in_rows:
            if not stripped or stripped.startswith(("#", "loop_", "_", "data_")):
                break
            fields = _split_cif_row(line)
            if len(fields) == len(columns):
                rows.append(fields)

    if not columns:
        raise InvalidInputError(f"{source} has no _atom_site loop", path=str(source))
    if not rows:
        raise InvalidInputError(f"{source} has an _atom_site loop but no atoms", path=str(source))

    try:
        position = {name: columns.index(name) for name in ("Cartn_x", "Cartn_y", "Cartn_z")}
    except ValueError:
        raise InvalidInputError(
            f"{source}: _atom_site loop has no coordinates", path=str(source)
        ) from None

    def column(*names: str) -> int | None:
        for name in names:
            if name in columns:
                return columns.index(name)
        return None

    chain_col = column("auth_asym_id", "label_asym_id")
    res_col = column("auth_seq_id", "label_seq_id")
    name_col = column("label_comp_id", "auth_comp_id")
    atom_col = column("label_atom_id", "auth_atom_id")
    element_col = column("type_symbol")
    bfactor_col = column("B_iso_or_equiv")
    model_col = column("pdbx_PDB_model_num")
    group_col = column("group_PDB")

    if chain_col is None or name_col is None or atom_col is None:
        raise InvalidInputError(
            f"{source}: _atom_site loop lacks chain, residue or atom names", path=str(source)
        )

    wanted_model = model
    if wanted_model is None and model_col is not None:
        wanted_model = _to_int(rows[0][model_col], 1)

    coords: list[tuple[float, float, float]] = []
    chain_ids: list[str] = []
    res_ids: list[int] = []
    res_names: list[str] = []
    atom_names: list[str] = []
    elements: list[str] = []
    b_factors: list[float] = []
    fallback_res_id = 0
    previous_label: tuple[str, str] | None = None

    for fields in rows:
        if model_col is not None and _to_int(fields[model_col], 1) != wanted_model:
            continue
        if group_col is not None and fields[group_col] not in ("ATOM", "HETATM"):
            continue
        residue_name = fields[name_col]
        if residue_name in WATER:
            continue
        try:
            xyz = (
                float(fields[position["Cartn_x"]]),
                float(fields[position["Cartn_y"]]),
                float(fields[position["Cartn_z"]]),
            )
        except ValueError:
            continue

        chain = fields[chain_col]
        raw_res = fields[res_col] if res_col is not None else "."
        res_id = _to_int(raw_res, None)
        if res_id is None:
            # Ligands often carry "." as label_seq_id; number them sequentially
            # so each group still gets a distinct residue key.
            marker = (chain, residue_name)
            if marker != previous_label:
                fallback_res_id += 1
                previous_label = marker
            res_id = fallback_res_id

        coords.append(xyz)
        chain_ids.append(chain)
        res_ids.append(res_id)
        res_names.append(residue_name)
        atom_names.append(fields[atom_col])
        elements.append(
            fields[element_col] if element_col is not None else _element_from_name(fields[atom_col])
        )
        b_factors.append(_to_float(fields[bfactor_col], 0.0) if bfactor_col is not None else 0.0)

    if not coords:
        raise InvalidInputError(
            f"{source}: no atoms left after filtering (model={wanted_model})", path=str(source)
        )

    return Structure(
        coords=np.array(coords, dtype=np.float64),
        chain_ids=np.array(chain_ids, dtype=object),
        res_ids=np.array(res_ids, dtype=np.int64),
        res_names=np.array(res_names, dtype=object),
        atom_names=np.array(atom_names, dtype=object),
        elements=np.array(elements, dtype=object),
        b_factors=np.array(b_factors, dtype=np.float64),
        source=source,
    )


def _to_int(text: str, default: int | None) -> int | None:
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


def _to_float(text: str, default: float) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _element_from_name(atom_name: str) -> str:
    for char in atom_name:
        if char.isalpha():
            return char.upper()
    return "C"
