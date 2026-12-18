"""AF3's own view of an MSA row, mirrored so our checks match its behaviour.

When AlphaFold 3 turns an a3m row into features
(``data/msa_features.py::extract_msa_features``) it keeps only match columns —
lowercase insertions become deletion counts — and maps each residue letter to a
numeric id. Several letters share an id:

===========  ======================================
``B``        same id as ``D`` (Asx)
``Z``        same id as ``E`` (Glx)
``U``        same id as ``C`` (selenocysteine)
``J``, ``O`` same id as ``X`` (unknown)
===========  ======================================

and for nucleic chains every letter other than the four bases collapses onto the
unknown-nucleotide id.

That matters because ``model/msa_pairing.py::deduplicate_unpaired_sequences``
hashes those encoded rows. Two rows differing only at a ``B``/``D`` position are
**one row** to AF3. Comparing the letters instead would miss such a duplicate,
AF3 would drop it from that chain alone, and every row below it would shift —
the exact asymmetry :mod:`cofold_agent.msa.rowalign` exists to prevent.

So equality against AF3 is always tested on :func:`canonical_projection`, never
on raw text and never on the letter projection. Statistics we compute for
ourselves (Neff, coverage) deliberately keep the letters: they are descriptions
of the alignment, not predictions of what AF3 will do with it.

Mirrored from AlphaFold 3 3.0.1. If a future release changes these maps, the
copy here goes stale: :func:`check_against_af3` re-derives them from an
installed AF3 when there is one, and the test suite uses it when available.
"""

from __future__ import annotations

from ..errors import InvalidInputError
from ..types import ChainKind

# Mirrors _PROTEIN_TO_ID in alphafold3/data/msa_features.py.
PROTEIN_TO_ID: dict[str, int] = {
    "A": 0,
    "B": 3,
    "C": 4,
    "D": 3,
    "E": 6,
    "F": 13,
    "G": 7,
    "H": 8,
    "I": 9,
    "J": 20,
    "K": 11,
    "L": 10,
    "M": 12,
    "N": 2,
    "O": 20,
    "P": 14,
    "Q": 5,
    "R": 1,
    "S": 15,
    "T": 16,
    "U": 4,
    "V": 19,
    "W": 17,
    "X": 20,
    "Y": 18,
    "Z": 6,
    "-": 21,
}

_UNKNOWN_NUCLEIC = 30

# Mirrors _RNA_TO_ID: every A-Z collapses to the unknown id, then the four
# bases and the gap are given their own.
RNA_TO_ID: dict[str, int] = {
    **{chr(code): _UNKNOWN_NUCLEIC for code in range(ord("A"), ord("Z") + 1)},
    "-": 21,
    "A": 22,
    "G": 23,
    "C": 24,
    "U": 25,
}

DNA_TO_ID: dict[str, int] = {
    **{chr(code): _UNKNOWN_NUCLEIC for code in range(ord("A"), ord("Z") + 1)},
    "-": 21,
    "A": 26,
    "G": 27,
    "C": 28,
    "T": 29,
}

_MAPS: dict[ChainKind, dict[str, int]] = {
    ChainKind.PROTEIN: PROTEIN_TO_ID,
    ChainKind.RNA: RNA_TO_ID,
    ChainKind.DNA: DNA_TO_ID,
}

# Ids are small, so one byte each encodes a row compactly and comparably.
_ENCODINGS: dict[ChainKind, bytes] = {}


def residue_map(kind: ChainKind) -> dict[str, int]:
    """AF3's letter-to-id map for a polymer kind."""
    try:
        return _MAPS[kind]
    except KeyError:
        raise InvalidInputError(
            f"{kind.value} chains have no MSA, so no residue map", kind=kind.value
        ) from None


def canonical_projection(projection: str, kind: ChainKind = ChainKind.PROTEIN) -> bytes:
    """Encode a match-column projection the way AF3 does, for equality tests.

    Args:
        projection: Match columns only — uppercase residues and ``-``. Pass
            ``A3mRow.projection``, not the raw a3m sequence.
        kind: Which residue map to use.

    Returns:
        One byte per column. Equal bytes mean AF3 treats the rows as identical.
    """
    mapping = residue_map(kind)
    unknown = mapping.get("X", _UNKNOWN_NUCLEIC)
    return bytes(mapping.get(char, unknown) for char in projection)


def collapses_to_same_id(first: str, second: str, kind: ChainKind = ChainKind.PROTEIN) -> bool:
    """True if two residue letters are indistinguishable to AF3."""
    mapping = residue_map(kind)
    unknown = mapping.get("X", _UNKNOWN_NUCLEIC)
    return mapping.get(first, unknown) == mapping.get(second, unknown)


def check_against_af3() -> dict[str, str]:
    """Compare the mirrored maps with an installed AlphaFold 3, if there is one.

    Returns a mapping of map name to a discrepancy description; empty means they
    agree. Raises :class:`ModuleNotFoundError` when AF3 is not importable, which
    is the normal case — the test that calls this skips then.
    """
    from alphafold3.data import msa_features  # noqa: PLC0415

    problems: dict[str, str] = {}
    for name, ours, theirs in (
        ("protein", PROTEIN_TO_ID, msa_features._PROTEIN_TO_ID),
        ("rna", RNA_TO_ID, msa_features._RNA_TO_ID),
        ("dna", DNA_TO_ID, msa_features._DNA_TO_ID),
    ):
        if dict(ours) != dict(theirs):
            differing = {key for key in set(ours) | set(theirs) if ours.get(key) != theirs.get(key)}
            problems[name] = f"differs at {sorted(differing)}"
    return problems
