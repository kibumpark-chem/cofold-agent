"""The a3m format, and the one idea the rest of the MSA layer rests on.

An a3m alignment has a **query** as its first record. Every later row is written
against that query:

* an **uppercase letter** or a **gap** (``-``) occupies one *match column*, and
  every row has exactly as many match columns as the query has residues;
* a **lowercase letter** (or ``.``) is an *insertion* — a residue the hit has
  that the query does not. Insertions occupy no match column and are what makes
  a3m compact instead of rectangular.

So a row's *match-column projection* — drop every insertion, keep uppercase and
gaps — is the rectangular alignment AF3 actually featurises. Three consequences
run through this whole package:

1. **Slicing columns means walking rows, not slicing strings.** Character *i* of
   an a3m row is not column *i*.
2. **Equality, as AF3 sees it, is equality of projections.** Its
   ``deduplicate_unpaired_sequences`` compares int8-encoded match columns, so
   two rows differing only in insertions are the *same row* to AF3. Comparing
   raw a3m text would miss that — see :mod:`cofold_agent.msa.rowalign`.
3. **Masking and subsampling act on projections**, never on raw text.

AF3 additionally requires the query to be the first record and every projection
to have the query's length (``docs/input.md``, "When setting your own MSA").
:meth:`A3mMsa.validate` enforces exactly that.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import InvalidInputError
from ..types import ResidueRange

GAP = "-"
"""Gap in a match column: occupies a column, contributes no residue."""

MASK = "X"
"""Unknown residue. What AFsample3-style column masking writes.

Masking means "this position is unknown", which is what X encodes; AF3 maps
it to the unknown-residue id. A gap would instead assert that the hit has no
residue there, which is a different claim about the alignment and shifts the
profile and deletion features the model reads.
"""

INSERT_GAP = "."
"""Insertion-column gap (a2m style). Occupies no match column, like lowercase."""

_ALLOWED = re.compile(r"^[A-Za-z\-.]*$")


def is_match_char(char: str) -> bool:
    """True if ``char`` occupies a match column (uppercase residue or gap)."""
    return char == GAP or char.isupper()


def match_columns(sequence: str) -> str:
    """The match-column projection: uppercase and gaps, insertions removed.

    This is the row as AF3 featurises and compares it.
    """
    return "".join(c for c in sequence if c == GAP or c.isupper())


def n_match_columns(sequence: str) -> int:
    return sum(1 for c in sequence if c == GAP or c.isupper())


@dataclass(frozen=True, slots=True)
class A3mRow:
    """One record: its header (without ``>``) and its raw a3m sequence."""

    header: str
    sequence: str

    @property
    def projection(self) -> str:
        return match_columns(self.sequence)

    @property
    def n_columns(self) -> int:
        return n_match_columns(self.sequence)

    @property
    def n_residues(self) -> int:
        """Residues in this row — uppercase plus lowercase, excluding gaps."""
        return sum(1 for c in self.sequence if c.isalpha())

    def is_all_gap(self) -> bool:
        """True if this row contributes nothing but gaps (an explicit pad row)."""
        return all(c == GAP for c in self.projection)

    def to_text(self) -> str:
        return f">{self.header}\n{self.sequence}\n"


def all_gap_row(n_columns: int, header: str = "padding") -> A3mRow:
    """An explicit all-gap row.

    AF3's docs call this an "empty hit to make sure pairing is achieved": it
    holds a row index open in one chain so another chain's hit is not paired
    with an unrelated sequence.
    """
    return A3mRow(header=header, sequence=GAP * n_columns)


class A3mMsa:
    """An a3m alignment: a query row followed by hits.

    Immutable by convention — every transformation returns a new instance.
    """

    __slots__ = ("_rows", "_matrix")

    def __init__(self, rows: Iterable[A3mRow]) -> None:
        self._rows: tuple[A3mRow, ...] = tuple(rows)
        if not self._rows:
            raise InvalidInputError("an a3m alignment needs at least a query row")
        self._matrix: np.ndarray | None = None

    # ------------------------------------------------------------------ basics
    @property
    def rows(self) -> tuple[A3mRow, ...]:
        return self._rows

    @property
    def query(self) -> A3mRow:
        return self._rows[0]

    @property
    def hits(self) -> tuple[A3mRow, ...]:
        """Every row after the query."""
        return self._rows[1:]

    @property
    def depth(self) -> int:
        """Number of rows, query included."""
        return len(self._rows)

    @property
    def n_columns(self) -> int:
        """Match columns, i.e. the query length."""
        return self._rows[0].n_columns

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[A3mRow]:
        return iter(self._rows)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"A3mMsa(depth={self.depth}, columns={self.n_columns})"

    # -------------------------------------------------------------- validation
    def validate(self) -> A3mMsa:
        """Check AF3's requirements on a custom MSA. Returns self for chaining.

        The query must carry no insertions (it defines the columns), and every
        row's projection must have the query's length.
        """
        query = self.query
        for row in self._rows:
            if not _ALLOWED.match(row.sequence):
                bad = sorted(set(re.sub(r"[A-Za-z\-.]", "", row.sequence)))
                raise InvalidInputError(
                    f"row {row.header!r} contains character(s) {bad} that are not valid in a3m",
                    header=row.header,
                )
        if any(c.islower() or c == INSERT_GAP for c in query.sequence):
            raise InvalidInputError(
                "the query row must contain no insertions: it defines the match columns",
                header=query.header,
            )
        if GAP in query.sequence:
            raise InvalidInputError("the query row must contain no gaps", header=query.header)
        width = self.n_columns
        for index, row in enumerate(self._rows):
            if row.n_columns != width:
                raise InvalidInputError(
                    f"row {index} ({row.header!r}) has {row.n_columns} match columns but the "
                    f"query has {width}; with insertions removed an a3m must be rectangular",
                    header=row.header,
                    row=index,
                )
        return self

    # ------------------------------------------------------------------- numpy
    def projection_matrix(self) -> np.ndarray:
        """``(depth, n_columns)`` uint8 array of match-column byte values.

        This is the representation AF3 compares rows in, so equality here is
        equality there. Cached.
        """
        if self._matrix is None:
            width = self.n_columns
            matrix = np.empty((self.depth, width), dtype=np.uint8)
            for index, row in enumerate(self._rows):
                matrix[index] = np.frombuffer(row.projection.encode("ascii"), dtype=np.uint8)
            self._matrix = matrix
        return self._matrix

    # -------------------------------------------------------------- transforms
    def with_rows(self, rows: Iterable[A3mRow]) -> A3mMsa:
        return A3mMsa(rows)

    def select(self, indices: Sequence[int]) -> A3mMsa:
        """Keep rows by index. The query is always kept and stays first."""
        keep = [0] + [i for i in indices if i != 0]
        seen: set[int] = set()
        ordered = [i for i in keep if not (i in seen or seen.add(i))]
        return A3mMsa(self._rows[i] for i in ordered)

    def subsample(self, max_rows: int, *, strategy: str = "top", seed: int | None = None) -> A3mMsa:
        """Reduce depth to ``max_rows`` (query included).

        ``strategy='top'`` keeps the first rows, which is how AF2/AF3 crop an
        MSA, so a depth ladder reproduces what the model would have seen.
        ``strategy='random'`` samples without replacement using ``seed``.
        """
        if max_rows < 1:
            raise InvalidInputError("max_rows must be at least 1 (the query)")
        if max_rows >= self.depth:
            return self
        if strategy == "top":
            return self.select(range(1, max_rows))
        if strategy == "random":
            rng = random.Random(seed)
            chosen = rng.sample(range(1, self.depth), max_rows - 1)
            return self.select(sorted(chosen))
        raise InvalidInputError(f"unknown subsample strategy {strategy!r}; use 'top' or 'random'")

    def mask_columns(
        self,
        fraction: float,
        *,
        seed: int,
        per_row: bool = False,
        mask_char: str = MASK,
    ) -> tuple[A3mMsa, tuple[int, ...]]:
        """AFsample3-style random column masking. The query is never touched.

        Masked positions become ``mask_char`` (``X``, unknown residue) rather
        than gaps, and the query row is never touched, so the alignment stays
        rectangular and still satisfies AF3's requirement that the first record
        equal the query. With ``per_row=False`` (the default) one
        set of columns is chosen and masked in every hit, which is what "column
        masking" means: the model loses those columns' coevolutionary signal
        entirely. With ``per_row=True`` each hit is masked independently, which
        thins the signal without removing any column outright.

        Returns the new alignment and the masked column indices (empty when
        ``per_row`` is set, since each row differs).
        """
        if not 0.0 <= fraction <= 1.0:
            raise InvalidInputError(f"mask fraction must be in [0, 1], got {fraction}")
        width = self.n_columns
        n_masked = int(round(fraction * width))
        if n_masked == 0 or self.depth == 1:
            return self, ()

        if len(mask_char) != 1 or not mask_char.isupper():
            raise InvalidInputError(
                f"mask_char must be a single uppercase residue letter, got {mask_char!r}; "
                f"a lowercase character would become an insertion and break the alignment"
            )
        rng = random.Random(seed)
        rows = [self.query]
        if per_row:
            for row in self.hits:
                columns = rng.sample(range(width), n_masked)
                rows.append(_mask_row(row, set(columns), mask_char))
            return A3mMsa(rows), ()

        columns = sorted(rng.sample(range(width), n_masked))
        column_set = set(columns)
        rows.extend(_mask_row(row, column_set, mask_char) for row in self.hits)
        return A3mMsa(rows), tuple(columns)

    def slice_columns(self, ranges: Sequence[ResidueRange]) -> A3mMsa:
        """Keep only the match columns inside ``ranges`` (1-based, inclusive).

        Rows are walked character by character: a match character advances the
        column counter, an insertion does not. An insertion is kept only when
        the match columns on either side of it both survive *and* stay adjacent
        in the result — an insertion spanning a chop boundary describes a
        relationship between residues that are no longer neighbours, so keeping
        it would be a fiction.
        """
        if not ranges:
            raise InvalidInputError("no ranges given")
        width = self.n_columns
        for residue_range in ranges:
            if residue_range.end > width:
                raise InvalidInputError(
                    f"range {residue_range} runs past the end of the alignment ({width} columns)",
                    n_columns=width,
                )
        keep = np.zeros(width, dtype=bool)
        for residue_range in ranges:
            keep[residue_range.start - 1 : residue_range.end] = True
        return A3mMsa(_slice_row(row, keep) for row in self._rows)

    # ------------------------------------------------------------------- output
    def to_text(self) -> str:
        return "".join(row.to_text() for row in self._rows)

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.write_text(self.to_text())
        return destination

    # ------------------------------------------------------------------ parsing
    @classmethod
    def parse(cls, text: str, *, validate: bool = True) -> A3mMsa:
        return parse_a3m(text, validate=validate)

    @classmethod
    def from_file(cls, path: str | Path, *, validate: bool = True) -> A3mMsa:
        return parse_a3m(Path(path).read_text(), validate=validate)

    @classmethod
    def from_sequence(cls, sequence: str, header: str = "query") -> A3mMsa:
        """A single-sequence alignment — AF3's MSA-free mode for one chain."""
        return cls([A3mRow(header=header, sequence=sequence)])


def _mask_row(row: A3mRow, columns: set[int], mask_char: str = MASK) -> A3mRow:
    """Mask the given match columns of one row, keeping its insertions.

    A gap in a masked column is left as a gap: there is nothing there to mask,
    and writing a residue would invent one.
    """
    out: list[str] = []
    column = 0
    for char in row.sequence:
        if is_match_char(char):
            masked = column in columns and char != GAP
            out.append(mask_char if masked else char)
            column += 1
        else:
            out.append(char)
    return A3mRow(header=row.header, sequence="".join(out))


def _slice_row(row: A3mRow, keep: np.ndarray) -> A3mRow:
    """Project one row onto the kept match columns (see `A3mMsa.slice_columns`).

    Insertions are buffered until the next match column resolves them. One is
    kept only when the match columns flanking it *both* survive: the column
    just before it (``previous_match_kept``) and the one just after (the column
    that triggers the flush). Insertions at either end of the fragment, or
    straddling a chop boundary, are dropped — they describe adjacency that the
    fragment no longer has.
    """
    out: list[str] = []
    pending_insert: list[str] = []
    column = 0
    previous_match_kept = False

    for char in row.sequence:
        if is_match_char(char):
            kept = bool(keep[column])
            if kept:
                if pending_insert:
                    if previous_match_kept:
                        out.extend(pending_insert)
                    pending_insert.clear()
                out.append(char)
            else:
                pending_insert.clear()
            previous_match_kept = kept
            column += 1
        else:
            pending_insert.append(char)
    # Trailing insertions have no following kept column: drop them.
    return A3mRow(header=row.header, sequence="".join(out))


def parse_a3m(text: str, *, validate: bool = True) -> A3mMsa:
    """Parse a3m text. The first record is the query.

    Blank lines are ignored; sequence lines are concatenated. A file with no
    ``>`` header, or sequence before the first header, is an error rather than a
    silently empty alignment.
    """
    rows: list[A3mRow] = []
    chunks: list[str] = []
    header: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                rows.append(A3mRow(header=header, sequence="".join(chunks)))
            header = line[1:].strip()
            chunks = []
        elif header is None:
            raise InvalidInputError("a3m text has sequence data before the first '>' header line")
        else:
            chunks.append(line)
    if header is not None:
        rows.append(A3mRow(header=header, sequence="".join(chunks)))

    if not rows:
        raise InvalidInputError("a3m text contains no records")
    msa = A3mMsa(rows)
    return msa.validate() if validate else msa
