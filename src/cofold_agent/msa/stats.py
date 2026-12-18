"""MSA statistics, and a sidecar so they are computed once.

A cached AF3 monomer entry can be tens of megabytes — one observed protein chain
held a 34 MB paired alignment and a 10 MB unpaired one. The diagnostics need a
few numbers from it (depth, effective depth, per-column coverage, how many
organisms, how many hits are fragments), so those are computed once and written
beside the entry as a small JSON sidecar keyed by a caller-supplied source key.
Repeat inspections then cost kilobytes instead of rereading the alignment.

On effective depth: ``neff`` is the 80 %-identity cluster-weighted count — each
sequence contributes ``1 / (number of sequences at least 80 % identical to it)``
— with identity measured over match columns, gaps included as a symbol.

Computing it is quadratic in depth, so above ``max_sequences`` rows it runs on a
seeded subsample. The subsample result is reported **unscaled**, and that choice
is deliberate. Scaling by ``depth / sampled`` is the obvious move and it is
wrong in the direction that matters: in a redundant alignment the neighbour
counts shrink with the sample, so each weight is already inflated by roughly the
sampling fraction, and scaling on top of that overstates Neff several-fold — on
a test alignment of 100 rows with a true Neff of 2, scaling returned 10.

Unscaled, the estimate is tight when the alignment is redundant (the usual case
for a deep MSA, and the case where the answer matters) and is a *lower bound*
when it is diverse, since a subsample cannot show more clusters than it has
rows. Under-reporting effective depth makes a diagnostic too cautious about
trusting coevolution, which is the safe direction to err. ``neff_is_estimate``
and ``neff_sampled_rows`` travel with the number so no reader mistakes it for
exact.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..errors import InvalidInputError
from ..types import ResidueRange
from .a3m import GAP, A3mMsa
from .taxonomy import species_counts, unidentified_fraction

SIDECAR_VERSION = 1
DEFAULT_MAX_SEQUENCES = 2000
"""Depth above which Neff is estimated from a seeded subsample."""

IDENTITY_THRESHOLD = 0.8
FRAGMENT_COVERAGE = 0.5
"""A hit covering less than this fraction of the query's columns is a fragment."""

TAIL_COVERAGE = 0.25
TAIL_MIN_LENGTH = 10


class MsaStatistics(BaseModel):
    """Everything the diagnostics read from one chain's alignment."""

    model_config = ConfigDict(frozen=True)

    depth: int
    """Rows including the query."""
    n_columns: int
    query_length: int

    neff: float
    neff_per_site: float
    neff_is_estimate: bool = False
    neff_sampled_rows: int | None = None

    mean_coverage: float
    coverage_profile: tuple[float, ...] = ()
    """Fraction of hits with a residue in each column."""

    gap_fraction: float
    fragment_fraction: float
    n_species: int
    unidentified_species_fraction: float
    max_hits_per_species: int

    n_terminal_tail: ResidueRange | None = None
    c_terminal_tail: ResidueRange | None = None
    """Low-coverage terminal runs — candidate disordered tails to trim."""

    @property
    def is_shallow(self) -> bool:
        """Rough "too few effective sequences to trust coevolution" test."""
        return self.neff_per_site < 1.0


def _identity_counts(matrix: np.ndarray, threshold: float, chunk: int = 128) -> np.ndarray:
    """For each row, how many rows (itself included) are >= `threshold` identical."""
    n_rows, n_cols = matrix.shape
    minimum_matches = int(np.ceil(threshold * n_cols))
    counts = np.zeros(n_rows, dtype=np.int64)
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        block = matrix[start:stop]
        matches = (block[:, None, :] == matrix[None, :, :]).sum(axis=2)
        counts[start:stop] = (matches >= minimum_matches).sum(axis=1)
    return counts


def compute_neff(
    msa: A3mMsa,
    *,
    threshold: float = IDENTITY_THRESHOLD,
    max_sequences: int = DEFAULT_MAX_SEQUENCES,
    seed: int = 0,
) -> tuple[float, bool, int | None]:
    """Cluster-weighted effective depth.

    Returns ``(neff, is_estimate, sampled_rows)``. When the alignment is deeper
    than ``max_sequences`` the computation runs on a seeded subsample and the
    result is returned unscaled — a conservative estimate, tight for redundant
    alignments and a lower bound for diverse ones. See the module docstring for
    why scaling it up would be worse than leaving it alone.
    """
    if not 0.0 < threshold <= 1.0:
        raise InvalidInputError(f"identity threshold must be in (0, 1], got {threshold}")
    matrix = msa.projection_matrix()
    depth = matrix.shape[0]
    if depth == 0 or matrix.shape[1] == 0:
        return 0.0, False, None

    is_estimate = depth > max_sequences
    sampled: int | None = None
    if is_estimate:
        rng = random.Random(seed)
        # Always keep the query, then sample the rest.
        chosen = [0, *sorted(rng.sample(range(1, depth), max_sequences - 1))]
        matrix = matrix[chosen]
        sampled = len(chosen)

    counts = _identity_counts(matrix, threshold)
    neff = float(np.sum(1.0 / counts))
    return neff, is_estimate, sampled


def _terminal_tail(coverage: np.ndarray, from_end: bool) -> ResidueRange | None:
    """Leading or trailing run of columns below `TAIL_COVERAGE`."""
    if coverage.size == 0:
        return None
    series = coverage[::-1] if from_end else coverage
    length = 0
    for value in series:
        if value < TAIL_COVERAGE:
            length += 1
        else:
            break
    if length < TAIL_MIN_LENGTH or length == coverage.size:
        # A whole alignment below threshold is not a "tail"; it is a bad MSA,
        # and is reported through coverage rather than as something to trim.
        return None
    if from_end:
        return ResidueRange(start=coverage.size - length + 1, end=coverage.size)
    return ResidueRange(start=1, end=length)


def compute_statistics(
    msa: A3mMsa,
    *,
    max_sequences: int = DEFAULT_MAX_SEQUENCES,
    seed: int = 0,
    coverage_profile: bool = True,
) -> MsaStatistics:
    """Summarise one chain's alignment."""
    matrix = msa.projection_matrix()
    n_columns = msa.n_columns
    gap_byte = ord(GAP)

    hits = matrix[1:]
    if hits.size:
        occupied = hits != gap_byte
        coverage = occupied.mean(axis=0)
        per_row_coverage = occupied.mean(axis=1)
        fragment_fraction = float((per_row_coverage < FRAGMENT_COVERAGE).mean())
        gap_fraction = float(1.0 - occupied.mean())
    else:
        coverage = np.ones(n_columns, dtype=float)
        fragment_fraction = 0.0
        gap_fraction = 0.0

    neff, is_estimate, sampled = compute_neff(msa, max_sequences=max_sequences, seed=seed)
    counts = species_counts(msa)

    return MsaStatistics(
        depth=msa.depth,
        n_columns=n_columns,
        query_length=len(msa.query.projection.replace(GAP, "")),
        neff=round(neff, 4),
        neff_per_site=round(neff / np.sqrt(n_columns), 4) if n_columns else 0.0,
        neff_is_estimate=is_estimate,
        neff_sampled_rows=sampled,
        mean_coverage=round(float(coverage.mean()), 4) if coverage.size else 0.0,
        coverage_profile=tuple(round(float(v), 4) for v in coverage) if coverage_profile else (),
        gap_fraction=round(gap_fraction, 4),
        fragment_fraction=round(fragment_fraction, 4),
        n_species=len(counts),
        unidentified_species_fraction=round(unidentified_fraction(msa), 4),
        max_hits_per_species=max(counts.values()) if counts else 0,
        n_terminal_tail=_terminal_tail(coverage, from_end=False),
        c_terminal_tail=_terminal_tail(coverage, from_end=True),
    )


# --------------------------------------------------------------------------- sidecar


class _Sidecar(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: int = SIDECAR_VERSION
    source_key: str
    statistics: MsaStatistics = Field(alias="statistics")


def save_sidecar(path: str | Path, statistics: MsaStatistics, *, source_key: str) -> Path:
    """Write statistics beside an alignment, tagged with the key they describe."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _Sidecar(source_key=source_key, statistics=statistics)
    destination.write_text(payload.model_dump_json(indent=1))
    return destination


def load_sidecar(path: str | Path, *, source_key: str) -> MsaStatistics | None:
    """Read cached statistics, or ``None`` if absent, stale or unreadable.

    A sidecar written for a different source key or an older schema version is
    treated as absent: recomputing is cheap compared with reporting statistics
    that describe some other alignment.
    """
    source = Path(path)
    if not source.is_file():
        return None
    try:
        payload = _Sidecar.model_validate_json(source.read_text())
    except (OSError, ValueError):
        return None
    if payload.version != SIDECAR_VERSION or payload.source_key != source_key:
        return None
    return payload.statistics


def load_or_compute(
    msa: A3mMsa,
    sidecar_path: str | Path,
    *,
    source_key: str,
    recompute: bool = False,
    max_sequences: int = DEFAULT_MAX_SEQUENCES,
    seed: int = 0,
) -> tuple[MsaStatistics, bool]:
    """Statistics for ``msa``, cached in ``sidecar_path``.

    Returns ``(statistics, from_cache)``.
    """
    if not recompute:
        cached = load_sidecar(sidecar_path, source_key=source_key)
        if cached is not None:
            return cached, True
    statistics = compute_statistics(msa, max_sequences=max_sequences, seed=seed)
    save_sidecar(sidecar_path, statistics, source_key=source_key)
    return statistics, False
