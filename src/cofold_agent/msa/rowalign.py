"""Row-aligned multi-chain alignments, and the contract they must satisfy.

AlphaFold 3 pairs a multi-chain MSA **by row index**. Its
``merge_msa_features`` pads every chain's unpaired MSA along axis 0 to the
deepest chain and concatenates along axis 1, so row *i* of chain A shares an MSA
row with row *i* of chain B. That is why AF3's own docs recommend supplying a
hand-paired alignment through ``unpairedMsa`` with ``pairedMsa: ""`` rather than
through ``pairedMsa``, whose pairing relies on UniProt name-matching heuristics:
row order *is* the pairing, and row order is something we can guarantee.

:func:`compose` produces that guarantee. It emits one a3m per chain and promises:

1. **Equal depth** across all chains.
2. **Query at row 0** in every chain.
3. **No hit row matches its chain's query** under AF3's comparison rule.

Why property 3 matters, and why it is enforced *across chains at once*: AF3 runs
``deduplicate_unpaired_sequences`` by default (``--resolve_msa_overlaps``
defaults to ``True``), dropping every unpaired row that also appears in the
paired block. With ``pairedMsa: ""`` that block still contains the query, so each
chain loses the rows matching its own query. Drop one row from chain A and none
from chain B and every row below shifts in A alone — the pairing silently
decays into noise. By removing such a row from *every* chain simultaneously
beforehand, we leave AF3 exactly one match per chain (row 0, the query itself),
it removes that one row uniformly, and the alignment survives the stock
pipeline. No AF3 flag is needed.

The comparison is on **match-column projections**, not raw a3m text: AF3 hashes
int8-encoded match columns, in which lowercase insertions do not appear, so two
rows differing only in insertions are one row to AF3.

Finally, AF3 crops the MSA to ``msa_crop_size`` (16384) keeping the *first* rows
of each chain. Stacking chain A's whole deep alignment before chain B's would
push B's past the crop, so B would silently contribute nothing while A kept
everything. :data:`AF3_MSA_CROP_ROWS` is therefore a budget, shared out fairly
between chains, and anything it costs is reported rather than hidden.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, ConfigDict

from ..errors import InvalidInputError, InvariantViolation
from ..types import ChainKind
from .a3m import A3mMsa, A3mRow, all_gap_row
from .af3_compat import canonical_projection

AF3_MSA_CROP_ROWS = 16384
"""AF3's ``msa_crop_size`` default: the merged MSA is cropped to this many rows."""

AF3_PAIRED_QUERY_ROWS = 1
"""Rows AF3 puts in the paired block even when ``pairedMsa`` is empty.

AF3 always adds the query to the paired block, and crops the unpaired MSA to
``msa_crop_size - len(paired block)`` before merging the two. Reserving that
row here means our alignment fits whole instead of losing its last row.
"""

DEFAULT_MAX_TOTAL_ROWS = AF3_MSA_CROP_ROWS - AF3_PAIRED_QUERY_ROWS
"""Default depth budget for the alignments we emit, so merging stays inside
AF3's crop with nothing dropped."""


class StackMode(str, Enum):
    """What, if anything, is stacked below the row-aligned paired block."""

    NONE = "none"
    """Curated rows only. Maximum pairing fidelity, minimum depth."""

    BLOCK_DIAGONAL = "block_diagonal"
    """Each chain's deep alignment below the paired block, with explicit all-gap
    rows in the other chains, so a deep row of one chain never shares a row with
    an unrelated hit from another. Keeps depth and pairing; costs rows."""

    FLAT = "flat"
    """Deep alignments stacked without gap blocks, reproducing stock AF3 unpaired
    behaviour below the paired block. Cheapest; mildly spurious pairing in the
    tail."""


@dataclass(frozen=True, slots=True)
class ChainAlignment:
    """One chain's contribution: its query, its paired rows, its own depth.

    ``paired_rows`` must be row-aligned across chains — row *k* of every chain
    is the same species or the same pairing decision — and must therefore have
    the same length for every chain. ``deep_rows`` are chain-specific and have
    no cross-chain meaning.
    """

    chain_id: str
    query: A3mRow
    paired_rows: tuple[A3mRow, ...] = ()
    deep_rows: tuple[A3mRow, ...] = field(default=())
    kind: ChainKind = ChainKind.PROTEIN
    """Selects AF3's residue-id map for the duplicate check."""

    @classmethod
    def from_msas(
        cls,
        chain_id: str,
        paired: A3mMsa,
        deep: A3mMsa | None = None,
        kind: ChainKind = ChainKind.PROTEIN,
    ) -> ChainAlignment:
        """Build from alignments, checking that both describe the same query."""
        if deep is not None and deep.query.projection != paired.query.projection:
            raise InvalidInputError(
                f"chain {chain_id}: the paired and deep alignments have different query "
                f"sequences, so their rows cannot describe the same chain",
                chain=chain_id,
            )
        return cls(
            chain_id=chain_id,
            query=paired.query,
            paired_rows=paired.hits,
            deep_rows=deep.hits if deep is not None else (),
            kind=kind,
        )


class ComposeReport(BaseModel):
    """What :func:`compose` did, including everything it had to give up."""

    model_config = ConfigDict(frozen=True)

    mode: StackMode
    chain_ids: tuple[str, ...]
    n_paired_rows: int
    """Paired rows kept, excluding the query."""
    deep_rows_used: dict[str, int]
    total_rows: int
    """Final depth, identical for every chain."""
    max_total_rows: int
    rows_per_chain_budget: int | None
    """Fair share of the deep-row budget, for block_diagonal; ``None`` otherwise."""
    truncated_chains: tuple[str, ...]
    """Chains whose deep alignment did not fit the budget. Reported, never silent."""
    dropped_paired_rows: tuple[int, ...]
    """Indices (1-based within the paired block) dropped from every chain because
    at least one chain's row there duplicated its query."""
    dropped_deep_rows: dict[str, int]
    padding_rows: dict[str, int]
    within_af3_crop: bool

    @property
    def lost_depth(self) -> bool:
        return bool(self.truncated_chains)


@dataclass(frozen=True, slots=True)
class ComposeResult:
    chains: dict[str, A3mMsa]
    report: ComposeReport

    def write(self, directory, suffix: str = "_rowaligned.a3m") -> dict[str, str]:
        """Write one a3m per chain into ``directory``; returns chain id -> path."""
        from pathlib import Path

        out: dict[str, str] = {}
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        for chain_id, msa in self.chains.items():
            out[chain_id] = str(msa.write(base / f"{chain_id}{suffix}"))
        return out


# --------------------------------------------------------------------------- helpers


def _fair_share(demands: Sequence[int], capacity: int) -> list[int]:
    """Max-min fair allocation of ``capacity`` slots among ``demands``.

    Every chain gets an equal share; a chain wanting less than its share frees
    the remainder for the others. Deterministic, and it never starves a chain
    just for being listed last.
    """
    allocation = [0] * len(demands)
    if capacity <= 0:
        return allocation
    order = sorted(range(len(demands)), key=lambda i: (demands[i], i))
    left = capacity
    for position, index in enumerate(order):
        share = left // (len(order) - position)
        take = min(demands[index], share)
        allocation[index] = take
        left -= take
    return allocation


def _validate_inputs(chains: Sequence[ChainAlignment]) -> None:
    if not chains:
        raise InvalidInputError("compose needs at least one chain")
    ids = [c.chain_id for c in chains]
    if len(set(ids)) != len(ids):
        raise InvalidInputError(f"duplicate chain ids: {ids}")

    paired_counts = {c.chain_id: len(c.paired_rows) for c in chains}
    if len(set(paired_counts.values())) != 1:
        raise InvalidInputError(
            "the paired blocks have different depths, so row k does not mean the same thing "
            f"in every chain: {paired_counts}",
            paired_counts=paired_counts,
        )
    for chain in chains:
        width = chain.query.n_columns
        if any(c.islower() or c == "." for c in chain.query.sequence):
            raise InvalidInputError(
                f"chain {chain.chain_id}: the query row must contain no insertions",
                chain=chain.chain_id,
            )
        for label, rows in (("paired", chain.paired_rows), ("deep", chain.deep_rows)):
            for index, row in enumerate(rows):
                if row.n_columns != width:
                    raise InvalidInputError(
                        f"chain {chain.chain_id}: {label} row {index} has {row.n_columns} "
                        f"match columns but the query has {width}",
                        chain=chain.chain_id,
                    )


def _symmetric_query_duplicates(chains: Sequence[ChainAlignment]) -> list[int]:
    """Paired-row indices where *any* chain duplicates its own query.

    Returned as 0-based indices into the paired block. Dropping these from every
    chain at once is what keeps AF3's own deduplication from shifting one
    chain's rows relative to another's.
    """
    queries = {c.chain_id: canonical_projection(c.query.projection, c.kind) for c in chains}
    n_rows = len(chains[0].paired_rows)
    duplicates: list[int] = []
    for index in range(n_rows):
        if any(
            canonical_projection(chain.paired_rows[index].projection, chain.kind)
            == queries[chain.chain_id]
            for chain in chains
        ):
            duplicates.append(index)
    return duplicates


# --------------------------------------------------------------------------- compose


def compose(
    chains: Sequence[ChainAlignment],
    *,
    mode: StackMode | str = StackMode.BLOCK_DIAGONAL,
    max_total_rows: int = DEFAULT_MAX_TOTAL_ROWS,
) -> ComposeResult:
    """Build row-aligned a3m alignments, one per chain.

    Args:
        chains: One entry per chain. Paired blocks must be the same depth.
        mode: How to stack chain-specific depth below the paired block.
        max_total_rows: Depth budget for each emitted alignment. The default
            leaves room for the query row AF3 adds to the paired block, so
            the merged MSA fits inside ``msa_crop_size`` with nothing lost.

    Returns:
        The alignments and a :class:`ComposeReport` naming every compromise.

    Raises:
        InvalidInputError: the inputs cannot describe a row-aligned set.
        InvariantViolation: the output failed its own guarantees — a bug here,
            never something a caller should see, and raised rather than returned
            because continuing would hand AF3 a silently mispaired MSA.
    """
    mode = StackMode(mode)
    _validate_inputs(chains)
    if max_total_rows < 1:
        raise InvalidInputError("max_total_rows must be at least 1 (the query row)")

    # 1) Paired rows duplicating a query, dropped from every chain together.
    duplicate_indices = _symmetric_query_duplicates(chains)
    duplicates = set(duplicate_indices)
    paired: dict[str, list[A3mRow]] = {
        chain.chain_id: [
            row for index, row in enumerate(chain.paired_rows) if index not in duplicates
        ]
        for chain in chains
    }

    # 2) The paired block itself may exceed the budget; truncate it symmetrically.
    n_paired = len(next(iter(paired.values()))) if paired else 0
    paired_capacity = max(0, max_total_rows - 1)
    paired_truncated = n_paired > paired_capacity
    if paired_truncated:
        n_paired = paired_capacity
        paired = {cid: rows[:n_paired] for cid, rows in paired.items()}

    # 3) Deep rows duplicating their own chain's query are dropped per chain:
    #    below the paired block there is no cross-chain row correspondence to
    #    protect, and leaving them would let AF3 drop them for us, unevenly.
    deep: dict[str, list[A3mRow]] = {}
    dropped_deep: dict[str, int] = {}
    for chain in chains:
        query_canonical = canonical_projection(chain.query.projection, chain.kind)
        kept = [
            row
            for row in chain.deep_rows
            if canonical_projection(row.projection, chain.kind) != query_canonical
        ]
        deep[chain.chain_id] = kept
        dropped_deep[chain.chain_id] = len(chain.deep_rows) - len(kept)

    # 4) Share out what is left of the budget.
    remaining = max(0, max_total_rows - 1 - n_paired)
    chain_ids = [c.chain_id for c in chains]
    widths = {c.chain_id: c.query.n_columns for c in chains}

    rows_per_chain_budget: int | None = None
    if mode is StackMode.NONE:
        taken = dict.fromkeys(chain_ids, 0)
    elif mode is StackMode.FLAT:
        # Chains overlay each other, so the cost is the deepest chain, not the sum.
        taken = {cid: min(len(deep[cid]), remaining) for cid in chain_ids}
    else:
        rows_per_chain_budget = remaining // len(chain_ids)
        demands = [len(deep[cid]) for cid in chain_ids]
        allocation = _fair_share(demands, remaining)
        taken = dict(zip(chain_ids, allocation, strict=True))

    truncated = tuple(cid for cid in chain_ids if taken[cid] < len(deep[cid]))

    # 5) Lay the rows out.
    built: dict[str, A3mMsa] = {}
    padding_rows: dict[str, int] = {}
    if mode is StackMode.BLOCK_DIAGONAL:
        before = 0
        totals = sum(taken.values())
        for chain in chains:
            cid = chain.chain_id
            mine = deep[cid][: taken[cid]]
            after = totals - before - len(mine)
            rows = [chain.query, *paired[cid]]
            rows.extend(all_gap_row(widths[cid], "padding_other_chain") for _ in range(before))
            rows.extend(mine)
            rows.extend(all_gap_row(widths[cid], "padding_other_chain") for _ in range(after))
            built[cid] = A3mMsa(rows)
            padding_rows[cid] = before + after
            before += len(mine)
    else:
        deepest = max(taken.values()) if taken else 0
        for chain in chains:
            cid = chain.chain_id
            mine = deep[cid][: taken[cid]]
            pad = deepest - len(mine)
            rows = [chain.query, *paired[cid], *mine]
            rows.extend(all_gap_row(widths[cid], "padding_depth") for _ in range(pad))
            built[cid] = A3mMsa(rows)
            padding_rows[cid] = pad

    total_rows = len(next(iter(built.values())))
    report = ComposeReport(
        mode=mode,
        chain_ids=tuple(chain_ids),
        n_paired_rows=n_paired,
        deep_rows_used={cid: taken[cid] for cid in chain_ids},
        total_rows=total_rows,
        max_total_rows=max_total_rows,
        rows_per_chain_budget=rows_per_chain_budget,
        truncated_chains=truncated,
        dropped_paired_rows=tuple(i + 1 for i in duplicate_indices),
        dropped_deep_rows=dropped_deep,
        padding_rows=padding_rows,
        within_af3_crop=total_rows <= AF3_MSA_CROP_ROWS,
    )
    verify_row_alignment(built, {c.chain_id: c.kind for c in chains})
    return ComposeResult(chains=built, report=report)


def verify_row_alignment(
    chains: dict[str, A3mMsa], kinds: dict[str, ChainKind] | None = None
) -> None:
    """Assert the three guarantees. Raises :class:`InvariantViolation` if broken.

    Called at the end of :func:`compose`, and worth calling again on any
    alignment set assembled by other means before handing it to AF3.
    """
    if not chains:
        raise InvariantViolation("no chains to verify")

    depths = {cid: msa.depth for cid, msa in chains.items()}
    if len(set(depths.values())) != 1:
        raise InvariantViolation(
            f"chains have different MSA depths, so row k is not the same row in each: {depths}",
            depths=depths,
        )

    for chain_id, msa in chains.items():
        kind = (kinds or {}).get(chain_id, ChainKind.PROTEIN)
        query_canonical = canonical_projection(msa.query.projection, kind)
        for index, row in enumerate(msa.hits, start=1):
            if canonical_projection(row.projection, kind) == query_canonical:
                raise InvariantViolation(
                    f"chain {chain_id}: row {index} ({row.header!r}) matches the query under "
                    f"AF3's comparison rule. AF3 would drop it from this chain alone and shift "
                    f"every row below it, breaking the pairing.",
                    chain=chain_id,
                    row=index,
                )


def concatenated_rows(chains: Sequence[A3mMsa]) -> list[str]:
    """The merged alignment AF3 will build, as one string per row.

    Chains are joined left to right in the order given — the same thing
    ``merge_msa_features`` does by concatenating along the residue axis. Useful
    for diagnostics and for checking a composition against a worked example.
    """
    if not chains:
        return []
    depths = {msa.depth for msa in chains}
    if len(depths) != 1:
        raise InvariantViolation(
            f"cannot concatenate alignments of different depths: {sorted(depths)}"
        )
    return [
        "".join(msa.rows[index].projection for msa in chains) for index in range(chains[0].depth)
    ]
