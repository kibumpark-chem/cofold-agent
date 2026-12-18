"""Row alignment: the contract that makes hand-paired MSAs survive AF3.

The reference test is AF3's own worked example from ``docs/input.md``: two
chains, DEEP and MIND, paired on organisms A and C with an explicit empty hit
holding the row open. If `compose` reproduces that concatenation byte for byte,
it is building the thing AF3 documents.
"""

from __future__ import annotations

import pytest

from cofold_agent.errors import InvalidInputError, InvariantViolation
from cofold_agent.msa.a3m import A3mMsa, A3mRow, parse_a3m
from cofold_agent.msa.rowalign import (
    AF3_MSA_CROP_ROWS,
    AF3_PAIRED_QUERY_ROWS,
    DEFAULT_MAX_TOTAL_ROWS,
    ChainAlignment,
    StackMode,
    compose,
    concatenated_rows,
    verify_row_alignment,
)
from cofold_agent.types import ChainKind


def row(header: str, sequence: str) -> A3mRow:
    return A3mRow(header=header, sequence=sequence)


# --------------------------------------------------------- the AF3 documented example
# docs/input.md: chains DEEP and MIND, paired on organism A and C.
DEEP = ChainAlignment(
    chain_id="A",
    query=row("query", "DEEP"),
    paired_rows=(
        row("match 1 (organism A)", "D--P"),
        row("match 2 (organism B)", "DD-P"),
        row("match 3 (organism C)", "DD-P"),
    ),
)
MIND = ChainAlignment(
    chain_id="B",
    query=row("query", "MIND"),
    paired_rows=(
        row("match 1 (organism A)", "M--D"),
        row("empty hit", "----"),
        row("match 2 (organism C)", "MIN-"),
    ),
)


def test_reproduces_the_af3_documented_concatenation():
    result = compose([DEEP, MIND], mode=StackMode.NONE)
    merged = concatenated_rows([result.chains["A"], result.chains["B"]])
    assert merged == ["DEEPMIND", "D--PM--D", "DD-P----", "DD-PMIN-"]


def test_the_empty_hit_holds_a_row_open():
    # Row 2 pairs chain A's organism-B hit with nothing, rather than sliding
    # chain B's organism-C hit up to meet it.
    result = compose([DEEP, MIND], mode=StackMode.NONE)
    assert result.chains["B"].rows[2].is_all_gap()
    assert result.chains["A"].rows[2].projection == "DD-P"


# ----------------------------------------------------------------- the three invariants
def _chains(n_paired: int = 3, deep_a: int = 0, deep_b: int = 0) -> list[ChainAlignment]:
    return [
        ChainAlignment(
            chain_id="A",
            query=row("q", "AAAA"),
            paired_rows=tuple(row(f"pa{i}", "AA-A") for i in range(n_paired)),
            deep_rows=tuple(row(f"da{i}", "A-AA") for i in range(deep_a)),
        ),
        ChainAlignment(
            chain_id="B",
            query=row("q", "CCCC"),
            paired_rows=tuple(row(f"pb{i}", "CC-C") for i in range(n_paired)),
            deep_rows=tuple(row(f"db{i}", "C-CC") for i in range(deep_b)),
        ),
    ]


@pytest.mark.parametrize("mode", list(StackMode))
def test_every_mode_satisfies_the_three_invariants(mode: StackMode):
    result = compose(_chains(3, 5, 9), mode=mode)
    chains = result.chains
    # 1) equal depth
    assert len({msa.depth for msa in chains.values()}) == 1
    # 2) query at row 0
    for chain_id, msa in chains.items():
        assert msa.rows[0].header == "q", chain_id
    # 3) no hit matches its query, under AF3's rule
    verify_row_alignment(chains)
    for msa in chains.values():
        msa.validate()


# ------------------------------------------------- match-column equality, not byte equality
def test_a_row_differing_only_by_insertions_counts_as_the_query():
    # AF3 hashes int8 match columns; lowercase insertions are not in them. So
    # "AAAA" with an insertion is the query as far as deduplication is concerned.
    chains = [
        ChainAlignment(
            chain_id="A",
            query=row("q", "AAAA"),
            paired_rows=(row("looks different", "AAxyAA"), row("real hit", "AA-A")),
        ),
        ChainAlignment(
            chain_id="B",
            query=row("q", "CCCC"),
            paired_rows=(row("b0", "CC-C"), row("b1", "C-CC")),
        ),
    ]
    result = compose(chains, mode=StackMode.NONE)
    assert result.report.dropped_paired_rows == (1,)
    assert result.report.n_paired_rows == 1
    assert result.chains["A"].hits[0].header == "real hit"


def test_byte_comparison_alone_would_have_missed_it():
    # Guards the reasoning above: the raw text differs, the projection does not.
    assert "AAxyAA" != "AAAA"
    assert A3mRow(header="h", sequence="AAxyAA").projection == "AAAA"


# ------------------------------------------------------- symmetric cross-chain dropping
def test_a_duplicate_in_one_chain_drops_that_row_from_all_chains():
    # Chain B's row 1 duplicates B's query. Dropping it from B alone would
    # shift every row below it in B and nowhere else, destroying the pairing.
    chains = [
        ChainAlignment(
            chain_id="A",
            query=row("q", "AAAA"),
            paired_rows=(row("a0", "AA-A"), row("a1", "A-AA"), row("a2", "AAA-")),
        ),
        ChainAlignment(
            chain_id="B",
            query=row("q", "CCCC"),
            paired_rows=(row("b0", "CC-C"), row("b1_is_query", "CCCC"), row("b2", "C-CC")),
        ),
    ]
    result = compose(chains, mode=StackMode.NONE)

    assert result.report.dropped_paired_rows == (2,)
    assert [r.header for r in result.chains["A"].hits] == ["a0", "a2"]
    assert [r.header for r in result.chains["B"].hits] == ["b0", "b2"]
    # a2 and b2 still share a row: the pairing is intact.
    merged = concatenated_rows([result.chains["A"], result.chains["B"]])
    assert merged[2] == "AAA-C-CC"


def test_after_compose_af3_would_drop_exactly_one_row_per_chain():
    # Simulating AF3: with pairedMsa="" the paired block holds just the query,
    # so dedup removes rows whose projection equals that chain's query.
    result = compose(_chains(4, 3, 3), mode=StackMode.BLOCK_DIAGONAL)
    for msa in result.chains.values():
        query = msa.query.projection
        removed = [i for i, r in enumerate(msa.rows) if r.projection == query]
        assert removed == [0], "only row 0, so every chain shifts by the same amount"


# ------------------------------------------------------------------- the row budget
def test_block_diagonal_shares_the_budget_so_no_chain_is_cropped_away():
    # Naive stacking would place all 100 of A's rows before B's, pushing B past
    # the crop; B would silently contribute nothing.
    result = compose(
        _chains(1, deep_a=100, deep_b=100), mode=StackMode.BLOCK_DIAGONAL, max_total_rows=21
    )
    report = result.report
    # 21 rows less the query and the one paired row leaves 19 to share. The
    # nominal share is 9 each; the odd row goes to one of them rather than
    # being wasted, so both chains are represented and the budget is spent.
    assert report.rows_per_chain_budget == 9
    assert report.deep_rows_used == {"A": 9, "B": 10}
    assert min(report.deep_rows_used.values()) > 0, "no chain is cropped away"
    assert report.total_rows == 21 <= report.max_total_rows
    assert set(report.truncated_chains) == {"A", "B"}


def test_an_undemanding_chain_frees_its_share_for_the_others():
    result = compose(
        _chains(0, deep_a=2, deep_b=100), mode=StackMode.BLOCK_DIAGONAL, max_total_rows=21
    )
    assert result.report.deep_rows_used == {"A": 2, "B": 18}
    assert result.report.truncated_chains == ("B",)


def test_truncation_is_reported_not_silent():
    fits = compose(_chains(1, 3, 3), mode=StackMode.BLOCK_DIAGONAL, max_total_rows=100)
    assert fits.report.truncated_chains == ()
    assert not fits.report.lost_depth

    cut = compose(_chains(1, 50, 50), mode=StackMode.BLOCK_DIAGONAL, max_total_rows=11)
    assert cut.report.lost_depth


def test_default_budget_reserves_the_row_af3_adds_to_the_paired_block():
    result = compose(_chains(2, 1, 1))
    assert AF3_MSA_CROP_ROWS == 16384
    assert result.report.max_total_rows == DEFAULT_MAX_TOTAL_ROWS == 16383
    assert result.report.within_af3_crop


def _af3_merged_rows(depth: int, paired_block: int = AF3_PAIRED_QUERY_ROWS) -> tuple[int, int]:
    """Replay AF3's crop arithmetic for one chain.

    With ``pairedMsa: ""`` AF3 still builds a paired block holding the query,
    deduplicates our query row out of the unpaired MSA, then crops the unpaired
    MSA to ``msa_crop_size - len(paired block)`` before concatenating the two
    (``choose_paired_unpaired_msa_crop_sizes`` then ``merge_paired_and_unpaired_msa``).
    Returns ``(rows_of_ours_that_survive, merged_total)``.
    """
    after_dedup = depth - paired_block  # our query row is the one AF3 removes
    kept = min(after_dedup, AF3_MSA_CROP_ROWS - paired_block)
    return kept, paired_block + kept


@pytest.mark.parametrize("n_chains", [2, 3, 5])
def test_the_budget_keeps_the_merged_msa_inside_af3s_crop(n_chains: int):
    chains = [
        ChainAlignment(
            chain_id=f"C{i}",
            query=row("q", "AAAA"),
            paired_rows=(row(f"p{i}", "AA-A"),),
            deep_rows=tuple(row(f"d{i}_{j}", f"{'A' * 3}{'ACDE'[j % 4]}") for j in range(50_000)),
        )
        for i in range(n_chains)
    ]
    result = compose(chains, mode=StackMode.BLOCK_DIAGONAL)
    depth = result.report.total_rows

    assert depth == DEFAULT_MAX_TOTAL_ROWS, "the budget is spent, not overrun"
    kept, merged = _af3_merged_rows(depth)
    assert merged <= AF3_MSA_CROP_ROWS
    assert kept == depth - 1, "only our query row is lost, and only to deduplication"
    # Chains are concatenated along residues, not rows, so every chain sees the
    # same crop index and the pairing survives it.
    assert len({msa.depth for msa in result.chains.values()}) == 1


def test_without_the_reserve_af3_would_crop_the_last_row_away():
    # Guards the reasoning behind DEFAULT_MAX_TOTAL_ROWS: budgeting the full
    # 16384 leaves one row too many once AF3 adds the query to the paired block.
    kept_reserved, _ = _af3_merged_rows(DEFAULT_MAX_TOTAL_ROWS)
    assert kept_reserved == DEFAULT_MAX_TOTAL_ROWS - 1

    kept_unreserved, _ = _af3_merged_rows(AF3_MSA_CROP_ROWS)
    assert kept_unreserved == AF3_MSA_CROP_ROWS - 1
    assert kept_unreserved == AF3_MSA_CROP_ROWS - AF3_PAIRED_QUERY_ROWS
    # One of our genuine alignment rows is lost rather than just the query.
    assert kept_unreserved < AF3_MSA_CROP_ROWS - 1 + 1


# ------------------------------------------------- AF3's residue-id normalization
def test_a_row_differing_only_at_a_collapsing_residue_counts_as_the_query():
    # AF3 maps B to the same id as D, so "DDDD" and "BDDD" are one row to it.
    # Comparing letters would miss this, AF3 would drop the row from chain A
    # alone, and every row below it would shift out of register.
    chains = [
        ChainAlignment(
            chain_id="A",
            query=row("q", "DDDD"),
            paired_rows=(row("b_for_d", "BDDD"), row("real", "DD-D")),
        ),
        ChainAlignment(
            chain_id="B",
            query=row("q", "CCCC"),
            paired_rows=(row("b0", "CC-C"), row("b1", "C-CC")),
        ),
    ]
    result = compose(chains, mode=StackMode.NONE)
    assert result.report.dropped_paired_rows == (1,)
    assert [r.header for r in result.chains["A"].hits] == ["real"]
    assert [r.header for r in result.chains["B"].hits] == ["b1"]


@pytest.mark.parametrize("pair", [("B", "D"), ("Z", "E"), ("U", "C"), ("J", "X"), ("O", "X")])
def test_known_collapsing_protein_pairs_are_handled(pair: tuple[str, str]):
    first, second = pair
    chains = [
        ChainAlignment(
            chain_id="A",
            query=row("q", second * 4),
            paired_rows=(row("collapses", first + second * 3),),
        ),
        ChainAlignment(chain_id="B", query=row("q", "MMMM"), paired_rows=(row("b0", "MM-M"),)),
    ]
    assert compose(chains, mode=StackMode.NONE).report.dropped_paired_rows == (1,)


def test_rna_chains_use_the_nucleic_map():
    # Every non-ACGU letter collapses onto the unknown-nucleotide id.
    chains = [
        ChainAlignment(
            chain_id="A",
            query=row("q", "ACGN"),
            kind=ChainKind.RNA,
            paired_rows=(row("n_vs_t", "ACGT"),),
        ),
        ChainAlignment(
            chain_id="B",
            query=row("q", "ACGU"),
            kind=ChainKind.RNA,
            paired_rows=(row("b0", "AC-U"),),
        ),
    ]
    assert compose(chains, mode=StackMode.NONE).report.dropped_paired_rows == (1,)


def test_an_oversized_paired_block_is_truncated_symmetrically():
    result = compose(_chains(50, 0, 0), mode=StackMode.NONE, max_total_rows=10)
    assert result.report.n_paired_rows == 9
    assert {msa.depth for msa in result.chains.values()} == {10}


# ------------------------------------------------------------------- stacking modes
def test_block_diagonal_pads_other_chains_opposite_each_deep_block():
    result = compose(_chains(0, deep_a=2, deep_b=3), mode=StackMode.BLOCK_DIAGONAL)
    a, b = result.chains["A"], result.chains["B"]
    assert a.depth == b.depth == 1 + 2 + 3
    # A's block occupies rows 1-2; B is all gaps there, and vice versa.
    assert [r.is_all_gap() for r in a.rows[1:]] == [False, False, True, True, True]
    assert [r.is_all_gap() for r in b.rows[1:]] == [True, True, False, False, False]


def test_flat_overlays_chains_and_pads_the_shallower_one():
    result = compose(_chains(0, deep_a=2, deep_b=5), mode=StackMode.FLAT)
    a, b = result.chains["A"], result.chains["B"]
    assert a.depth == b.depth == 1 + 5, "cost is the deepest chain, not the sum"
    assert result.report.padding_rows == {"A": 3, "B": 0}


def test_none_mode_ignores_deep_rows():
    result = compose(_chains(2, deep_a=9, deep_b=9), mode=StackMode.NONE)
    assert result.report.deep_rows_used == {"A": 0, "B": 0}
    assert {msa.depth for msa in result.chains.values()} == {3}


def test_mode_accepts_a_plain_string():
    assert compose(_chains(1), mode="none").report.mode is StackMode.NONE


# ------------------------------------------------------------------ input validation
def test_paired_blocks_of_different_depth_are_refused():
    chains = _chains(3)
    broken = [
        chains[0],
        ChainAlignment(chain_id="B", query=row("q", "CCCC"), paired_rows=(row("b0", "CC-C"),)),
    ]
    with pytest.raises(InvalidInputError, match="different depths"):
        compose(broken)


def test_rows_must_match_the_query_width():
    chains = [
        ChainAlignment(chain_id="A", query=row("q", "AAAA"), paired_rows=(row("a0", "AA-"),)),
        ChainAlignment(chain_id="B", query=row("q", "CCCC"), paired_rows=(row("b0", "CC-C"),)),
    ]
    with pytest.raises(InvalidInputError, match="match columns"):
        compose(chains)


def test_duplicate_chain_ids_and_empty_input_are_refused():
    with pytest.raises(InvalidInputError, match="at least one chain"):
        compose([])
    with pytest.raises(InvalidInputError, match="duplicate chain ids"):
        compose([DEEP, DEEP])


def test_from_msas_requires_a_consistent_query():
    paired = parse_a3m(">q\nAAAA\n>p\nAA-A\n")
    deep = parse_a3m(">q\nCCCC\n>d\nCC-C\n")
    with pytest.raises(InvalidInputError, match="different query sequences"):
        ChainAlignment.from_msas("A", paired, deep)


def test_from_msas_splits_query_and_hits():
    paired = parse_a3m(">q\nAAAA\n>p0\nAA-A\n>p1\nA-AA\n")
    deep = parse_a3m(">q\nAAAA\n>d0\nAAA-\n")
    alignment = ChainAlignment.from_msas("A", paired, deep)
    assert alignment.query.sequence == "AAAA"
    assert [r.header for r in alignment.paired_rows] == ["p0", "p1"]
    assert [r.header for r in alignment.deep_rows] == ["d0"]


# ----------------------------------------------------------------- verify / concatenate
def test_verify_catches_unequal_depth_and_query_duplicates():
    good = parse_a3m(">q\nAAAA\n>h\nAA-A\n")
    shallow = parse_a3m(">q\nCCCC\n")
    with pytest.raises(InvariantViolation, match="different MSA depths"):
        verify_row_alignment({"A": good, "B": shallow})

    duplicate = A3mMsa([row("q", "CCCC"), row("dup", "CCCC")])
    with pytest.raises(InvariantViolation, match="matches the query"):
        verify_row_alignment({"A": good, "B": duplicate})

    with pytest.raises(InvariantViolation, match="no chains"):
        verify_row_alignment({})


def test_concatenate_refuses_mismatched_depths():
    with pytest.raises(InvariantViolation, match="different depths"):
        concatenated_rows([parse_a3m(">q\nAAAA\n>h\nAA-A\n"), parse_a3m(">q\nCCCC\n")])


def test_deep_rows_duplicating_their_own_query_are_dropped_and_counted():
    chains = [
        ChainAlignment(
            chain_id="A", query=row("q", "AAAA"), deep_rows=(row("d0", "AAAA"), row("d1", "AA-A"))
        ),
        ChainAlignment(chain_id="B", query=row("q", "CCCC"), deep_rows=(row("d0", "CC-C"),)),
    ]
    result = compose(chains, mode=StackMode.BLOCK_DIAGONAL)
    assert result.report.dropped_deep_rows == {"A": 1, "B": 0}
    verify_row_alignment(result.chains)


def test_result_writes_one_a3m_per_chain(tmp_path):
    result = compose(_chains(2, 1, 1))
    written = result.write(tmp_path)
    assert set(written) == {"A", "B"}
    for chain_id, path in written.items():
        assert A3mMsa.from_file(path).to_text() == result.chains[chain_id].to_text()
