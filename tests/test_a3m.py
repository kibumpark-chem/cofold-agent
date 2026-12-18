"""The a3m model: match columns, slicing, masking, subsampling.

The through-line: character *i* of an a3m row is not column *i*. Lowercase
insertions occupy no column, so every operation here walks rows rather than
slicing strings, and every test that matters involves a row with insertions.
"""

from __future__ import annotations

import pytest

from cofold_agent.errors import InvalidInputError
from cofold_agent.msa.a3m import (
    A3mMsa,
    A3mRow,
    all_gap_row,
    match_columns,
    n_match_columns,
    parse_a3m,
)
from cofold_agent.types import parse_ranges

# query columns:        1 2 3 4 5 6 7 8
QUERY = "ABCDEFGH"
# "xy" is an insertion anchored between columns 2 and 3.
WITH_INSERT = "ABxyCDEFGH"
SIMPLE = """\
>query
ABCDEFGH
>hit_plain
AB-DEFGH
>hit_insert
ABxyCDEFGH
"""


@pytest.fixture
def msa() -> A3mMsa:
    return parse_a3m(SIMPLE)


# --------------------------------------------------------------------- projections
def test_insertions_do_not_occupy_columns():
    assert match_columns(WITH_INSERT) == QUERY
    assert n_match_columns(WITH_INSERT) == 8
    assert len(WITH_INSERT) == 10, "the raw row is longer than the alignment is wide"


def test_dot_is_an_insertion_gap_not_a_column():
    assert match_columns("AB..CDEFGH") == QUERY


def test_gaps_occupy_columns_but_contribute_no_residue():
    row = A3mRow(header="h", sequence="AB-DEFGH")
    assert row.n_columns == 8
    assert row.n_residues == 7


def test_all_gap_row_is_recognised():
    assert all_gap_row(8).is_all_gap()
    assert not A3mRow(header="h", sequence="AB-DEFGH").is_all_gap()


# -------------------------------------------------------------------------- parsing
def test_parse_round_trip(msa: A3mMsa):
    assert msa.depth == 3
    assert msa.n_columns == 8
    assert msa.query.header == "query"
    assert [r.header for r in msa.hits] == ["hit_plain", "hit_insert"]
    assert parse_a3m(msa.to_text()).to_text() == msa.to_text()


def test_wrapped_sequence_lines_are_joined():
    wrapped = parse_a3m(">query\nABCD\nEFGH\n>h\nAB-DEFGH\n")
    assert wrapped.query.sequence == QUERY


@pytest.mark.parametrize(
    "text, match",
    [
        ("ABCDEFGH\n", "before the first"),
        ("", "no records"),
        (">query\nABCDEFGH\n>h\nABC\n", "match columns"),  # not rectangular
        (">query\nABcDEFGH\n", "no insertions"),  # query defines the columns
        (">query\nAB-DEFGH\n", "no gaps"),
        (">query\nAB1DEFGH\n", "not valid in a3m"),
    ],
)
def test_malformed_alignments_are_rejected(text: str, match: str):
    with pytest.raises(InvalidInputError, match=match):
        parse_a3m(text)


def test_validation_can_be_skipped_for_intermediate_states():
    assert parse_a3m(">query\nABC\n>h\nAB\n", validate=False).depth == 2


# -------------------------------------------------------------------------- slicing
def test_slice_keeps_an_interior_insertion(msa: A3mMsa):
    sliced = msa.slice_columns(parse_ranges("1-4"))
    assert sliced.query.sequence == "ABCD"
    by_header = {r.header: r.sequence for r in sliced.rows}
    # xy sits between columns 2 and 3, both kept and still adjacent.
    assert by_header["hit_insert"] == "ABxyCD"
    assert by_header["hit_plain"] == "AB-D"
    sliced.validate()


def test_slice_drops_an_insertion_whose_right_neighbour_is_cut(msa: A3mMsa):
    # Keep 1-2 and 5-8: column 3 goes, so the insertion before it loses its anchor.
    sliced = msa.slice_columns(parse_ranges("1-2:5-8"))
    by_header = {r.header: r.sequence for r in sliced.rows}
    assert by_header["hit_insert"] == "ABEFGH"
    assert sliced.n_columns == 6
    sliced.validate()


def test_slice_drops_an_insertion_whose_left_neighbour_is_cut():
    # "pq" sits between columns 3 and 4; dropping column 3 strands it.
    text = ">query\nABCDEFGH\n>h\nABCpqDEFGH\n"
    sliced = parse_a3m(text).slice_columns(parse_ranges("1-2:4-8"))
    assert sliced.hits[0].sequence == "ABDEFGH"


def test_slice_drops_leading_and_trailing_insertions():
    text = ">query\nABCD\n>h\nzzABCDzz\n"
    sliced = parse_a3m(text).slice_columns(parse_ranges("1-4"))
    assert sliced.hits[0].sequence == "ABCD"


def test_adjacent_ranges_behave_like_one_range(msa: A3mMsa):
    joined = msa.slice_columns(parse_ranges("1-8"))
    split = msa.slice_columns(parse_ranges("1-4:5-8"))
    assert joined.to_text() == split.to_text() == msa.to_text()


def test_slice_preserves_rectangularity_for_every_row(msa: A3mMsa):
    sliced = msa.slice_columns(parse_ranges("2-3:6-7"))
    assert sliced.n_columns == 4
    assert {r.n_columns for r in sliced.rows} == {4}


def test_slice_past_the_end_is_refused(msa: A3mMsa):
    with pytest.raises(InvalidInputError, match="past the end"):
        msa.slice_columns(parse_ranges("1-99"))
    with pytest.raises(InvalidInputError, match="no ranges"):
        msa.slice_columns([])


# -------------------------------------------------------------------------- masking
def test_masking_never_touches_the_query(msa: A3mMsa):
    masked, columns = msa.mask_columns(0.5, seed=1)
    assert masked.query.sequence == QUERY
    assert len(columns) == 4


def test_masked_columns_become_unknown_residues_in_every_hit(msa: A3mMsa):
    # X, not a gap: masking says "unknown here", while a gap would assert the
    # hit has no residue there, which is a different claim about the alignment.
    masked, columns = msa.mask_columns(0.5, seed=1)
    for row in masked.hits:
        projection = row.projection
        for column in columns:
            assert projection[column] in ("X", "-")
    assert any("X" in row.projection for row in masked.hits)


def test_masking_leaves_existing_gaps_alone(msa: A3mMsa):
    # hit_plain has a gap at column 2; there is nothing there to mask, and
    # writing a residue would invent one.
    masked, _ = msa.mask_columns(1.0, seed=1)
    plain = {r.header: r for r in masked.hits}["hit_plain"]
    assert plain.projection == "AB-DEFGH".replace("A", "X").replace("B", "X").replace(
        "D", "X"
    ).replace("E", "X").replace("F", "X").replace("G", "X").replace("H", "X")
    assert plain.projection[2] == "-"


def test_masking_keeps_the_alignment_rectangular_and_valid(msa: A3mMsa):
    masked, _ = msa.mask_columns(0.5, seed=4)
    masked.validate()
    assert masked.n_columns == msa.n_columns
    assert {row.n_columns for row in masked.rows} == {msa.n_columns}
    assert masked.rows[0].sequence == msa.query.sequence, "row 0 untouched"


def test_the_mask_character_must_be_a_match_character(msa: A3mMsa):
    with pytest.raises(InvalidInputError, match="mask_char"):
        msa.mask_columns(0.5, seed=1, mask_char="x")
    with pytest.raises(InvalidInputError, match="mask_char"):
        msa.mask_columns(0.5, seed=1, mask_char="XY")


def test_masking_preserves_insertions_and_width(msa: A3mMsa):
    masked, _ = msa.mask_columns(0.5, seed=3)
    insert_row = {r.header: r for r in masked.hits}["hit_insert"]
    assert "xy" in insert_row.sequence
    masked.validate()


def test_masking_is_reproducible_from_the_seed(msa: A3mMsa):
    first, cols_a = msa.mask_columns(0.4, seed=7)
    second, cols_b = msa.mask_columns(0.4, seed=7)
    assert first.to_text() == second.to_text()
    assert cols_a == cols_b
    third, cols_c = msa.mask_columns(0.4, seed=8)
    assert cols_c != cols_a or third.to_text() != first.to_text()


def test_per_row_masking_differs_between_rows():
    rows = [A3mRow(header="query", sequence="A" * 20)]
    rows += [A3mRow(header=f"h{i}", sequence="C" * 20) for i in range(6)]
    masked, columns = A3mMsa(rows).mask_columns(0.5, seed=2, per_row=True)
    assert columns == (), "per-row masking has no single column set to report"
    assert len({r.sequence for r in masked.hits}) > 1


def test_zero_fraction_is_a_no_op(msa: A3mMsa):
    masked, columns = msa.mask_columns(0.0, seed=1)
    assert masked.to_text() == msa.to_text()
    assert columns == ()


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_out_of_range_mask_fraction_is_refused(msa: A3mMsa, fraction: float):
    with pytest.raises(InvalidInputError, match="mask fraction"):
        msa.mask_columns(fraction, seed=1)


# ---------------------------------------------------------------------- subsampling
@pytest.fixture
def deep() -> A3mMsa:
    rows = [A3mRow(header="query", sequence="ABCDE")]
    rows += [A3mRow(header=f"h{i}", sequence="ABCD-") for i in range(9)]
    return A3mMsa(rows)


def test_subsample_top_keeps_the_query_and_the_first_rows(deep: A3mMsa):
    reduced = deep.subsample(4)
    assert reduced.depth == 4
    assert [r.header for r in reduced.rows] == ["query", "h0", "h1", "h2"]


def test_subsample_random_keeps_the_query_first_and_is_seeded(deep: A3mMsa):
    a = deep.subsample(5, strategy="random", seed=11)
    b = deep.subsample(5, strategy="random", seed=11)
    assert a.query.header == "query"
    assert a.depth == 5
    assert [r.header for r in a.rows] == [r.header for r in b.rows]


def test_subsample_is_a_no_op_when_already_shallow(deep: A3mMsa):
    assert deep.subsample(50) is deep


def test_depth_ladder_is_monotonic(deep: A3mMsa):
    depths = [deep.subsample(n).depth for n in (8, 4, 2, 1)]
    assert depths == [8, 4, 2, 1]


def test_subsample_rejects_bad_arguments(deep: A3mMsa):
    with pytest.raises(InvalidInputError, match="at least 1"):
        deep.subsample(0)
    with pytest.raises(InvalidInputError, match="unknown subsample strategy"):
        deep.subsample(3, strategy="clever")


# --------------------------------------------------------------------------- misc
def test_projection_matrix_shape_and_content(msa: A3mMsa):
    matrix = msa.projection_matrix()
    assert matrix.shape == (3, 8)
    assert bytes(matrix[0]).decode() == QUERY
    assert bytes(matrix[2]).decode() == QUERY, "insertions are absent from the projection"
    assert msa.projection_matrix() is matrix, "cached"


def test_single_sequence_alignment(tmp_path):
    msa = A3mMsa.from_sequence("ACDEF")
    assert msa.depth == 1 and msa.n_columns == 5
    written = msa.write(tmp_path / "x.a3m")
    assert A3mMsa.from_file(written).to_text() == msa.to_text()


def test_select_always_keeps_the_query_first(deep: A3mMsa):
    assert [r.header for r in deep.select([3, 1]).rows] == ["query", "h2", "h0"]


def test_empty_alignment_is_refused():
    with pytest.raises(InvalidInputError, match="at least a query"):
        A3mMsa([])
