"""MSA statistics and the sidecar cache.

Neff is checked against alignments small enough to count by hand. With a 0.8
threshold over L columns a pair clusters when it matches in at least
``ceil(0.8 * L)`` columns, so L = 5 gives a clean boundary at 4 matches.
"""

from __future__ import annotations

import random

import pytest

from cofold_agent.errors import InvalidInputError
from cofold_agent.msa.a3m import A3mMsa, A3mRow
from cofold_agent.msa.stats import (
    SIDECAR_VERSION,
    compute_neff,
    compute_statistics,
    load_or_compute,
    load_sidecar,
    save_sidecar,
)


def msa(*sequences: str, headers: list[str] | None = None) -> A3mMsa:
    names = headers or ["query"] + [f"h{i}" for i in range(len(sequences) - 1)]
    return A3mMsa(A3mRow(header=n, sequence=s) for n, s in zip(names, sequences, strict=True))


# ------------------------------------------------------------------------------ Neff
def test_all_distinct_sequences_each_count_as_one():
    neff, estimate, sampled = compute_neff(msa("AAAAA", "CCCCC", "DDDDD", "EEEEE"))
    assert neff == pytest.approx(4.0)
    assert not estimate and sampled is None


def test_identical_sequences_share_a_cluster():
    # Two copies at weight 1/2 each, plus two singletons.
    assert compute_neff(msa("AAAAA", "AAAAA", "CCCCC", "DDDDD"))[0] == pytest.approx(3.0)


def test_the_eighty_percent_threshold_is_where_it_should_be():
    # 4 of 5 columns identical == 0.8, so these cluster.
    assert compute_neff(msa("AAAAA", "AAAAC"))[0] == pytest.approx(1.0)
    # 3 of 5 == 0.6, so these do not.
    assert compute_neff(msa("AAAAA", "AAACC"))[0] == pytest.approx(2.0)


def test_identity_is_measured_on_match_columns_not_raw_text():
    # The insertion makes the rows differ as text but not as alignment rows.
    assert compute_neff(msa("AAAAA", "AAxyAAA"))[0] == pytest.approx(1.0)


def test_a_custom_threshold_changes_clustering():
    assert compute_neff(msa("AAAAA", "AAACC"), threshold=0.6)[0] == pytest.approx(1.0)
    with pytest.raises(InvalidInputError, match="identity threshold"):
        compute_neff(msa("AAAAA"), threshold=0.0)


def diverse(n: int, length: int = 20, seed: int = 0) -> list[str]:
    """`n` deterministic low-identity rows: no pair clusters at 80 %.

    Seeded rather than arithmetic: a closed-form generator is easy to give an
    accidental period, which silently makes the rows duplicates.
    """
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(length)) for _ in range(n)]


def test_a_redundant_alignment_is_estimated_tightly():
    # 99 near-identical rows plus the query: true Neff is 2 (one cluster of 99
    # at weight 1/99 each, plus the query on its own).
    rows = ["AAAAAAAAAA"] + [f"{'C' * 9}{chr(65 + i % 20)}" for i in range(99)]
    exact, exact_estimate, _ = compute_neff(msa(*rows), max_sequences=1000)
    assert exact_estimate is False
    assert exact == pytest.approx(2.0)

    estimated, is_estimate, sampled = compute_neff(msa(*rows), max_sequences=20, seed=1)
    assert (is_estimate, sampled) == (True, 20)
    # Unscaled, the subsample lands on the same answer. Scaling by depth/sampled
    # would have returned ~10 here — see the module docstring.
    assert estimated == pytest.approx(exact)


def test_a_diverse_alignment_is_estimated_as_a_lower_bound():
    rows = diverse(80)
    exact, _, _ = compute_neff(msa(*rows), max_sequences=1000)
    assert exact == pytest.approx(80.0), "no two rows cluster"

    estimated, is_estimate, sampled = compute_neff(msa(*rows), max_sequences=20, seed=1)
    assert (is_estimate, sampled) == (True, 20)
    assert estimated == pytest.approx(20.0)
    assert estimated <= exact, "an estimate must never overstate effective depth"


# ------------------------------------------------------------------------ statistics
def test_basic_counts():
    stats = compute_statistics(msa("ABCDE", "AB-DE", "ABCD-"))
    assert stats.depth == 3
    assert stats.n_columns == 5
    assert stats.query_length == 5
    assert stats.coverage_profile == (1.0, 1.0, 0.5, 1.0, 0.5)
    assert stats.mean_coverage == pytest.approx(0.8)
    assert stats.gap_fraction == pytest.approx(0.2)


def test_fragment_fraction_counts_poorly_covering_hits():
    stats = compute_statistics(msa("ABCDEFGHIJ", "ABCDEFGHIJ", "AB--------"))
    assert stats.fragment_fraction == pytest.approx(0.5)


def test_a_query_only_alignment_has_no_hits_and_does_not_divide_by_zero():
    stats = compute_statistics(msa("ABCDE"))
    assert stats.depth == 1
    assert stats.fragment_fraction == 0.0
    assert stats.neff == pytest.approx(1.0)


def test_low_coverage_terminal_tails_are_found():
    # 12 uncovered columns at each end, 10 well covered in the middle.
    query = "A" * 34
    hit = "-" * 12 + "A" * 10 + "-" * 12
    stats = compute_statistics(msa(query, hit, hit, hit))
    assert stats.n_terminal_tail is not None
    assert (stats.n_terminal_tail.start, stats.n_terminal_tail.end) == (1, 12)
    assert (stats.c_terminal_tail.start, stats.c_terminal_tail.end) == (23, 34)


def test_a_short_terminal_dip_is_not_a_tail():
    query = "A" * 30
    hit = "---" + "A" * 27
    assert compute_statistics(msa(query, hit)).n_terminal_tail is None


def test_a_wholly_uncovered_alignment_is_not_reported_as_a_tail():
    # That is a bad MSA, not something to trim; coverage says so instead.
    query = "A" * 30
    stats = compute_statistics(msa(query, "-" * 30))
    assert stats.n_terminal_tail is None
    assert stats.c_terminal_tail is None
    assert stats.mean_coverage == 0.0


def test_species_fields_come_from_the_headers():
    stats = compute_statistics(
        msa(
            "ABCDE",
            "AB-DE",
            "ABCD-",
            "ABCDE",
            headers=["query", "sp|P1|A_HUMAN x", "sp|P2|B_HUMAN x", "mystery"],
        )
    )
    assert stats.n_species == 1
    assert stats.max_hits_per_species == 2
    # Stored rounded to 4 decimal places, so compare with that tolerance.
    assert stats.unidentified_species_fraction == pytest.approx(1 / 3, abs=1e-4)


def test_shallow_flag_tracks_neff_per_site():
    assert compute_statistics(msa("ABCDEFGHIJ")).is_shallow

    # Many near-identical rows are still shallow: depth is not effective depth.
    redundant = msa("ABCDEFGHIJ", *[f"ABCDEFGHI{chr(65 + i)}" for i in range(20)])
    assert compute_statistics(redundant).depth == 21
    assert compute_statistics(redundant).is_shallow

    assert not compute_statistics(msa(*diverse(25))).is_shallow


def test_coverage_profile_can_be_suppressed_for_long_chains():
    stats = compute_statistics(msa("ABCDE", "AB-DE"), coverage_profile=False)
    assert stats.coverage_profile == ()
    assert stats.mean_coverage > 0


# --------------------------------------------------------------------------- sidecar
def test_sidecar_round_trip(tmp_path):
    alignment = msa("ABCDE", "AB-DE")
    stats = compute_statistics(alignment)
    path = save_sidecar(tmp_path / "s.json", stats, source_key="protein_abc")
    assert load_sidecar(path, source_key="protein_abc") == stats


def test_sidecar_for_another_chain_is_ignored(tmp_path):
    path = save_sidecar(tmp_path / "s.json", compute_statistics(msa("ABCDE")), source_key="a")
    assert load_sidecar(path, source_key="b") is None


def test_missing_or_corrupt_sidecar_reads_as_absent(tmp_path):
    assert load_sidecar(tmp_path / "absent.json", source_key="a") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_sidecar(bad, source_key="a") is None


def test_stale_schema_version_is_ignored(tmp_path):
    path = tmp_path / "s.json"
    save_sidecar(path, compute_statistics(msa("ABCDE")), source_key="a")
    payload = path.read_text().replace(f'"version": {SIDECAR_VERSION}', '"version": 0')
    path.write_text(payload)
    assert load_sidecar(path, source_key="a") is None


def test_load_or_compute_caches_the_second_call(tmp_path):
    alignment = msa("ABCDE", "AB-DE")
    path = tmp_path / "s.json"
    first, cached = load_or_compute(alignment, path, source_key="k")
    assert not cached
    second, cached_now = load_or_compute(alignment, path, source_key="k")
    assert cached_now and second == first


def test_recompute_overrides_the_cache(tmp_path):
    alignment = msa("ABCDE", "AB-DE")
    path = tmp_path / "s.json"
    load_or_compute(alignment, path, source_key="k")
    _, cached = load_or_compute(alignment, path, source_key="k", recompute=True)
    assert not cached
