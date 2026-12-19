"""ipSAE and the LIS family, against matrices small enough to work out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cofold_agent.errors import InvalidInputError
from cofold_agent.scoring.ipsae import DEFAULT_MIN_D0, compute_d0, compute_ipsae
from cofold_agent.scoring.lis import compute_lis

CHAINS_2x2 = ["A", "A", "B", "B"]


def pae_matrix(block_ab: list[list[float]], block_ba: list[list[float]] | None = None):
    """A 4x4 PAE: 2 tokens of chain A, 2 of chain B, with explicit cross blocks."""
    matrix = np.full((4, 4), 30.0)
    matrix[np.ix_([0, 1], [0, 1])] = 0.5
    matrix[np.ix_([2, 3], [2, 3])] = 0.5
    matrix[np.ix_([0, 1], [2, 3])] = np.asarray(block_ab, dtype=float)
    reverse = block_ab if block_ba is None else block_ba
    matrix[np.ix_([2, 3], [0, 1])] = np.asarray(reverse, dtype=float).T
    return matrix


# ------------------------------------------------------------------------------ d0
def test_d0_follows_the_tm_score_formula():
    # 1.24 * cbrt(100 - 15) - 1.8
    expected = 1.24 * (85 ** (1 / 3)) - 1.8
    assert float(compute_d0(100, min_d0=0.1)) == pytest.approx(expected)


def test_d0_is_floored_and_the_floor_is_the_ipsae2_default():
    assert DEFAULT_MIN_D0 == 2.0, "IPSAE2 >= v0.1.13 raised the protein floor from 1.0"
    # Short alignments would otherwise give a tiny or negative d0.
    assert float(compute_d0(20, min_d0=2.0)) == 2.0
    assert float(compute_d0(20, min_d0=1.0)) == 1.0
    assert float(compute_d0(2, min_d0=2.0)) == 2.0


def test_d0_stays_real_below_fifteen_residues():
    value = compute_d0(np.array([0, 5, 14, 15, 16]), min_d0=0.01)
    assert np.all(np.isfinite(value)), "cbrt keeps negative arguments real"


def test_d0_grows_with_length():
    lengths = np.array([50, 100, 200, 400])
    values = compute_d0(lengths, min_d0=0.1)
    assert np.all(np.diff(values) > 0)


# --------------------------------------------------------------------------- ipSAE
def test_ipsae_matches_a_hand_computed_value():
    # Chain A token 0 sees both B tokens at PAE 2; token 1 sees neither.
    pae = pae_matrix([[2.0, 2.0], [25.0, 25.0]])
    result = compute_ipsae(pae, CHAINS_2x2, "A", "B", pae_cutoff=10.0, min_d0=2.0)

    # n0 = 2 -> d0 floors at 2.0 -> each term is 1/(1+(2/2)^2) = 0.5
    assert result.forward.n0_res == 2
    assert result.forward.d0_res == pytest.approx(2.0)
    assert result.forward.ipsae == pytest.approx(0.5)
    assert result.forward.best_token == 0


def test_lower_pae_scores_higher():
    close = compute_ipsae(pae_matrix([[1.0, 1.0], [1.0, 1.0]]), CHAINS_2x2, "A", "B")
    far = compute_ipsae(pae_matrix([[8.0, 8.0], [8.0, 8.0]]), CHAINS_2x2, "A", "B")
    assert close.max > far.max


def test_tokens_above_the_cutoff_are_excluded_entirely():
    # One excellent pair and one terrible one: the terrible one is filtered out,
    # so the score reflects only what passed.
    pae = pae_matrix([[1.0, 40.0], [40.0, 40.0]])
    result = compute_ipsae(pae, CHAINS_2x2, "A", "B", pae_cutoff=10.0, min_d0=2.0)
    assert result.forward.n0_res == 1
    assert result.forward.ipsae == pytest.approx(1 / (1 + (1.0 / 2.0) ** 2))


def test_ipsae_is_zero_not_nan_when_nothing_passes():
    result = compute_ipsae(pae_matrix([[30.0, 30.0], [30.0, 30.0]]), CHAINS_2x2, "A", "B")
    assert result.forward.ipsae == 0.0
    assert result.reverse.ipsae == 0.0
    assert result.max == 0.0
    assert not math.isnan(result.max)
    assert result.forward.best_token is None
    assert result.n_pairs_passing == 0


# --------------------------------------------------------- directional asymmetry
def test_direction_is_reported_separately_and_can_differ():
    # A->B is confident, B->A is not: PAE is not symmetric.
    pae = pae_matrix([[1.0, 1.0], [1.0, 1.0]], block_ba=[[25.0, 25.0], [25.0, 25.0]])
    result = compute_ipsae(pae, CHAINS_2x2, "A", "B", pae_cutoff=10.0)

    assert result.forward.ipsae > 0.5
    assert result.reverse.ipsae == 0.0
    assert result.max == result.forward.ipsae
    assert result.min == 0.0
    assert result.asymmetry == pytest.approx(result.forward.ipsae)


def test_directions_carry_their_chain_labels():
    result = compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "B")
    assert (result.forward.source_chain, result.forward.target_chain) == ("A", "B")
    assert (result.reverse.source_chain, result.reverse.target_chain) == ("B", "A")


def test_a_symmetric_matrix_scores_the_same_both_ways():
    result = compute_ipsae(pae_matrix([[3.0, 3.0], [3.0, 3.0]]), CHAINS_2x2, "A", "B")
    assert result.forward.ipsae == pytest.approx(result.reverse.ipsae)
    assert result.asymmetry == pytest.approx(0.0)


def test_swapping_the_chain_arguments_swaps_the_directions():
    pae = pae_matrix([[1.0, 1.0], [1.0, 1.0]], block_ba=[[25.0, 25.0], [25.0, 25.0]])
    forward = compute_ipsae(pae, CHAINS_2x2, "A", "B")
    backward = compute_ipsae(pae, CHAINS_2x2, "B", "A")
    assert backward.forward.ipsae == pytest.approx(forward.reverse.ipsae)
    assert backward.max == pytest.approx(forward.max)


# ----------------------------------------------------------------- d0 conventions
def test_both_d0_conventions_are_reported():
    # The floor hides the difference on tiny inputs, so use chains long enough
    # that d0 is actually length-driven: 60 tokens each.
    size = 60
    chains = ["A"] * size + ["B"] * size
    pae = np.full((2 * size, 2 * size), 0.5)
    pae[np.ix_(range(size), range(size, 2 * size))] = 4.0
    pae[np.ix_(range(size, 2 * size), range(size))] = 4.0

    result = compute_ipsae(pae, chains, "A", "B", pae_cutoff=10.0, min_d0=2.0)
    forward = result.forward

    assert forward.n0_res == size, "every token of B passed the cutoff"
    assert forward.n0_chn == 2 * size
    assert forward.d0_res == pytest.approx(float(compute_d0(size, 2.0)))
    assert forward.d0_chn == pytest.approx(float(compute_d0(2 * size, 2.0)))
    assert forward.d0_chn > forward.d0_res

    # A larger d0 divides the error down, so the chain-level convention scores higher.
    assert forward.ipsae_d0chn > forward.ipsae
    assert forward.ipsae == pytest.approx(1 / (1 + (4.0 / forward.d0_res) ** 2))
    assert forward.ipsae_d0chn == pytest.approx(1 / (1 + (4.0 / forward.d0_chn) ** 2))


def test_the_floor_can_make_the_two_conventions_coincide():
    # Below the floor both d0 values clamp to the same number, which is the
    # floor doing its job rather than a bug.
    result = compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "B", min_d0=2.0)
    assert result.forward.d0_res == result.forward.d0_chn == 2.0
    assert result.forward.ipsae == pytest.approx(result.forward.ipsae_d0chn)


def test_cutoff_is_recorded_on_the_result():
    result = compute_ipsae(
        pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "B", pae_cutoff=15.0, min_d0=1.0
    )
    assert (result.pae_cutoff, result.min_d0) == (15.0, 1.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"pae_cutoff": 0}, "pae_cutoff"),
        ({"min_d0": -1}, "min_d0"),
    ],
)
def test_invalid_settings_are_refused(kwargs, match):
    with pytest.raises(InvalidInputError, match=match):
        compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "B", **kwargs)


def test_a_chain_against_itself_is_refused():
    with pytest.raises(InvalidInputError, match="two different chains"):
        compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "A")


def test_an_absent_chain_names_the_ones_present():
    with pytest.raises(InvalidInputError, match="no tokens"):
        compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "Z")


def test_token_count_must_match_the_matrix():
    with pytest.raises(InvalidInputError, match="tokens"):
        compute_ipsae(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), ["A", "B"], "A", "B")


# ----------------------------------------------------------------------- LIS family
def test_lis_matches_the_hand_computed_transform():
    # All four cross pairs at PAE 6: (12 - 6) / 12 = 0.5
    result = compute_lis(pae_matrix([[6.0, 6.0], [6.0, 6.0]]), CHAINS_2x2, "A", "B")
    assert result.lis == pytest.approx(0.5)
    assert result.lia == 4


def test_pae_exactly_at_the_lis_cutoff_is_excluded():
    # AFM-LIS masks with `pae_matrix < pae_cutoff`, strictly, so a pair sitting
    # exactly on the cutoff transforms to 0 and is counted by neither LIA nor
    # the mean. Verified against flyark/AFM-LIS.
    result = compute_lis(pae_matrix([[12.0, 12.0], [12.0, 12.0]]), CHAINS_2x2, "A", "B")
    assert result.lis == pytest.approx(0.0)
    assert result.lia == 0


def test_pae_just_inside_the_lis_cutoff_is_included():
    result = compute_lis(pae_matrix([[11.99, 11.99], [11.99, 11.99]]), CHAINS_2x2, "A", "B")
    assert result.lia == 4
    assert result.lis > 0.0


def test_the_two_metrics_use_opposite_cutoff_conventions():
    # Not an inconsistency to tidy up: ipsae2 masks with `<=` and AFM-LIS with
    # `<`, and each is matched to its own reference rather than to the other.
    at_cutoff = pae_matrix([[10.0, 10.0], [10.0, 10.0]])
    ipsae = compute_ipsae(at_cutoff, CHAINS_2x2, "A", "B", pae_cutoff=10.0)
    assert ipsae.forward.n0_res == 2, "ipSAE includes the boundary"

    lis = compute_lis(at_cutoff, CHAINS_2x2, "A", "B", pae_cutoff=10.0)
    assert lis.lia == 0, "LIS excludes it"


def test_pae_above_the_cutoff_is_excluded():
    result = compute_lis(pae_matrix([[6.0, 13.0], [13.0, 13.0]]), CHAINS_2x2, "A", "B")
    assert result.lia == 1
    assert result.lis == pytest.approx(0.5)


def test_contacts_restrict_clis_and_clia():
    pae = pae_matrix([[6.0, 6.0], [6.0, 6.0]])
    contacts = np.array([[True, False], [False, False]])
    result = compute_lis(pae, CHAINS_2x2, "A", "B", contact_map=contacts)
    assert result.lia == 4
    assert result.clia == 1
    assert result.clis == pytest.approx(0.5)
    assert result.ilis == pytest.approx(math.sqrt(0.5 * 0.5))


def test_confident_but_not_touching_drives_ilis_to_zero():
    # The near-miss this metric exists to catch: good PAE, nothing in contact.
    pae = pae_matrix([[2.0, 2.0], [2.0, 2.0]])
    contacts = np.zeros((2, 2), dtype=bool)
    result = compute_lis(pae, CHAINS_2x2, "A", "B", contact_map=contacts)
    assert result.lis > 0.8
    assert result.clis == 0.0
    assert result.clia == 0
    assert result.ilis == 0.0
    assert result.confident_but_not_touching


def test_ilis_is_the_geometric_mean():
    pae = pae_matrix([[3.0, 9.0], [9.0, 9.0]])
    contacts = np.array([[True, False], [False, False]])
    result = compute_lis(pae, CHAINS_2x2, "A", "B", contact_map=contacts)
    assert result.ilis == pytest.approx(math.sqrt(result.lis * result.clis))


def test_no_contact_map_means_not_measured_rather_than_zero():
    result = compute_lis(pae_matrix([[2.0, 2.0], [2.0, 2.0]]), CHAINS_2x2, "A", "B")
    assert result.contacts_available is False
    assert result.clia == 0 and result.ilis == 0.0
    assert not result.confident_but_not_touching, "absence of data is not a verdict"


def test_lis_is_zero_not_nan_when_nothing_passes():
    result = compute_lis(
        pae_matrix([[30.0, 30.0], [30.0, 30.0]]),
        CHAINS_2x2,
        "A",
        "B",
        contact_map=np.ones((2, 2), dtype=bool),
    )
    for value in (result.lis, result.clis, result.ilis):
        assert value == 0.0 and not math.isnan(value)
    assert result.lia == 0 and result.clia == 0


def test_both_directions_are_kept_and_averaged():
    pae = pae_matrix([[0.0, 0.0], [0.0, 0.0]], block_ba=[[12.0, 12.0], [12.0, 12.0]])
    result = compute_lis(pae, CHAINS_2x2, "A", "B")
    assert result.lis_forward == pytest.approx(1.0)
    assert result.lis_reverse == pytest.approx(0.0)
    assert result.lis == pytest.approx(0.5)


def test_a_mis_shaped_contact_map_is_refused():
    with pytest.raises(InvalidInputError, match="contact_map"):
        compute_lis(
            pae_matrix([[2.0, 2.0], [2.0, 2.0]]),
            CHAINS_2x2,
            "A",
            "B",
            contact_map=np.ones((3, 3), dtype=bool),
        )
