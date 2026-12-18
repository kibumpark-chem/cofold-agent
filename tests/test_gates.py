"""The acceptance gates, and the four Goodhart traps they exist to catch.

Every threshold here is stated in the test, not imported, so a change to a
default shows up as a failing test rather than as a quietly different standard.
"""

from __future__ import annotations

import pytest

from cofold_agent.agents.gates import (
    CropBaseline,
    GateInput,
    GateThresholds,
    Regime,
    SeedObservation,
    Verdict,
    evaluate_pair,
    overall_verdict,
)
from cofold_agent.scoring.aggregate import PairScores, QualityFlag


def good_pair(**overrides) -> PairScores:
    """A result that passes every globular gate, before overrides."""
    base = dict(
        chains=("A", "B"),
        iptm=0.85,
        ipsae=0.62,
        ilis=0.41,
        lia=400,
        clia=28,
        n_contacts=120,
        n_clashes=0,
        buried_area_A2=1450.0,
        interface_residues={"A": [10, 11, 12, 13], "B": [40, 41, 42, 43]},
    )
    base.update(overrides)
    return PairScores(**base)


def gate(**overrides) -> GateInput:
    return GateInput(**overrides)


# ------------------------------------------------------------------- thresholds
def test_globular_defaults_are_the_agreed_numbers():
    t = GateThresholds.for_regime(Regime.GLOBULAR)
    assert (t.min_bsa_A2, t.soft_bsa_A2) == (400.0, 600.0)
    assert (t.min_cb_contacts, t.min_heavy_contacts) == (5, 10)
    assert t.min_kept_residues == 40
    assert (t.min_ipsae, t.min_ilis) == (0.50, 0.25)


def test_peptide_defaults_are_the_agreed_numbers():
    t = GateThresholds.for_regime(Regime.PEPTIDE_OR_SLIM)
    assert t.min_bsa_A2 == 200.0
    assert (t.min_cb_contacts, t.min_heavy_contacts) == (3, 6)
    assert t.min_kept_residues == 10
    assert (t.min_ipsae, t.min_ilis) == (0.40, 0.223)


@pytest.mark.parametrize(
    "lengths, expected",
    [
        ({"A": 300, "B": 280}, Regime.GLOBULAR),
        ({"A": 300, "B": 40}, Regime.PEPTIDE_OR_SLIM),
        ({"A": 300, "B": 25}, Regime.PEPTIDE_OR_SLIM),
        ({"A": 41, "B": 300}, Regime.GLOBULAR),
    ],
)
def test_the_regime_is_chosen_from_chain_length(lengths, expected):
    assert GateThresholds.for_chain_lengths(lengths).regime is expected


def test_a_declared_peptide_selects_the_peptide_regime():
    chosen = GateThresholds.for_chain_lengths({"A": 300, "B": 200}, declared_peptides={"B"})
    assert chosen.regime is Regime.PEPTIDE_OR_SLIM


def test_a_real_peptide_interface_passes_peptide_but_fails_globular():
    # The reason two regimes exist: judging a SLiM by globular thresholds
    # rejects biology that is real.
    peptide = good_pair(buried_area_A2=280.0, clia=4, n_contacts=8, ipsae=0.44, ilis=0.24)
    assert evaluate_pair(
        peptide, gate(thresholds=GateThresholds.for_regime(Regime.PEPTIDE_OR_SLIM))
    ).accepted
    assert not evaluate_pair(
        peptide, gate(thresholds=GateThresholds.for_regime(Regime.GLOBULAR))
    ).accepted


# ----------------------------------------------------------------- basic accept
def test_a_good_interface_is_accepted():
    result = evaluate_pair(good_pair(), gate())
    assert result.verdict is Verdict.ACCEPT
    assert result.failures == ()
    assert QualityFlag.CONFIDENT_AND_CONTACTING in result.flags


def test_acceptance_requires_all_of_the_conjunction():
    # Each of these alone is enough to reject, which is the point: no single
    # artifact can satisfy all of them at once.
    for field, value in (
        ("ipsae", 0.49),
        ("ilis", 0.24),
        ("clia", 4),
        ("n_contacts", 9),
        ("buried_area_A2", 399.0),
    ):
        result = evaluate_pair(good_pair(**{field: value}), gate())
        assert not result.accepted, f"{field}={value} should have been rejected"


def test_a_small_but_sufficient_interface_passes_with_a_warning():
    result = evaluate_pair(good_pair(buried_area_A2=500.0), gate())
    assert result.accepted
    assert any("small" in warning for warning in result.warnings)
    assert QualityFlag.TINY_INTERFACE in result.flags


# ----------------------------------------------------- trap 1: clashing geometry
def test_a_clashing_interface_is_rejected_however_it_scores():
    result = evaluate_pair(good_pair(n_clashes=3, ipsae=0.95, ilis=0.9), gate())
    assert not result.accepted
    assert QualityFlag.CLASHING in result.flags
    assert any("physically impossible" in failure for failure in result.failures)


def test_the_predictors_own_clash_flag_is_honoured():
    result = evaluate_pair(good_pair(), gate(global_has_clash=1.0))
    assert not result.accepted
    assert QualityFlag.CLASHING in result.flags


# -------------------------------------------- trap 2: confident but not touching
def test_confident_pae_with_no_contacts_is_rejected():
    near_miss = good_pair(clia=0, lia=500, n_contacts=0, ilis=0.0, buried_area_A2=0.0)
    result = evaluate_pair(near_miss, gate())
    assert not result.accepted
    assert QualityFlag.NO_PHYSICAL_CONTACT in result.flags
    assert any("near-miss" in failure for failure in result.failures)


def test_high_iptm_cannot_rescue_an_interface_with_no_contacts():
    result = evaluate_pair(
        good_pair(clia=0, lia=500, n_contacts=0, buried_area_A2=0.0, ipsae=0.99, ilis=0.0),
        gate(current_iptm=0.97),
    )
    assert not result.accepted


# -------------------------------------------------------- trap 3: over-cropping
def credible_baseline(**overrides) -> CropBaseline:
    base = dict(
        attempt=1,
        clia=20,
        iptm=0.55,
        high_plddt_interface_residues={"A": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]},
    )
    base.update(overrides)
    return CropBaseline(**base)


def test_a_crop_that_removes_the_interface_while_iptm_rises_is_rejected():
    # The reward-hacking pattern: a better score for a smaller interface.
    cropped = good_pair(interface_residues={"A": [10, 11], "B": [40, 41]})
    result = evaluate_pair(
        cropped,
        gate(
            baseline=credible_baseline(),
            cropped_chains={"A": 120},
            current_iptm=0.88,
        ),
    )
    assert not result.accepted
    assert QualityFlag.OVERCROPPED in result.flags
    assert any("reward-hacking" in failure for failure in result.failures)


def test_the_same_crop_is_only_warned_about_when_iptm_did_not_rise():
    cropped = good_pair(interface_residues={"A": [10, 11], "B": [40, 41]})
    result = evaluate_pair(
        cropped,
        gate(baseline=credible_baseline(), cropped_chains={"A": 120}, current_iptm=0.40),
    )
    assert result.accepted
    assert any("did not rise" in warning for warning in result.warnings)


def test_a_crop_that_keeps_the_interface_is_fine():
    kept = good_pair(interface_residues={"A": [10, 11, 12, 13, 14, 15, 16, 17], "B": [40]})
    result = evaluate_pair(
        kept,
        gate(baseline=credible_baseline(), cropped_chains={"A": 120}, current_iptm=0.90),
    )
    assert result.accepted


def test_a_failed_baseline_does_not_block_every_later_crop():
    # A baseline with no interface would make "the crop removed it" vacuously
    # true, blocking every crop after a bad first attempt.
    weak = CropBaseline(attempt=1, clia=1, iptm=0.2, high_plddt_interface_residues={"A": [10]})
    result = evaluate_pair(
        good_pair(interface_residues={"A": [99], "B": [40]}),
        gate(baseline=weak, cropped_chains={"A": 120}, current_iptm=0.9),
    )
    assert result.accepted
    assert any("too little interface to judge" in w for w in result.warnings)


def test_cropping_below_the_length_floor_is_rejected():
    result = evaluate_pair(good_pair(), gate(cropped_chains={"A": 30}))
    assert not result.accepted
    assert QualityFlag.OVERCROPPED in result.flags
    assert any("40-residue floor" in failure for failure in result.failures)


def test_the_peptide_regime_allows_a_much_shorter_crop():
    thresholds = GateThresholds.for_regime(Regime.PEPTIDE_OR_SLIM)
    assert evaluate_pair(
        good_pair(), gate(thresholds=thresholds, cropped_chains={"A": 12})
    ).accepted
    assert not evaluate_pair(
        good_pair(), gate(thresholds=thresholds, cropped_chains={"A": 9})
    ).accepted


# -------------------------------------------------------- trap 4: single-seed flukes
def seed(index: int, *, good: bool = True, residues: list[int] | None = None) -> SeedObservation:
    return SeedObservation(
        seed=index,
        ipsae=0.62 if good else 0.20,
        ilis=0.41 if good else 0.05,
        interface_residues={"A": residues if residues is not None else [10, 11, 12, 13]},
    )


def test_one_good_seed_among_several_is_rejected():
    result = evaluate_pair(
        good_pair(),
        gate(seeds=(seed(1), seed(2, good=False), seed(3, good=False))),
    )
    assert not result.accepted
    assert QualityFlag.SINGLE_SEED_OUTLIER in result.flags
    assert any("sampling noise" in failure for failure in result.failures)


def test_two_agreeing_seeds_are_accepted():
    result = evaluate_pair(good_pair(), gate(seeds=(seed(1), seed(2), seed(3, good=False))))
    assert result.accepted
    assert any("seeds agree" in passed for passed in result.passed)


def test_passing_seeds_that_disagree_about_the_interface_are_rejected():
    # Two confident seeds predicting different interfaces is not consensus.
    result = evaluate_pair(
        good_pair(),
        gate(
            seeds=(
                seed(1, residues=[10, 11, 12, 13]),
                seed(2, residues=[80, 81, 82, 83]),
                seed(3, good=False),
            )
        ),
    )
    assert not result.accepted
    assert QualityFlag.SINGLE_SEED_OUTLIER in result.flags
    assert any("different interfaces" in failure for failure in result.failures)


def test_partial_overlap_at_the_jaccard_threshold_is_accepted():
    # 4 shared of 6 union = 0.67, above the 0.5 floor.
    result = evaluate_pair(
        good_pair(),
        gate(
            seeds=(
                seed(1, residues=[10, 11, 12, 13]),
                seed(2, residues=[11, 12, 13, 14]),
                seed(3, good=False),
            )
        ),
    )
    assert result.accepted


def test_too_few_seeds_means_consensus_is_not_checked_rather_than_assumed():
    result = evaluate_pair(good_pair(), gate(seeds=(seed(1), seed(2))))
    assert result.accepted
    assert any("consensus needs" in warning for warning in result.warnings)


# ------------------------------------------------------------ missing measurements
@pytest.mark.parametrize(
    "field", ["ipsae", "ilis", "clia", "n_contacts", "buried_area_A2", "n_clashes"]
)
def test_an_unmeasured_metric_fails_the_gate_and_is_named(field: str):
    # Treating "not measured" as passing is how a false positive gets through.
    result = evaluate_pair(good_pair(**{field: None}), gate())
    assert not result.accepted
    assert any(
        field.split("_")[0] in reason.lower() or field in reason for reason in result.unmeasured
    )
    assert any("unavailable" in failure for failure in result.failures)


# ------------------------------------------------------------------- overall
def test_overall_accepts_when_any_interface_passes():
    good = evaluate_pair(good_pair(), gate())
    bad = evaluate_pair(good_pair(chains=("A", "C"), ipsae=0.1, ilis=0.0), gate())
    assert overall_verdict((good, bad)) is Verdict.ACCEPT


def test_overall_rejects_when_anything_clashes():
    good = evaluate_pair(good_pair(), gate())
    clashing = evaluate_pair(good_pair(chains=("A", "C"), n_clashes=5), gate())
    assert overall_verdict((good, clashing)) is Verdict.REJECT


def test_overall_rejects_when_there_is_nothing_to_judge():
    assert overall_verdict(()) is Verdict.REJECT
