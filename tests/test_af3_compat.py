"""AF3's residue-id normalization, mirrored.

These maps are copied from AlphaFold 3, so the risk is that the copy drifts.
`test_mirrored_maps_match_an_installed_af3` re-derives them from a real AF3 when
one is importable and is skipped otherwise, which is the usual case here.
"""

from __future__ import annotations

import pytest

from cofold_agent.errors import InvalidInputError
from cofold_agent.msa.af3_compat import (
    DNA_TO_ID,
    PROTEIN_TO_ID,
    RNA_TO_ID,
    canonical_projection,
    check_against_af3,
    collapses_to_same_id,
    residue_map,
)
from cofold_agent.types import ChainKind


@pytest.mark.parametrize(
    "first, second",
    [("B", "D"), ("Z", "E"), ("U", "C"), ("J", "X"), ("O", "X"), ("J", "O")],
)
def test_protein_letters_af3_cannot_tell_apart(first: str, second: str):
    assert collapses_to_same_id(first, second)
    assert canonical_projection(first) == canonical_projection(second)


@pytest.mark.parametrize("first, second", [("A", "C"), ("D", "E"), ("K", "R")])
def test_distinct_residues_stay_distinct(first: str, second: str):
    assert not collapses_to_same_id(first, second)


def test_gaps_encode_to_their_own_id_in_every_map():
    assert PROTEIN_TO_ID["-"] == RNA_TO_ID["-"] == DNA_TO_ID["-"] == 21
    assert canonical_projection("-") != canonical_projection("A")


def test_projection_length_is_preserved():
    assert len(canonical_projection("ACD-EF")) == 6


def test_nucleic_maps_collapse_everything_but_their_bases():
    # RNA keeps A/G/C/U; DNA keeps A/G/C/T. Anything else is unknown-nucleotide.
    assert collapses_to_same_id("T", "N", ChainKind.RNA)
    assert not collapses_to_same_id("A", "U", ChainKind.RNA)
    assert collapses_to_same_id("U", "N", ChainKind.DNA)
    assert not collapses_to_same_id("A", "T", ChainKind.DNA)


def test_rna_and_dna_bases_use_different_ids():
    # The maps continue one another's numbering, so an RNA A and a DNA A differ.
    assert canonical_projection("A", ChainKind.RNA) != canonical_projection("A", ChainKind.DNA)


def test_unknown_characters_fall_back_to_the_unknown_id():
    assert canonical_projection("@") == canonical_projection("X")


def test_ligands_have_no_residue_map():
    with pytest.raises(InvalidInputError, match="no MSA"):
        residue_map(ChainKind.LIGAND)


def test_mirrored_maps_match_an_installed_af3():
    pytest.importorskip("alphafold3", reason="AlphaFold 3 is not importable here")
    problems = check_against_af3()
    assert problems == {}, f"mirrored residue maps have drifted from AF3: {problems}"
