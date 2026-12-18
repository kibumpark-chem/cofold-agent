"""Reading identity and organism out of MSA headers.

The header shapes here are the ones AF3's own data pipeline produces, taken
from a real cached monomer entry (UniRef90 for the unpaired alignment, UniProt
``sp|``/``tr|`` for the paired one).
"""

from __future__ import annotations

import pytest

from cofold_agent.msa.a3m import A3mMsa, A3mRow
from cofold_agent.msa.taxonomy import (
    paralog_species,
    parse_header,
    species_counts,
    species_overlap,
    unidentified_fraction,
)


def test_uniref_header():
    identity = parse_header(
        "UniRef90_A0A7R9KG71/19-362 [subseq from] T-complex protein 1 subunit epsilon "
        "n=1 Tax=Medioppia subpectinata TaxID=1979941 RepID=A0A7R9KG71_9ACAR"
    )
    assert identity.database == "UniRef90"
    assert identity.accession == "A0A7R9KG71"
    assert identity.taxid == 1979941
    assert identity.organism == "Medioppia subpectinata"
    assert (identity.start, identity.end) == (19, 362)
    assert identity.is_subsequence
    assert identity.species_key == "taxid:1979941"


def test_uniprot_pipe_header_with_entry_name():
    identity = parse_header("tr|A0A7R9KG71|A0A7R9KG71_9ACAR/19-362 [subseq from] T-complex")
    assert identity.database == "tr"
    assert identity.accession == "A0A7R9KG71"
    assert identity.entry_name == "A0A7R9KG71_9ACAR"
    assert identity.species_code == "9ACAR"
    assert identity.taxid is None
    assert identity.species_key == "code:9ACAR"


def test_swissprot_header_with_os_and_ox():
    identity = parse_header(
        "sp|P61221|ABCE1_HUMAN ATP-binding cassette sub-family E member 1 "
        "OS=Homo sapiens OX=9606 GN=ABCE1 PE=1 SV=1"
    )
    assert identity.accession == "P61221"
    assert identity.species_code == "HUMAN"
    assert identity.organism == "Homo sapiens"
    assert identity.taxid == 9606
    assert identity.species_key == "taxid:9606", "the numeric id wins over the mnemonic"


def test_bare_uniprot_entry_name_yields_its_organism_code():
    # Clustered databases AF3 searches write entry names with no sp|/tr| prefix.
    identity = parse_header("A0A0N5BWK7_STREA/800-1330 [subseq from] A0A0N5BWK7_STREA")
    assert identity.entry_name == "A0A0N5BWK7_STREA"
    assert identity.accession == "A0A0N5BWK7"
    assert identity.species_code == "STREA"
    assert (identity.start, identity.end) == (800, 1330)


@pytest.mark.parametrize(
    "header",
    [
        "ERR1712004_475297/49-531 [subseq from] ERR1712004_475297",
        "ERR1719186_605769/30-519 [subseq from] ERR1719186_605769",
    ],
)
def test_metagenomic_read_identifiers_are_not_mistaken_for_organisms(header: str):
    # Same ACCESSION_SUFFIX shape as an entry name, but the suffix is a read
    # number. Reading it as a species would invent organisms wholesale.
    identity = parse_header(header)
    assert identity.species_code is None
    assert identity.species_key is None


@pytest.mark.parametrize("suffix", ["475297", "AB", "TOOLONG", "human"])
def test_only_well_formed_mnemonics_count_as_organism_codes(suffix: str):
    assert parse_header(f"A0A123_{suffix}").species_code is None


@pytest.mark.parametrize("suffix", ["HUMAN", "YEAST", "STREA", "9ACAR", "ECOLI"])
def test_real_mnemonics_are_accepted(suffix: str):
    assert parse_header(f"A0A123_{suffix}").species_code == suffix


def test_bare_accession_and_query_headers():
    assert parse_header("A0A7R9KG71").accession == "A0A7R9KG71"
    query = parse_header("query")
    assert query.accession == "query"
    assert query.species_key is None, "no organism should be invented"


@pytest.mark.parametrize("header", ["", "   "])
def test_empty_headers_do_not_crash(header: str):
    assert parse_header(header).species_key is None


def test_a_header_with_no_organism_has_no_species_key():
    # It must not silently collapse into "same species as everything else".
    assert parse_header("some_random_label description here").species_key is None


def _msa(headers: list[str]) -> A3mMsa:
    rows = [A3mRow(header="query", sequence="ABCD")]
    rows += [A3mRow(header=h, sequence="AB-D") for h in headers]
    return A3mMsa(rows)


def test_species_counts_skip_unidentified_rows():
    msa = _msa(["sp|P1|A_HUMAN x", "sp|P2|B_HUMAN x", "sp|P3|C_YEAST x", "mystery"])
    counts = species_counts(msa)
    assert counts == {"code:HUMAN": 2, "code:YEAST": 1}
    assert unidentified_fraction(msa) == pytest.approx(0.25)


def test_species_overlap_is_the_pairable_pool():
    first = _msa(["sp|P1|A_HUMAN x", "sp|P2|B_YEAST x"])
    second = _msa(["sp|Q1|C_HUMAN x", "sp|Q2|D_ECOLI x"])
    assert species_overlap(first, second) == {"code:HUMAN"}


def test_paralogs_are_species_contributing_several_hits():
    msa = _msa(["sp|P1|A_HUMAN x", "sp|P2|B_HUMAN x", "sp|P3|C_YEAST x"])
    assert paralog_species(msa) == {"code:HUMAN": 2}
    assert paralog_species(msa, threshold=3) == {}


def test_query_is_excluded_from_counts_unless_asked():
    msa = _msa(["sp|P1|A_HUMAN x"])
    assert sum(species_counts(msa).values()) == 1
    assert sum(species_counts(msa, include_query=True).values()) == 1  # query has no key
