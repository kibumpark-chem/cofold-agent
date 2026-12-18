"""The af3fasta binding: cache keys, entry layout, template slicing.

The cache-key test is a golden one. The key and sequence below were taken from
an MSA cache a real pipeline wrote, so it checks our implementation against
output af3fasta actually produced rather than against a restatement of the same
formula. If monomer reuse ever silently stops working, this is what catches it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cofold_agent.adapters.af3fasta import (
    CACHE_KEY_RE,
    Af3Fasta,
    CachedChain,
    Template,
    cache_key,
    slice_templates,
)
from cofold_agent.errors import InvalidInputError, MissingDependencyError, NotFoundError
from cofold_agent.msa.a3m import parse_a3m
from cofold_agent.types import ChainKind

# Golden pair observed in a real af3fasta MSA cache (chaperonin subunit CCT5).
GOLDEN_KEY = "protein_e814b9bc75fc80826558"
GOLDEN_SEQUENCE = (
    "MASMGTLAFDEYGRPFLIIKDQDRKSRLMGLEALKSHIMAAKAVANTMRTSLGPNGLDKMMVDKDGDVTVTNDGATILSM"
    "MDVDHQIAKLMVELSKSQDDEIGDGTTGVVVLAGALLEEAEQLLDRGIHPIRIADGYEQAARVAIEHLDKISDSVLVDIK"
    "DTEPLIQTAKTTLGSKVVNSCHRQMAEIAVNAVLTVADMERRDVDFELIKVEGKVGGRLEDTKLIKGVIVDKDFSHPQMP"
    "KKVEDAKIAILTCPFEPPKPKTKHKLDVTSVEDYKALQKYEKEKFEEMIQQIKETGANLAICQWGFDDEANHLLLQNNLP"
    "AVRWVGGPEIELIAIATGGRIVPRFSELTAEKLGFAGLVQEISFGTTKDKMLVIEQCKNSRAVTIFIRGGNKMIIEEAKR"
    "SLHDALCVIRNLIRDNRVVYGGGAAEISCALAVSQEADKCPTLEQYAMRAFADALEVIPMALSENSGMNPIQTMTEVRAR"
    "QVKEMNPALGIDCLHKGTNDMKQQHVIETLIGKKQQISLATQMVRMILKIDDIRKPGESEE"
)


def test_cache_key_matches_one_a_real_pipeline_wrote():
    assert len(GOLDEN_SEQUENCE) == 541
    assert cache_key(ChainKind.PROTEIN, GOLDEN_SEQUENCE) == GOLDEN_KEY


def test_cache_key_shape_matches_af3fastas_own_pattern():
    key = cache_key(ChainKind.PROTEIN, "MKTAYIAK")
    assert CACHE_KEY_RE.match(key), "af3fasta recognises a cache dir by this pattern"


def test_cache_key_depends_on_kind_and_sequence():
    assert cache_key(ChainKind.PROTEIN, "ACGU") != cache_key(ChainKind.RNA, "ACGU")
    assert cache_key("protein", "AAA") != cache_key("protein", "AAC")
    assert cache_key("protein", "AAA") == cache_key(ChainKind.PROTEIN, "AAA")


@pytest.mark.parametrize("kind", [ChainKind.DNA, ChainKind.LIGAND])
def test_only_protein_and_rna_are_cached(kind: ChainKind):
    with pytest.raises(InvalidInputError, match="only protein and rna"):
        cache_key(kind, "ACGT")


# --------------------------------------------------------------------- entry layout
def make_chain(sequence: str = "ACDEFGHIKL", key: str | None = None) -> CachedChain:
    return CachedChain(
        key=key or cache_key(ChainKind.PROTEIN, sequence),
        kind=ChainKind.PROTEIN,
        sequence=sequence,
        label="test",
        unpaired_msa=parse_a3m(f">query\n{sequence}\n>h\n{sequence[:-1]}-\n"),
        paired_msa=None,
        templates=(),
    )


def test_write_then_read_round_trip(tmp_path: Path):
    chain = make_chain()
    directory = Af3Fasta.write_cache_entry(tmp_path, chain, origin="unit test")
    assert (directory / "DONE").is_file()
    assert (directory / "data.json").is_file()
    assert (directory / "info.txt").is_file()

    back = Af3Fasta.read_cache_entry(tmp_path, chain.key)
    assert back.sequence == chain.sequence
    assert back.kind is ChainKind.PROTEIN
    assert back.unpaired_depth == 2


def test_written_entry_is_shaped_the_way_assemble_expects(tmp_path: Path):
    # jobs/assemble.py fills any of these three that is absent by looking the
    # chain up in the cache, and exits if it is not there. So all three are
    # always written, even when empty.
    Af3Fasta.write_cache_entry(tmp_path, make_chain())
    document = json.loads(
        (tmp_path / cache_key(ChainKind.PROTEIN, "ACDEFGHIKL") / "data.json").read_text()
    )
    body = document["sequences"][0]["protein"]
    assert set(body) >= {"id", "sequence", "unpairedMsa", "pairedMsa", "templates"}
    assert body["pairedMsa"] == ""
    assert body["templates"] == []
    assert document["dialect"] == "alphafold3"


def test_info_txt_matches_af3fastas_tab_separated_shape(tmp_path: Path):
    chain = make_chain()
    Af3Fasta.write_cache_entry(tmp_path, chain)
    lines = (tmp_path / chain.key / "info.txt").read_text().splitlines()
    kind, length, _label = lines[0].split("\t")
    assert kind == "protein"
    assert int(length) == len(chain.sequence)
    assert lines[1] == chain.sequence


def test_a_directory_of_entries_is_recognisable_as_a_cache(tmp_path: Path):
    assert not Af3Fasta.is_cache_dir(tmp_path)
    Af3Fasta.write_cache_entry(tmp_path, make_chain())
    assert Af3Fasta.is_cache_dir(tmp_path), "af3 --msa-from relies on this"


def test_entries_without_a_done_marker_are_not_offered(tmp_path: Path):
    chain = make_chain()
    Af3Fasta.write_cache_entry(tmp_path, chain)
    (tmp_path / chain.key / "DONE").unlink()
    assert not Af3Fasta.has_entry(tmp_path, chain.key)
    with pytest.raises(NotFoundError, match="not finished"):
        Af3Fasta.read_cache_entry(tmp_path, chain.key)


def test_empty_msa_fields_stay_absent_rather_than_becoming_empty_alignments(tmp_path: Path):
    # An empty unpairedMsa means "single-sequence mode on purpose" to both AF3
    # and af3fasta; turning it into an alignment object would lose that.
    chain = CachedChain(
        key=cache_key(ChainKind.PROTEIN, "ACDE"),
        kind=ChainKind.PROTEIN,
        sequence="ACDE",
    )
    Af3Fasta.write_cache_entry(tmp_path, chain)
    back = Af3Fasta.read_cache_entry(tmp_path, chain.key)
    assert back.unpaired_msa is None and back.paired_msa is None


def test_summarise_does_not_parse_the_alignment(tmp_path: Path):
    chain = make_chain()
    Af3Fasta.write_cache_entry(tmp_path, chain)
    summary = Af3Fasta.summarise_entry(tmp_path, chain.key)
    assert summary.sequence_length == len(chain.sequence)
    assert summary.complete
    assert summary.size_bytes > 0


def test_list_entries_ignores_unrelated_directories(tmp_path: Path):
    Af3Fasta.write_cache_entry(tmp_path, make_chain())
    (tmp_path / "notes").mkdir()
    (tmp_path / "stray.json").write_text("{}")
    assert [e.key for e in Af3Fasta.list_entries(tmp_path)] == [
        cache_key(ChainKind.PROTEIN, "ACDEFGHIKL")
    ]


def test_malformed_keys_are_refused(tmp_path: Path):
    with pytest.raises(InvalidInputError, match="not an af3fasta cache key"):
        Af3Fasta.entry_dir(tmp_path, "../escape")
    with pytest.raises(InvalidInputError):
        Af3Fasta.entry_dir(tmp_path, "protein_short")


def test_command_needs_a_checkout(tmp_path: Path):
    with pytest.raises(MissingDependencyError, match="no af3fasta checkout"):
        Af3Fasta().command()
    with pytest.raises(MissingDependencyError, match="does not look like"):
        Af3Fasta(tmp_path).command()


def test_command_uses_the_launcher_when_present(tmp_path: Path):
    launcher = tmp_path / "af3"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    assert Af3Fasta(tmp_path).command() == [str(launcher)]


# ----------------------------------------------------------------- template slicing
def template(pairs: list[tuple[int, int]]) -> Template:
    return Template(
        mmcif="data_TEST\n",
        query_indices=tuple(q for q, _ in pairs),
        template_indices=tuple(t for _, t in pairs),
    )


def test_kept_pairs_are_renumbered_into_the_fragment_frame():
    # Keep query columns 0-2 and 6-7; they become 0-2 and 3-4.
    keep = {0, 1, 2, 6, 7}
    new_index = {old: new for new, old in enumerate(sorted(keep))}
    original = template([(0, 10), (1, 11), (2, 12), (4, 14), (6, 16), (7, 17)])

    result = slice_templates((original,), keep, new_index, min_mapped_residues=1)
    kept = result.templates[0]
    assert kept.query_indices == (0, 1, 2, 3, 4)
    # The template side is untouched: the chop changes the query, not the template.
    assert kept.template_indices == (10, 11, 12, 16, 17)
    assert result.dropped_pairs == 1
    assert kept.mmcif == "data_TEST\n"


def test_a_template_left_with_too_few_residues_is_dropped_whole():
    keep = {0, 1}
    new_index = {0: 0, 1: 1}
    result = slice_templates(
        (template([(0, 5), (1, 6), (50, 55), (51, 56)]),),
        keep,
        new_index,
        min_mapped_residues=5,
    )
    assert result.templates == ()
    assert result.dropped_templates == 1
    assert "below the floor" in result.dropped_template_reasons[0]


def test_a_template_with_nothing_left_never_becomes_an_empty_entry():
    # An empty queryIndices is a shape AF3 has no reason to accept.
    keep = {0}
    result = slice_templates((template([(9, 1), (10, 2)]),), keep, {0: 0}, min_mapped_residues=0)
    assert result.templates == (), "zero mapped residues is dropped even with no floor"


def test_the_floor_is_configurable():
    keep = {0, 1, 2}
    new_index = {0: 0, 1: 1, 2: 2}
    pairs = template([(0, 5), (1, 6), (2, 7)])
    assert slice_templates((pairs,), keep, new_index, min_mapped_residues=3).templates
    assert not slice_templates((pairs,), keep, new_index, min_mapped_residues=4).templates


def test_templates_fully_inside_the_fragment_survive_unchanged():
    keep = set(range(10))
    new_index = {i: i for i in range(10)}
    original = template([(i, i + 100) for i in range(10)])
    result = slice_templates((original,), keep, new_index)
    assert result.templates[0].query_indices == original.query_indices
    assert result.dropped_templates == 0 and result.dropped_pairs == 0


def test_mismatched_index_arrays_do_not_crash():
    # Defensive: zip stops at the shorter array rather than raising.
    odd = Template(mmcif="x", query_indices=(0, 1, 2), template_indices=(5,))
    result = slice_templates((odd,), {0, 1, 2}, {0: 0, 1: 1, 2: 2}, min_mapped_residues=1)
    assert result.templates[0].query_indices == (0,)


def test_negative_floor_is_refused():
    with pytest.raises(InvalidInputError, match="cannot be negative"):
        slice_templates((), set(), {}, min_mapped_residues=-1)


def test_template_json_round_trip():
    original = template([(0, 1), (2, 3)])
    assert Template.from_json(original.to_json()) == original
    with_path = Template(mmcif_path="/x/t.cif", query_indices=(0,), template_indices=(1,))
    assert Template.from_json(with_path.to_json()).mmcif_path == "/x/t.cif"
