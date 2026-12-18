"""Reading identity and organism out of MSA headers.

Headers in an AF3 cache entry come from the databases AF3 searched and arrive in
a handful of shapes:

``UniRef90_A0A7R9KG71/19-362 [subseq from] T-complex protein 1 ... TaxID=6945``
``tr|A0A7R9KG71|A0A7R9KG71_9ACAR/19-362 [subseq from] ...``
``sp|P61221|ABCE1_HUMAN ATP-binding cassette ... OS=Homo sapiens OX=9606``

What the diagnostics need from them is a **species key** — whether two chains'
alignments cover the same organism, and whether one organism appears several
times in one chain (a paralog, which is where naive pairing goes wrong). A
numeric taxon id is used when present; otherwise the mnemonic organism code
(``HUMAN``, ``9ACAR``) from a UniProt entry name. When neither is there the row
has no species key, which is reported rather than guessed: a header this parser
cannot read must not quietly become "same species as everything else".
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .a3m import A3mMsa, A3mRow

_RANGE_SUFFIX = re.compile(r"/(\d+)-(\d+)\s*$")
_UNIREF = re.compile(r"^UniRef(?:100|90|50)_([A-Za-z0-9]+)")
_PIPE = re.compile(r"^(sp|tr|up)\|([^|]+)\|(\S+)", re.IGNORECASE)
_TAXID = re.compile(r"\b(?:TaxID|OX)=(\d+)\b", re.IGNORECASE)
_ORGANISM = re.compile(r"\b(?:Tax|OS)=(.+?)(?=\s+\w{2,6}=|$)")
_ENTRY_NAME = re.compile(r"^([A-Za-z0-9]+)_([A-Za-z0-9]+)$")


def _organism_mnemonic(candidate: str) -> str | None:
    """The UniProt organism code in an entry-name suffix, if that is what it is.

    UniProt mnemonics are 3–5 uppercase alphanumerics containing at least one
    letter: ``HUMAN``, ``YEAST``, ``STREA``, ``9ACAR``. The check matters
    because AF3's alignments mix UniProt entry names with metagenomic read
    identifiers of the same shape — ``A0A0N5BWK7_STREA`` carries an organism,
    ``ERR1712004_475297`` carries a read number — and reading the latter as a
    species would invent organisms and corrupt every species-based diagnostic
    downstream.
    """
    if not 3 <= len(candidate) <= 5:
        return None
    if not candidate.isupper() or not any(c.isalpha() for c in candidate):
        return None
    return candidate


@dataclass(frozen=True, slots=True)
class SequenceId:
    """What could be read out of one header."""

    raw: str
    database: str | None = None
    accession: str | None = None
    entry_name: str | None = None
    species_code: str | None = None
    taxid: int | None = None
    organism: str | None = None
    start: int | None = None
    end: int | None = None

    @property
    def species_key(self) -> str | None:
        """Stable organism key, preferring the numeric taxon id."""
        if self.taxid is not None:
            return f"taxid:{self.taxid}"
        if self.species_code:
            return f"code:{self.species_code.upper()}"
        return None

    @property
    def is_subsequence(self) -> bool:
        """True if the header advertises a residue range, i.e. a partial hit."""
        return self.start is not None and self.end is not None


def parse_header(header: str) -> SequenceId:
    """Parse one MSA header (without the leading ``>``)."""
    raw = header.strip()
    if not raw:
        return SequenceId(raw=header)

    text = raw
    start = end = None
    first_token = text.split(None, 1)[0]
    range_match = _RANGE_SUFFIX.search(first_token)
    if range_match:
        start, end = int(range_match.group(1)), int(range_match.group(2))
        first_token = first_token[: range_match.start()]

    database = accession = entry_name = species_code = None

    uniref = _UNIREF.match(first_token)
    pipe = _PIPE.match(first_token)
    if uniref:
        database = first_token.split("_", 1)[0]
        accession = uniref.group(1)
    elif pipe:
        database = pipe.group(1).lower()
        accession = pipe.group(2)
        entry_name = pipe.group(3)
    else:
        # A bare UniProt entry name such as "A0A0N5BWK7_STREA" — common in the
        # clustered databases AF3 searches, where no sp|/tr| prefix is written.
        bare = _ENTRY_NAME.match(first_token) if first_token else None
        if bare and _organism_mnemonic(bare.group(2)):
            entry_name = first_token
            accession = bare.group(1)
        else:
            accession = first_token or None

    if entry_name:
        species_match = _ENTRY_NAME.match(entry_name)
        if species_match:
            species_code = _organism_mnemonic(species_match.group(2))

    taxid_match = _TAXID.search(text)
    taxid = int(taxid_match.group(1)) if taxid_match else None

    organism = None
    organism_match = _ORGANISM.search(text)
    if organism_match:
        organism = organism_match.group(1).strip() or None

    return SequenceId(
        raw=raw,
        database=database,
        accession=accession,
        entry_name=entry_name,
        species_code=species_code,
        taxid=taxid,
        organism=organism,
        start=start,
        end=end,
    )


def parse_rows(rows: Iterable[A3mRow]) -> list[SequenceId]:
    return [parse_header(row.header) for row in rows]


def species_counts(msa: A3mMsa, *, include_query: bool = False) -> Counter[str]:
    """How many hits each organism contributes. Rows with no species key are skipped."""
    rows = msa.rows if include_query else msa.hits
    counts: Counter[str] = Counter()
    for identity in parse_rows(rows):
        key = identity.species_key
        if key is not None:
            counts[key] += 1
    return counts


def unidentified_fraction(msa: A3mMsa) -> float:
    """Fraction of hits whose organism could not be determined.

    A high value means the species-based diagnostics below it are weak evidence,
    and callers are expected to say so rather than quietly trusting them.
    """
    hits = msa.hits
    if not hits:
        return 0.0
    unknown = sum(1 for identity in parse_rows(hits) if identity.species_key is None)
    return unknown / len(hits)


def species_overlap(first: A3mMsa, second: A3mMsa) -> set[str]:
    """Organisms present in both alignments — the pool pairing can draw on."""
    return set(species_counts(first)) & set(species_counts(second))


def paralog_species(msa: A3mMsa, *, threshold: int = 2) -> dict[str, int]:
    """Organisms contributing ``threshold`` or more hits.

    Several hits from one organism mean pairing has to choose, and choosing
    wrongly pairs a protein with its partner's paralog — the failure mode
    ortholog curation exists to fix.
    """
    return {species: count for species, count in species_counts(msa).items() if count >= threshold}
