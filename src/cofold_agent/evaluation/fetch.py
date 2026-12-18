"""`cofold eval fetch` — sequences from UniProt, references from the PDB.

The manifest commits accessions, not data. Sequences and experimental
structures are downloaded on demand into gitignored directories, which keeps
the repo small and makes the benchmark reproducible from the accessions alone.

Nothing here invents a fallback. A sequence that will not download is reported
as missing, and a target whose reference is absent has its ground-truth metrics
marked unavailable rather than estimated some other way.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import ExternalToolError
from .manifest import DEFAULT_REFERENCES, Manifest, load_manifest

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json?fields=sequence"
PDB_URL = "https://files.rcsb.org/download/{entry}.cif"
USER_AGENT = "cofold-agent/eval-fetch"
TIMEOUT_S = 60


@dataclass
class FetchReport:
    sequences: dict[str, int] = field(default_factory=dict)
    references: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        return (
            f"{len(self.sequences)} sequence(s), {len(self.references)} reference(s), "
            f"{len(self.skipped)} already present, {len(self.failures)} failed"
        )


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return response.read()
    except (urllib.error.URLError, OSError) as exc:
        raise ExternalToolError(f"could not fetch {url}: {exc}", url=url) from None


def fetch_sequence(accession: str) -> str:
    document = json.loads(_get(UNIPROT_URL.format(accession=accession)))
    sequence = (document.get("sequence") or {}).get("value")
    if not sequence:
        raise ExternalToolError(
            f"UniProt returned no sequence for {accession}", accession=accession
        )
    return sequence


def fetch_reference(entry: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = _get(PDB_URL.format(entry=entry.upper()))
    if b"_atom_site." not in data:
        raise ExternalToolError(f"{entry} download has no atom records", entry=entry)
    destination.write_bytes(data)
    return destination


def fetch_all(
    manifest: Manifest | None = None,
    *,
    sequences_dir: Path | None = None,
    references_dir: Path | None = None,
    force: bool = False,
) -> FetchReport:
    """Download every sequence and reference the manifest names."""
    manifest = manifest or load_manifest()
    references = references_dir or DEFAULT_REFERENCES
    sequences = sequences_dir or (references.parent / "sequences")
    sequences.mkdir(parents=True, exist_ok=True)
    report = FetchReport()

    wanted = {chain.uniprot for target in manifest.targets for chain in target.chains}
    for accession in sorted(wanted):
        path = sequences / f"{accession}.fasta"
        if path.is_file() and not force:
            report.skipped.append(accession)
            continue
        try:
            sequence = fetch_sequence(accession)
        except ExternalToolError as exc:
            report.failures[accession] = str(exc)
            continue
        path.write_text(f">{accession}\n{sequence}\n")
        report.sequences[accession] = len(sequence)

    for target in manifest.targets:
        if not target.reference_pdb:
            continue
        path = target.reference_path(references)
        if path.is_file() and not force:
            report.skipped.append(target.reference_pdb)
            continue
        try:
            fetch_reference(target.reference_pdb, path)
        except ExternalToolError as exc:
            report.failures[target.reference_pdb] = str(exc)
            continue
        report.references[target.reference_pdb] = str(path)
    return report


def load_sequences(manifest: Manifest, sequences_dir: Path | None = None) -> Manifest:
    """Return the manifest with fetched sequences filled in.

    Chains whose sequence is not on disk are left empty, so `to_target_spec`
    reports exactly which ones are missing instead of failing vaguely.
    """
    base = sequences_dir or (DEFAULT_REFERENCES.parent / "sequences")
    cache: dict[str, str] = {}
    for path in base.glob("*.fasta") if base.is_dir() else []:
        lines = path.read_text().splitlines()
        cache[path.stem] = "".join(line.strip() for line in lines if not line.startswith(">"))

    targets = []
    for target in manifest.targets:
        chains = tuple(
            chain.model_copy(update={"sequence": cache.get(chain.uniprot, chain.sequence)})
            for chain in target.chains
        )
        targets.append(target.model_copy(update={"chains": chains}))
    return manifest.model_copy(update={"targets": tuple(targets)})
