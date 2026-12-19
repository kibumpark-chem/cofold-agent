"""The evaluation manifest: typed, validated, and loud about missing references.

The manifest is data, not code, so that adding a target does not mean editing
the harness. It is validated on load because a typo in an accession produces a
run that looks fine and measures nothing.

A note on where this package lives. The plan put the harness in a top-level
``eval/`` directory; the Python ended up in ``cofold_agent.evaluation`` instead,
because ``eval`` is both a Python builtin's name and awkward to ship as an
importable package. The *data* — this manifest, the replay fixtures, the
fetched references — stays under ``eval/``, which is what the CLI points at.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..agents.gates import PEPTIDE_LENGTH
from ..errors import InvalidInputError, MissingDependencyError, NotFoundError
from ..types import ChainKind, ChainSpec, TargetSpec

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = REPO_ROOT / "eval" / "manifest.yaml"
DEFAULT_REFERENCES = REPO_ROOT / "eval" / "references"
DEFAULT_FIXTURES = REPO_ROOT / "eval" / "fixtures"


class TargetClass(str, Enum):
    HARD_COEVOLVING = "hard_coevolving"
    MULTI_STATE = "multi_state"
    DECOY_NON_INTERACTOR = "decoy_non_interactor"
    PULLDOWN_REPEAT = "pulldown_repeat"
    CACHE_REUSE_CONTROL = "cache_reuse_control"
    """Same chains, more than one reference. Measures variance and cache reuse.

    Distinct from ``multi_state``, which claims the two references differ
    enough to test conformational choice -- a claim that has to be measured
    before it is made.
    """


class ManifestChain(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    uniprot: str
    length: int = Field(ge=1)
    sequence: str | None = None
    """Filled by ``cofold eval fetch``; absent in the committed manifest."""
    is_peptide: bool = False
    residue_range: str | None = None
    """``"start-end"``, 1-based inclusive, into the fetched UniProt sequence.

    A manifest entry often means a fragment of a protein rather than the whole
    of it -- a peptide resolved in a crystal structure, a single domain. The
    accession fetches the full chain, so without a range the target silently
    becomes a different, much larger complex than the one described. The range
    is the only place that difference can be stated.
    """

    @property
    def bounds(self) -> tuple[int, int] | None:
        """``(start, end)``, 1-based inclusive, or ``None`` for the whole chain."""
        if self.residue_range is None:
            return None
        start, _, end = self.residue_range.partition("-")
        return int(start), int(end)

    @model_validator(mode="after")
    def _consistent(self) -> ManifestChain:
        if self.residue_range is not None:
            start, _, end = self.residue_range.partition("-")
            if not (start.isdigit() and end.isdigit()):
                raise ValueError(
                    f"chain {self.label}: residue_range must be 'start-end', "
                    f"1-based inclusive; got {self.residue_range!r}"
                )
            lo, hi = int(start), int(end)
            if lo < 1 or hi < lo:
                raise ValueError(
                    f"chain {self.label}: residue_range {self.residue_range!r} is not "
                    f"a valid 1-based inclusive span"
                )
            if hi - lo + 1 != self.length:
                raise ValueError(
                    f"chain {self.label}: residue_range {self.residue_range!r} spans "
                    f"{hi - lo + 1} residues but length is {self.length}"
                )
        # The reason this check exists: `is_peptide` loosens every gate
        # threshold for the whole target, and it does so for every condition
        # equally -- so a full-length chain wearing the flag inflates the pass
        # rate without ever showing up as a difference between conditions. It
        # has to fail at load, not at judgement time.
        if self.is_peptide and self.length > PEPTIDE_LENGTH:
            raise ValueError(
                f"chain {self.label} is marked is_peptide but is {self.length} residues "
                f"(> {PEPTIDE_LENGTH}); give it a residue_range that cuts the peptide out "
                f"of its parent, or drop the flag"
            )
        return self

    def resolved_sequence(self) -> str:
        """The sequence this chain actually contributes, range applied."""
        if self.sequence is None:
            raise NotFoundError(
                f"chain {self.label} has no sequence; run `cofold eval fetch`",
                chain=self.label,
            )
        bounds = self.bounds
        if bounds is None:
            return self.sequence
        start, end = bounds
        if end > len(self.sequence):
            raise InvalidInputError(
                f"chain {self.label}: residue_range {self.residue_range!r} runs past the "
                f"end of {self.uniprot}, which is {len(self.sequence)} residues; the "
                f"entry may have been revised since the range was recorded",
                chain=self.label,
                uniprot=self.uniprot,
                fetched_length=len(self.sequence),
            )
        return self.sequence[start - 1 : end]


class ManifestTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    target_class: TargetClass = Field(alias="class")
    description: str = ""
    organism: str = ""
    chains: tuple[ManifestChain, ...]
    expected_interaction: bool
    reference_pdb: str | None = None
    reference_chains: dict[str, str] = Field(default_factory=dict)
    reference_note: str = ""
    conformational_partner: str | None = None
    seeds: int | None = None
    samples: int | None = None

    @model_validator(mode="after")
    def _shape(self) -> ManifestTarget:
        if len(self.chains) < 2:
            raise ValueError(f"target {self.id} needs at least two chains")
        labels = [chain.label for chain in self.chains]
        if len(set(labels)) != len(labels):
            raise ValueError(f"target {self.id} has duplicate chain labels: {labels}")
        unknown = set(self.reference_chains) - set(labels)
        if unknown:
            raise ValueError(
                f"target {self.id} maps reference chains for unknown labels: {sorted(unknown)}"
            )
        if self.reference_chains and not self.reference_pdb:
            raise ValueError(f"target {self.id} maps reference chains but names no PDB entry")
        return self

    @property
    def is_decoy(self) -> bool:
        return not self.expected_interaction

    @property
    def chain_labels(self) -> tuple[str, ...]:
        return tuple(chain.label for chain in self.chains)

    def to_target_spec(self) -> TargetSpec:
        """A `TargetSpec` the tools accept. Requires sequences to have been fetched."""
        missing = [chain.label for chain in self.chains if not chain.sequence]
        if missing:
            raise NotFoundError(
                f"target {self.id} has no sequence for {missing}; run `cofold eval fetch` "
                f"to download them from UniProt",
                target=self.id,
                missing=missing,
            )
        return TargetSpec(
            name=self.id,
            chains=tuple(
                ChainSpec(
                    kind=ChainKind.PROTEIN,
                    label=chain.label,
                    sequence=chain.resolved_sequence(),
                    is_peptide=chain.is_peptide,
                )
                for chain in self.chains
            ),
        )

    def reference_path(self, references_dir: Path | None = None) -> Path | None:
        if not self.reference_pdb:
            return None
        base = references_dir or DEFAULT_REFERENCES
        return base / f"{self.reference_pdb.lower()}.cif"

    def reference_available(self, references_dir: Path | None = None) -> bool:
        path = self.reference_path(references_dir)
        return path is not None and path.is_file()

    def unavailable_reason(self, references_dir: Path | None = None) -> str:
        """Why ground-truth scoring cannot run, in words a report can print."""
        if not self.reference_pdb:
            return self.reference_note or "no experimental reference structure exists"
        if not self.reference_available(references_dir):
            return f"reference {self.reference_pdb} has not been fetched; run `cofold eval fetch`"
        return ""


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: int = 1
    defaults: dict[str, int] = Field(default_factory=dict)
    targets: tuple[ManifestTarget, ...]
    source: Path | None = None

    @model_validator(mode="after")
    def _unique_ids(self) -> Manifest:
        ids = [target.id for target in self.targets]
        if len(set(ids)) != len(ids):
            duplicated = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate target ids: {duplicated}")
        for target in self.targets:
            partner = target.conformational_partner
            if partner and partner not in ids:
                raise ValueError(
                    f"target {target.id} names conformational partner {partner!r}, "
                    f"which is not in the manifest"
                )
        return self

    def by_id(self, target_id: str) -> ManifestTarget:
        for target in self.targets:
            if target.id == target_id:
                return target
        raise NotFoundError(
            f"no target {target_id!r}; the manifest holds: {', '.join(t.id for t in self.targets)}",
            target=target_id,
        )

    def of_class(self, target_class: TargetClass | str) -> tuple[ManifestTarget, ...]:
        wanted = TargetClass(target_class)
        return tuple(t for t in self.targets if t.target_class is wanted)

    @property
    def decoys(self) -> tuple[ManifestTarget, ...]:
        return tuple(t for t in self.targets if t.is_decoy)

    @property
    def positives(self) -> tuple[ManifestTarget, ...]:
        return tuple(t for t in self.targets if not t.is_decoy)

    def shared_chains(self) -> dict[str, tuple[str, ...]]:
        """Accession to the targets using it — the monomer-reuse opportunity."""
        uses: dict[str, list[str]] = {}
        for target in self.targets:
            for chain in target.chains:
                uses.setdefault(chain.uniprot, []).append(target.id)
        return {
            accession: tuple(targets)
            for accession, targets in sorted(uses.items())
            if len(targets) > 1
        }

    def seeds_for(self, target: ManifestTarget) -> int:
        return target.seeds or self.defaults.get("seeds", 1)

    def samples_for(self, target: ManifestTarget) -> int:
        return target.samples or self.defaults.get("samples", 5)


def load_manifest(path: str | Path | None = None) -> Manifest:
    """Read and validate the manifest."""
    source = Path(path) if path else DEFAULT_MANIFEST
    if not source.is_file():
        raise NotFoundError(f"manifest not found: {source}", path=str(source))
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - yaml is a core dependency
        raise MissingDependencyError("reading the manifest needs PyYAML", package="pyyaml") from exc
    try:
        document = yaml.safe_load(source.read_text())
    except yaml.YAMLError as exc:
        raise InvalidInputError(f"{source} is not valid YAML: {exc}", path=str(source)) from None
    if not isinstance(document, dict):
        raise InvalidInputError(f"{source} must contain a mapping", path=str(source))
    try:
        return Manifest.model_validate({**document, "source": source})
    except ValueError as exc:
        raise InvalidInputError(f"{source}: {exc}", path=str(source)) from None
