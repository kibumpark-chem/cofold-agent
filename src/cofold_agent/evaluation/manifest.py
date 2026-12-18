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


class ManifestChain(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    uniprot: str
    length: int = Field(ge=1)
    sequence: str | None = None
    """Filled by ``cofold eval fetch``; absent in the committed manifest."""
    is_peptide: bool = False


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
                    sequence=chain.sequence,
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
