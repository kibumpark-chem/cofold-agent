"""Shared models.

The contract every tool obeys: validated input in, :class:`ToolResult` out.
A tool never raises past its own boundary and never returns a bare string —
failure is a :class:`TypedError` with an :class:`~cofold_agent.errors.ErrorCode`,
and every result carries :class:`Provenance` saying what produced it, from what
inputs, in which run mode.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from enum import Enum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .errors import CofoldError, ErrorCode, InvalidInputError
from .runmode import RunMode

# --------------------------------------------------------------------------- errors


class TypedError(BaseModel):
    """A failure, in a form a planner or report can branch on."""

    model_config = ConfigDict(frozen=True)

    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_exception(cls, exc: Exception) -> TypedError:
        """Wrap an exception, preserving the code when it is a `CofoldError`."""
        if isinstance(exc, CofoldError):
            return cls(code=exc.code, message=exc.message, details=exc.details)
        return cls(
            code=ErrorCode.INVALID_INPUT,
            message=f"{type(exc).__name__}: {exc}",
            details={"exception_type": type(exc).__name__},
        )


# --------------------------------------------------------------------------- provenance


def canonical_hash(payload: Any, *, length: int = 16) -> str:
    """Stable short hash of any JSON-serialisable payload or pydantic model.

    Used for ``Provenance.inputs_hash`` and for the ``hash8`` in generated
    prediction names, so an identical request produces an identical identifier.
    """
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:length]


class Provenance(BaseModel):
    """Where a result came from."""

    model_config = ConfigDict(frozen=True)

    tool: str
    version: str
    run_mode: RunMode
    inputs_hash: str
    duration_s: float = 0.0
    artifacts: tuple[str, ...] = ()
    """Files written by this call, as absolute paths."""
    notes: tuple[str, ...] = ()
    """Non-fatal remarks: a truncation applied, a fallback taken."""


# --------------------------------------------------------------------------- tool result

T = TypeVar("T", bound=BaseModel)


class ToolResult(BaseModel, Generic[T]):
    """What every tool returns. Never raises, never a free-form error string."""

    ok: bool
    data: T | None = None
    error: TypedError | None = None
    provenance: Provenance

    @model_validator(mode="after")
    def _consistent(self) -> ToolResult[T]:
        if self.ok and self.data is None:
            raise ValueError("a successful ToolResult must carry data")
        if self.ok and self.error is not None:
            raise ValueError("a successful ToolResult must not carry an error")
        if not self.ok and self.error is None:
            raise ValueError("a failed ToolResult must carry an error")
        return self

    @classmethod
    def success(cls, data: T, provenance: Provenance) -> ToolResult[T]:
        return cls(ok=True, data=data, provenance=provenance)

    @classmethod
    def failure(cls, error: TypedError | Exception, provenance: Provenance) -> ToolResult[T]:
        if isinstance(error, Exception):
            error = TypedError.from_exception(error)
        return cls(ok=False, error=error, provenance=provenance)


# --------------------------------------------------------------------------- residue ranges

_RANGE_RE = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$")


class ResidueRange(BaseModel):
    """A 1-based, inclusive residue range."""

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=1)
    end: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> ResidueRange:
        if self.end < self.start:
            raise ValueError(f"range {self.start}-{self.end} ends before it starts")
        return self

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def indices0(self) -> range:
        """The range as 0-based indices, for slicing sequences and MSA columns."""
        return range(self.start - 1, self.end)

    def __str__(self) -> str:
        return f"{self.start}-{self.end}"


def parse_ranges(spec: str) -> tuple[ResidueRange, ...]:
    """Parse an AlphaPulldown-style chop spec such as ``"1-120:180-310"``.

    Accepts ``:`` or ``,`` as the separator and a bare number for a single
    residue. Ranges must be ascending and non-overlapping — an overlapping chop
    would duplicate residues in the fragment and silently corrupt the residue
    map that carries numbering back to the parent chain.
    """
    if not spec or not spec.strip():
        raise InvalidInputError("empty residue-range spec")
    parts = [p for p in re.split(r"[:,]", spec) if p.strip()]
    if not parts:
        raise InvalidInputError(f"no ranges found in {spec!r}")

    ranges: list[ResidueRange] = []
    for part in parts:
        m = _RANGE_RE.match(part)
        if not m:
            raise InvalidInputError(
                f"{part.strip()!r} is not a residue range; expected forms like '1-120' or '55'",
                spec=spec,
            )
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else start
        if start < 1:
            raise InvalidInputError("residue numbering is 1-based; 0 is not a residue", spec=spec)
        if end < start:
            raise InvalidInputError(f"range {part.strip()!r} ends before it starts", spec=spec)
        ranges.append(ResidueRange(start=start, end=end))

    for prev, nxt in zip(ranges, ranges[1:], strict=False):
        if nxt.start <= prev.end:
            raise InvalidInputError(
                f"ranges must be ascending and non-overlapping; {prev} overlaps {nxt}",
                spec=spec,
            )
    return tuple(ranges)


def total_length(ranges: Sequence[ResidueRange]) -> int:
    return sum(r.length for r in ranges)


# --------------------------------------------------------------------------- chains


class ChainKind(str, Enum):
    PROTEIN = "protein"
    DNA = "dna"
    RNA = "rna"
    LIGAND = "ligand"

    @property
    def is_polymer(self) -> bool:
        return self is not ChainKind.LIGAND

    @property
    def has_msa(self) -> bool:
        """True for the kinds AF3 searches an MSA for."""
        return self in (ChainKind.PROTEIN, ChainKind.RNA)


class ChainSpec(BaseModel):
    """One entity of a prediction."""

    model_config = ConfigDict(frozen=True)

    kind: ChainKind
    label: str
    copies: int = Field(default=1, ge=1, le=200)
    sequence: str | None = None
    ccd_codes: tuple[str, ...] = ()
    smiles: str | None = None
    is_peptide: bool = False
    """Declares a short peptide/SLiM, which exempts the chain from the minimum
    domain-length floor the OVERCROPPED gate applies."""

    @model_validator(mode="after")
    def _shape(self) -> ChainSpec:
        if self.kind.is_polymer:
            if not self.sequence:
                raise ValueError(f"{self.kind.value} chain {self.label!r} needs a sequence")
            if self.ccd_codes or self.smiles:
                raise ValueError(f"polymer chain {self.label!r} cannot carry ligand fields")
        else:
            if bool(self.ccd_codes) == bool(self.smiles):
                raise ValueError(f"ligand {self.label!r} needs exactly one of ccd_codes or smiles")
            if self.sequence:
                raise ValueError(f"ligand {self.label!r} cannot carry a sequence")
        return self

    @property
    def length(self) -> int:
        return len(self.sequence) if self.sequence else 0


class TargetSpec(BaseModel):
    """A complex to predict."""

    model_config = ConfigDict(frozen=True)

    name: str
    chains: tuple[ChainSpec, ...]

    @model_validator(mode="after")
    def _non_empty(self) -> TargetSpec:
        if not self.chains:
            raise ValueError(f"target {self.name!r} has no chains")
        labels = [c.label for c in self.chains]
        if len(set(labels)) != len(labels):
            raise ValueError(f"target {self.name!r} has duplicate chain labels: {labels}")
        return self

    @property
    def polymer_chains(self) -> tuple[ChainSpec, ...]:
        return tuple(c for c in self.chains if c.kind.is_polymer)


# --------------------------------------------------------------------------- diagnostics


class DiagnosticCode(str, Enum):
    """Typed findings the playbook keys on. Added to as the layers land."""

    SHALLOW_MSA = "SHALLOW_MSA"
    DEEP_MSA_LOW_SPECIES_OVERLAP = "DEEP_MSA_LOW_SPECIES_OVERLAP"
    PARALOG_AMBIGUITY = "PARALOG_AMBIGUITY"
    FRAGMENTED_MSA = "FRAGMENTED_MSA"
    DISORDERED_TAIL = "DISORDERED_TAIL"
    OVERSIZED_COMPLEX = "OVERSIZED_COMPLEX"
    SHARED_MONOMER_REUSE = "SHARED_MONOMER_REUSE"
    MSA_ROW_BUDGET_EXCEEDED = "MSA_ROW_BUDGET_EXCEEDED"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


class Diagnostic(BaseModel):
    """One finding, addressed to the planner."""

    model_config = ConfigDict(frozen=True)

    code: DiagnosticCode
    severity: Severity = Severity.WARNING
    message: str
    chain: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- misc

Predictor = Literal["af3", "af2", "boltz"]
"""Which model produced a structure. Selects scoring-cutoff defaults."""
