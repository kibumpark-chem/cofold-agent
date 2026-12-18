"""``run_steered_cofold`` — inference-time steering, behind a uniform interface.

When unguided co-folding produces clashes, collapses onto one basin, or needs an
experimental restraint honoured, the next move is a sampler that can be pushed:
Boltz with physics potentials, Feynman–Kac particle steering, AF3 repulsive
diffusion, restraint guidance. These are separate projects at different stages
of maturity, and most will not be installed anywhere in particular.

So the backend is a protocol with an availability probe, and a backend that is
not installed reports that fact with an install hint instead of failing
mid-run. The agent can then plan around it — which is the difference between
"this intervention is unavailable here" and an opaque crash three steps into a
trajectory.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ..errors import ExternalToolError, MissingDependencyError
from ..types import ChainKind, TargetSpec
from . import ToolContext, register


class ContactConstraint(BaseModel):
    """Pull two residues together, e.g. from a crosslink or a mutagenesis result."""

    model_config = ConfigDict(frozen=True)

    chain_a: str
    residue_a: int = Field(ge=1)
    chain_b: str
    residue_b: int = Field(ge=1)
    max_distance: float = Field(default=8.0, gt=0)


class PocketConstraint(BaseModel):
    """Bind a chain into a pocket defined by residues of another."""

    model_config = ConfigDict(frozen=True)

    binder_chain: str
    pocket_chain: str
    pocket_residues: tuple[int, ...]
    max_distance: float = Field(default=6.0, gt=0)


class AvailabilityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    backend: str
    available: bool
    version: str | None = None
    reason: str = ""
    install_hint: str = ""


class SteeredIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    backend: str = "boltz_potentials"
    target: TargetSpec
    out_dir: Path
    msa_paths: dict[str, Path] = Field(default_factory=dict)
    contact_constraints: tuple[ContactConstraint, ...] = ()
    pocket_constraints: tuple[PocketConstraint, ...] = ()
    backend_options: dict[str, str | int | float | bool] = Field(default_factory=dict)
    seeds: int = Field(default=1, ge=1, le=50)
    samples: int = Field(default=5, ge=1, le=100)
    dry_run: bool = True
    timeout_s: int = Field(default=7200, ge=60)
    probe_only: bool = False
    """Report availability and build inputs without running anything."""


class SteeredOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    backend: str
    availability: AvailabilityReport
    input_path: Path | None = None
    structures: tuple[Path, ...] = ()
    confidences: tuple[Path, ...] = ()
    job_ids: tuple[str, ...] = ()
    ran: bool = False
    exit_code: int | None = None
    stdout_tail: str = ""
    warnings: tuple[str, ...] = ()


@runtime_checkable
class SteeringBackend(Protocol):
    """What a steering backend must provide."""

    name: str

    def available(self) -> AvailabilityReport: ...

    def prepare(self, request: SteeredIn, context: ToolContext) -> Path:
        """Write the backend's input file and return its path."""
        ...

    def run(self, request: SteeredIn, context: ToolContext, input_path: Path) -> SteeredOut: ...


class BoltzPotentials:
    """Boltz with physics potentials: ``boltz predict --use_potentials``.

    The potentials push the sampler away from physically impossible geometry,
    which is the right tool when unguided prediction gives a clashing or
    interpenetrating interface rather than a wrong one.
    """

    name = "boltz_potentials"
    install_hint = "pip install boltz (and a GPU) to enable physics-steered sampling"

    def available(self) -> AvailabilityReport:
        executable = shutil.which("boltz")
        if executable is None:
            return AvailabilityReport(
                backend=self.name,
                available=False,
                reason="the boltz command is not on PATH",
                install_hint=self.install_hint,
            )
        try:
            completed = subprocess.run(
                ["boltz", "--version"], capture_output=True, text=True, timeout=30, check=False
            )
            version = (completed.stdout or completed.stderr).strip()[:80] or None
        except (OSError, subprocess.TimeoutExpired):
            version = None
        return AvailabilityReport(backend=self.name, available=True, version=version)

    def prepare(self, request: SteeredIn, context: ToolContext) -> Path:
        out_dir = context.workspace.ensure_dir(request.out_dir)
        lines = ["version: 1", "sequences:"]
        letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        chain_ids: dict[str, str] = {}
        for chain in request.target.chains:
            identifier = next(letters)
            chain_ids[chain.label] = identifier
            if chain.kind is ChainKind.LIGAND:
                lines.append("  - ligand:")
                lines.append(f"      id: {identifier}")
                if chain.ccd_codes:
                    lines.append(f"      ccd: {chain.ccd_codes[0]}")
                else:
                    lines.append(f"      smiles: '{chain.smiles}'")
                continue
            lines.append(f"  - {chain.kind.value}:")
            lines.append(f"      id: {identifier}")
            lines.append(f"      sequence: {chain.sequence}")
            msa = request.msa_paths.get(chain.label)
            if msa is not None:
                lines.append(f"      msa: {context.workspace.resolve_readable(msa)}")

        if request.contact_constraints or request.pocket_constraints:
            lines.append("constraints:")
            for constraint in request.contact_constraints:
                lines.append("  - contact:")
                lines.append(
                    f"      token1: [{chain_ids.get(constraint.chain_a, constraint.chain_a)}, "
                    f"{constraint.residue_a}]"
                )
                lines.append(
                    f"      token2: [{chain_ids.get(constraint.chain_b, constraint.chain_b)}, "
                    f"{constraint.residue_b}]"
                )
                lines.append(f"      max_distance: {constraint.max_distance}")
            for constraint in request.pocket_constraints:
                lines.append("  - pocket:")
                binder = chain_ids.get(constraint.binder_chain, constraint.binder_chain)
                lines.append(f"      binder: {binder}")
                residues = ", ".join(
                    f"[{chain_ids.get(constraint.pocket_chain, constraint.pocket_chain)}, {r}]"
                    for r in constraint.pocket_residues
                )
                lines.append(f"      contacts: [{residues}]")
                lines.append(f"      max_distance: {constraint.max_distance}")

        path = out_dir / f"{request.target.name}_boltz.yaml"
        path.write_text("\n".join(lines) + "\n")
        return path

    def run(self, request: SteeredIn, context: ToolContext, input_path: Path) -> SteeredOut:
        out_dir = context.workspace.ensure_dir(request.out_dir)
        argv = [
            "boltz",
            "predict",
            str(input_path),
            "--out_dir",
            str(out_dir),
            "--use_potentials",
            "--diffusion_samples",
            str(request.samples),
        ]
        for key, value in request.backend_options.items():
            argv.append(f"--{key}")
            if not isinstance(value, bool):
                argv.append(str(value))
        try:
            completed = subprocess.run(
                argv, capture_output=True, text=True, timeout=request.timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            raise ExternalToolError(
                f"boltz did not finish within {request.timeout_s}s", argv=argv
            ) from None
        return SteeredOut(
            backend=self.name,
            availability=self.available(),
            input_path=input_path,
            structures=tuple(sorted(out_dir.rglob("*.cif"))),
            confidences=tuple(sorted(out_dir.rglob("confidence*.json"))),
            ran=True,
            exit_code=completed.returncode,
            stdout_tail=completed.stdout[-3000:],
        )


class UnimplementedBackend:
    """A backend named in the design that is not wired up in this version.

    It reports why and how to enable it rather than pretending to steer, so a
    planner is told the intervention is unavailable instead of being handed a
    structure produced by something else.
    """

    def __init__(self, name: str, reason: str, install_hint: str) -> None:
        self.name = name
        self._reason = reason
        self._hint = install_hint

    def available(self) -> AvailabilityReport:
        return AvailabilityReport(
            backend=self.name, available=False, reason=self._reason, install_hint=self._hint
        )

    def prepare(self, request: SteeredIn, context: ToolContext) -> Path:
        raise MissingDependencyError(self._reason, backend=self.name, hint=self._hint)

    def run(self, request: SteeredIn, context: ToolContext, input_path: Path) -> SteeredOut:
        raise MissingDependencyError(self._reason, backend=self.name, hint=self._hint)


BACKENDS: dict[str, SteeringBackend] = {
    BoltzPotentials.name: BoltzPotentials(),
    "boltz_fk": UnimplementedBackend(
        "boltz_fk",
        "Feynman-Kac particle steering is not wired up in v0.1",
        "install FKSFold-Boltz and register it as a backend",
    ),
    "af3_red": UnimplementedBackend(
        "af3_red",
        "AF3 repulsive diffusion (AF3-ReD) is not wired up in v0.1",
        "install an AF3-ReD build and register it as a backend",
    ),
    "af3_guided": UnimplementedBackend(
        "af3_guided",
        "restraint-guided AF3 diffusion is not wired up in v0.1",
        "install guided_alphafold and register it as a backend",
    ),
}


def register_backend(backend: SteeringBackend) -> None:
    """Add a backend at runtime, so one can be supplied without editing this file."""
    BACKENDS[backend.name] = backend


def available_backends() -> dict[str, AvailabilityReport]:
    return {name: backend.available() for name, backend in BACKENDS.items()}


@register(
    "run_steered_cofold",
    SteeredIn,
    SteeredOut,
    "Run inference-time steered co-folding (Boltz physics potentials, with hooks for "
    "FK steering and guided AF3 diffusion), reporting unavailable backends explicitly.",
)
def run_steered_cofold(payload: SteeredIn, context: ToolContext) -> SteeredOut:
    backend = BACKENDS.get(payload.backend)
    if backend is None:
        raise MissingDependencyError(
            f"unknown steering backend {payload.backend!r}; registered: "
            f"{', '.join(sorted(BACKENDS))}",
            backend=payload.backend,
        )

    report = backend.available()
    if payload.probe_only:
        return SteeredOut(backend=backend.name, availability=report)
    if not report.available:
        raise MissingDependencyError(
            f"steering backend {backend.name} is not available: {report.reason}",
            backend=backend.name,
            hint=report.install_hint,
        )

    input_path = backend.prepare(payload, context)
    if payload.dry_run or not context.run_mode.may_submit:
        return SteeredOut(
            backend=backend.name,
            availability=report,
            input_path=input_path,
            ran=False,
            warnings=(
                f"input prepared but not run (dry_run={payload.dry_run}, "
                f"run_mode={context.run_mode.value})",
            ),
        )
    return backend.run(payload, context, input_path)
