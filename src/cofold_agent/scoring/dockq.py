"""Ground-truth comparison against an experimental structure, when one exists.

DockQ is a published, carefully specified measure, and a reimplementation of it
would be a second thing to validate for no benefit. So this wraps the upstream
``DockQ`` package or command when installed, and reports the metric as
**unavailable with a reason** when it is not.

What it must never do is substitute something easier — an interface RMSD, a
contact overlap — and report it under DockQ's name. A benchmark table whose
DockQ column is sometimes DockQ and sometimes a stand-in is worse than one with
gaps in it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..errors import ExternalToolError


@dataclass(frozen=True, slots=True)
class DockQResult:
    """DockQ and its components, or the reason they are missing."""

    available: bool
    dockq: float | None = None
    irmsd: float | None = None
    lrmsd: float | None = None
    fnat: float | None = None
    implementation: str = ""
    reason: str = ""
    chain_mapping: dict[str, str] | None = None


INSTALL_HINT = (
    "install it with `pip install DockQ` (extras: cofold-agent[eval]) to score "
    "against an experimental reference"
)


def dockq_available() -> tuple[bool, str]:
    """Whether an upstream DockQ can be used, and which one."""
    try:
        import DockQ  # noqa: F401,PLC0415

        return True, "DockQ (python package)"
    except ImportError:
        pass
    if shutil.which("DockQ"):
        return True, "DockQ (command line)"
    return False, ""


def compute_dockq(
    model: str | Path,
    reference: str | Path,
    *,
    chain_map: dict[str, str] | None = None,
    timeout_s: int = 600,
) -> DockQResult:
    """Run upstream DockQ, or say why it could not run.

    Never raises for a missing dependency: an absent reference tool is a normal
    state that the report must be able to show.
    """
    model_path, reference_path = Path(model), Path(reference)
    for path, label in ((model_path, "model"), (reference_path, "reference")):
        if not path.is_file():
            return DockQResult(available=False, reason=f"{label} structure not found: {path}")

    available, implementation = dockq_available()
    if not available:
        return DockQResult(
            available=False,
            reason=f"no DockQ implementation found; {INSTALL_HINT}",
        )

    if implementation.endswith("(python package)"):
        result = _run_python(model_path, reference_path, chain_map)
        if result is not None:
            return result

    command = shutil.which("DockQ")
    if command is None:
        return DockQResult(
            available=False,
            reason=f"the DockQ package is installed but its API did not return a score, "
            f"and no DockQ command was found; {INSTALL_HINT}",
        )
    return _run_cli(command, model_path, reference_path, chain_map, timeout_s)


def _run_python(
    model: Path, reference: Path, chain_map: dict[str, str] | None
) -> DockQResult | None:
    """Try the python API. Returns ``None`` if this build does not expose it."""
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces  # noqa: PLC0415
    except ImportError:
        return None
    try:
        model_structure = load_PDB(str(model))
        native_structure = load_PDB(str(reference))
        results, total = run_on_all_native_interfaces(
            model_structure, native_structure, chain_map=chain_map
        )
    except Exception as exc:  # noqa: BLE001 - upstream raises many types
        return DockQResult(
            available=False,
            reason=f"upstream DockQ failed: {type(exc).__name__}: {exc}",
            implementation="DockQ (python package)",
        )
    if not results:
        return DockQResult(
            available=False,
            reason="upstream DockQ found no common interface between model and reference",
            implementation="DockQ (python package)",
        )
    best = max(results.values(), key=lambda item: item.get("DockQ", 0.0))
    return DockQResult(
        available=True,
        dockq=_number(best.get("DockQ")),
        irmsd=_number(best.get("iRMSD") or best.get("irms")),
        lrmsd=_number(best.get("LRMSD") or best.get("Lrms")),
        fnat=_number(best.get("fnat")),
        implementation="DockQ (python package)",
        chain_mapping=chain_map,
    )


def _run_cli(
    command: str,
    model: Path,
    reference: Path,
    chain_map: dict[str, str] | None,
    timeout_s: int,
) -> DockQResult:
    # `--json` names a file to write, and DockQ keeps its human banner on
    # stdout regardless. Passing "-" does not mean stdout here: it creates a
    # file called "-" in the working directory and leaves stdout unparseable,
    # which is how DockQ came back silently unavailable against a reference
    # that scores perfectly well.
    with tempfile.TemporaryDirectory(prefix="cofold-dockq-") as scratch:
        report = Path(scratch) / "dockq.json"
        argv = [command, str(model), str(reference), "--json", str(report)]
        if chain_map:
            argv += ["--mapping", "".join(chain_map.keys()) + ":" + "".join(chain_map.values())]
        try:
            completed = subprocess.run(
                argv, capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except OSError as exc:
            return DockQResult(available=False, reason=f"could not run DockQ: {exc}")
        except subprocess.TimeoutExpired:
            raise ExternalToolError(
                f"DockQ did not finish within {timeout_s}s", argv=argv
            ) from None
        if completed.returncode != 0:
            return DockQResult(
                available=False,
                reason=f"DockQ exited {completed.returncode}: {completed.stderr.strip()[:300]}",
                implementation="DockQ (command line)",
            )
        try:
            document = json.loads(report.read_text())
        except (OSError, ValueError):
            return DockQResult(
                available=False,
                reason=(
                    "DockQ exited cleanly but wrote no readable JSON report; "
                    f"stdout tail: {completed.stdout.strip()[-200:]}"
                ),
                implementation="DockQ (command line)",
            )
    best = document.get("best_result") or document
    if isinstance(best, dict) and len(best) == 1:
        best = next(iter(best.values()))
    return DockQResult(
        available=True,
        dockq=_number(
            document.get("GlobalDockQ") or document.get("best_dockq") or best.get("DockQ")
        ),
        irmsd=_number(best.get("iRMSD")),
        lrmsd=_number(best.get("LRMSD")),
        fnat=_number(best.get("fnat")),
        implementation="DockQ (command line)",
        chain_mapping=chain_map,
    )


def _number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
