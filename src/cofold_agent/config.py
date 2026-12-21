"""Cluster configuration — the only place site-specific values live.

Nothing about a particular cluster is written into this package. Paths to the
external repos, the workspace, the shared MSA cache and the scheduler polling
policy all come from one TOML file, resolved in this order:

1. an explicit ``--cluster-config PATH``
2. ``$COFOLD_CLUSTER_CONFIG``
3. ``./cofold.cluster.toml``
4. ``~/.config/cofold-agent/cluster.toml``

GPU tiers are **not** configured here. They are read at runtime from the
``af3fasta`` site ``.ini`` named by ``paths.af3_config``, so that file stays the
single source of truth and tier names never appear in cofold-agent's code.

See ``configs/cluster.example.toml``.
"""

from __future__ import annotations

import configparser
import math
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .errors import ConfigError
from .paths import Workspace, real

if sys.version_info >= (3, 11):  # pragma: no cover - interpreter dependent
    import tomllib
else:  # pragma: no cover - interpreter dependent
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

ENV_VAR = "COFOLD_CLUSTER_CONFIG"
CWD_CONFIG_NAME = "cofold.cluster.toml"
USER_CONFIG_PATH = Path("~/.config/cofold-agent/cluster.toml")

DEFAULT_MIN_POLL_INTERVAL_S = 60.0
"""Default seconds between scheduler queries."""

MIN_POLL_INTERVAL_FLOOR_S = 15.0
"""Hard sanity floor. Anything lower is clamped up to this."""

RECOMMENDED_MIN_POLL_INTERVAL_S = 60.0
"""Below this a warning is emitted; some sites require considerably more."""


# --------------------------------------------------------------------------- GPU tiers


def parse_slurm_duration(text: str) -> int:
    """``'D-HH:MM:SS'`` / ``'HH:MM:SS'`` / ``'MM:SS'`` / ``'MM'`` to seconds."""
    raw = str(text).strip()
    if not raw:
        raise ConfigError("empty time limit")
    days = 0
    if "-" in raw:
        head, raw = raw.split("-", 1)
        days = int(head)
    try:
        parts = [int(p) for p in raw.split(":")]
    except ValueError:
        raise ConfigError(f"{text!r} is not a time limit") from None
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = (0, parts[0], parts[1]) if days == 0 else (parts[0], parts[1], 0)
    elif len(parts) == 1:
        hours, minutes, seconds = (0, parts[0], 0) if days == 0 else (parts[0], 0, 0)
    else:
        raise ConfigError(f"{text!r} is not a time limit")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


class GpuTier(BaseModel):
    """One ``[gpu.NAME]`` section of the ``af3fasta`` site ``.ini``."""

    model_config = ConfigDict(frozen=True)

    name: str
    label: str = ""
    partitions: tuple[str, ...] = ()
    max_tokens: int | None = None
    """Largest padded input this tier holds. ``None`` means no limit."""
    max_time_s: int | None = None
    max_jobs: int = 1000
    speed: float = 1.0
    cpus: int = 8
    mem: str = ""
    gres: str = ""
    unified_memory: bool = False

    def holds(self, padded_tokens: int) -> bool:
        return self.max_tokens is None or padded_tokens <= self.max_tokens


def parse_gpu_tiers(ini_path: Path) -> tuple[GpuTier, ...]:
    """Read ``[gpu.*]`` sections from an ``af3fasta`` site ``.ini``, in file order.

    Deliberately a plain ``configparser`` read of the same file ``af3fasta``
    uses, rather than an import of ``af3fasta.config``: tier discovery needs no
    part of that package, and keeping it dependency-free means the whole config
    layer is testable against a fixture ``.ini`` with no checkout present.
    """
    if not ini_path.is_file():
        raise ConfigError(
            f"af3 site config not found: {ini_path}. Set paths.af3_config in your cluster "
            f"config to the .ini that alphafold3-from-fasta reads.",
            path=str(ini_path),
        )
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    try:
        parser.read(ini_path)
    except configparser.Error as exc:
        raise ConfigError(f"{ini_path}: {exc}", path=str(ini_path)) from None

    tiers: list[GpuTier] = []
    for section in parser.sections():
        if not section.startswith("gpu."):
            continue
        name = section.split(".", 1)[1]
        sec = parser[section]
        try:
            max_tokens = int(sec.get("max_tokens", "0")) or None
            max_time = sec.get("max_time", "").strip()
            tiers.append(
                GpuTier(
                    name=name,
                    label=sec.get("label", name),
                    partitions=tuple(
                        p for p in sec.get("partition", "").replace(" ", "").split(",") if p
                    ),
                    max_tokens=max_tokens,
                    max_time_s=parse_slurm_duration(max_time) if max_time else None,
                    max_jobs=int(sec.get("max_jobs", "1000")),
                    speed=float(sec.get("speed", "1.0")),
                    cpus=int(sec.get("cpus", "8")),
                    mem=sec.get("mem", ""),
                    gres=sec.get("gres", ""),
                    unified_memory=sec.getboolean("unified_memory", False),
                )
            )
        except (ValueError, ConfigError) as exc:
            raise ConfigError(
                f"{ini_path} section [{section}]: {exc}", path=str(ini_path)
            ) from None

    if not tiers:
        raise ConfigError(
            f"{ini_path} defines no [gpu.NAME] sections, so there are no GPU tiers to use",
            path=str(ini_path),
        )
    return tuple(tiers)


# --------------------------------------------------------------------------- config model


class ClusterPaths(BaseModel):
    model_config = ConfigDict(frozen=True)

    af3_repo: Path | None = None
    af3_config: Path | None = None
    orthopair_repo: Path | None = None
    orthopair_python: Path | None = None
    """Interpreter for OrthoPairMSA's scripts. ``None`` uses this process's own.

    Needed only where the packages its scripts import will not install
    alongside cofold-agent. ``ete3`` is the usual reason: it imports ``six``
    without declaring it, and on some Python versions it reaches for stdlib
    modules that have been removed. Pointing this at a conda environment keeps
    that problem out of the main one.
    """
    workspace: Path | None = None
    default_msa_cache: Path | None = None

    def require(self, field: str) -> Path:
        value = getattr(self, field)
        if value is None:
            raise ConfigError(
                f"paths.{field} is not set in the cluster config; copy "
                f"configs/cluster.example.toml and fill it in",
                missing=field,
            )
        return value


class AgentPolicy(BaseModel):
    """Settings for the agent layer."""

    model_config = ConfigDict(frozen=True)

    log_prompts: bool = False
    """Write prompt and response text into trajectories, not only hashes.

    For local debugging. Off by default: a trajectory with prompts in it holds
    sequences and paths, and should not be shared without someone deciding to."""


class SchedulerPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_poll_interval_s: float = DEFAULT_MIN_POLL_INTERVAL_S
    warnings: tuple[str, ...] = ()


class ClusterConfig(BaseModel):
    """Everything site-specific, loaded from one file."""

    model_config = ConfigDict(frozen=True)

    source: Path | None = None
    paths: ClusterPaths = Field(default_factory=ClusterPaths)
    scheduler: SchedulerPolicy = Field(default_factory=SchedulerPolicy)
    agent: AgentPolicy = Field(default_factory=AgentPolicy)

    # ---- derived
    def workspace(self, read_roots: tuple[Path, ...] = ()) -> Workspace:
        """The sandbox for this run: the configured workspace plus the read-only repos."""
        roots: list[Path] = []
        for field in ("af3_repo", "orthopair_repo", "default_msa_cache"):
            value = getattr(self.paths, field)
            if value is not None:
                roots.append(value)
        roots.extend(read_roots)
        return Workspace(self.paths.require("workspace"), roots)

    def gpu_tiers(self) -> tuple[GpuTier, ...]:
        """GPU tiers, read from the ``af3fasta`` site ``.ini`` this config names."""
        return parse_gpu_tiers(self.paths.require("af3_config"))

    def tier(self, name: str) -> GpuTier:
        tiers = self.gpu_tiers()
        for tier in tiers:
            if tier.name == name:
                return tier
        raise ConfigError(
            f"unknown GPU tier {name!r}; this site defines: {', '.join(t.name for t in tiers)}",
            requested=name,
            available=[t.name for t in tiers],
        )


# --------------------------------------------------------------------------- loading


def candidate_config_paths(
    explicit: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> list[Path]:
    """The resolution order, as concrete paths. Exposed so tests can assert it."""
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else cwd
    out: list[Path] = []
    if explicit:
        out.append(Path(os.path.expanduser(os.fspath(explicit))))
    from_env = env.get(ENV_VAR)
    if from_env:
        out.append(Path(os.path.expanduser(from_env)))
    out.append(cwd / CWD_CONFIG_NAME)
    out.append(Path(os.path.expanduser(str(USER_CONFIG_PATH))))
    return out


def find_cluster_config(
    explicit: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> Path | None:
    """First existing config in the resolution order, or ``None``.

    An explicitly named file that does not exist is an error, not a miss: the
    user asked for that file and silently falling through would hide a typo.
    """
    candidates = candidate_config_paths(explicit, env, cwd)
    if explicit and not candidates[0].is_file():
        raise ConfigError(f"cluster config not found: {candidates[0]}", path=str(candidates[0]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _clamp_poll_interval(value: Any, source: Path | None) -> SchedulerPolicy:
    where = f" in {source}" if source else ""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"scheduler.min_poll_interval_s{where} must be a number, got {value!r}"
        ) from None
    if math.isnan(seconds) or math.isinf(seconds):
        raise ConfigError(f"scheduler.min_poll_interval_s{where} must be finite, got {value!r}")

    notes: list[str] = []
    if seconds < MIN_POLL_INTERVAL_FLOOR_S:
        notes.append(
            f"scheduler.min_poll_interval_s was {seconds:g}s{where}; clamped up to the "
            f"{MIN_POLL_INTERVAL_FLOOR_S:g}s floor. Polling a shared scheduler faster than "
            f"this is never justified."
        )
        seconds = MIN_POLL_INTERVAL_FLOOR_S
    elif seconds < RECOMMENDED_MIN_POLL_INTERVAL_S:
        notes.append(
            f"scheduler.min_poll_interval_s is {seconds:g}s{where}, below the recommended "
            f"{RECOMMENDED_MIN_POLL_INTERVAL_S:g}s. Check your site's shared-infrastructure "
            f"policy; some require 180s."
        )
    for note in notes:
        warnings.warn(note, UserWarning, stacklevel=3)
    return SchedulerPolicy(min_poll_interval_s=seconds, warnings=tuple(notes))


def _read_toml(path: Path) -> dict[str, Any]:
    if tomllib is None:  # pragma: no cover - only on 3.10 without tomli
        raise ConfigError(
            "reading TOML on Python 3.10 needs the 'tomli' package; install cofold-agent's "
            "dependencies or use Python 3.11+"
        )
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}", path=str(path)) from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}", path=str(path)) from None


_PLACEHOLDER_RE = re.compile(r"^/path/to/|^<.*>$")


def load_cluster_config(
    explicit: str | os.PathLike[str] | None = None,
    *,
    allow_missing: bool = False,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> ClusterConfig:
    """Load the cluster config.

    Args:
        explicit: A path from ``--cluster-config``. Must exist if given.
        allow_missing: Return defaults instead of raising when no file is found.
            For ``--help`` and for tests, not for anything that runs work.
    """
    path = find_cluster_config(explicit, env, cwd)
    if path is None:
        if allow_missing:
            return ClusterConfig()
        searched = "\n  ".join(str(p) for p in candidate_config_paths(explicit, env, cwd))
        raise ConfigError(
            "no cluster config found. Copy configs/cluster.example.toml, edit it, and point "
            f"at it with --cluster-config or ${ENV_VAR}.\nSearched:\n  {searched}"
        )

    raw = _read_toml(path)
    unknown = set(raw) - {"paths", "scheduler", "agent"}
    if unknown:
        raise ConfigError(
            f"{path}: unknown top-level section(s): {', '.join(sorted(unknown))}; "
            f"expected 'paths', 'scheduler' and/or 'agent'",
            path=str(path),
        )

    raw_paths = raw.get("paths", {})
    if not isinstance(raw_paths, dict):
        raise ConfigError(f"{path}: [paths] must be a table", path=str(path))
    known = set(ClusterPaths.model_fields)
    unknown_keys = set(raw_paths) - known
    if unknown_keys:
        raise ConfigError(
            f"{path}: unknown key(s) in [paths]: {', '.join(sorted(unknown_keys))}; "
            f"expected: {', '.join(sorted(known))}",
            path=str(path),
        )

    resolved: dict[str, Path | None] = {}
    for key in known:
        value = raw_paths.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            resolved[key] = None
            continue
        if not isinstance(value, str):
            raise ConfigError(f"{path}: paths.{key} must be a string", path=str(path))
        if _PLACEHOLDER_RE.match(value.strip()):
            raise ConfigError(
                f"{path}: paths.{key} is still the example placeholder {value!r}; "
                f"edit it to a real path",
                path=str(path),
            )
        resolved[key] = real(value)

    raw_sched = raw.get("scheduler", {})
    if not isinstance(raw_sched, dict):
        raise ConfigError(f"{path}: [scheduler] must be a table", path=str(path))
    unknown_sched = set(raw_sched) - {"min_poll_interval_s"}
    if unknown_sched:
        raise ConfigError(
            f"{path}: unknown key(s) in [scheduler]: {', '.join(sorted(unknown_sched))}",
            path=str(path),
        )
    scheduler = _clamp_poll_interval(
        raw_sched.get("min_poll_interval_s", DEFAULT_MIN_POLL_INTERVAL_S), path
    )

    raw_agent = raw.get("agent", {})
    if not isinstance(raw_agent, dict):
        raise ConfigError(f"{path}: [agent] must be a table", path=str(path))
    unknown_agent = set(raw_agent) - set(AgentPolicy.model_fields)
    if unknown_agent:
        raise ConfigError(
            f"{path}: unknown key(s) in [agent]: {', '.join(sorted(unknown_agent))}",
            path=str(path),
        )

    return ClusterConfig(
        source=path,
        paths=ClusterPaths(**resolved),
        scheduler=scheduler,
        agent=AgentPolicy(**raw_agent),
    )
