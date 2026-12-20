"""Typed binding to the ``alphafold3-from-fasta`` pipeline.

That pipeline already does everything cofold-agent needs in order to *run* a
prediction — GPU tiering, MSA search, OOM escalation — and it already keeps an
AlphaPulldown-style per-monomer feature store keyed by sequence hash. So this
adapter adds no mechanism; it reads that store and drives the ``af3`` command.

**The external checkout and its cache are never written to.** They are read
roots in :class:`~cofold_agent.paths.Workspace`, so writing there is refused by
construction. Fragments we derive are written into a cofold-agent-owned cache in
the workspace that uses the *same on-disk layout*, which ``af3 --msa-from``
recognises: its scanner identifies a directory as an MSA cache by matching
``(protein|rna)_<20 hex>`` against the names inside it, then hard-links the
entries it wants into the run's own cache. Reuse, no writes, no coupling.

Only five filenames matter inside an entry — ``data.json``, ``DONE``,
``info.txt``, ``input.json``, ``job`` — and ``af3fasta`` opens each by name. It
never globs inside an entry, so adding files there would be harmless; we keep
out anyway, because the cache may be shared between people and because a file
ending ``_data.json`` *would* be picked up by its scanner.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..errors import (
    ExternalToolError,
    InvalidInputError,
    MissingDependencyError,
    NotFoundError,
)
from ..msa.a3m import A3mMsa, parse_a3m
from ..types import ChainKind

CACHE_KEY_RE = re.compile(r"^(protein|rna)_[0-9a-f]{20}$")
"""Entry-name pattern ``af3fasta`` uses to recognise an MSA cache directory."""

PIPELINE_DIR = "_pipeline"
MAX_PREDICTION_NAME = 80
"""``af3fasta.common.sanitise_name`` truncates to this many characters."""
MSA_SCAN_DEPTH = 3
"""How deep ``af3 --msa-from FOLDER`` searches. Mirrors ``msa_reuse.SCAN_DEPTH``."""

DONE_MARKER = "DONE"
DATA_FILE = "data.json"
INFO_FILE = "info.txt"
INPUT_FILE = "input.json"

MSA_FIELDS = ("unpairedMsa", "pairedMsa", "templates")
"""The three fields ``jobs/assemble.py`` fills from the cache if they are absent.

Any protein chain we hand to ``af3`` must set all three, or assemble looks the
chain up in the cache and exits if it is not there.
"""


def af3_safe_name(text: str) -> str:
    """Exactly what ``af3`` will call a prediction, given this name.

    A faithful mirror of ``af3fasta.common.sanitise_name``. It exists because
    ``af3`` renames silently: it collapses runs of underscores, so a name built
    as ``target__intervention__hash`` lands on disk as
    ``target_intervention_hash`` and every status file, metrics file and output
    directory uses the shortened form. Polling for the name we asked for then
    waits forever for something that will never appear.

    Anything handed to ``af3`` should be a fixed point of this function, so the
    name we record is the name on disk.
    """
    text = re.sub(r"\s+", "_", text.strip())
    text = re.sub(r"[^A-Za-z0-9_.-]", "_", text)
    text = re.sub(r"_+", "_", text).strip("_.-")
    return text[:MAX_PREDICTION_NAME] or "prediction"


def cache_key(kind: ChainKind | str, sequence: str) -> str:
    """The cache key ``af3fasta`` uses for a polymer chain.

    Mirrors ``af3fasta.common.cache_key``: ``sha256("<kind>:<sequence>")``,
    first 20 hex characters, prefixed with the kind. Identical sequences must
    land on identical keys or monomer reuse silently stops working, so this is
    checked against keys a real pipeline produced (see the tests).
    """
    name = kind.value if isinstance(kind, ChainKind) else str(kind)
    if name not in ("protein", "rna"):
        raise InvalidInputError(
            f"only protein and rna chains are cached by af3fasta, not {name!r}", kind=name
        )
    digest = hashlib.sha256(f"{name}:{sequence}".encode()).hexdigest()
    return f"{name}_{digest[:20]}"


class Template(BaseModel):
    """One structural template, as AF3 input JSON carries it.

    ``query_indices`` and ``template_indices`` are parallel 0-based arrays: the
    *i*-th pair says query position ``query_indices[i]`` aligns to template
    position ``template_indices[i]``.
    """

    model_config = ConfigDict(frozen=True)

    mmcif: str = ""
    mmcif_path: str | None = None
    query_indices: tuple[int, ...] = ()
    template_indices: tuple[int, ...] = ()

    @property
    def n_mapped(self) -> int:
        return len(self.query_indices)

    def to_json(self) -> dict:
        body: dict = {}
        if self.mmcif_path:
            body["mmcifPath"] = self.mmcif_path
        else:
            body["mmcif"] = self.mmcif
        body["queryIndices"] = list(self.query_indices)
        body["templateIndices"] = list(self.template_indices)
        return body

    @classmethod
    def from_json(cls, body: dict) -> Template:
        return cls(
            mmcif=body.get("mmcif") or "",
            mmcif_path=body.get("mmcifPath"),
            query_indices=tuple(body.get("queryIndices") or ()),
            template_indices=tuple(body.get("templateIndices") or ()),
        )


@dataclass(slots=True)
class CachedChain:
    """One monomer's searched features, as stored in a cache entry."""

    key: str
    kind: ChainKind
    sequence: str
    label: str = ""
    unpaired_msa: A3mMsa | None = None
    paired_msa: A3mMsa | None = None
    templates: tuple[Template, ...] = ()
    source: Path | None = None

    @property
    def unpaired_depth(self) -> int:
        return self.unpaired_msa.depth if self.unpaired_msa else 0

    @property
    def paired_depth(self) -> int:
        return self.paired_msa.depth if self.paired_msa else 0

    def to_af3_body(self, chain_id: str | list[str] = "A") -> dict:
        """The AF3 ``sequences`` entry body for this chain.

        All three MSA/template fields are always written, so ``assemble.py``
        never has to look anything up.
        """
        return {
            "id": chain_id,
            "sequence": self.sequence,
            "unpairedMsa": self.unpaired_msa.to_text() if self.unpaired_msa else "",
            "pairedMsa": self.paired_msa.to_text() if self.paired_msa else "",
            "templates": [t.to_json() for t in self.templates],
        }


class EntrySummary(BaseModel):
    """What an entry holds, without loading its alignments."""

    model_config = ConfigDict(frozen=True)

    key: str
    directory: Path
    kind: ChainKind
    sequence_length: int
    label: str = ""
    complete: bool = False
    size_bytes: int = 0


class Af3Fasta:
    """Reads an ``af3fasta`` checkout, its MSA caches and its results folders."""

    def __init__(self, repo: Path | None = None, site_config: Path | None = None) -> None:
        self.repo = Path(repo) if repo else None
        self.site_config = Path(site_config) if site_config else None

    # ------------------------------------------------------------------ command
    def command(self) -> list[str]:
        """Argv prefix that runs the pipeline, as a list — never a shell string."""
        if self.repo is None:
            raise MissingDependencyError(
                "no af3fasta checkout configured; set paths.af3_repo in the cluster config",
                program="af3",
            )
        launcher = self.repo / "af3"
        if launcher.is_file() and os.access(launcher, os.X_OK):
            return [str(launcher)]
        package = self.repo / "af3fasta" / "__main__.py"
        if not package.is_file():
            raise MissingDependencyError(
                f"{self.repo} does not look like an alphafold3-from-fasta checkout "
                f"(no af3 launcher and no af3fasta/__main__.py)",
                path=str(self.repo),
            )
        import sys

        return [sys.executable, "-m", "af3fasta"]

    def run_cli(
        self,
        args: list[str],
        *,
        timeout_s: int = 900,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``af3 <args>``. Returns the completed process; never raises on exit code."""
        argv = self.command() + list(args)
        if self.site_config:
            argv += ["--config", str(self.site_config)]
        env = dict(os.environ)
        if self.repo:
            env["PYTHONPATH"] = os.pathsep.join([str(self.repo), env.get("PYTHONPATH", "")]).rstrip(
                os.pathsep
            )
        env.update(extra_env or {})
        try:
            return subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise MissingDependencyError(f"cannot run {argv[0]}: {exc}", program=argv[0]) from None
        except subprocess.TimeoutExpired:
            raise ExternalToolError(
                f"af3 did not finish within {timeout_s}s", argv=argv, timeout_s=timeout_s
            ) from None

    # -------------------------------------------------------------------- cache
    @staticmethod
    def is_cache_dir(directory: Path) -> bool:
        """True if ``af3fasta`` would recognise this directory as an MSA cache."""
        try:
            return any(CACHE_KEY_RE.match(name) for name in os.listdir(directory))
        except OSError:
            return False

    @classmethod
    def is_msa_source(cls, directory: Path, *, depth: int = MSA_SCAN_DEPTH) -> bool:
        """True if ``af3 --msa-from`` would accept this directory.

        ``af3`` treats an unusable ``--msa-from`` as a hard error, not a no-op,
        so a freshly created cache directory — which is simply empty until the
        first search finishes — fails the whole submission. Asking first is the
        difference between skipping a useless argument and losing the run.

        The rule mirrors ``af3fasta.msa_reuse._scan``: a results folder (it has
        ``_pipeline/``), a cache folder (it holds entry directories), or
        anything containing ``*_data.json``, searched the same three levels
        deep. Matching upstream matters more than being clever: a predicate
        that disagreed either way would drop a usable cache or pass one that
        still errors.
        """
        directory = Path(directory)
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            return False
        if PIPELINE_DIR in names and (directory / PIPELINE_DIR).is_dir():
            return True
        if any(CACHE_KEY_RE.match(name) for name in names):
            return True
        for name in names:
            child = directory / name
            if name.endswith("_data.json") and child.is_file():
                return True
            if depth > 0 and not name.startswith(".") and child.is_dir():
                if cls.is_msa_source(child, depth=depth - 1):
                    return True
        return False

    @staticmethod
    def entry_dir(cache_dir: Path, key: str) -> Path:
        if not CACHE_KEY_RE.match(key):
            raise InvalidInputError(
                f"{key!r} is not an af3fasta cache key (expected protein_ or rna_ "
                f"followed by 20 hex characters)",
                key=key,
            )
        return Path(cache_dir) / key

    @classmethod
    def has_entry(cls, cache_dir: Path, key: str) -> bool:
        directory = cls.entry_dir(cache_dir, key)
        return (directory / DONE_MARKER).is_file() and (directory / DATA_FILE).is_file()

    @classmethod
    def summarise_entry(cls, cache_dir: Path, key: str) -> EntrySummary:
        """Read an entry's ``info.txt`` without touching its alignments."""
        directory = cls.entry_dir(cache_dir, key)
        data = directory / DATA_FILE
        kind_name = key.split("_", 1)[0]
        label, length = "", 0
        info = directory / INFO_FILE
        if info.is_file():
            try:
                header = info.read_text().splitlines()[0].split("\t")
                if len(header) >= 2:
                    length = int(header[1])
                if len(header) >= 3:
                    label = header[2]
            except (OSError, ValueError, IndexError):
                pass
        return EntrySummary(
            key=key,
            directory=directory,
            kind=ChainKind(kind_name),
            sequence_length=length,
            label=label,
            complete=cls.has_entry(cache_dir, key),
            size_bytes=data.stat().st_size if data.is_file() else 0,
        )

    @classmethod
    def list_entries(cls, cache_dir: Path) -> list[EntrySummary]:
        try:
            names = sorted(os.listdir(cache_dir))
        except OSError as exc:
            raise NotFoundError(f"cannot read MSA cache {cache_dir}: {exc}") from None
        return [cls.summarise_entry(cache_dir, n) for n in names if CACHE_KEY_RE.match(n)]

    @classmethod
    def read_cache_entry(cls, cache_dir: Path, key: str, *, load_msas: bool = True) -> CachedChain:
        """Load one entry.

        ``load_msas=False`` skips parsing the alignments, which matters: a single
        entry observed in practice held 46 MB of a3m text.
        """
        directory = cls.entry_dir(cache_dir, key)
        data_path = directory / DATA_FILE
        if not (directory / DONE_MARKER).is_file():
            raise NotFoundError(
                f"MSA cache entry {key} is not finished (no DONE marker in {directory})",
                key=key,
                directory=str(directory),
            )
        if not data_path.is_file():
            raise NotFoundError(f"no {DATA_FILE} in {directory}", key=key)
        try:
            document = json.loads(data_path.read_text())
        except (OSError, ValueError) as exc:
            raise NotFoundError(f"cannot read {data_path}: {exc}", key=key) from None
        return cls._chain_from_document(document, key=key, source=data_path, load_msas=load_msas)

    @classmethod
    def _chain_from_document(
        cls, document: dict, *, key: str, source: Path | None, load_msas: bool
    ) -> CachedChain:
        kind_name = key.split("_", 1)[0]
        body = None
        for entry in document.get("sequences") or []:
            if isinstance(entry, dict) and kind_name in entry:
                body = entry[kind_name]
                break
        if body is None or not body.get("sequence"):
            raise NotFoundError(
                f"cache entry {key} holds no {kind_name} chain with a sequence", key=key
            )
        label = ""
        if source is not None:
            info = source.parent / INFO_FILE
            if info.is_file():
                try:
                    parts = info.read_text().splitlines()[0].split("\t")
                    label = parts[2] if len(parts) >= 3 else ""
                except (OSError, IndexError):
                    pass
        unpaired = paired = None
        templates: tuple[Template, ...] = ()
        if load_msas:
            unpaired = _parse_optional(body.get("unpairedMsa"))
            paired = _parse_optional(body.get("pairedMsa"))
            templates = tuple(Template.from_json(t) for t in (body.get("templates") or []))
        return CachedChain(
            key=key,
            kind=ChainKind(kind_name),
            sequence=body["sequence"],
            label=label,
            unpaired_msa=unpaired,
            paired_msa=paired,
            templates=templates,
            source=source,
        )

    @classmethod
    def write_cache_entry(cls, cache_dir: Path, chain: CachedChain, *, origin: str = "") -> Path:
        """Write an entry in ``af3fasta``'s layout, into a cache we own.

        Mirrors ``af3fasta.msa_reuse.write_cache_entry``: a one-chain AF3 input
        as ``data.json``, a tab-separated ``info.txt``, and a ``DONE`` marker
        written last so a half-written entry is never mistaken for a finished
        one. ``data.json`` goes through a temporary file and an atomic rename
        for the same reason.
        """
        directory = cls.entry_dir(cache_dir, chain.key)
        directory.mkdir(parents=True, exist_ok=True)

        document = {
            "name": chain.key,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [{chain.kind.value: chain.to_af3_body("A")}],
        }
        data_path = directory / DATA_FILE
        temporary = data_path.with_suffix(f".json.tmp{os.getpid()}")
        temporary.write_text(json.dumps(document))
        os.replace(temporary, data_path)

        note = f"derived by cofold-agent from {origin}" if origin else "derived by cofold-agent"
        (directory / INFO_FILE).write_text(
            f"{chain.kind.value}\t{len(chain.sequence)}\t{chain.label or note}\n{chain.sequence}\n"
        )
        (directory / DONE_MARKER).touch()
        return directory

    # ------------------------------------------------------------- results folder
    @staticmethod
    def results_cache_dir(results_dir: Path) -> Path:
        return Path(results_dir) / "_pipeline" / "msa_cache"

    @staticmethod
    def available_tools() -> dict[str, bool]:
        """Which external programs are on PATH, for a dependency report."""
        return {name: shutil.which(name) is not None for name in ("sbatch", "squeue", "sacct")}


def _parse_optional(text: str | None) -> A3mMsa | None:
    """Parse an a3m field, treating empty as deliberately absent.

    An empty ``unpairedMsa`` means "single-sequence mode on purpose" in both AF3
    and ``af3fasta``, which is why it must not become an empty alignment object.
    """
    if not text:
        return None
    return parse_a3m(text)


class SliceResult(BaseModel):
    """Templates kept after a chop, and what it cost."""

    model_config = ConfigDict(frozen=True)

    templates: tuple[Template, ...] = ()
    dropped_templates: int = 0
    dropped_pairs: int = 0
    kept_pairs: int = 0
    dropped_template_reasons: tuple[str, ...] = Field(default=())


def slice_templates(
    templates: tuple[Template, ...],
    keep_columns: set[int],
    new_index: dict[int, int],
    *,
    min_mapped_residues: int = 5,
) -> SliceResult:
    """Re-map templates onto a fragment's local numbering.

    Keeps the ``(query, template)`` index pairs whose query position survives the
    chop and renumbers the query side into the fragment's 0-based frame. The
    template side and the mmCIF text are untouched — they describe the template
    structure, which the chop does not change.

    A template left with fewer than ``min_mapped_residues`` mapped positions is
    **dropped entirely** rather than emitted with a near-empty index array: a
    template aligned at one or two residues carries no structural information,
    and an empty ``queryIndices`` is a shape AF3 has no reason to accept. What
    was dropped, and why, is reported rather than discarded silently.
    """
    if min_mapped_residues < 0:
        raise InvalidInputError("min_mapped_residues cannot be negative")

    kept: list[Template] = []
    reasons: list[str] = []
    dropped_pairs = 0
    kept_pairs = 0

    for position, template in enumerate(templates):
        query_kept: list[int] = []
        template_kept: list[int] = []
        for query_index, template_index in zip(
            template.query_indices, template.template_indices, strict=False
        ):
            if query_index in keep_columns:
                query_kept.append(new_index[query_index])
                template_kept.append(template_index)
            else:
                dropped_pairs += 1
        # Zero mapped residues is dropped whatever the floor says: an empty
        # queryIndices is a shape AF3 has no reason to accept, and `0 < 0` is
        # false, so the floor alone would let it through.
        if not query_kept:
            reasons.append(f"template {position} has no residue left inside the fragment")
            continue
        if len(query_kept) < min_mapped_residues:
            reasons.append(
                f"template {position} kept {len(query_kept)} mapped residue(s), "
                f"below the floor of {min_mapped_residues}"
            )
            continue
        kept_pairs += len(query_kept)
        kept.append(
            Template(
                mmcif=template.mmcif,
                mmcif_path=template.mmcif_path,
                query_indices=tuple(query_kept),
                template_indices=tuple(template_kept),
            )
        )

    return SliceResult(
        templates=tuple(kept),
        dropped_templates=len(templates) - len(kept),
        dropped_pairs=dropped_pairs,
        kept_pairs=kept_pairs,
        dropped_template_reasons=tuple(reasons),
    )
