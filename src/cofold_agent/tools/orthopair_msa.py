"""``run_orthopair_msa`` — phylogeny-aware species pairing, row-aligned for AF3.

When two proteins coevolve, the signal lives in which *species* pairs with
which. Default paired MSAs pair by name-matching heuristics, which a paralogous
family defeats: the alignment is deep, the pairing is wrong, and the prediction
is confidently wrong with it. OrthoPairMSA curates one ortholog per shared
species and clusters redundant pairs; this adapter runs it and then does the
part AF3 actually needs.

That part is row order. AF3 pairs chains by row index, so the curated
alignments go into ``unpairedMsa`` with ``pairedMsa`` empty — AF3's own
recommendation — and :func:`cofold_agent.msa.rowalign.compose` guarantees equal
depth, query at row 0, and no hit matching its chain's query under AF3's
comparison rule. Without that last guarantee AF3's deduplication removes rows
from one chain and not another, and every row below shifts out of register.

The external repo is never modified: its scripts run as subprocesses with an
output directory inside our workspace.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters.af3fasta import Af3Fasta
from ..errors import ExternalToolError, MissingDependencyError
from ..msa.a3m import A3mMsa, parse_a3m
from ..msa.rowalign import ChainAlignment, ComposeReport, StackMode, compose
from ..types import ChainKind
from . import ToolContext, register

REQUIRED_PROGRAMS = ("mafft", "cd-hit", "perl")
REQUIRED_MODULES = ("ete3", "Bio", "pandas", "requests", "yaml", "numpy")
"""What OrthoPairMSA's own scripts import, checked in the interpreter that runs them.

The programs on PATH were never the whole story: the first live curation got
past this probe and then died inside the subprocess on
``from ete3 import NCBITaxa``, surfacing a Python traceback where a typed
``MissingDependency`` belonged. ``ete3`` additionally imports ``six`` without
declaring it, so importing ``ete3`` here -- rather than checking that it is
installed -- is what makes the probe honest.
"""

PHYLOMSA_SRC = Path("src") / "phylomsa"


class ProteinInput(BaseModel):
    """One chain for ortholog curation.

    Three ways in, so an engineered or mutant construct with no clean accession
    is a first-class input rather than something to work around.
    """

    model_config = ConfigDict(frozen=True)

    uniprot_id: str | None = None
    sequence: str | None = None
    fasta_path: Path | None = None
    """A pre-fetched ortholog set; skips the fetch step entirely."""
    interpro_ids: tuple[str, ...] = ()
    """Drive the family lookup explicitly when there is no accession to follow."""
    label: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> ProteinInput:
        if not (self.uniprot_id or self.sequence or self.fasta_path):
            raise ValueError("give one of uniprot_id, sequence or fasta_path")
        if self.sequence and not (self.uniprot_id or self.interpro_ids or self.fasta_path):
            raise ValueError(
                "a bare sequence has nothing to search against; add interpro_ids or a "
                "fasta_path of orthologs"
            )
        return self

    @property
    def name(self) -> str:
        """What a reader calls this chain: its label, else its accession."""
        return self.label or self.uniprot_id or "chain"

    @property
    def stem(self) -> str:
        """The identifier ``phylomsa`` names its files after.

        ``get_data.py`` writes ``{uniprot_id}_interpro.tsv`` and the later
        steps read ``{protein_id}_interpro.tsv`` and write
        ``{protein_id}_paired_cdhit.fasta``, so every step has to be handed the
        *same* identifier or they look past each other's output. Passing the
        accession to one and the label to another is why ortholog curation
        never produced an alignment in a live run: ``get_data`` wrote
        ``Q03195_interpro.tsv`` and the next step asked for
        ``RLI1_interpro.tsv``. The label stays a display name and never names a
        file.
        """
        return self.uniprot_id or self.label or "chain"


class OrthoPairIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    chain_a: ProteinInput
    chain_b: ProteinInput
    source: Literal["eggnog", "orthodb", "interpro"] = "eggnog"
    out_dir: Path
    cdhit_c: float = Field(default=0.90, gt=0.0, le=1.0)
    cdhit_n: int = Field(default=5, ge=2, le=5)
    spacer_len: int = Field(default=40, ge=0)
    append_unpaired_depth: StackMode = StackMode.BLOCK_DIAGONAL
    cache_dir: Path | None = None
    """Where the deep per-chain alignments come from, for the stacking modes."""
    deep_cache_keys: dict[str, str] = Field(default_factory=dict)
    timeout_s: int = Field(default=7200, ge=60)
    write_cache_entries: bool = True


class OrthoPairOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    chain_labels: tuple[str, str]
    a3m_paths: dict[str, Path] = Field(default_factory=dict)
    """Row-aligned alignments, destined for ``unpairedMsa``."""
    af3_chain_ids: dict[str, str] = Field(default_factory=dict)
    n_paired_rows: int = 0
    depth_before: dict[str, int] = Field(default_factory=dict)
    depth_after: dict[str, int] = Field(default_factory=dict)
    row_alignment_verified: bool = False
    compose_report: ComposeReport | None = None
    cache_entries: dict[str, Path] = Field(default_factory=dict)
    missing_dependencies: tuple[str, ...] = ()
    stdout_tail: str = ""
    warnings: tuple[str, ...] = ()


def check_dependencies(repo: Path | None, *, interpreter: Path | None = None) -> list[str]:
    """Programs, packages and inputs OrthoPairMSA needs that are not present.

    The package check runs in ``interpreter`` -- the same one that will run the
    scripts -- rather than in this process, because the two can differ when a
    separate environment is configured for them.
    """
    missing = [name for name in REQUIRED_PROGRAMS if shutil.which(name) is None]
    missing += [f"python package {name}" for name in _missing_modules(interpreter)]
    if repo is None:
        missing.append("orthopair_repo (not set in the cluster config)")
    elif not (repo / PHYLOMSA_SRC).is_dir():
        missing.append(f"{repo}/{PHYLOMSA_SRC} (not an OrthoPairMSA checkout)")
    return missing


def _missing_modules(interpreter: Path | None) -> list[str]:
    """Which of :data:`REQUIRED_MODULES` the target interpreter cannot import."""
    if interpreter is None or Path(interpreter) == Path(sys.executable):
        missing = []
        for name in REQUIRED_MODULES:
            try:
                importlib.import_module(name)
            except Exception:  # noqa: BLE001 - an import that errors is as absent as one that is gone
                missing.append(name)
        return missing

    probe = (
        "import importlib,sys\n"
        f"names = {list(REQUIRED_MODULES)!r}\n"
        "bad = []\n"
        "for n in names:\n"
        "    try: importlib.import_module(n)\n"
        "    except Exception: bad.append(n)\n"
        "print(' '.join(bad))\n"
    )
    try:
        done = subprocess.run(
            [str(interpreter), "-c", probe],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return [f"(cannot run {interpreter})"]
    if done.returncode != 0:
        return [f"(cannot run {interpreter})"]
    return done.stdout.split()


def _run(argv: list[str], cwd: Path, timeout_s: int, env: dict[str, str]):
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd),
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
            f"{argv[0]} did not finish within {timeout_s}s", argv=argv
        ) from None


@register(
    "run_orthopair_msa",
    OrthoPairIn,
    OrthoPairOut,
    "Curate a phylogeny-aware species-paired MSA for two chains with OrthoPairMSA, "
    "then row-align it so AF3's index-based pairing reads it correctly.",
)
def run_orthopair_msa(payload: OrthoPairIn, context: ToolContext) -> OrthoPairOut:
    repo = context.config.paths.orthopair_repo
    interpreter = context.config.paths.orthopair_python if context.config else None
    missing = check_dependencies(repo, interpreter=interpreter)
    if missing:
        raise MissingDependencyError(
            "OrthoPairMSA cannot run here: missing " + ", ".join(missing),
            missing=missing,
            hint=(
                "mafft and cd-hit must be on PATH and ete3's NCBI taxonomy database built "
                "once; see the OrthoPairMSA README"
            ),
        )

    out_dir = context.workspace.ensure_dir(payload.out_dir)
    source_dir = Path(repo) / PHYLOMSA_SRC
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    labels = (payload.chain_a.name, payload.chain_b.name)
    # One stem per chain, used for every file phylomsa reads or writes, keyed
    # by the label the caller and the returned alignments use.
    stems = {payload.chain_a.name: payload.chain_a.stem, payload.chain_b.name: payload.chain_b.stem}
    warnings: list[str] = []
    stdout: list[str] = []
    import sys

    # 1) ortholog sets, unless the caller supplied them
    for chain in (payload.chain_a, payload.chain_b):
        if chain.fasta_path is not None:
            source = context.workspace.resolve_readable(chain.fasta_path)
            (out_dir / f"{chain.stem}_interpro.fasta").write_text(source.read_text())
            warnings.append(f"{chain.name}: used the supplied ortholog FASTA; no database fetch")
            continue
        argv = [
            str(interpreter or sys.executable),
            "get_data.py",
            "--uniprot_id",
            chain.stem,
            "--output_dir",
            str(out_dir),
            "--source",
            payload.source,
        ]
        if chain.interpro_ids:
            argv += ["--interpro_ids", *chain.interpro_ids]
        completed = _run(argv, source_dir, payload.timeout_s, env)
        stdout.append(completed.stdout[-1000:])
        if completed.returncode != 0:
            raise ExternalToolError(
                f"OrthoPairMSA could not fetch orthologs for {chain.name}: "
                f"{completed.stderr.strip()[-500:]}",
                chain=chain.name,
            )

    # 2) species pairing and redundancy filtering
    sequences = {
        chain.name: chain.sequence or _read_query(out_dir / f"{chain.stem}.fasta")
        for chain in (payload.chain_a, payload.chain_b)
    }
    completed = _run(
        [
            str(interpreter or sys.executable),
            "create_filtered_fasta.py",
            "--protein1_id",
            stems[labels[0]],
            "--protein1_seq",
            sequences[labels[0]],
            "--protein2_id",
            stems[labels[1]],
            "--protein2_seq",
            sequences[labels[1]],
            "--output_dir",
            str(out_dir),
            "--cdhit_c",
            str(payload.cdhit_c),
            "--cdhit_n",
            str(payload.cdhit_n),
            "--spacer_len",
            str(payload.spacer_len),
        ],
        source_dir,
        payload.timeout_s,
        env,
    )
    stdout.append(completed.stdout[-1000:])
    if completed.returncode != 0:
        raise ExternalToolError(f"species pairing failed: {completed.stderr.strip()[-500:]}")

    # 3) align each chain and convert to a3m
    alignments: dict[str, A3mMsa] = {}
    for label in labels:
        stem = stems[label]
        paired = out_dir / f"{stem}_paired_cdhit.fasta"
        if not paired.is_file():
            raise ExternalToolError(
                f"no paired FASTA produced for {label} ({stem})", chain=label, stem=stem
            )
        aligned = out_dir / f"{stem}_aligned.fasta"
        with aligned.open("w") as handle:
            mafft = subprocess.run(
                ["mafft", "--auto", str(paired)],
                stdout=handle,
                stderr=subprocess.PIPE,
                text=True,
                timeout=payload.timeout_s,
                check=False,
            )
        if mafft.returncode != 0:
            raise ExternalToolError(f"mafft failed for {label}: {mafft.stderr[-400:]}")
        a3m = out_dir / f"{stem}_aligned.a3m"
        reformat = _run(
            [
                "perl",
                str(Path(repo) / "scripts" / "reformat.pl"),
                "fas",
                "a3m",
                str(aligned),
                str(a3m),
            ],
            source_dir,
            payload.timeout_s,
            env,
        )
        if reformat.returncode != 0 or not a3m.is_file():
            raise ExternalToolError(f"a3m conversion failed for {label}")
        alignments[label] = parse_a3m(a3m.read_text())

    # 4) the part AF3 needs: equal depth, query first, no query duplicates
    deep: dict[str, A3mMsa | None] = dict.fromkeys(labels)
    if payload.cache_dir is not None and payload.deep_cache_keys:
        cache_dir = context.workspace.resolve_readable(payload.cache_dir)
        for label in labels:
            key = payload.deep_cache_keys.get(label)
            if key and Af3Fasta.has_entry(cache_dir, key):
                deep[label] = Af3Fasta.read_cache_entry(cache_dir, key).unpaired_msa

    result = compose(
        [ChainAlignment.from_msas(label, alignments[label], deep[label]) for label in labels],
        mode=payload.append_unpaired_depth,
    )
    written = result.write(out_dir, suffix="_rowaligned.a3m")

    entries: dict[str, Path] = {}
    if payload.write_cache_entries:
        from ..adapters.af3fasta import CachedChain, cache_key

        for label in labels:
            alignment = result.chains[label]
            root = context.workspace.ensure_dir(Path("orthopair_caches") / label)
            entries[label] = Af3Fasta.write_cache_entry(
                root,
                CachedChain(
                    key=cache_key(ChainKind.PROTEIN, alignment.query.projection),
                    kind=ChainKind.PROTEIN,
                    sequence=alignment.query.projection,
                    label=f"{label}_orthopair",
                    unpaired_msa=alignment,
                ),
                origin=f"OrthoPairMSA {payload.source}",
            )

    if result.report.truncated_chains:
        warnings.append(
            f"depth was budgeted to stay inside AF3's row crop; truncated: "
            f"{', '.join(result.report.truncated_chains)}"
        )

    return OrthoPairOut(
        chain_labels=labels,
        a3m_paths={label: Path(path) for label, path in written.items()},
        af3_chain_ids={labels[0]: "A", labels[1]: "B"},
        n_paired_rows=result.report.n_paired_rows,
        depth_before={label: alignments[label].depth for label in labels},
        depth_after={label: result.chains[label].depth for label in labels},
        row_alignment_verified=True,
        compose_report=result.report,
        cache_entries=entries,
        stdout_tail="\n".join(stdout)[-3000:],
        warnings=tuple(warnings),
    )


def _read_query(path: Path) -> str:
    text = path.read_text()
    return "".join(line.strip() for line in text.splitlines() if line and not line.startswith(">"))
