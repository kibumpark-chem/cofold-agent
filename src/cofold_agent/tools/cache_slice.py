"""``cache_and_slice_features`` — AlphaPulldown-style monomer reuse and chopping.

Two jobs, one tool, because they are the same operation at different scales.

**Reuse.** A monomer's MSA and template search depends only on its sequence, and
``af3fasta`` already stores the result under ``sha256(kind:sequence)``. A
bait-versus-prey matrix, an all-versus-all screen or a seed sweep shares most of
its chains, so the search should happen once. This tool reports whether an entry
already exists, which is what makes "cache hit rate / GPU-hours saved" a
measurable quantity rather than a claim.

**Chopping.** Screening domains or trimming a disordered tail means slicing the
sequence, every MSA column and every template mapping *consistently*. The
fragment is then stored under its own cache key, so AF3 and ``af3fasta`` treat
it as an ordinary chain and a later run that reuses the same fragment is a plain
cache hit.

Residue numbering needs care: AF3 has no numbering field for protein chains — a
chain is numbered 1..N from the sequence given — so a fragment's parent
numbering cannot be expressed on the input side at all. It is carried instead in
``residue_map`` and in a provenance sidecar, and applied when results are read
back. The sidecar lives in cofold-agent's workspace, never in the external
cache, which is read-only to us.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters.af3fasta import Af3Fasta, CachedChain, slice_templates
from ..errors import InvalidInputError, NotFoundError
from ..msa.a3m import A3mMsa
from ..types import ChainKind, ResidueRange, parse_ranges, total_length
from . import ToolContext, register

PROVENANCE_FILE = "cofold_provenance.json"


class CacheSliceIn(BaseModel):
    """Index a cached monomer, or derive a fragment of one."""

    model_config = ConfigDict(frozen=True)

    cache_dir: Path
    """An ``af3fasta`` MSA cache to read from. Never written to."""
    cache_key: str | None = None
    sequence: str | None = None
    """Alternative to ``cache_key``: look the chain up by sequence."""
    kind: ChainKind = ChainKind.PROTEIN

    ranges: str | None = None
    """Chop spec such as ``"1-120:180-310"``. ``None`` indexes without slicing."""
    label: str | None = None

    include_paired: bool = True
    include_templates: bool = True
    min_kept_residues: int = Field(default=10, ge=1)
    """Absolute floor on kept residues. Below this the chop is refused.

    Lower it deliberately to screen a short peptide or SLiM."""
    warn_kept_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    """Kept fraction below which a warning is emitted. Not a refusal.

    A fraction floor cannot be a hard limit: 5% of a 3,000-residue protein is
    150 residues, which would block a perfectly ordinary 100-residue domain or a
    25-residue SLiM screen. Aggressive cropping is a real way to inflate ipTM,
    but catching it belongs to the Verifier gates in the agent layer, which can
    see whether the interface survived (BSA, cLIA, iLIS) — something this tool
    cannot know from the sequence alone."""
    min_template_mapped_residues: int = Field(default=5, ge=0)
    """Templates left with fewer mapped residues than this are dropped entirely."""
    write_cache_entry: bool = True

    @model_validator(mode="after")
    def _identifier(self) -> CacheSliceIn:
        if bool(self.cache_key) == bool(self.sequence):
            raise ValueError("give exactly one of cache_key or sequence")
        if not self.kind.has_msa:
            raise ValueError(f"{self.kind.value} chains have no cached MSA")
        return self


class CacheSliceOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    cache_key: str
    parent_cache_key: str
    sliced: bool
    sequence: str
    residue_map: tuple[int, ...] = ()
    """1-based parent residue number for each 1-based position of the fragment."""
    n_residues: int
    n_parent_residues: int
    kept_fraction: float = 1.0
    warnings: tuple[str, ...] = ()
    """Non-fatal concerns. An aggressive chop warns here; it is not refused."""

    unpaired_depth: int = 0
    paired_depth: int = 0
    n_templates: int = 0
    n_parent_templates: int = 0
    dropped_templates: int = 0
    dropped_template_pairs: int = 0
    dropped_template_reasons: tuple[str, ...] = ()

    entry_dir: Path | None = None
    provenance_path: Path | None = None
    cache_hit: bool = False
    """True when the entry already existed, so no search or slice work was needed."""
    parent_cache_hit: bool = False


def _resolve_parent_key(payload: CacheSliceIn) -> str:
    if payload.cache_key:
        return payload.cache_key
    from ..adapters.af3fasta import cache_key as make_key

    return make_key(payload.kind, payload.sequence or "")


def _residue_map(ranges: tuple[ResidueRange, ...]) -> tuple[int, ...]:
    return tuple(position for r in ranges for position in range(r.start, r.end + 1))


@register(
    "cache_and_slice_features",
    CacheSliceIn,
    CacheSliceOut,
    "Index a cached monomer's MSA/template features, or derive a residue-range "
    "fragment of one, slicing sequence, MSA columns and template mappings together.",
)
def cache_and_slice_features(payload: CacheSliceIn, context: ToolContext) -> CacheSliceOut:
    cache_dir = context.workspace.resolve_readable(payload.cache_dir)
    parent_key = _resolve_parent_key(payload)

    if not Af3Fasta.has_entry(cache_dir, parent_key):
        raise NotFoundError(
            f"no finished MSA cache entry {parent_key} in {cache_dir}. Run the chain through "
            f"the af3 pipeline once, or point cache_dir at a results folder that has it.",
            key=parent_key,
            cache_dir=str(cache_dir),
        )

    # Indexing only: report what is there without parsing tens of megabytes.
    if payload.ranges is None:
        summary = Af3Fasta.summarise_entry(cache_dir, parent_key)
        parent = Af3Fasta.read_cache_entry(cache_dir, parent_key, load_msas=True)
        return CacheSliceOut(
            cache_key=parent_key,
            parent_cache_key=parent_key,
            sliced=False,
            sequence=parent.sequence,
            residue_map=tuple(range(1, len(parent.sequence) + 1)),
            n_residues=len(parent.sequence),
            n_parent_residues=len(parent.sequence),
            kept_fraction=1.0,
            unpaired_depth=parent.unpaired_depth,
            paired_depth=parent.paired_depth,
            n_templates=len(parent.templates),
            n_parent_templates=len(parent.templates),
            entry_dir=summary.directory,
            cache_hit=True,
            parent_cache_hit=True,
        )

    ranges = parse_ranges(payload.ranges)
    parent = Af3Fasta.read_cache_entry(cache_dir, parent_key, load_msas=True)
    parent_length = len(parent.sequence)

    last = ranges[-1].end
    if last > parent_length:
        raise InvalidInputError(
            f"chop {payload.ranges} runs to residue {last} but {parent_key} has "
            f"{parent_length} residues",
            parent_length=parent_length,
        )

    kept = total_length(ranges)
    if kept < payload.min_kept_residues:
        raise InvalidInputError(
            f"chop {payload.ranges} keeps only {kept} residue(s), below the floor of "
            f"{payload.min_kept_residues}. Lower min_kept_residues deliberately if you "
            f"really are screening a peptide this short.",
            kept=kept,
            parent_length=parent_length,
            min_kept_residues=payload.min_kept_residues,
        )

    kept_fraction = kept / parent_length
    warnings: list[str] = []
    if kept_fraction < payload.warn_kept_fraction:
        warnings.append(
            f"chop keeps {kept} of {parent_length} residues ({kept_fraction:.1%}), below "
            f"{payload.warn_kept_fraction:.0%} of the parent"
            + (f"; only {kept} residues remain" if kept < 50 else "")
            + ". Cropping hard can raise ipTM while the interface disappears, so judge the "
            "result on interface evidence (BSA, contacts, cLIA, iLIS), not on ipTM."
        )

    sliced_sequence = "".join(parent.sequence[r.start - 1 : r.end] for r in ranges)
    residue_map = _residue_map(ranges)

    from ..adapters.af3fasta import cache_key as make_key

    fragment_key = make_key(parent.kind, sliced_sequence)
    entry_dir = context.fragment_cache / fragment_key
    already = Af3Fasta.has_entry(context.fragment_cache, fragment_key)

    unpaired: A3mMsa | None = None
    paired: A3mMsa | None = None
    if parent.unpaired_msa is not None:
        unpaired = parent.unpaired_msa.slice_columns(ranges)
    if payload.include_paired and parent.paired_msa is not None:
        paired = parent.paired_msa.slice_columns(ranges)

    keep_columns = {position - 1 for position in residue_map}
    new_index = {old: new for new, old in enumerate(sorted(keep_columns))}
    if payload.include_templates:
        template_result = slice_templates(
            parent.templates,
            keep_columns,
            new_index,
            min_mapped_residues=payload.min_template_mapped_residues,
        )
    else:
        template_result = slice_templates(
            (), keep_columns, new_index, min_mapped_residues=payload.min_template_mapped_residues
        )

    fragment = CachedChain(
        key=fragment_key,
        kind=parent.kind,
        sequence=sliced_sequence,
        label=payload.label or f"{parent.label or parent_key}[{payload.ranges}]",
        unpaired_msa=unpaired,
        paired_msa=paired,
        templates=template_result.templates,
    )

    written_dir: Path | None = None
    provenance_path: Path | None = None
    if payload.write_cache_entry and not already:
        written_dir = Af3Fasta.write_cache_entry(
            context.fragment_cache, fragment, origin=f"{parent_key} {payload.ranges}"
        )
    elif payload.write_cache_entry:
        written_dir = entry_dir

    if payload.write_cache_entry:
        provenance_path = context.sidecar_dir(fragment_key) / PROVENANCE_FILE
        provenance_path.write_text(
            json.dumps(
                {
                    "cache_key": fragment_key,
                    "parent_cache_key": parent_key,
                    "parent_cache_dir": str(cache_dir),
                    "ranges": payload.ranges,
                    "residue_map": list(residue_map),
                    "kind": parent.kind.value,
                    "note": (
                        "AF3 numbers a chain 1..N from the sequence given, so parent numbering "
                        "cannot be expressed in the input. residue_map maps 1-based fragment "
                        "positions back to 1-based parent positions when reading results."
                    ),
                },
                indent=1,
            )
        )

    return CacheSliceOut(
        cache_key=fragment_key,
        parent_cache_key=parent_key,
        sliced=True,
        sequence=sliced_sequence,
        residue_map=residue_map,
        n_residues=len(sliced_sequence),
        n_parent_residues=parent_length,
        kept_fraction=round(kept_fraction, 6),
        warnings=tuple(warnings),
        unpaired_depth=unpaired.depth if unpaired else 0,
        paired_depth=paired.depth if paired else 0,
        n_templates=len(template_result.templates),
        n_parent_templates=len(parent.templates),
        dropped_templates=template_result.dropped_templates,
        dropped_template_pairs=template_result.dropped_pairs,
        dropped_template_reasons=template_result.dropped_template_reasons,
        entry_dir=written_dir,
        provenance_path=provenance_path,
        cache_hit=already,
        parent_cache_hit=True,
    )
