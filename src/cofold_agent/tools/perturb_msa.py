"""``perturb_msa_afsample3`` — MSA interventions for conformational diversity.

AlphaFold collapses onto one basin when the MSA speaks with one voice. AFsample3
breaks that by degrading the alignment on purpose: mask columns so the model
cannot lean on particular coevolving positions, and cut depth so the signal
weakens, then sample across the resulting ensemble.

Three interventions, all reproducible from an explicit seed because a
conformational hypothesis nobody can regenerate is not evidence:

* **column masking** — a fraction of match columns (default 40%) become ``X``,
  unknown residue, in every hit. Not a gap: a gap asserts the hit has no residue
  there, which changes the profile and deletion features the model reads, while
  ``X`` says only that the identity is unknown. The query row is never touched,
  so the alignment still satisfies AF3's requirement that record one equal the
  query exactly.
* **depth ladder** — the ``max_ali`` sweep (512, 256, 128, 64, 32, 16), taking
  the first rows as AF2/AF3 themselves crop, so a variant reproduces what the
  model would have seen at that depth.
* **cluster selection** — AF-Cluster-style: group hits by sequence identity and
  build one variant per cluster, so each carries a single coherent evolutionary
  signal rather than their average. This is the intervention that recovers
  alternative states when the average is a blur of two.

Every variant is written as its own cache entry, so the executor runs it like
any other chain and a repeat of the same seed is a cache hit rather than a
second GPU job.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters.af3fasta import Af3Fasta, CachedChain, cache_key
from ..errors import InvalidInputError, NotFoundError
from ..msa.a3m import MASK, A3mMsa, parse_a3m
from ..types import ChainKind
from . import ToolContext, register

DEFAULT_LADDER = (512, 256, 128, 64, 32, 16)
DEFAULT_MASK_FRACTION = 0.40


class PerturbIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    cache_dir: Path | None = None
    cache_key: str | None = None
    a3m_path: Path | None = None
    """Alternative source: an a3m file instead of a cache entry."""

    mode: Literal["column_mask", "depth_ladder", "cluster_select", "combined"] = "combined"
    mask_fraction: float = Field(default=DEFAULT_MASK_FRACTION, ge=0.0, le=1.0)
    mask_char: str = MASK
    per_row_masking: bool = False
    max_ali_ladder: tuple[int, ...] = DEFAULT_LADDER
    n_replicates: int = Field(default=1, ge=1, le=20)
    cluster_identity: float = Field(default=0.7, gt=0.0, le=1.0)
    max_clusters: int = Field(default=5, ge=1, le=50)
    cluster_max_sequences: int = Field(default=2000, ge=2)
    seed: int = 0
    max_variants: int = Field(default=24, ge=1)
    """Hard cap on the fan-out. A full ladder times replicates is a lot of GPU."""

    @model_validator(mode="after")
    def _source(self) -> PerturbIn:
        from_cache = self.cache_key is not None and self.cache_dir is not None
        if from_cache == (self.a3m_path is not None):
            raise ValueError("give either cache_dir plus cache_key, or a3m_path")
        return self


class PerturbVariant(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    intervention: str
    cache_key: str
    a3m_path: Path | None = None
    entry_dir: Path | None = None
    depth: int
    parent_depth: int
    seed: int
    masked_columns: int = 0
    masked_fraction_actual: float = 0.0
    cluster_size: int | None = None
    cache_hit: bool = False


class PerturbOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_cache_key: str
    parent_depth: int
    n_columns: int
    variants: tuple[PerturbVariant, ...]
    query_preserved: bool
    """Asserted on every variant, not assumed."""
    truncated_to_max: bool = False
    warnings: tuple[str, ...] = ()


def _load(payload: PerturbIn, context: ToolContext) -> tuple[A3mMsa, str, ChainKind, str]:
    if payload.a3m_path is not None:
        path = context.workspace.resolve_readable(payload.a3m_path)
        msa = parse_a3m(path.read_text())
        key = cache_key(ChainKind.PROTEIN, msa.query.projection)
        return msa, key, ChainKind.PROTEIN, path.name
    cache_dir = context.workspace.resolve_readable(payload.cache_dir)
    key = str(payload.cache_key)
    if not Af3Fasta.has_entry(cache_dir, key):
        raise NotFoundError(f"no finished cache entry {key} in {cache_dir}", key=key)
    chain = Af3Fasta.read_cache_entry(cache_dir, key)
    if chain.unpaired_msa is None:
        raise InvalidInputError(f"cache entry {key} has no unpaired MSA to perturb", key=key)
    return chain.unpaired_msa, key, chain.kind, chain.label or key


def _cluster(msa: A3mMsa, identity: float, limit: int, max_sequences: int, seed: int):
    """Greedy identity clustering of the hits, largest clusters first.

    Greedy rather than hierarchical on purpose: it is deterministic from the
    seed, linear in the number of representatives, and the intervention only
    needs coherent groups, not an optimal partition.
    """
    matrix = msa.projection_matrix()
    hits = np.arange(1, matrix.shape[0])
    if hits.size == 0:
        return []
    if hits.size > max_sequences:
        rng = random.Random(seed)
        hits = np.array(sorted(rng.sample(list(hits), max_sequences)))

    width = matrix.shape[1]
    threshold = int(np.ceil(identity * width))
    unassigned = list(hits)
    clusters: list[list[int]] = []
    while unassigned and len(clusters) < limit * 4:
        centre = unassigned[0]
        rest = np.array(unassigned[1:], dtype=np.int64)
        members = [int(centre)]
        if rest.size:
            matches = (matrix[rest] == matrix[centre]).sum(axis=1)
            close = matches >= threshold
            members.extend(int(i) for i in rest[close])
            unassigned = [int(i) for i in rest[~close]]
        else:
            unassigned = []
        clusters.append(members)
    clusters.sort(key=len, reverse=True)
    return clusters[:limit]


@register(
    "perturb_msa_afsample3",
    PerturbIn,
    PerturbOut,
    "Build AFsample3-style MSA variants — column masking, a max_ali depth ladder, "
    "and AF-Cluster-style selection — each written as its own reusable cache entry.",
)
def perturb_msa_afsample3(payload: PerturbIn, context: ToolContext) -> PerturbOut:
    msa, source_key, kind, label = _load(payload, context)
    query_sequence = msa.query.sequence
    warnings: list[str] = []
    variants: list[PerturbVariant] = []

    def emit(variant_msa: A3mMsa, intervention: str, seed: int, **extra) -> None:
        if variant_msa.query.sequence != query_sequence:
            raise InvalidInputError(
                f"{intervention}: the query row changed, which would make AF3 reject the "
                f"alignment and silently change what is being predicted"
            )
        variant_msa.validate()
        key = cache_key(kind, variant_msa.query.projection)
        name = f"{label}__{intervention}__seed{seed}"
        # The variant differs from its parent only in its MSA, so it shares the
        # parent's cache key. Entries are therefore stored by variant name.
        entry_key = cache_key(kind, variant_msa.query.projection)
        directory = context.workspace.ensure_dir(Path("msa_variants") / name)
        path = variant_msa.write(directory / "msa.a3m")
        variants.append(
            PerturbVariant(
                name=name,
                intervention=intervention,
                cache_key=entry_key,
                a3m_path=path,
                entry_dir=directory,
                depth=variant_msa.depth,
                parent_depth=msa.depth,
                seed=seed,
                **extra,
            )
        )
        _ = key

    wants = payload.mode
    do_mask = wants in ("column_mask", "combined")
    do_ladder = wants in ("depth_ladder", "combined")
    do_cluster = wants in ("cluster_select", "combined")

    if do_mask:
        for replicate in range(payload.n_replicates):
            seed = payload.seed + replicate
            masked, columns = msa.mask_columns(
                payload.mask_fraction,
                seed=seed,
                per_row=payload.per_row_masking,
                mask_char=payload.mask_char,
            )
            emit(
                masked,
                f"mask{int(payload.mask_fraction * 100)}",
                seed,
                masked_columns=len(columns),
                masked_fraction_actual=(len(columns) / msa.n_columns if msa.n_columns else 0.0),
            )

    if do_ladder:
        for depth in payload.max_ali_ladder:
            if depth >= msa.depth:
                warnings.append(
                    f"max_ali {depth} is not below the alignment's own depth "
                    f"({msa.depth}); that rung would be the unmodified MSA"
                )
                continue
            emit(msa.subsample(depth), f"depth{depth}", payload.seed)

    if do_cluster:
        clusters = _cluster(
            msa,
            payload.cluster_identity,
            payload.max_clusters,
            payload.cluster_max_sequences,
            payload.seed,
        )
        if not clusters:
            warnings.append("no clusters found; the alignment has no hits to group")
        for index, members in enumerate(clusters):
            emit(
                msa.select(members),
                f"cluster{index}",
                payload.seed,
                cluster_size=len(members),
            )

    truncated = len(variants) > payload.max_variants
    if truncated:
        warnings.append(
            f"{len(variants)} variants were built but max_variants is "
            f"{payload.max_variants}; the rest were dropped. Each variant is a GPU job."
        )
        variants = variants[: payload.max_variants]

    if not variants:
        warnings.append("no variants were produced for this mode and alignment")

    # Write one cache entry per distinct variant alignment so the executor can
    # reuse them. The sequence is unchanged, so entries live under the variant
    # name rather than colliding on the parent's key.
    for variant in variants:
        entry_root = context.workspace.ensure_dir(Path("msa_variant_caches") / variant.name)
        chain = CachedChain(
            key=variant.cache_key,
            kind=kind,
            sequence=query_sequence,
            label=variant.name,
            unpaired_msa=parse_a3m(Path(variant.a3m_path).read_text()),
        )
        Af3Fasta.write_cache_entry(entry_root, chain, origin=f"{source_key} {variant.intervention}")

    return PerturbOut(
        source_cache_key=source_key,
        parent_depth=msa.depth,
        n_columns=msa.n_columns,
        variants=tuple(variants),
        query_preserved=True,
        truncated_to_max=truncated,
        warnings=tuple(warnings),
    )
