"""``inspect_target_and_msa`` — the diagnosis the planner reasons from.

Reports, per chain, what the alignment actually supports: depth and *effective*
depth, per-column coverage, how many organisms it covers, how much of it is
fragments, and where a disordered tail might be. Across chains it reports the
species overlap, which is the pool any pairing can draw on, and the chains two
runs share, which is the monomer-reuse opportunity.

Findings come back as typed :class:`~cofold_agent.types.Diagnostic` codes rather
than prose, so the playbook keys on them and the eval harness can count them.
Where the evidence is weak the diagnostic says so: if most headers carry no
organism, the species-based findings are downgraded rather than asserted.

Statistics are cached in a workspace sidecar keyed by cache key, because a
single entry can hold tens of megabytes of a3m text and the planner may look at
the same chain many times in one run.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..adapters.af3fasta import Af3Fasta, cache_key
from ..msa.stats import MsaStatistics, load_or_compute
from ..msa.taxonomy import species_counts
from ..types import (
    ChainKind,
    ChainSpec,
    Diagnostic,
    DiagnosticCode,
    ResidueRange,
    Severity,
    TargetSpec,
)
from . import ToolContext, register

STATS_FILE = "msa_stats.json"

SHALLOW_NEFF_PER_SITE = 1.0
PARALOG_FRACTION = 0.25
"""Share of organisms contributing more than one hit above which pairing has to guess."""
FRAGMENT_FRACTION = 0.5
LOW_SPECIES_OVERLAP = 50
UNRELIABLE_TAXONOMY = 0.5
AF3_BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)


def bucket_for(tokens: int) -> int:
    """Padded size AF3 compiles for. Mirrors ``af3fasta.common.bucket_for``."""
    for bucket in AF3_BUCKETS:
        if tokens <= bucket:
            return bucket
    return tokens


class InspectIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: TargetSpec
    cache_dir: Path | None = None
    recompute_stats: bool = False
    coverage_profile: bool = False
    """Per-column coverage is long; off by default, on when a chop is being planned."""
    neff_max_sequences: int = Field(default=2000, ge=2)


class ChainMsaReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    kind: ChainKind
    length: int
    copies: int
    tokens: int
    cache_key: str | None = None
    cached: bool = False
    statistics: MsaStatistics | None = None
    statistics_from_cache: bool = False
    species_overlap: dict[str, int] = Field(default_factory=dict)
    """Shared organisms with each other polymer chain, by label."""
    low_coverage_tails: tuple[ResidueRange, ...] = ()


class InspectOut(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_name: str
    chains: tuple[ChainMsaReport, ...]
    total_tokens: int
    af3_bucket: int
    n_cached_chains: int
    n_uncached_chains: int
    shared_chain_keys: tuple[str, ...] = ()
    """Cache keys used by more than one chain of this target: searched once, used many times."""
    diagnostics: tuple[Diagnostic, ...] = ()
    cache_dir: Path | None = None


def _ligand_tokens(chain: ChainSpec) -> int:
    """Rough token cost of a ligand: one per heavy atom, unknown codes assumed small.

    Only used for the bucket estimate, which `af3 check` later reports exactly.
    """
    if chain.smiles:
        return max(1, sum(1 for c in chain.smiles if c.isalpha() and c.isupper()))
    return 20 * max(1, len(chain.ccd_codes))


@register(
    "inspect_target_and_msa",
    InspectIn,
    InspectOut,
    "Report chain sizes, cached MSA depth and effective depth, taxonomic coverage, "
    "paralog and fragment warnings, and monomer-reuse opportunities for a complex.",
)
def inspect_target_and_msa(payload: InspectIn, context: ToolContext) -> InspectOut:
    cache_dir: Path | None = None
    if payload.cache_dir is not None:
        cache_dir = context.workspace.resolve_readable(payload.cache_dir)

    reports: list[ChainMsaReport] = []
    diagnostics: list[Diagnostic] = []
    key_uses: dict[str, list[str]] = {}
    counts_by_label: dict[str, dict[str, int]] = {}
    total_tokens = 0

    for chain in payload.target.chains:
        tokens = chain.length * chain.copies if chain.kind.is_polymer else _ligand_tokens(chain)
        total_tokens += tokens

        key = None
        cached = False
        statistics: MsaStatistics | None = None
        from_cache = False
        tails: list[ResidueRange] = []

        if chain.kind.has_msa and chain.sequence:
            key = cache_key(chain.kind, chain.sequence)
            key_uses.setdefault(key, []).append(chain.label)
            if cache_dir is not None and Af3Fasta.has_entry(cache_dir, key):
                cached = True
                entry = Af3Fasta.read_cache_entry(cache_dir, key, load_msas=True)
                if entry.unpaired_msa is not None:
                    statistics, from_cache = load_or_compute(
                        entry.unpaired_msa,
                        context.sidecar_dir(key) / STATS_FILE,
                        source_key=key,
                        recompute=payload.recompute_stats,
                        max_sequences=payload.neff_max_sequences,
                    )
                    counts_by_label[chain.label] = dict(species_counts(entry.unpaired_msa))
                    if not payload.coverage_profile and statistics.coverage_profile:
                        statistics = statistics.model_copy(update={"coverage_profile": ()})
                    tails = [
                        t
                        for t in (statistics.n_terminal_tail, statistics.c_terminal_tail)
                        if t is not None
                    ]

        reports.append(
            ChainMsaReport(
                label=chain.label,
                kind=chain.kind,
                length=chain.length,
                copies=chain.copies,
                tokens=tokens,
                cache_key=key,
                cached=cached,
                statistics=statistics,
                statistics_from_cache=from_cache,
                low_coverage_tails=tuple(tails),
            )
        )

    reports = [
        report.model_copy(
            update={
                "species_overlap": {
                    other: len(set(counts_by_label[report.label]) & set(counts_by_label[other]))
                    for other in counts_by_label
                    if other != report.label
                }
            }
        )
        if report.label in counts_by_label
        else report
        for report in reports
    ]

    diagnostics.extend(_chain_diagnostics(reports))
    diagnostics.extend(_target_diagnostics(reports, key_uses, total_tokens))

    shared = tuple(sorted(key for key, labels in key_uses.items() if len(labels) > 1))
    return InspectOut(
        target_name=payload.target.name,
        chains=tuple(reports),
        total_tokens=total_tokens,
        af3_bucket=bucket_for(total_tokens),
        n_cached_chains=sum(1 for r in reports if r.cached),
        n_uncached_chains=sum(1 for r in reports if r.cache_key and not r.cached),
        shared_chain_keys=shared,
        diagnostics=tuple(diagnostics),
        cache_dir=cache_dir,
    )


def _chain_diagnostics(reports: list[ChainMsaReport]) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    for report in reports:
        stats = report.statistics
        if stats is None:
            continue

        if stats.neff_per_site < SHALLOW_NEFF_PER_SITE:
            found.append(
                Diagnostic(
                    code=DiagnosticCode.SHALLOW_MSA,
                    severity=Severity.WARNING,
                    chain=report.label,
                    message=(
                        f"{report.label}: {stats.depth} rows but Neff/site "
                        f"{stats.neff_per_site:.2f} — too few effective sequences to read "
                        f"coevolution from. Depth is not effective depth."
                    ),
                    evidence={
                        "depth": stats.depth,
                        "neff": stats.neff,
                        "neff_per_site": stats.neff_per_site,
                        "neff_is_estimate": stats.neff_is_estimate,
                    },
                )
            )

        taxonomy_weak = stats.unidentified_species_fraction > UNRELIABLE_TAXONOMY
        if stats.n_species:
            # Needs the per-species counts, which only the caller holds; use the
            # cheap proxy the statistics already carry.
            if stats.max_hits_per_species > 1:
                found.append(
                    Diagnostic(
                        code=DiagnosticCode.PARALOG_AMBIGUITY,
                        severity=Severity.INFO if taxonomy_weak else Severity.WARNING,
                        chain=report.label,
                        message=(
                            f"{report.label}: at least one organism contributes "
                            f"{stats.max_hits_per_species} hits, so pairing has to choose "
                            f"between paralogs"
                            + (
                                " (weak evidence: most headers carry no organism)"
                                if taxonomy_weak
                                else ""
                            )
                        ),
                        evidence={
                            "n_species": stats.n_species,
                            "max_hits_per_species": stats.max_hits_per_species,
                            "unidentified_species_fraction": (stats.unidentified_species_fraction),
                        },
                    )
                )

        if stats.fragment_fraction > FRAGMENT_FRACTION:
            found.append(
                Diagnostic(
                    code=DiagnosticCode.FRAGMENTED_MSA,
                    severity=Severity.WARNING,
                    chain=report.label,
                    message=(
                        f"{report.label}: {stats.fragment_fraction:.0%} of hits cover less "
                        f"than half the query"
                    ),
                    evidence={"fragment_fraction": stats.fragment_fraction},
                )
            )

        for tail in report.low_coverage_tails:
            found.append(
                Diagnostic(
                    code=DiagnosticCode.DISORDERED_TAIL,
                    severity=Severity.INFO,
                    chain=report.label,
                    message=(
                        f"{report.label}: residues {tail} are covered by almost no hit — a "
                        f"candidate disordered tail, if the structure agrees"
                    ),
                    evidence={"start": tail.start, "end": tail.end, "length": tail.length},
                )
            )
    return found


def _target_diagnostics(
    reports: list[ChainMsaReport], key_uses: dict[str, list[str]], total_tokens: int
) -> list[Diagnostic]:
    found: list[Diagnostic] = []

    shared = {key: labels for key, labels in key_uses.items() if len(labels) > 1}
    if shared:
        found.append(
            Diagnostic(
                code=DiagnosticCode.SHARED_MONOMER_REUSE,
                severity=Severity.INFO,
                message=(
                    f"{len(shared)} sequence(s) appear in more than one chain; their MSA "
                    f"search is done once and reused"
                ),
                evidence={"shared": {k: v for k, v in sorted(shared.items())}},
            )
        )

    with_overlap = [r for r in reports if r.species_overlap]
    for report in with_overlap:
        for other, shared_species in sorted(report.species_overlap.items()):
            if report.label < other and shared_species < LOW_SPECIES_OVERLAP:
                found.append(
                    Diagnostic(
                        code=DiagnosticCode.DEEP_MSA_LOW_SPECIES_OVERLAP,
                        severity=Severity.WARNING,
                        message=(
                            f"{report.label} and {other} share only {shared_species} "
                            f"organism(s); there is little for species pairing to work with"
                        ),
                        evidence={
                            "chains": [report.label, other],
                            "shared_species": shared_species,
                        },
                    )
                )

    bucket = bucket_for(total_tokens)
    if total_tokens > AF3_BUCKETS[-1]:
        found.append(
            Diagnostic(
                code=DiagnosticCode.OVERSIZED_COMPLEX,
                severity=Severity.WARNING,
                message=(
                    f"{total_tokens} tokens is beyond AF3's largest compiled bucket "
                    f"({AF3_BUCKETS[-1]}); expect long runs and consider predicting "
                    f"sub-complexes"
                ),
                evidence={"total_tokens": total_tokens, "bucket": bucket},
            )
        )
    return found
