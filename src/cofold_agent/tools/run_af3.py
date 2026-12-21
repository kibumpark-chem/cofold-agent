"""``run_af3_job`` — build an AF3 input and hand it to the pipeline.

The pipeline already owns submission, GPU tiering and OOM escalation, so this
tool's real job is to produce an input that cannot fail in the two ways a
generated input fails silently.

**The assemble invariant.** ``jobs/assemble.py`` fills any of ``unpairedMsa``,
``pairedMsa`` or ``templates`` that is missing from a protein chain by looking
that chain's exact sequence up in the MSA cache, and exits if it is not there.
So every protein chain we write carries all three, even when two of them are
empty — ``pairedMsa: ""`` and ``templates: []`` are the correct way to say
"skip this channel".

**The rowalign invariant.** When a custom MSA is supplied, AF3 pairs chains by
row index, so the alignments must be equal depth with the query at row 0 and no
hit duplicating its chain's query under AF3's own comparison. That is checked
here rather than trusted, because the failure is silent: the model runs, and
quietly reads mispaired evolutionary signal.

**Naming.** ``{target}__{intervention}__{hash8}``, because the pipeline refuses
a finished prediction of the same name whose input differs, and an agent that
reuses names either collides or needs ``--force``, which would overwrite real
results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters.af3fasta import MSA_FIELDS, Af3Fasta, af3_safe_name, cache_key
from ..errors import InvalidInputError, NotImplementedInVersionError
from ..msa.a3m import parse_a3m
from ..msa.rowalign import verify_row_alignment
from ..types import ChainKind, ChainSpec, TargetSpec, canonical_hash
from . import ToolContext, register

NAME_PATTERN = "{target}-{intervention}-{hash8}"
"""Separator is ``-``, not ``__``.

``af3`` collapses runs of underscores when it sanitises a prediction name, so
``target__intervention__hash`` became ``target_intervention_hash`` on disk --
the name every status file, metrics file and output directory used, while we
polled for the one we asked for and waited out the wall clock. ``-`` survives
sanitisation, so the three fields stay separable and the name we record is the
name af3 uses.
"""

MAX_FIELD = 34
"""Per-field cap, chosen so the assembled name never reaches af3's 80."""


class MsaSource(BaseModel):
    """Where one chain's MSA comes from."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["pipeline", "cache", "a3m", "none"] = "pipeline"
    """``pipeline`` lets af3fasta search or reuse; ``none`` is single-sequence mode."""
    cache_dir: Path | None = None
    cache_key: str | None = None
    unpaired_a3m: Path | None = None
    paired_a3m: Path | None = None

    @model_validator(mode="after")
    def _shape(self) -> MsaSource:
        if self.kind == "cache" and not (self.cache_dir and self.cache_key):
            raise ValueError("kind='cache' needs cache_dir and cache_key")
        if self.kind == "a3m" and not self.unpaired_a3m:
            raise ValueError("kind='a3m' needs unpaired_a3m")
        return self


class RunAF3In(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: TargetSpec
    intervention: str = "default"
    """What is being tried, e.g. ``orthopair`` or ``mask40``. Goes in the name."""
    out_dir: Path
    msa_sources: dict[str, MsaSource] = Field(default_factory=dict)
    """Chain label to source. Chains not named here use the pipeline."""
    seeds: int = Field(default=1, ge=1, le=50)
    samples: int = Field(default=5, ge=1, le=50)
    gpu_tier: str | None = None
    msa_from: tuple[Path, ...] = ()
    force: bool = False
    dry_run: bool = True
    """Default: plan with ``af3 check`` and submit nothing."""
    extra_af3_flags: tuple[str, ...] = ()
    """Validated but not executed in v0.1. See docs/upstream-patches.md."""
    timeout_s: int = Field(default=900, ge=10)


class AF3Plan(BaseModel):
    model_config = ConfigDict(frozen=True)

    tokens: int | None = None
    bucket: int | None = None
    tier: str | None = None
    estimate: str | None = None
    msa_to_search: int | None = None
    msa_already_searched: int | None = None
    reused_from: tuple[str, ...] = ()
    raw: str = ""


class RunAF3Out(BaseModel):
    model_config = ConfigDict(frozen=True)

    prediction_name: str
    af3_json: Path
    chain_ids: dict[str, str]
    """Chain label to the AF3 chain id it was given."""
    submitted: bool = False
    dry_run: bool = True
    run_id: str | None = None
    msa_job: str | None = None
    gpu_jobs: tuple[str, ...] = ()
    summary_job: str | None = None
    plan: AF3Plan = Field(default_factory=AF3Plan)
    reused_msa_keys: tuple[str, ...] = ()
    new_msa_keys: tuple[str, ...] = ()
    custom_msa_chains: tuple[str, ...] = ()
    skipped_msa_from: tuple[str, ...] = ()
    """``msa_from`` paths left off the command because ``af3`` would refuse them.

    Recorded rather than dropped silently: on a cold sweep this is normally the
    shared cache before anything has populated it, and seeing it stop appearing
    is how you know reuse has started.
    """
    rowalign_verified: bool = False
    exit_code: int | None = None
    stderr_tail: str = ""
    stdout_tail: str = ""
    """Why a refused submission was refused.

    ``af3`` prints the reasons a caller most needs -- a tier with no free slot,
    a QOS limit, "Wait for your running jobs to finish" -- to stdout, not
    stderr. Reporting only stderr turned those into a bare "af3 exited 1".
    """


def chain_id_for(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA. The AF3 and mmCIF convention."""
    number = index + 1
    out: list[str] = []
    while number > 0:
        number -= 1
        out.append(chr(ord("A") + number % 26))
        number //= 26
    return "".join(out)


def build_prediction_name(target: str, intervention: str, payload: object) -> str:
    """``{target}-{intervention}-{hash8}``, stable for identical inputs.

    The result is a fixed point of :func:`af3_safe_name`, so the name recorded
    here is the name ``af3`` writes on disk. That equality is the whole point:
    a prediction is tracked by name, and a name af3 quietly rewrites is a
    prediction that can never be found again.
    """
    name = NAME_PATTERN.format(
        target=_sanitise(target),
        intervention=_sanitise(intervention),
        hash8=canonical_hash(payload, length=8),
    )
    safe = af3_safe_name(name)
    if safe != name:  # pragma: no cover - the field caps make this unreachable
        raise InvalidInputError(
            f"built a prediction name af3 would rename: {name!r} -> {safe!r}",
            built=name,
            af3_would_use=safe,
        )
    return safe


def _sanitise(text: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-.") else "_" for c in text.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_.-")[:MAX_FIELD] or "x"


def _chain_body(chain: ChainSpec, ids: list[str]) -> dict:
    identifier = ids[0] if len(ids) == 1 else ids
    if chain.kind is ChainKind.LIGAND:
        body: dict = {"id": identifier}
        if chain.ccd_codes:
            body["ccdCodes"] = list(chain.ccd_codes)
        else:
            body["smiles"] = chain.smiles
        return body
    return {"id": identifier, "sequence": chain.sequence}


def _apply_msa(body: dict, source: MsaSource, context: ToolContext) -> tuple[bool, object]:
    """Fill a protein body's MSA fields. Returns (is_custom, alignment-or-None)."""
    if source.kind == "pipeline":
        return False, None

    if source.kind == "none":
        # AF3's documented single-sequence mode: all three set, all empty.
        body["unpairedMsa"] = ""
        body["pairedMsa"] = ""
        body["templates"] = []
        return False, None

    if source.kind == "cache":
        cache_dir = context.workspace.resolve_readable(source.cache_dir)
        chain = Af3Fasta.read_cache_entry(cache_dir, str(source.cache_key))
        body["unpairedMsa"] = chain.unpaired_msa.to_text() if chain.unpaired_msa else ""
        body["pairedMsa"] = chain.paired_msa.to_text() if chain.paired_msa else ""
        body["templates"] = [t.to_json() for t in chain.templates]
        return True, chain.unpaired_msa

    unpaired_path = context.workspace.resolve_readable(source.unpaired_a3m)
    alignment = parse_a3m(unpaired_path.read_text())
    body["unpairedMsa"] = alignment.to_text()
    if source.paired_a3m is not None:
        paired_path = context.workspace.resolve_readable(source.paired_a3m)
        body["pairedMsa"] = parse_a3m(paired_path.read_text()).to_text()
    else:
        # AF3's own guidance for hand-paired MSAs: the curated alignment goes in
        # unpairedMsa and pairedMsa is explicitly empty.
        body["pairedMsa"] = ""
    body["templates"] = []
    return True, alignment


def assert_assemble_invariant(document: dict) -> None:
    """A protein chain carries all three MSA/template fields, or none of them.

    ``jobs/assemble.py`` fills any of ``unpairedMsa``, ``pairedMsa`` and
    ``templates`` that is absent by looking the chain's exact sequence up in the
    MSA cache, and exits if it is not there.

    Both complete states are correct, and they mean different things:

    * **All three absent** asks the pipeline to supply them. That is the normal
      case and the one that makes monomer reuse work — the pipeline either finds
      the chain already searched or searches it once and caches it.
    * **All three present** supplies them inline, which is what a custom or
      perturbed MSA does.

    A *partial* set is the dangerous state, and the one this catches: supply
    ``unpairedMsa`` but omit ``templates`` and assemble goes looking for a cache
    entry that an agent-derived chain has no reason to have, failing on the GPU
    node after the job has already been queued and scheduled.
    """
    for entry in document.get("sequences", []):
        for kind, body in entry.items():
            if kind != "protein":
                continue
            present = [field for field in MSA_FIELDS if field in body or f"{field}Path" in body]
            if present and len(present) != len(MSA_FIELDS):
                missing = [field for field in MSA_FIELDS if field not in present]
                raise InvalidInputError(
                    f"protein chain {body.get('id')} sets {present} but not {missing}. "
                    f"Set all three (supplying the MSA inline) or none (letting the "
                    f"pipeline supply them); a partial set makes af3fasta's assemble step "
                    f"look for a cache entry that may not exist.",
                    chain=body.get("id"),
                    present=present,
                    missing=missing,
                )


@register(
    "run_af3_job",
    RunAF3In,
    RunAF3Out,
    "Build a validated AlphaFold 3 input for a complex and plan or submit it "
    "through the alphafold3-from-fasta pipeline.",
)
def run_af3_job(payload: RunAF3In, context: ToolContext) -> RunAF3Out:
    if payload.extra_af3_flags:
        raise NotImplementedInVersionError(
            "extra_af3_flags is accepted by the schema but not executed in v0.1: the af3 "
            "command exposes no way to pass flags to run_alphafold.py. The row-alignment "
            "invariant makes the stock path safe without it. See docs/upstream-patches.md.",
            flags=list(payload.extra_af3_flags),
        )

    out_dir = context.workspace.ensure_dir(payload.out_dir)
    name = build_prediction_name(
        payload.target.name,
        payload.intervention,
        {
            "chains": [c.model_dump(mode="json") for c in payload.target.chains],
            "sources": {k: v.model_dump(mode="json") for k, v in payload.msa_sources.items()},
            "seeds": payload.seeds,
            "samples": payload.samples,
        },
    )

    sequences: list[dict] = []
    chain_ids: dict[str, str] = {}
    custom: dict[str, object] = {}
    reused: list[str] = []
    new: list[str] = []
    index = 0

    for chain in payload.target.chains:
        ids = [chain_id_for(index + offset) for offset in range(chain.copies)]
        index += chain.copies
        chain_ids[chain.label] = ids[0]
        body = _chain_body(chain, ids)

        if chain.kind is ChainKind.PROTEIN:
            source = payload.msa_sources.get(chain.label, MsaSource())
            is_custom, alignment = _apply_msa(body, source, context)
            if is_custom and alignment is not None:
                custom[ids[0]] = alignment
            key = cache_key(ChainKind.PROTEIN, chain.sequence or "")
            (reused if is_custom or source.kind == "none" else new).append(key)
        elif chain.kind is ChainKind.RNA:
            new.append(cache_key(ChainKind.RNA, chain.sequence or ""))

        sequences.append({chain.kind.value: body})

    document = {
        "name": name,
        "modelSeeds": list(range(1, payload.seeds + 1)),
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 2,
    }
    assert_assemble_invariant(document)

    rowalign_verified = False
    if len(custom) > 1:
        verify_row_alignment(custom)  # type: ignore[arg-type]
        rowalign_verified = True

    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(document, indent=1))

    adapter = Af3Fasta(
        repo=context.config.paths.af3_repo, site_config=context.config.paths.af3_config
    )
    argv = ["check" if payload.dry_run else "run", str(json_path), "--out", str(out_dir)]
    if payload.dry_run:
        argv = ["check", str(json_path), "--out", str(out_dir)]
    else:
        argv = [str(json_path), "--out", str(out_dir)]
    argv += ["--seeds", str(payload.seeds), "--samples", str(payload.samples)]
    if payload.gpu_tier:
        argv += ["--gpu", payload.gpu_tier]
    if payload.force:
        argv.append("--force")
    skipped_msa_from: list[str] = []
    for extra in payload.msa_from:
        resolved = context.workspace.resolve_readable(extra)
        # af3 rejects an unusable --msa-from outright, so a cache directory
        # that exists but holds nothing yet would fail the very first run of a
        # cold sweep -- the one run that cannot possibly have a populated
        # cache. Skip what af3 would refuse; it has nothing to offer anyway.
        if Af3Fasta.is_msa_source(resolved):
            argv += ["--msa-from", str(resolved)]
        else:
            skipped_msa_from.append(str(resolved))

    result = RunAF3Out(
        prediction_name=name,
        af3_json=json_path,
        chain_ids=chain_ids,
        dry_run=payload.dry_run,
        custom_msa_chains=tuple(sorted(custom)),
        skipped_msa_from=tuple(skipped_msa_from),
        rowalign_verified=rowalign_verified,
        reused_msa_keys=tuple(sorted(set(reused))),
        new_msa_keys=tuple(sorted(set(new))),
    )

    if not context.run_mode.may_submit and not payload.dry_run:
        raise InvalidInputError(
            f"run_mode {context.run_mode.value} may not submit jobs; use dry_run, or run "
            f"in live mode"
        )

    completed = adapter.run_cli(argv, timeout_s=payload.timeout_s)
    plan = _parse_plan(completed.stdout)
    return result.model_copy(
        update={
            "plan": plan,
            "exit_code": completed.returncode,
            "stderr_tail": completed.stderr.strip()[-2000:],
            "stdout_tail": completed.stdout.strip()[-2000:],
            "submitted": (not payload.dry_run) and completed.returncode == 0,
            **_parse_job_ids(completed.stdout),
        }
    )


def _parse_plan(stdout: str) -> AF3Plan:
    """Read what ``af3 check`` reported, without re-deriving any of it."""
    import re

    tokens = bucket = tier = estimate = None
    to_search = searched = None
    reused: list[str] = []

    match = re.search(r"(\d+) tokens \(padded\s+(\d+)\)\s+->\s+(.+?)\s{2,}(~.*)?$", stdout, re.M)
    if match:
        tokens, bucket = int(match.group(1)), int(match.group(2))
        tier = match.group(3).strip()
        estimate = (match.group(4) or "").strip() or None

    match = re.search(r"(\d+) to search, (\d+) already searched", stdout)
    if match:
        to_search, searched = int(match.group(1)), int(match.group(2))

    match = re.search(r"Reused from: (.+)$", stdout, re.M)
    if match:
        reused = [part.strip() for part in match.group(1).split(",") if part.strip()]

    return AF3Plan(
        tokens=tokens,
        bucket=bucket,
        tier=tier,
        estimate=estimate,
        msa_to_search=to_search,
        msa_already_searched=searched,
        reused_from=tuple(reused),
        raw=stdout[-4000:],
    )


def _parse_job_ids(stdout: str) -> dict:
    import re

    out: dict = {}
    match = re.search(r"Submitted \(run ([^)]+)\)", stdout)
    if match:
        out["run_id"] = match.group(1)
    match = re.search(r"MSA search\s+job (\S+)", stdout)
    if match:
        out["msa_job"] = match.group(1)
    match = re.search(r"GPU\s+job\(s\) (.+)$", stdout, re.M)
    if match:
        out["gpu_jobs"] = tuple(p.strip() for p in match.group(1).split(",") if p.strip())
    match = re.search(r"summary\s+job (\S+)", stdout)
    if match:
        out["summary_job"] = match.group(1)
    return out
