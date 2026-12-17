# cofold-agent — Step 0 architecture plan

## Context

**Why.** Protein-complex co-folding with AlphaFold 3 fails in characteristic, diagnosable ways
(paralog/lineage noise in paired MSAs, single-basin collapse, disordered-tail interference,
steric clashes, oversized complexes), and the standard success metric (ipTM) is easy to
Goodhart — cropping a complex until ipTM rises, or reporting a "confident" interface with no
physical contacts. Today a structural biologist diagnoses the failure, picks an intervention,
re-runs on the cluster, and judges the result. That loop is slow, inconsistent, and rarely
audited.

**What is being built.** `cofold-agent`: a standalone, model-agnostic Python package
implementing an evaluation-driven multi-agent system that diagnoses, executes, steers and
*verifies* complex-structure predictions, with a deterministic tool layer underneath and an
ablation harness that measures whether the agent layer actually helps.

**Intended outcome.** A repo where (a) every tool is Pydantic-validated with structured JSON
output and an offline replay mode, so the whole test suite and all five eval conditions run on
a login node with no GPU, no scheduler and no network; (b) the orchestration is a readable
typed state machine, not a framework; (c) the headline claim — "the multi-agent system beats
single-shot AF3 and beats a heuristic script" — is backed by a reproducible benchmark with
false-positive controls, not by cherry-picked examples; and (d) nothing about one site's
cluster is baked into the code.

**Two external repos, read-only**, located through the cluster config (below), never hardcoded:

- `af3fasta` — the `alphafold3-from-fasta` submission pipeline (`$af3_repo`).
- `phylomsa` — `OrthoPairMSA`, phylogeny-aware paired-MSA curation (`$orthopair_repo`).

Findings from inspecting both, plus the AlphaFold 3 source itself, drive the whole design.

---

## Inspection findings

### `alphafold3-from-fasta` (package `af3fasta`)

Python 3.6-compatible, standard library only, driven by an `af3` wrapper
(`python3 -m af3fasta`). ~1.9k lines.

**CLI surface** (`af3fasta/cli.py`): subcommands `check | status | cancel | setup | summary |
import-msa | escalate | help`; bare `af3 FILES...` = run. Run/check flags: `--out DIR`,
`--seeds N`, `--samples N`, `--split`, `--gpu TIER`, `--force`, `--msa-from PATH` (repeatable),
`--email`, `--no-email`, `--weights DIR`, `--config FILE`.

**Two integration surfaces matter, and only two:**

1. **AF3 input JSON is accepted directly.** `inputs.read_af3_json()` takes any
   `{"dialect":"alphafold3"}` file, resolves `unpairedMsaPath` / `pairedMsaPath` /
   `templates[].mmcifPath` to real paths and adds their parent dirs to the container bind list.
   A chain carrying an MSA gets `msa_key=None`, so no MSA search job is submitted for it.
   **Every MSA intervention therefore reduces to: write a modified AF3 JSON (+ a3m files), then
   call `af3 that.json`.** This is the single steering surface — cofold-agent never reimplements
   submission, GPU tiering, or OOM escalation.

2. **The MSA cache is already an AlphaPulldown-style per-monomer feature store.**
   `<out>/_pipeline/msa_cache/<kind>_<sha256(kind:seq)[:20]>/` holding `input.json`,
   `data.json`, `info.txt` (TSV `kind<TAB>len<TAB>label` + sequence line), `job`, `DONE`
   (`af3fasta.common.cache_key()`; layout in `af3fasta/layout.py`). `data.json` is a one-chain
   AF3 JSON whose protein body has `id, sequence, modifications, unpairedMsa, pairedMsa,
   templates[{mmcif, queryIndices, templateIndices}]`. Read/write doors already exist:
   `--msa-from PATH`, `af3 import-msa FILES`, `msa_reuse.write_cache_entry()`, and a
   cross-folder registry at `~/.af3fasta/msa_caches.txt`.
   **cofold-agent reuses this cache; it does not build a second one.**

**Non-obvious constraints found by reading the code — each becomes a test:**

- `jobs/assemble.py` fills *any* of `unpairedMsa/pairedMsa/templates` absent from a protein
  body by looking the chain's exact sequence up in the cache, and `SystemExit`s if it is not
  there. So a JSON we hand to `af3` must set **all three** fields on every protein chain we
  control (`pairedMsa: ""` and `templates: []` are the correct "skip this channel" values;
  `pairedMsaPath: ""` is rejected by AF3).
- `submit.classify_existing()` raises if a finished prediction of the same *name* exists with a
  different input hash. Agent runs use unique names: `{target}__{intervention}__{hash8}`.
- An empty `unpairedMsa` means "single-sequence mode on purpose" and is deliberately never
  reused (`msa_reuse.polymer_chains_with_msa()`), so it is safe for us to emit.
- `Layout` resolves every path with `os.path.realpath`, because the container runtime refuses to
  bind through a symlink that leaves the mount. cofold-agent hands over real paths too.
- **AF3 has no residue-numbering field for proteins** — a chain is numbered 1..N from the
  sequence given. Preserving parent numbering across a domain chop is therefore impossible on
  the *input* side; it is done by carrying an explicit offset map and remapping on the *output*
  side (`token_res_ids` → parent numbering). This shapes the slicing API.
- `data.json` files are **large**: a single ~540-residue chain observed at 46 MB (`pairedMsa`
  34 MB / 50 000 rows, `unpairedMsa` 10.7 MB / 16 472 rows, 4 templates with full mmCIF text
  inline). Any tool touching them processes one chain at a time and caches derived statistics.

**Outputs per prediction** (`<out>/NAME/`, confirmed against a real completed run):
`NAME_model.cif`; `NAME_summary_confidences.json` (`ptm, iptm, ranking_score, has_clash,
fraction_disordered, chain_ptm[], chain_iptm[], chain_pair_iptm[][], chain_pair_pae_min[][]`);
`NAME_confidences.json` (`pae[n][n], contact_probs[n][n], token_chain_ids[n], token_res_ids[n],
atom_chain_ids[m], atom_plddts[m]`); `NAME_ranking_scores.csv`; `seed-S_sample-K/` per model;
`report.txt`; `pae.png`. Plus `_pipeline/metrics/NAME.json`, `_pipeline/state/NAME.json`
(jobs, tier, msa_keys, input_hash) and `_pipeline/state/NAME.status`
(`STATE<TAB>epoch<TAB>message`).

**Scheduler model.** An MSA CPU array job (one task per unique chain) → per-tier GPU jobs
(`afterany` on just the chains they need) → one summary job. GPU tiers are defined entirely in
the site `.ini` that `af3fasta` reads; OOM auto-escalates to the next tier via `af3 escalate`.
Thin wrappers over `sbatch/squeue/sacct/scancel/scontrol` live in `af3fasta/slurm.py`.
**cofold-agent reads the tier list from that same file at runtime and never hardcodes tier
names or partitions.**

### AF3 custom-MSA pairing semantics (verified in the AlphaFold 3 source)

Checked against an AlphaFold 3 3.0.1 source tree. This governs the whole MSA-intervention
design and is the single most important finding.

- **`docs/input.md`** — "We recommend users do the pairing manually … and then provide the MSA
  using **only the `unpairedMsa` field**. This method gives exact control over the placement of
  each sequence in the MSA, as opposed to relying on name-matching post-processing heuristics
  used for `pairedMsa`." When setting `unpairedMsa` manually, `pairedMsa` **must** be `""`.
  `pairedMsa`-only is explicitly "not recommended".
- **Pairing is by row index.** `model/merging_features.py::merge_msa_features()` pads each
  chain's unpaired MSA along axis 0 to the deepest chain, then concatenates along axis 1. Row
  *i* of chain A therefore occupies the same MSA row as row *i* of chain B; shorter chains are
  gap-padded. A correctly ordered `unpairedMsa` *is* exact pairing — no species matching needed.
  The `DEEP`/`MIND` worked example in `docs/input.md` is an exact unit-test fixture.
- **Deduplication compares match columns, not a3m bytes.**
  `model/msa_pairing.py::deduplicate_unpaired_sequences()` builds
  `set(hash(row.tobytes()) for row in chain['msa_all_seq'].astype(np.int8))` and drops every
  `chain['msa']` row whose int8 encoding is in that set. `msa` holds only *match columns* —
  a3m lowercase insertions live in `deletion_matrix`, not here. **So two a3m rows differing
  only in insertions are "equal" to AF3.** Our invariant must be stated on the
  uppercase-and-gap projection, never on raw bytes.
- **`--resolve_msa_overlaps` defaults to `True`** (`run_alphafold.py`), and the docs say to set
  it to `false` with hand-ordered MSAs. With `pairedMsa: ""` AF3 still builds a paired block
  containing the query, so dedup runs per chain and can shift row indices asymmetrically.
- **`alphafold3-from-fasta` never passes that flag** — its GPU job invokes `run_alphafold.py`
  with only `--json_path --model_dir --output_dir --norun_data_pipeline --num_diffusion_samples
  --jax_compilation_cache_dir`, and `af3` exposes no way to add AF3 flags. v0.1 therefore makes
  the stock path *provably* safe via the `rowalign` invariant (Amendment 1); see
  [Decision 2](#decisions) and [Deferred to v0.2](#deferred-to-v02).
- **AF3 crops the MSA to 16 384 rows.** `model/pipeline/pipeline.py` sets
  `msa_crop_size: int = 16384`, and `msa_pairing.choose_paired_unpaired_msa_crop_sizes()` ⇒
  `chain[feat][:unpaired_crop_size]` where
  `unpaired_crop_size = min(depth, 16384 - n_paired_rows)`. The crop keeps the **first** N rows
  of each chain. This is why block-diagonal stacking needs an explicit row budget: naive
  stacking puts chain A's whole deep block before chain B's, so chain B's block falls past the
  crop and is silently discarded while chain A keeps everything (Amendment 1).

### `OrthoPairMSA` (package `phylomsa`)

Python ≥3.8; deps `biopython pandas numpy ete3 requests pyyaml`; needs `mafft`, `cd-hit`,
`perl` on PATH and a built ete3 NCBI taxonomy DB. Driven by
`bash generate_paired_msa.sh <P1> <P2> <out_dir> [eggnog|orthodb|interpro]`. Modular entry
points:

- `src/phylomsa/get_data.py --uniprot_id --output_dir --source [--interpro_ids]`
  → `{id}.fasta`, `{id}_interpro.fasta`, `{id}_interpro.tsv`
- `src/phylomsa/create_filtered_fasta.py --protein1_id --protein1_seq --protein2_id
  --protein2_seq --output_dir [--spacer_len 40] [--cdhit_c 0.90] [--cdhit_n 5] [--debug]
  [--update_taxonomy]` → one ortholog per shared species, CD-HIT on the concatenated pair
  → `{id}_paired_cdhit.fasta`
- MAFFT `--auto` → `{id}_aligned.fasta`; `scripts/reformat.pl fas a3m` → `{id}_aligned.a3m`
- `src/phylomsa/generate_inputs.py --job-name --target {af3,protenix,boltz,all} --seed
  --chain ID SEQ [UNPAIRED_A3M] [PAIRED_A3M] [TEMPLATE] --ligand ID {ccd,smiles} VALUE`

`generate_inputs._ensure_af3_custom_msa_complete()` already enforces the all-three-fields rule,
and UniProt accessions are remapped to `A`, `B`, … chain ids.

**`generate_paired_msa.sh` is doing the right thing.** It writes the species-paired alignment
into AF3's `unpairedMsa` slot with `pairedMsa: ""` — exactly the idiom AF3's own docs recommend
for hand-paired MSAs. The adapter keeps that slot choice; cofold-agent's contribution is the
row-order *guarantee*, not a different slot. See [Decision 2](#decisions).

### Environment assumptions

Target **Python ≥3.10**; developed under `uv`. The host used for development had no `mafft`,
`cd-hit`, `boltz`, `DockQ`, `ipsae`, `gemmi` or `biotite` installed, which is treated as the
normal case: **every heavy scientific dependency is an optional extra, probed at runtime**, and
a missing one yields an explicit `unavailable` reason rather than a silent `None`. The full test
suite must pass with none of them installed and with no GPU, scheduler or network.

---

## Cluster portability (Amendment 6)

**No site-specific value appears in committed code, tests or docs.** All of it lives in one
file, resolved in this order: `--cluster-config PATH`, then `$COFOLD_CLUSTER_CONFIG`, then
`./cofold.cluster.toml`, then `~/.config/cofold-agent/cluster.toml`.

```toml
# configs/cluster.example.toml   (the only config committed; copy and edit)
[paths]
af3_repo          = "/path/to/alphafold3-from-fasta"
af3_config        = "/path/to/alphafold3-from-fasta/config/<your-site>.ini"
orthopair_repo    = "/path/to/OrthoPairMSA"
workspace         = "/path/to/scratch/cofold-agent"
default_msa_cache = ""        # "" = use each results folder's own cache

[scheduler]
min_poll_interval_s = 60      # seconds between scheduler queries; raise per site policy
```

- `min_poll_interval_s` defaults to **60 s**, with a hard sanity floor of **15 s** that
  `config.py` clamps to and a loud warning below 60 s. Sites with stricter shared-infrastructure
  policies raise it in their own file; some require 180 s. The value is *data*, not code.
- **GPU tiers are read dynamically** from the `.ini` named by `paths.af3_config`, parsed through
  `af3fasta.config.Config` when importable (ConfigParser fallback otherwise). Tier names,
  partitions, token limits and time limits are never written into cofold-agent.
- `.gitignore` excludes `*.local.toml` and `cofold.cluster.toml`.
- Tests construct a config pointing at `tmp_path` fixtures; no test reads a real cluster path.
- The API-key note in `README.md` is institution-agnostic: use a provisioned/organizational key
  rather than a personal account, per whatever policy governs the machine.

---

## Layout

```
cofold-agent/
  pyproject.toml  README.md  LICENSE  .gitignore  PLAN.md  CITATIONS.md
  configs/cluster.example.toml
  docs/upstream-patches.md      # changes the external repos would benefit from, proposed not applied
  src/cofold_agent/
    types.py          # shared Pydantic models: Target, ChainSpec, ResidueRange, ToolResult[T]
    errors.py         # CofoldError hierarchy; every tool failure is typed, never a traceback
    config.py         # ClusterConfig loader + GPU-tier discovery from af3_config
    paths.py          # workspace-rooted path validation; no LLM-supplied path escapes it
    runmode.py        # LIVE | DRY_RUN | RECORD | REPLAY
    adapters/   af3fasta.py  orthopair.py  boltz.py  steering.py
    msa/        a3m.py  rowalign.py  taxonomy.py  stats.py
    structure/  cif.py
    scoring/    confidences.py  ipsae.py  lis.py  physics.py  dockq.py  aggregate.py
    slurm/      poller.py  classify.py
    tools/      __init__.py (TOOL_REGISTRY)  cache_slice.py  inspect_msa.py
                orthopair_msa.py  perturb_msa.py  run_af3.py  steered.py
                slurm_monitor.py  score.py
    agents/     actions.py  state.py  machine.py  roles.py  gates.py  budget.py  trajectory.py
    llm/        base.py  mock.py  anthropic.py  gemini.py  openai.py
    mcp/server.py
    cli.py
  prompts/  biophysics_playbook.md  planner.md  executor.md  verifier.md
  eval/     manifest.yaml  harness.py  report.py  metrics.py
            conditions/{default_af3,heuristic,single_agent,multi_agent_no_playbook,multi_agent_full}.py
            fixtures/     # tiny synthetic replay cassettes, marked "synthetic": true
            references/   # experimental structures, fetched not committed (gitignored)
  tests/    # mirrors src/ one-to-one
```

**Design rules.** One registry (`TOOL_REGISTRY`) feeds the Python API, the CLI and the MCP
server, so a tool is defined once. Every tool returns `ToolResult[T]` = `{ok, data|None,
error: TypedError|None, provenance: {tool, version, inputs_hash, duration_s, run_mode,
artifacts[]}}` — never a bare exception, never a free-form string. Nothing in `tools/` shells
out to a string-built command; subprocesses take argv lists with workspace-validated paths.

---

## Adapter signatures

Pydantic models; `-> ToolResult[XOut]` throughout. Field types indicative.

### 1. `cache_and_slice_features`

```python
class ResidueRange(BaseModel):        # 1-based, inclusive, parsed from "1-120:180-310"
    start: PositiveInt; end: PositiveInt

class CacheSliceIn(BaseModel):
    source: CacheRef | AF3JsonRef           # cache key, or a *_data.json + chain id
    cache_dir: DirPath                      # an af3fasta msa_cache
    ranges: list[ResidueRange] | None       # None = index only, no slicing
    label: str | None
    include_paired: bool = True
    include_templates: bool = True
    min_kept_fraction: float = 0.05         # guardrail against degenerate chops
    write_cache_entry: bool = True

class CacheSliceOut(BaseModel):
    cache_key: str                          # cache_key("protein", sliced_sequence)
    parent_cache_key: str
    sequence: str
    residue_map: list[int]                  # new 1-based index -> parent 1-based index
    n_residues: int; n_parent_residues: int
    unpaired_depth: int; paired_depth: int; n_templates: int
    dropped_template_pairs: int
    entry_dir: DirPath | None
    cache_hit: bool
```

Slicing semantics: in a3m the first record is the query and defines *match columns*; lowercase
letters are insertions with no column index. Slicing a column range walks each row, consuming
one match column per uppercase-or-`-` character, keeping residues whose match column falls in a
kept range and dropping insertions anchored outside it. Templates are sliced by filtering the
parallel `queryIndices`/`templateIndices` arrays to kept query positions and renumbering
`queryIndices` into the fragment's local 0-based frame; `templateIndices` and `mmcif` untouched.

The fragment is stored under its own `cache_key(kind, sliced_sequence)` so AF3 and `af3fasta`
treat it as an ordinary chain and later reuse is a cache hit. Provenance (`parent_cache_key`,
`ranges`, `residue_map`) goes in a `cofold_provenance.json` sidecar *next to*, never inside,
the `af3fasta` entry files.

### 2. `inspect_target_and_msa`

```python
class InspectIn(BaseModel):
    target: TargetSpec                      # chains: seq | uniprot | fasta path, + stoichiometry
    cache_dir: DirPath | None
    recompute_stats: bool = False

class ChainMsaReport(BaseModel):
    chain_id: str; label: str; length: int; copies: int
    cache_key: str; cached: bool
    unpaired_depth: int; paired_depth: int
    neff: float; neff_per_site: float       # 80%-identity-clustered Neff
    coverage_profile: list[float]
    n_species: int; species_overlap: dict[str, int]
    paralog_warnings: list[str]
    fragment_fraction: float
    low_coverage_tail: tuple[int, int] | None

class InspectOut(BaseModel):
    chains: list[ChainMsaReport]
    total_tokens: int; af3_bucket: int; suggested_gpu_tier: str   # tier from af3_config
    shared_chain_keys: list[str]
    diagnostics: list[Diagnostic]
```

Reads cached `data.json` one chain at a time and writes a small `msa_stats.json` sidecar per
cache key, so repeat calls are O(KB) not O(46 MB).

### 3. `run_orthopair_msa` (Amendments 1, 4)

```python
class ProteinInput(BaseModel):
    """A chain for ortholog curation. Exactly one of the three must be given, so
    engineered / mutant / designed sequences with no clean accession are first-class."""
    uniprot_id: str | None = None
    sequence: str | None = None             # raw sequence, e.g. a mutant or designed chain
    fasta_path: FilePath | None = None      # pre-fetched ortholog FASTA (+ optional .tsv)
    interpro_ids: list[str] | None = None   # override family lookup when accession is absent
    label: str | None = None

class OrthoPairIn(BaseModel):
    chain_a: ProteinInput; chain_b: ProteinInput
    source: Literal["eggnog","orthodb","interpro"] = "eggnog"
    out_dir: DirPath                        # single out_dir (duplicate field removed)
    cdhit_c: float = 0.90; cdhit_n: int = 5; spacer_len: int = 40
    append_unpaired_depth: Literal["none","block_diagonal","flat"] = "block_diagonal"
    max_total_rows: int = 16384             # AF3 msa_crop_size; see rowalign below
    cache_dir: DirPath | None               # af3fasta msa_cache, for the deep-MSA stacking modes
    timeout_s: int = 7200

class OrthoPairOut(BaseModel):
    a3m_paths: dict[str, FilePath]          # chain id -> row-aligned a3m (goes in unpairedMsa)
    af3_json: FilePath                      # pairedMsa="", templates=[]
    n_species_paired: int; n_after_cdhit: int
    n_paired_rows: int                      # identical across chains, asserted
    rows_per_chain_budget: int | None       # block_diagonal only
    depth_before: dict[str,int]; depth_after: dict[str,int]
    truncated_chains: list[str]             # chains whose deep block was budget-limited
    row_alignment_verified: bool
    missing_dependencies: list[str]         # ["mafft","cd-hit","ete3-taxdb"] -> ok=False
```

`sequence` / `fasta_path` / `interpro_ids` let the tool serve engineered constructs: with
`fasta_path` the fetch step is skipped entirely and curation starts from the user's ortholog
set; with `sequence` + `interpro_ids` the family lookup is driven explicitly rather than
through an accession cross-reference.

Runs `phylomsa` as argv-list subprocesses in the configured repo; never modifies it. Probes
`mafft`/`cd-hit`/`perl`/ete3 DB first and fails with a typed `MissingDependency` rather than a
half-built MSA.

### `msa/rowalign.py` — the row-alignment contract (Amendment 1)

The curated alignment goes in `unpairedMsa` with `pairedMsa: ""`. `rowalign.compose()` emits one
a3m per chain and **guarantees** three properties, returned as data and asserted in tests:

1. **Equal depth** across all chains.
2. **Query at row 0** in every chain.
3. **No row k > 0 matches its chain's query under AF3's rule** — equality of the
   uppercase-and-gap *match-column projection*, exactly as
   `deduplicate_unpaired_sequences()` compares int8-encoded `msa` rows, **not** raw a3m bytes.
   Because that comparison ignores lowercase insertions, a row that differs from the query only
   by insertions counts as a match and is handled.

**Symmetric row dropping.** Property 3 is enforced *across chains simultaneously*: if **any**
chain's row *k* (k > 0) matches that chain's query under the projection rule, row *k* is dropped
from **every** chain at once. Dropping per chain would shift row indices asymmetrically and
break pairing — which is precisely the hazard `--resolve_msa_overlaps=false` exists to avoid.
With this invariant, AF3's default dedup finds exactly one match per chain (row 0, the query
itself), removes it uniformly, and the pairing survives the stock `af3` path.

**Row budget.** `max_total_rows` (default 16384, AF3's `msa_crop_size`) is enforced because AF3
crops each chain with `[:crop]` keeping the *first* rows. Modes:

- `none` — curated rows only; maximum pairing fidelity, minimum depth.
- `block_diagonal` (default) — each chain's deep cached MSA is appended below the curated block
  with explicit all-gap rows in the other chains (the `docs/input.md` "Empty hit to make sure
  pairing is achieved" trick, generalised to N chains). Each chain is budgeted
  `(max_total_rows - n_paired) // n_chains` deep rows, so a later chain's block can never fall
  past the crop while an earlier chain keeps everything. Chains limited by the budget are named
  in `truncated_chains` — reported, never silent. Interleaving blocks round-robin is an
  equivalent strategy and is permitted behind the same budget.
- `flat` — deep MSAs appended without gap blocks, reproducing stock AF3 unpaired behaviour
  below the curated block. Cheapest; mildly spurious pairing in the tail.

### 4. `perturb_msa_afsample3`

```python
class PerturbIn(BaseModel):
    source: CacheRef | FilePath
    mode: Literal["column_mask","depth_ladder","cluster_select","combined"]
    mask_fraction: float = 0.40             # AFsample3 default; query row never masked
    max_ali_ladder: list[int] = [512,256,128,64,32,16]
    n_replicates: int = 1
    cluster_eps: float | None = None        # AF-Cluster-style selection
    seed: int                               # explicit — perturbation must be reproducible
    out_dir: DirPath

class PerturbVariant(BaseModel):
    name: str; a3m_path: FilePath; cache_key: str
    depth: int; masked_fraction_actual: float; seed: int

class PerturbOut(BaseModel):
    variants: list[PerturbVariant]; query_preserved: bool   # asserted, not assumed
```

The number of variants a single planner step may request is capped by `Budget`
(Amendment 3) — a full ladder × replicates fan-out is the easiest way to burn a GPU allocation.

### 5. `run_af3_job`

```python
class RunAF3In(BaseModel):
    name: str                               # {target}__{intervention}__{hash8}
    chains: list[ChainSpec]
    msa_sources: dict[str, MsaSource]       # chain -> cache key | a3m paths | inline | none
    out_dir: DirPath
    seeds: int = 1; samples: int = 5
    gpu_tier: str | None = None             # validated against tiers read from af3_config
    msa_from: list[DirPath] = []
    force: bool = False
    dry_run: bool = False                   # -> `af3 check`; submits nothing
    extra_af3_flags: list[str] = []         # validated in v0.1; execution deferred to v0.2

class RunAF3Out(BaseModel):
    prediction_name: str
    af3_json: FilePath
    run_id: str | None; msa_job: str | None; gpu_jobs: list[str]; summary_job: str | None
    submitted: bool
    plan: AF3Plan                           # tokens, bucket, tier, estimate_s, per-chain MSA status
    reused_msa_keys: list[str]; new_msa_keys: list[str]    # the cache-hit measurement
```

Builds the AF3 JSON itself, guaranteeing the all-three-MSA-fields invariant and, for any custom
MSA, the `rowalign` contract. `dry_run=True` maps to `af3 check` and is what the test suite and
`DRY_RUN` mode use.

### 6. `run_steered_cofold`

```python
class SteeringBackend(Protocol):
    name: str
    def available(self) -> AvailabilityReport: ...
    def run(self, req: SteeredIn, ws: Workspace) -> SteeredOut: ...

class SteeredIn(BaseModel):
    backend: str                            # "boltz_potentials" | "boltz_fk" | "af3_red" | "af3_guided"
    chains: list[ChainSpec]; msa_sources: dict[str, MsaSource]
    constraints: list[ContactConstraint | PocketConstraint] = []
    backend_options: dict[str, JsonValue] = {}      # validated per-backend, not free-form
    out_dir: DirPath; seeds: int = 1; samples: int = 5

class SteeredOut(BaseModel):
    backend: str; backend_version: str | None
    structures: list[FilePath]; confidences: list[FilePath]
    job_ids: list[str]; availability: AvailabilityReport
```

Built-in: `boltz_potentials` (`boltz predict --use_potentials` + constraint YAML); stubs for
`boltz_fk`, `af3_red`, `af3_guided` reporting `available=False` with an actionable install hint.
Entry-point registry, so a backend can be added without touching the package.

### 7. `monitor_slurm_job`

```python
class MonitorIn(BaseModel):
    out_dir: DirPath
    prediction_names: list[str] | None
    job_ids: list[str] | None
    log_tail_lines: int = 200               # bounded
    allow_slurm_query: bool = True

class PredictionStatus(BaseModel):
    name: str
    state: Literal["QUEUED","WAITING","RUNNING","DONE","FAILED","STOPPED","CANCELLED"]
    failure: FailureMode | None             # OOM|TIMEOUT|GPU_ERROR|SCHEMA_ERROR|MSA_MISSING|UNKNOWN
    detail: str; log_tail: str | None
    escalated_from: str | None; suggested_recovery: RecoveryAction | None

class MonitorOut(BaseModel):
    predictions: list[PredictionStatus]
    slurm_queried: bool; seconds_since_last_query: float
```

`slurm/poller.py` is a process-wide rate limiter whose minimum interval comes from
`scheduler.min_poll_interval_s` in the cluster config (default 60 s, sanity floor 15 s). Status
readable from `_pipeline/state/*.status` and `_pipeline/metrics/*.json` is read from disk and
costs no scheduler call. There is no polling loop anywhere in the package: the state machine's
wait step sleeps and re-enters, and the rate limiter is the only thing that may query.

### 8. `score_complex_interface` (Amendment 2)

```python
class ScoreIn(BaseModel):
    structure: FilePath
    confidences: FilePath | None            # AF3 *_confidences.json (PAE)
    summary: FilePath | None
    chain_pairs: list[tuple[str,str]] | None
    reference: FilePath | None              # -> DockQ / iRMSD / TM
    residue_maps: dict[str, list[int]] | None
    predictor: Literal["af3","af2","boltz"] = "af3"
    pae_cutoff: float | None = None         # None -> predictor default: af3/boltz 10.0, af2 15.0
    dist_cutoff: float | None = None        # None -> predictor default: af3/boltz 10.0, af2 15.0
    protein_min_d0: float = 2.0             # IPSAE2 >= v0.1.13 default (was 1.0)
    lis_cutoff: float = 12.0
    contact_cb_angstrom: float = 8.0        # Cb, with Ca fallback for Gly
    plugins: list[str] = []

class PairScores(BaseModel):
    chains: tuple[str,str]
    iptm: float | None; pae_min: float | None
    ipsae: float | None; ipsae2: float | None; ipsae_d0: float | None; n_pae_filtered: int
    lis: float | None; clis: float | None; ilis: float | None; clia: float | None
    bsa_A2: float | None; n_contacts: int; n_clashes: int; n_hbonds: int
    interface_residues: dict[str, list[int]]        # parent numbering when residue_maps given
    dockq: float | None; irmsd: float | None; lrmsd: float | None; tm_score: float | None
    unavailable: list[str]

class ScoreProvenance(BaseModel):
    predictor: str
    pae_cutoff: float; dist_cutoff: float; protein_min_d0: float   # resolved, never implicit
    cutoff_source: Literal["explicit","predictor_default"]
    implementations: dict[str, str]         # metric -> "cofold-agent" | "ipsae2 x.y" | ...
    cross_checked: dict[str, str]           # metric -> reference + agreement, or "not cross-checked"
```

**Cutoff defaults are explicit, resolved and recorded.** Dunbrack's IPSAE2 scores protein and
nucleic units at a PAE cutoff of ≤10 Å by default with `protein_min_d0 = 2.0` (raised from 1.0
in v0.1.13); the original ipSAE used 15/15 for AF2-multimer and 10/10 for AF3. `ScoreIn`
resolves `None` to the predictor's default and `ScoreProvenance` records the resolved numbers
and whether they came from an explicit argument, so a score is never comparable-looking across
different cutoffs by accident. These values are re-read from the upstream code at Phase 1c
implementation time rather than trusted from this document.

**Glycine handling.** `structure/cif.py` resolves the Cβ atom for the `Cβ ≤ 8 Å` contact test
used by cLIS/cLIA, falling back to **Cα for glycine** (which has no Cβ). A residue with neither
is excluded and counted in `unavailable`, never silently treated as non-contacting. This is a
dedicated unit test with a Gly-containing micro-structure.

`unavailable` and `provenance` exist so a missing optional dependency produces an explicit
"not computed" rather than a silent `None` that a downstream reader mistakes for a real score.

---

## Layer 2 — orchestration

`agents/machine.py` is a single async state machine over frozen state, target ~200 lines:

```
INSPECT -> PLAN -> EXECUTE -> WAIT -> SCORE -> VERIFY -> {ACCEPT | PLAN | ESCALATE | BUDGET_EXHAUSTED}
```

- **Action space** (`agents/actions.py`), a discriminated union — `RunDefault`, `SliceDomains`,
  `TrimTails`, `CurateOrthologs`, `PerturbMsa`, `AddCofactorOrIon` (Amendment 3), `Steer`,
  `AddSeeds`, `Accept`, `Escalate`. A planner's only legal output is one of these; anything else
  is a schema violation counted in the eval's tool-call-validity metric. The LLM never emits a
  shell command or a path. `AddCofactorOrIon` carries a CCD code or SMILES plus a justification,
  covering the common real failure where a complex will not assemble without its structural
  metal, nucleotide or heme.
- **Roles.** Planner (diagnosis → next minimal-cost action with justification), Executor
  (caching, submission, scheduler recovery), Verifier (critique + `ACCEPT | ITERATE |
  ESCALATE_TO_HUMAN`).
- **Gates are code, not judgement** (`agents/gates.py`). The verifier LLM writes the critique;
  the *decision* must pass deterministic rules. An LLM cannot override a gate — only request
  escalation. Acceptance requires `ipSAE2` **and** `iLIS` **and** physics QC to agree.
  - `has_clash` → reject.
  - Zero physical contacts with high ipTM → `NO_PHYSICAL_CONTACT`.
  - A single seed disagreeing with its siblings → `SINGLE_SEED_OUTLIER`.
  - **`OVERCROPPED` (Amendment 2)** is *not* defined solely as "fewer contacts than before the
    crop", because a failed baseline legitimately has zero contacts and any crop would look like
    an improvement. It fires on structural guardrails instead, any of:
    (a) buried surface area or contact count below an absolute floor while ipTM is high;
    (b) a kept region shorter than a minimum domain-length floor, unless the chain is explicitly
    declared a peptide/SLiM in the target spec;
    (c) the crop excised a segment that scored high-pLDDT **and** was interface-contacting in a
    previous attempt.
    Rule (c) is why `RunState` keeps per-attempt interface-residue sets.
- **Budgets** (`agents/budget.py`): max iterations, max GPU-hours, max LLM tokens, wall clock,
  and a **per-step fan-out cap on `PerturbMsa` variants** (Amendment 3) so one planner step
  cannot expand a depth ladder × replicates into dozens of GPU jobs. Checked before every
  action; every check is recorded in the trajectory.
- **Trajectory** (`agents/trajectory.py`): one JSONL line per event (`state`, `llm_call`,
  `tool_call`, `gate`, `budget`), with prompt/response hashes, token counts and durations.
- **LLM layer** (`llm/`): one `structured_call(schema, messages) -> parsed` interface, three
  thin providers behind extras, plus `MockLLM` replaying scripted responses for tests.
  `--provider` is required — no default (Decision 4). Keys come from the environment and are
  never logged or written to a trajectory.

`prompts/biophysics_playbook.md` holds the documented failure→intervention rules and is loaded
at runtime; `--no-playbook` drops it for the ablation.

---

## Layer 3 — eval

`eval/manifest.yaml`: per target — chains (accession + sequence), stoichiometry, class
(`hard_coevolving` | `multi_state` | `decoy_non_interactor` | `pulldown_repeat`), optional
reference PDB id + expected interface, and a `fixtures` pointer for replay.

Five conditions behind one `Condition` protocol, driven by `eval/harness.py` in `LIVE` or
`REPLAY` mode. `eval/report.py` emits Markdown + CSV: DockQ / iRMSD per target; AUROC and
FPR@95%TPR on the decoy set for ipTM alone vs. ipSAE2 + iLIS + physics; Goodhart-rejection rate;
tool-call schema validity; scheduler recovery rate; monomer-cache hit rate and GPU-hours saved;
wall clock; LLM token cost.

**Honesty rules, enforced structurally.** Replay fixtures live only under `eval/fixtures/`,
every fixture carries a `"synthetic": true` marker, and `eval/report.py` refuses to emit a
benchmark table from a `REPLAY` run without stamping **"OFFLINE REPLAY — NOT A BENCHMARK"** in
the header and every row. A test asserts that. No number in `README.md` is hand-written; the
benchmark table is generated from a real-run report or is absent.

---

## Build order and verification

Each phase ends with `uv run pytest` green and a reviewable diff.

| Phase | Contents | Verification |
|---|---|---|
| **0** | `pyproject.toml` (py≥3.10; extras `gemini anthropic openai mcp eval dev`), `types.py`, `errors.py`, `paths.py`, `runmode.py`, `config.py`, `configs/cluster.example.toml` | `uv sync --extra dev`; path-escape tests; config resolution order; `min_poll_interval_s` clamping to the 15 s floor; GPU tiers parsed from a *fixture* `.ini`, with no site value in the test |
| **1a** | `msa/a3m.py`, `msa/rowalign.py`, `msa/taxonomy.py`, `msa/stats.py` | a3m round-trip; lowercase-insertion-aware column slicing; Neff on a known tiny MSA; **`rowalign.compose()` reproduces the `DEEP`/`MIND` example from AF3 `docs/input.md` exactly**; all three invariants in all three stacking modes; **match-column (not byte) query-equality**; **symmetric cross-chain row dropping**; **`max_total_rows` budget keeps every chain inside the 16384 crop and reports `truncated_chains`** |
| 1b | `tools/cache_slice.py`, `tools/inspect_msa.py`, `adapters/af3fasta.py` | hashing matches `af3fasta.common.cache_key`; slice → `assemble.cached_chain()` round-trip; template index renumbering; `min_kept_fraction` guardrail |
| 1c | `structure/cif.py`, `scoring/*` | ipSAE/LIS math on hand-computed micro-matrices; **Gly Cα-fallback contact test**; cutoff defaults resolved and recorded in provenance; symmetry and cutoff-monotonicity; `unavailable` populated when an optional dep is absent |
| 1d | `tools/run_af3.py`, `tools/perturb_msa.py`, `tools/orthopair_msa.py`, `slurm/*`, `tools/slurm_monitor.py`, `tools/steered.py` | `dry_run` JSON satisfies the assemble *and* rowalign invariants; failure-classification table; **poller honours the configured interval**; masking preserves the query row; `ProteinInput` accepts sequence / fasta_path / interpro_ids |
| 1e | `mcp/server.py`, `cli.py` | every `TOOL_REGISTRY` entry exposed by both, schemas match |
| 2 | `agents/*`, `llm/*`, `prompts/*` | full machine against `MockLLM`; Goodhart-rejection tests (all three `OVERCROPPED` guardrails, non-contact, clashing, single-seed); `PerturbMsa` fan-out cap; budget exhaustion; malformed-LLM-output recovery |
| 3 | `eval/*` | all five conditions end-to-end in `REPLAY`; report determinism; "not a benchmark" stamp test |
| 4 | `README.md` (Mermaid diagram, quickstart, citations), `CITATIONS.md` | full suite green with no GPU, scheduler, network or optional scientific deps |

**End-to-end check once Layer 1 lands**: against a completed `af3fasta` results folder, slice
one chain, confirm the fragment cache entry is readable by `jobs/assemble.py`, build an AF3
JSON, run `cofold run --dry-run` and confirm `af3 check` reports the expected tier/tokens and
`MSA: reuse` for the unsliced chains — all without submitting anything.

---

## Decisions

**1. Scoring — reimplement in-repo, cross-check against upstream.** `scoring/ipsae.py` and
`scoring/lis.py` implement ipSAE/ipSAE2 and LIS/cLIS/iLIS/cLIA with numpy only, so they run
offline in CI and replay eval with no extra dependency. Formulas are read from the papers and
upstream code **at implementation time**, not from memory, with source and equation cited in
the module docstring. Validation is a `skipif`-guarded test running upstream `ipsae` / `IPSAE2`
/ `AFM-LIS` when installed, asserting agreement within tolerance, plus hand-computed
micro-matrix tests. `README.md` states what each metric was checked against; if a cross-check
has not been run, it says so rather than implying validation.

**2. Curated MSA goes in `unpairedMsa`, `pairedMsa: ""`.** AF3's docs recommend hand-pairing via
`unpairedMsa` precisely *because* pairing is by row index, giving exact control, while
`pairedMsa` relies on name-matching heuristics. `run_orthopair_msa` keeps that slot choice;
cofold-agent's contribution is the row-order guarantee in `msa/rowalign.py` — match-column
equality, symmetric cross-chain dropping, and an explicit 16384-row budget.

**3. Eval ground truth — committed manifest of accessions plus a fetch step.**
`cofold eval fetch` downloads mmCIFs into gitignored `eval/references/`. DockQ/iRMSD are
skipped with an explicit `unavailable` reason — never a substituted number — when a reference
has not been fetched.

**4. No default LLM provider.** `--provider {anthropic,gemini,openai}` (or
`COFOLD_LLM_PROVIDER`) is required for any agent run; no implicit fallback to a billable
backend. `MockLLM` is the only client that runs unconfigured and is what the test suite uses.
Provider and model id are recorded in every trajectory and report header.

---

## Deferred to v0.2

- **`extra_af3_flags` execution.** v0.1 validates the field and documents the need, but does not
  ship the cofold-owned GPU script that would let flags such as `--resolve_msa_overlaps=false`
  reach `run_alphafold.py`. The `rowalign` invariant makes the stock `af3` path provably safe
  without it, and the cleaner fix is an upstream flag passthrough — written up in
  `docs/upstream-patches.md`. Setting the field in v0.1 returns a typed `NotImplemented` error
  rather than silently ignoring it. Deferring keeps v0.1 focused on shipping Layers 1–3 and
  running a real benchmark.

## Out of scope

- No modification of `alphafold3-from-fasta` or `OrthoPairMSA`. Useful upstream changes (an AF3
  flag passthrough; a row-alignment check in `phylomsa`) go in `docs/upstream-patches.md`.
- No AF3 weights handling and no container building — `af3 setup` owns that.
- No hand-written benchmark numbers anywhere in the repo.
