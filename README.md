# cofold-agent

An evaluation-driven multi-agent system for diagnosing, executing, steering and
**verifying** protein-complex structure predictions — where the accept/reject
decision belongs to deterministic code, not to a language model.

```bash
uv sync --extra dev                                     # install
uv run pytest                                           # 611 tests, no GPU, no keys, no network
uv run cofold eval run --mode replay \
    --condition default_af3 --condition heuristic \
    --out eval_report                                   # offline benchmark replay
```

That third command produces a full Markdown + CSV report on a laptop. It is
stamped `OFFLINE REPLAY — NOT A BENCHMARK`, which is the point: see
[Benchmark results](#benchmark-results).

---

## The problem

AlphaFold 3 predicts complexes well and fails in characteristic ways. Paralogous
families defeat name-matched MSA pairing, so a deep alignment pairs the wrong
orthologs. A unanimous MSA pins one conformation for a protein that has two.
Disordered tails drape across interfaces. Complexes that need a structural zinc
will not assemble without it.

None of that is the hard part. The hard part is that **the obvious success
metric rewards the wrong behaviour.** ipTM is a prediction *about a model*, and
it rises when you crop a complex, when you drop a chain, and when two chains are
placed confidently near each other without touching. An automated loop optimising
ipTM will find those moves. It will report success, and the structures will be
wrong in ways that look right.

So this project is built around a refusal: **a language model never decides
whether a prediction is good.** It diagnoses, it proposes, it critiques — and
the verdict is computed from measured quantities by code it cannot reach. The
Verifier's response schema has no verdict field at all. Acceptance requires
buried surface area **and** physical residue contacts **and** ipSAE2 **and**
iLIS, together, because each of those alone is satisfiable by an artifact and
they are not all satisfiable by the same one.

---

## Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1 · Deterministic tool layer"]
        direction LR
        T1["cache_and_slice_features<br/><i>monomer reuse · domain chopping</i>"]
        T2["inspect_target_and_msa<br/><i>depth · Neff · paralogs · tails</i>"]
        T3["run_orthopair_msa<br/><i>species pairing</i>"]
        T4["perturb_msa_afsample3<br/><i>masking · depth ladder · clusters</i>"]
        T5["run_af3_job · run_steered_cofold<br/><i>execution · physics steering</i>"]
        T6["monitor_slurm_job<br/><i>rate-limited · failure classes</i>"]
        T7["score_complex_interface<br/><i>ipSAE2 · iLIS/cLIA · BSA · DockQ</i>"]
    end

    REG(["TOOL_REGISTRY<br/><i>one definition</i>"])
    CLI["cofold CLI"]
    MCP["cofold-agent-mcp<br/><i>MCP server</i>"]
    API["Python API"]

    subgraph L2["Layer 2 · Async state machine"]
        direction LR
        PL["Planner<br/><i>diagnose → one typed action</i>"]
        EX["Executor<br/><i>reuse · recover</i>"]
        VE["Verifier<br/><i>critique only</i>"]
        PL --> EX --> VE --> PL
    end

    PB[/"prompts/biophysics_playbook.md<br/><i>6 failure modes · --no-playbook ablates</i>"/]
    BU[["Budget<br/><i>iterations · GPU-h · tokens · fan-out</i>"]]

    subgraph L3["Layer 3 · Deterministic gates"]
        direction LR
        G1["BSA · contacts · clashes"]
        G2["ipSAE2 ∧ iLIS"]
        G3["OVERCROPPED<br/>SINGLE_SEED_OUTLIER"]
    end

    VD{{"ACCEPT / REJECT<br/><i>code decides</i>"}}

    subgraph L4["Layer 4 · Evaluation harness"]
        direction LR
        C1["default_af3"]
        C2["heuristic"]
        C3["single_agent"]
        C4["multi_agent_no_playbook"]
        C5["multi_agent_full"]
    end

    RP["report.md + results.csv<br/><i>AUROC · FPR · Goodhart rate · cost</i>"]

    L1 --> REG --> CLI & MCP & API
    REG --> L2
    PB -.-> PL
    BU -.-> L2
    L2 --> L3 --> VD
    VD -->|REJECT| PL
    VD -->|ACCEPT| RP
    L2 --> L4 --> RP

    style VD fill:#1f6feb,color:#fff,stroke:#0b3d91
    style L3 fill:#0d3b2e,color:#fff
    style PB fill:#3d2b00,color:#fff
    style RP fill:#2d1b4e,color:#fff
```

Built on two external projects, used **read-only and never modified**:
`alphafold3-from-fasta` for submission, GPU tiering and monomer MSA caching, and
[OrthoPairMSA](https://github.com/kibumpark-chem/OrthoPairMSA) for
phylogeny-aware species pairing. Improvements they would benefit from are
written up in [`docs/upstream-patches.md`](docs/upstream-patches.md) rather than
applied.

---

## Quickstart

### 1 · Verify the repo (no GPU, no keys, no network)

```bash
uv sync --extra dev
uv run pytest                 # 611 passed, 9 skipped
uv run ruff check . && uv run ruff format --check .
```

The whole suite runs offline with none of the optional scientific dependencies
installed. That is enforced, not incidental: a missing dependency produces an
explicit `unavailable` with a reason, never a silent `None`.

### 2 · Run the evaluation offline

```bash
uv run cofold eval targets                    # the 11 manifest targets
uv run cofold eval run --mode replay \
    --condition default_af3 --condition heuristic \
    --out eval_report
```

The agent conditions additionally need sequences and a provider:

```bash
uv run cofold eval fetch                      # UniProt sequences + PDB references
uv run cofold eval run --mode replay --provider anthropic --out eval_report
```

### 3 · Point it at a cluster

```bash
uv run cofold config                                   # what resolves with no config at all
cp configs/cluster.example.toml cofold.cluster.toml    # gitignored
$EDITOR cofold.cluster.toml                            # fill in the four paths
uv run cofold --cluster-config cofold.cluster.toml config     # tiers read from your site .ini
uv run cofold --cluster-config cofold.cluster.toml \
    inspect_target_and_msa --input @my_target.json
```

The example file is deliberately *not* loadable as shipped: pointing at it
reports which placeholder still needs editing, rather than starting a run
against `/path/to/...`.

Nothing site-specific lives in the code. GPU tiers are read at runtime from the
`alphafold3-from-fasta` site `.ini` that config points at, so tier names,
partitions and token limits are never hardcoded here.

### 4 · Serve the tools over MCP

```bash
uv sync --extra mcp
uv run cofold-agent-mcp --list                         # the tool descriptors
uv run cofold-agent-mcp --cluster-config cofold.cluster.toml
```

The CLI, the MCP server and the Python API are all generated from one
`TOOL_REGISTRY`; a test asserts all three agree on every schema.

---

## Validation & honesty status

What has actually been checked, and how. "Verified" means a test asserts it, not
that it looked right.

| Component | Implementation | Verified against | Not yet done |
|---|---|---|---|
| **ipSAE / ipSAE2** | reimplemented (numpy) | hand-computed PAE matrices; d0 formula against the TM-score definition; directional asymmetry; zero-not-NaN when nothing passes; IPSAE2 AF3 defaults (PAE ≤ 10 Å, min d0 2.0) asserted as literals | **upstream `IPSAE2` cross-check not run** — no numerical comparison against the reference implementation yet |
| **LIS / cLIS / iLIS / cLIA** | reimplemented (numpy) | hand-computed matrices for the `(12−PAE)/12` transform, the cutoff boundary, the contact restriction, and `iLIS = √(LIS·cLIS)` collapsing to 0 on a confident non-contact | **upstream `AFM-LIS` cross-check not run** |
| **Buried surface area** | Shrake–Rupley (numpy) | **analytic**: isolated sphere = 4πr² to 1e-9; two overlapping spheres against the analytic cap formula to 1%; probe-horizon pruning equals the full calculation to 1e-9 at four separations, and bit-identically on real AF3 output | cross-check against `freesasa`/`biotite` not run |
| **AF3 ID-collapse dedup** (`msa/af3_compat`) | mirrored from AF3 source | AF3 collapses `B→D`, `Z→E`, `U→C`, `J/O→X`; a guarded test re-derives all three maps from an installed AlphaFold 3 so the copy cannot drift | the drift test is skipped unless AF3 is importable |
| **Row alignment & 16,383 crop** | `msa/rowalign` | reproduces AF3's own `DEEP`/`MIND` worked example byte for byte; the budget keeps the merged MSA inside `msa_crop_size = 16384` with only the query row lost, replayed through AF3's crop arithmetic at 2, 3 and 5 chains | — |
| **AlphaPulldown-style slicing** | `tools/cache_slice` | **real AF3 data**: a 541-residue chain sliced to 292 kept 16,472 unpaired and 50,000 paired rows rectangular, renumbered 4 templates, and was read back by `alphafold3-from-fasta`'s own `jobs/assemble.py` | — |
| **Per-residue pLDDT** | from mmCIF B-factors | **real AF3 data**: B-factor column is bit-identical to `atom_plddts` across 36,577 atoms (max diff 0.0) | — |
| **DockQ** | upstream wrapper, never reimplemented | reports `unavailable` with an install hint when absent; no substitute metric is ever printed under DockQ's name | not exercised against an installed DockQ here |
| **Gates** | `agents/gates` | all four Goodhart traps; both threshold regimes; unmeasured metrics fail their gate and are named | thresholds are a scientific judgement, not a measurement |
| **Manifest accessions** | `eval/manifest.yaml` | every UniProt accession resolved against the UniProt API; every PDB entry and chain mapping against RCSB; GroES fetches at exactly the 97 residues claimed; `1AON` downloads and parses into 21 chains | — |

**Known gap worth stating plainly.** The three scoring reimplementations
(ipSAE2, iLIS, and the physics) are validated against hand-computed values and
analytic cases, not yet against the upstream scripts. The cross-check tests are
written and guarded by `pytest.mark.needs_upstream`; they have not been run
because those packages are not installed here. Until they are, treat the
absolute values as "implemented from the published definition" rather than
"numerically identical to the reference".

---

## Benchmark results

**Pending live GPU execution. There are no numbers here, by design.**

No value in this README is written by hand. The comparison table is generated by
`cofold_agent.evaluation.report` from a real run and pasted in, or it is absent.
The pipeline that will fill it:

```bash
cofold eval fetch                                  # sequences + reference structures
cofold eval run --mode live --provider <provider> \
    --cluster-config cofold.cluster.toml --out eval_report
cat eval_report/report.md                          # paste the tables here
```

What it will report, per condition: accepted positives, false positives on the
decoy set, mean DockQ where a reference exists, Goodhart-rejection rate, and the
central comparison — **AUROC and FPR@95%TPR for ipTM alone versus ipSAE2
alone versus the ipSAE2 + iLIS + physics conjunction.** That table is built so it
*can* say ipTM won; a comparison that could only confirm the thesis would not be
evidence of anything.

Three safeguards on that section:

1. A `REPLAY` run is stamped `OFFLINE REPLAY — NOT A BENCHMARK` in the report
   header **and on every row of both the Markdown and the CSV**, enforced by
   test. Synthetic fixtures escalate it to `SYNTHETIC FIXTURES — NOT A BENCHMARK`.
2. Anything not measured prints as `unavailable` **with its reason**. A column
   that is sometimes a measurement and sometimes a stand-in is worse than a
   column with gaps.
3. With few positives, `ceil(0.95 × n)` rounds to `n`, so "FPR @ 95% TPR" is
   really measured at full recall. The table says so per row rather than
   looking better than it is.

---

## Design notes

**The action space is the vocabulary.** A planner emits one of ten typed
actions — never a shell command, never a path. Anything else is a schema
violation counted in the tool-call-validity metric, not retried into existence.

**The sandbox decides where.** Every path a tool receives is resolved through a
workspace root; symlinks are followed, so a link out of the workspace is an
escape. The external repos and MSA caches are *read roots*: writing to them is
refused by construction, which is why derived fragments go to a workspace-owned
cache that `af3 --msa-from` recognises.

**The scheduler is shared infrastructure.** There is no polling loop anywhere.
Job state is read from the pipeline's own files wherever possible; the scheduler
is reached only through a rate limiter whose interval comes from the cluster
config, and when a caller asks too soon it is handed the cached answer and the
time remaining rather than being made to sleep.

**Trajectories record prompts by hash.** Enough to prove two runs saw the same
prompt, which is what an ablation needs, without copying sequences and paths
into a log that gets passed around. `log_prompts` opts in for local debugging.

**No default LLM provider.** `--provider` is required, so an unconfigured run
cannot silently bill a backend nobody chose. Keys are read from the environment,
never logged, never written to a trajectory. Use a key provisioned by your
institution or organization where that is the applicable policy.

---

## Repository layout

```
src/cofold_agent/
  types · errors · paths · runmode · config     typed core and the path sandbox
  msa/        a3m · rowalign · af3_compat · taxonomy · stats
  structure/  mmCIF reading, Cβ/Gly handling, AF3 token mapping
  scoring/    confidences · ipsae · lis · physics · dockq · aggregate
  slurm/      rate-limited poller · failure classification
  tools/      the eight registered tools
  agents/     actions · gates · budget · machine · roles · trajectory
  llm/        base · mock · anthropic · gemini · openai
  evaluation/ manifest · conditions · harness · metrics · report · fetch
  cli.py · mcp/server.py
prompts/      biophysics_playbook.md + the three role prompts
eval/         manifest.yaml · fixtures/ (synthetic) · references/ (fetched)
docs/         upstream-patches.md
```

## Licence

MIT — see [LICENSE](LICENSE). AlphaFold 3 model weights and outputs carry their
own terms from Google DeepMind; this project neither redistributes nor
relicenses them. See [CITATIONS.md](CITATIONS.md) for the methods this builds on
— if you publish results produced with this, cite them, not this.
