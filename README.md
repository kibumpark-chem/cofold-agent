# cofold-agent

Evaluation-driven multi-agent system for diagnosing, executing, steering and **verifying**
protein-complex structure predictions.

> **Status: under construction.** Phases 0 and 1a of [`PLAN.md`](PLAN.md) are implemented.
> The tool layer, orchestration and evaluation harness are not yet. This README will carry a
> benchmark table only once one has actually been produced from a real run — see
> [Benchmarks](#benchmarks).

## What it is

AlphaFold 3 fails on complexes in characteristic, diagnosable ways — paralog noise in paired
MSAs, single-basin collapse, disordered-tail interference, steric clashes — and its headline
score, ipTM, is easy to Goodhart: crop a complex far enough and ipTM rises while the interface
disappears. `cofold-agent` wraps a co-folding pipeline in

1. a **deterministic, schema-validated tool layer** — every tool returns a typed `ToolResult`,
   never a free-form string, with an offline replay mode so tests need no GPU or scheduler;
2. a **typed state machine** with Planner / Executor / Verifier roles, where the
   accept-or-retry *decision* is made by code, not by a language model; and
3. an **ablation harness** measuring whether the agent layer actually beats single-shot
   AlphaFold 3 and a plain heuristic script, with false-positive controls.

It builds on two external projects, both used **read-only and never modified**:
`alphafold3-from-fasta` for submission, GPU tiering and monomer MSA caching, and
[`OrthoPairMSA`](https://github.com/kibumpark-chem/OrthoPairMSA) for phylogeny-aware
species-paired MSA curation.

## Install

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest
```

The suite passes with no GPU, no scheduler, no network and none of the optional scientific
dependencies installed. That is a deliberate property, not a coincidence.

Optional extras: `anthropic`, `gemini`, `openai`, `mcp`, `eval`, `dev`.

## Configure your cluster

Nothing site-specific lives in the code. Copy the example and edit it:

```bash
cp configs/cluster.example.toml cofold.cluster.toml   # gitignored
export COFOLD_CLUSTER_CONFIG=$PWD/cofold.cluster.toml
```

It names the two repo checkouts, your workspace, an optional shared monomer MSA cache, and
`scheduler.min_poll_interval_s` (default 60 s; raise it to whatever your site's
shared-infrastructure policy requires — some ask for 180 s).

**GPU tiers are not configured there.** They are read at runtime from the
`alphafold3-from-fasta` site `.ini` that the config points at, so that file stays the single
source of truth and no tier name, partition or token limit is ever hardcoded here.

## API keys

The agent layer requires `--provider {anthropic,gemini,openai}` explicitly — there is no
default, so an unconfigured run can never silently bill a backend. Keys are read from the
environment and are never logged or written to a trajectory. Where your institution or
organization provides keys, use one of those rather than a personal account.

## Benchmarks

None yet. No number in this README is written by hand; the comparison table is generated from
a real evaluation run or is absent. Offline replay runs are stamped
`OFFLINE REPLAY — NOT A BENCHMARK` and cannot be presented as results.

## Licence

MIT — see [LICENSE](LICENSE). AlphaFold 3 model weights and outputs carry their own terms from
Google DeepMind; this project neither redistributes nor relicenses them.
