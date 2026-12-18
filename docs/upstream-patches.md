# Upstream changes that would help

Both external repos are read-only to this project. Where a change there would
be cleaner than working around it here, it is written up below rather than
applied, so the proposal exists without anyone's checkout being modified.

## `alphafold3-from-fasta`: pass flags through to `run_alphafold.py`

**What.** An `--af3-flag KEY=VALUE` (repeatable) on `af3 run`, forwarded
verbatim by `jobs/gpu_job.sh` to `run_alphafold.py`.

**Why.** AF3's `--resolve_msa_overlaps` defaults to `True`, and its own docs
(`docs/input.md`) say to set it to `false` when supplying a hand-paired MSA
through `unpairedMsa`. With `pairedMsa: ""` AF3 still builds a paired block
holding the query, then `deduplicate_unpaired_sequences` drops every unpaired
row matching it — per chain. Drop a row from one chain and not another and
every row below shifts, so the crafted pairing decays into noise.

`jobs/gpu_job.sh` invokes `run_alphafold.py` with a fixed argument list, and
`af3` exposes no way to add to it, so a caller supplying a custom MSA cannot
set the flag the documentation tells them to set.

**How cofold-agent copes meanwhile.** `msa/rowalign.py` guarantees the query
appears exactly once, at row 0, in every chain's alignment, compared the way AF3
compares rows (match-column projections through its residue-id map, where
`B`/`D`, `Z`/`E`, `U`/`C` and `J`/`O`/`X` collapse). AF3's deduplication then
finds exactly one match per chain, removes it uniformly, and the pairing
survives. The flag is unnecessary — but the invariant has to be re-established
by every tool that writes an MSA, where one flag would settle it centrally.

`run_af3_job` accepts `extra_af3_flags` and refuses it with a typed
`NOT_IMPLEMENTED` error, so the need is visible in the schema rather than
silently absent.

## `OrthoPairMSA`: state the MSA slot, and check row alignment

**What.** Two small additions to `generate_paired_msa.sh` / `generate_inputs.py`:

1. A comment or flag recording *why* the curated alignment goes in
   `unpairedMsa` with `pairedMsa: ""`. It is the right choice — AF3's docs
   recommend hand-pairing through `unpairedMsa` because pairing is by row index
   and that gives exact control, while `pairedMsa` relies on name-matching
   heuristics — but nothing in the repo says so, and it reads like an oversight.

2. A check that the emitted chains have equal depth and that no hit duplicates
   its chain's query. Both are required for the row ordering to survive AF3, and
   neither is currently verified.

**Why.** The pairing is the whole product. A silent off-by-one in row order
produces a plausible-looking prediction built on mismatched species.
