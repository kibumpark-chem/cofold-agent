# Proposed upstream improvements

Both external repositories are read-only to this project. Where a change there
would be cleaner than working around it here, it is written up below rather than
applied, so the proposal exists without anyone's checkout being modified.

Neither of these is a bug report. Both repositories do what they say; these are
places where a small addition would remove a sharp edge that `cofold-agent`
currently has to defend against on every call.

---

## 1 · `alphafold3-from-fasta`: pass flags through to `run_alphafold.py`

**Proposal.** A repeatable `--af3-flag KEY=VALUE` on `af3 run`, forwarded
verbatim by `jobs/gpu_job.sh` to `run_alphafold.py`.

**Why.** AlphaFold 3's `--resolve_msa_overlaps` defaults to `True`
(`run_alphafold.py`), and AF3's own documentation says to set it to `false` when
supplying a hand-paired MSA through `unpairedMsa` (`docs/input.md`). The reason
is specific: with `pairedMsa: ""` AF3 still builds a paired block containing the
query, and then `model/msa_pairing.py::deduplicate_unpaired_sequences` drops
every unpaired row matching it — **per chain**. Drop a row from one chain and not
another and every row below it shifts, so a carefully constructed pairing decays
into noise with no error and no warning.

`jobs/gpu_job.sh` invokes `run_alphafold.py` with a fixed argument list
(`--json_path --model_dir --output_dir --norun_data_pipeline
--num_diffusion_samples --jax_compilation_cache_dir`) and `af3` exposes no way to
add to it. So a user following AF3's documentation for custom MSAs cannot set
the flag that documentation tells them to set.

**What cofold-agent does instead.** `msa/rowalign.py` establishes a provable
invariant: the query appears exactly once, at row 0, in every chain's alignment,
compared the way AF3 itself compares rows. AF3's deduplication then finds exactly
one match per chain, removes it uniformly, and the pairing survives the stock
pipeline. The flag becomes unnecessary.

That comparison is subtler than it sounds, which is the second half of the
argument for fixing this upstream. AF3's `data/msa_features.py` maps residue
letters to numeric ids before hashing, and several letters share one:

| Collapses to | Letters |
|---|---|
| `D` (Asx) | `B` |
| `E` (Glx) | `Z` |
| `C` | `U` (selenocysteine) |
| `X` (unknown) | `J`, `O` |
| unknown nucleotide | every non-`ACGU` / non-`ACGT` letter |

Insertions are excluded entirely — they become deletion counts, not columns. So
two rows differing only at a `B`/`D` position, or only in their lowercase
insertions, are **the same row** to AF3. A naive byte comparison misses both
cases. `cofold-agent` mirrors those maps in `msa/af3_compat.py`, with a test that
re-derives them from an installed AlphaFold 3 so the copy cannot drift silently.

**Cost of not fixing it.** Every tool that writes an MSA has to re-establish the
invariant independently. One flag would settle it centrally.

**Status here.** `run_af3_job` accepts `extra_af3_flags` and refuses it with a
typed `NOT_IMPLEMENTED` error naming this document, so the need is visible in the
schema rather than silently absent.

---

## 1b · `alphafold3-from-fasta`: let a caller exclude a node

`sbatch --exclude=NODE` has no route through `af3`. That matters because a
single bad node is not a rare event and Slurm will keep scheduling onto it:
nine consecutive GPU jobs of ours landed on one GPU host and every one died in
under twenty seconds with

```
XlaRuntimeError: INTERNAL: no supported devices found for platform CUDA
unable to create StreamExecutor for CUDA:0: CUDA_ERROR_UNKNOWN
```

The node reported four healthy GPUs and an available state throughout, so
nothing in Slurm's own view marked it as unusable. The only remedies open to a
caller were to change tier — which changes the partition, the token ceiling and
the QOS job limit all at once — or to wait for an administrator to drain it.

A per-tier `extra_sbatch` already exists in the site config, so the smallest
change is a CLI passthrough that appends to it, e.g.

```
af3 run.json --gpu full --sbatch-extra "--exclude=NODENAME"
```

This is deliberately *not* worked around in cofold-agent. Threading an
`--exclude` through the tool layer would put scheduler-topology detail into a
scientific API, and the knob belongs with the thing that owns submission.

---

## 2 · `OrthoPairMSA`: state the MSA slot, and check the row-alignment invariant

Two small additions to `generate_paired_msa.sh` / `generate_inputs.py`.

### 2a · Record *why* the curated alignment goes in `unpairedMsa`

The script writes the species-paired alignment into AF3's `unpairedMsa` field
with `pairedMsa: ""`. **This is correct**, and it reads like an oversight.

It is correct because AF3 pairs chains *by row index*:
`model/merging_features.py::merge_msa_features` pads each chain's unpaired MSA
along axis 0 to the deepest chain and concatenates along axis 1, so row *i* of
chain A occupies the same MSA row as row *i* of chain B. A correctly ordered
`unpairedMsa` therefore *is* exact pairing. AF3's docs recommend precisely this
over `pairedMsa`, whose pairing relies on UniProt name-matching heuristics.

A one-line comment saying so would stop the next reader "fixing" it.

### 2b · Assert the invariant before writing the config

The pairing is the product. Two properties have to hold for the row ordering to
survive AF3, and neither is currently checked:

1. **Equal depth across chains.** Otherwise row *k* does not mean the same thing
   in each.
2. **No hit row matching its chain's query**, compared on the match-column
   projection *through AF3's residue-id map* (see the table above) — not on raw
   a3m text. Any such row is removed by AF3's deduplication from that chain
   alone, shifting every row below it.

A dozen lines before `generate_inputs.py` writes its config would catch both. The
failure mode they prevent is the worst kind: a plausible-looking prediction built
on mismatched species, with nothing in the output indicating anything went wrong.

A reference implementation is `verify_row_alignment` in
`src/cofold_agent/msa/rowalign.py`, together with `canonical_projection` in
`src/cofold_agent/msa/af3_compat.py`.

### 2c · Smaller notes

- `mafft`, `cd-hit` and `perl` must be on `PATH`, and `ete3`'s NCBI taxonomy
  database needs a one-time build. A dependency check at startup would turn a
  mid-pipeline failure into an immediate, actionable message.
- AF3 crops the merged MSA to `msa_crop_size` (16384), keeping the *first* rows
  of each chain, so a very deep curated alignment can lose its tail silently.
  Reporting the emitted depth would make that visible.
