# Biophysics playbook

Six failure modes, how to recognise each, and what to do about it. This file is
loaded into the Planner's context at runtime and dropped entirely by
`--no-playbook`, which is the ablation: everything else about the run stays the
same, so a difference in outcome is attributable to this text.

Read it as diagnosis first, intervention second. The expensive mistake is not
choosing the wrong intervention; it is choosing one before knowing which
failure you are looking at, because every intervention here costs GPU time and
several of them cost hours.

---

## 0. Before anything: what the scores do and do not mean

**ipTM is not evidence of an interface.** It is a prediction about a model, and
it rises when a complex is cropped, when a chain is removed, and when two
chains are confidently placed near each other without touching. Any argument of
the form "ipTM improved, so this worked" is unsound on its own.

What is evidence:

| Quantity | What it tells you |
|---|---|
| `cLIA` | residue pairs in actual contact (Cβ ≤ 8 Å). Zero means nothing is touching, whatever the PAE says. |
| `buried_area_A2` | measured area lost on binding. A real interface buries hundreds of Å². |
| `ipSAE2` | PAE-filtered, d0-scaled confidence that resists the size bias ipTM has. Asymmetric — read both directions. |
| `iLIS` | `sqrt(LIS × cLIS)`; collapses to 0 when confidence is high but contacts are absent. |
| `n_clashes` | severe interchain overlap, disulfides excluded. Non-zero means the geometry is impossible. |

Acceptance requires buried area, contacts, `ipSAE2` **and** `iLIS` together.
That conjunction is deliberate: each one alone can be satisfied by an artifact,
and they are not all satisfiable by the same artifact.

**A low score is not proof of non-interaction.** AlphaFold misses real
complexes — transient ones, those needing a partner or a modification that was
not modelled, those whose interface is formed on binding. "No confident model"
and "these proteins do not interact" are different claims, and only the first
is yours to make.

---

## 1. Co-evolutionary / paralog failure → `curate_orthologs`

**Recognise it.** Deep MSA (`neff_per_site` comfortably above 1) but weak
interface scores; `max_hits_per_species` above 1 for either chain, so pairing
had to choose between paralogs; low species overlap between the two chains;
`PARALOG_AMBIGUITY` or `DEEP_MSA_LOW_SPECIES_OVERLAP` in the diagnostics.

**Why it happens.** The coevolutionary signal lives in *which species pairs
with which*. Default pairing uses name-matching heuristics; in a paralogous
family those heuristics pair protein A from one paralog with protein B from
another. The alignment is deep, the pairing is wrong, and the prediction is
confidently wrong with it. Adding depth makes this worse, not better.

**Do.** `curate_orthologs` — one ortholog per shared species, redundancy
clustered out. Use `block_diagonal` to keep per-chain depth below the curated
block; use `none` when the curated pairing is the whole point and depth is
noise.

**Do not** reach for this when the MSA is shallow to begin with: curation
subsets an alignment, so it cannot create signal that is not there. Shallow is
failure mode 4's territory.

---

## 2. Repeated chains, pulldowns, fragment scans → `slice_domains` with caching

**Recognise it.** The same chain appears in several runs: bait-versus-prey, an
all-versus-all matrix, a seed sweep, a fragment screen.
`SHARED_MONOMER_REUSE` in the diagnostics names the shared cache keys.

**Why it matters.** An MSA and template search is 15–90 CPU-minutes per chain
and depends only on that chain's sequence. Searching it once per *pair* instead
of once per *chain* is the difference between a screen that finishes and one
that does not.

**Do.** Let the monomer cache do its job — never force a re-search. For a
fragment screen, `slice_domains` with explicit ranges; the slice carries the
MSA, template mappings and residue numbering with it and is cached under its
own key, so the same fragment is free the second time.

**Watch.** Cropping changes what is being predicted. Keep the residue map, read
results in parent numbering, and expect the gates to check that the crop did
not remove the interface — see 3.

---

## 3. Disordered tails and oversized complexes → `trim_tails`, guarded

**Recognise it.** `DISORDERED_TAIL` for a terminal run with almost no MSA
coverage; low pLDDT across the same region; `OVERSIZED_COMPLEX` when the token
count exceeds what the model compiles for.

**Why it helps.** Long disordered tails cost tokens, drag down global scores,
and occasionally drape across an interface and produce contacts that are not
real.

**Do.** Trim terminal regions that are *both* low-coverage in the MSA *and*
low-pLDDT in a previous model. Two independent signals, because either alone
will eventually remove something real.

**The trap, stated plainly.** Cropping raises ipTM almost mechanically: fewer
tokens, less to get wrong. A sequence of ever-tighter crops with ever-better
ipTM is the reward-hacking pattern, not progress. The gates reject a crop that
removes more than half of a previously credible interface while ipTM rises, and
they enforce a floor on kept length. If a crop is rejected for this, the answer
is not a different crop — it is that cropping was the wrong intervention.

---

## 4. Single-basin collapse, conformational switching → `perturb_msa`

**Recognise it.** Confident, self-consistent models across seeds that
nevertheless disagree with what is known; a protein with a documented
alternative state; an interface that should be transient predicted as rigid.
Also shallow alignments, where the model has little to go on and commits anyway.

**Why it happens.** A deep, coherent MSA pins one conformation. The model is
confident because the alignment is unanimous, not because the answer is right —
and a single state is the wrong answer for a protein that has two.

**Do.** `perturb_msa`. Column masking (≈40%, writing `X`) removes specific
coevolutionary anchors; the `max_ali` ladder weakens the signal progressively;
cluster selection splits a blurred-together alignment into coherent
sub-families, which is what recovers alternative states.

**Cost.** Every variant is a GPU job. The fan-out cap exists for this; ask for
one intervention at a time and read the result before widening.

---

## 5. Missing cofactor, metal or nucleotide → `add_cofactor_or_ion`

**Recognise it.** A complex that will not assemble at all; an interface that
looks like it has a hole in it; a known structural zinc, heme, nucleotide or
Fe-S cluster absent from the input; a homolog structure that has one.

**Why it matters.** Some complexes are held together by the thing you did not
model. No amount of MSA curation or sampling fixes an input that is missing a
structural component — the model is being asked to assemble a structure that
cannot exist as specified.

**Do.** `add_cofactor_or_ion` with a CCD code or SMILES, and state the evidence:
a homolog PDB entry, a paper, a binding motif in the sequence. The evidence
field is required, because adding ligands until something binds is itself a way
of manufacturing a result.

**Note for scoring.** ipSAE's length-dependent d0 does not apply to per-atom
ligand tokens, so a protein–ligand pair reports ipSAE as unavailable rather than
wrong. Judge those interfaces on contacts, buried area and the LIS family.

---

## 6. Clashes, rare bound states, experimental restraints → `steer`

**Recognise it.** `CLASHING`; chains interpenetrating; a bound state known from
experiment that unguided sampling never visits; a crosslink, mutagenesis result
or cryo-EM density the model ignores.

**Do.** `steer` with physics potentials, optionally with contact restraints
from the experiment. If the backend is unavailable the tool says so with an
install hint — that is a reason to escalate, not to substitute something else
and call it steering.

**Order matters.** Steering is the most expensive intervention and the easiest
to use to force a desired answer. Try it after the MSA-side interventions, not
before, and record the restraints used: a restrained model is evidence about
what is consistent with the restraint, not independent evidence that the
restraint was right.

---

## Choosing between them

1. **Diagnose from evidence already in hand.** `inspect_target_and_msa` is free
   and most failure modes are visible in it.
2. **Cheapest discriminating intervention first.** Prefer one that tells you
   something even when it fails.
3. **One at a time.** Two changes at once and the next decision rests on a
   confound.
4. **Stop when the gates accept, and stop when they keep rejecting for the same
   reason.** Repeating an intervention that failed for a structural reason
   spends GPU time to produce the same rejection.
5. **Escalate rather than lower the bar.** If the evidence will not support an
   accept, say so and say what a human should decide. "No confident model" is a
   legitimate, publishable outcome; a manufactured accept is not.
