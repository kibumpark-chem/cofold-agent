# Citations

Every DOI below was resolved against the Crossref API and every repository
against the GitHub API while writing this file. Where a reference could **not**
be verified that way, it says so rather than carrying a DOI I could not check —
a citation list with one invented identifier in it is worse than one with a gap.

If you are citing this project's *outputs*, cite the upstream methods: this
repository is an orchestration layer, and the science is theirs.

---

## Structure prediction

**AlphaFold 3** — the model everything here orchestrates.
Abramson J. *et al.* (2024) "Accurate structure prediction of biomolecular
interactions with AlphaFold 3." *Nature*.
[10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) ·
[google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3)

> Weights and outputs carry Google DeepMind's own terms. This project neither
> redistributes nor relicenses them.

**AlphaFold-Multimer** — the predecessor whose scoring conventions several of
the metrics below were defined against.
Evans R. *et al.* (2021) "Protein complex prediction with AlphaFold-Multimer."
*bioRxiv*. [10.1101/2021.10.04.463034](https://doi.org/10.1101/2021.10.04.463034)

**Boltz-1** — the steering backend `run_steered_cofold` drives.
Wohlwend J. *et al.* (2024) "Boltz-1: Democratizing Biomolecular Interaction
Modeling." *bioRxiv*.
[10.1101/2024.11.19.624167](https://doi.org/10.1101/2024.11.19.624167) ·
[jwohlwend/boltz](https://github.com/jwohlwend/boltz)

**Boltz-2** — *reference not verified here.* The repository above covers both
versions; I could not resolve a Boltz-2 DOI through Crossref, so no identifier
is asserted. Check the repository for the current citation.

---

## Monomer feature reuse and fragment screens

**AlphaPulldown** — the per-monomer feature-cache idea
`cache_and_slice_features` adopts, and the residue-range chopping convention.
Yu D. *et al.* (2023) "AlphaPulldown — a python package for protein–protein
interaction screens using AlphaFold-Multimer." *Bioinformatics*.
[10.1093/bioinformatics/btac749](https://doi.org/10.1093/bioinformatics/btac749) ·
[KosinskiLab/AlphaPulldown](https://github.com/KosinskiLab/AlphaPulldown)

**AlphaPulldown 2**
Bellinzona G. *et al.* (2024) "Accelerating Protein-Protein Interaction screens
with reduced AlphaFold-Multimer sampling." *bioRxiv*.
[10.1101/2024.06.07.597882](https://doi.org/10.1101/2024.06.07.597882)

---

## Paired-MSA curation

**OrthoPairMSA** — phylogeny-aware species pairing; the adapter in
`tools/orthopair_msa.py` drives it.
[kibumpark-chem/OrthoPairMSA](https://github.com/kibumpark-chem/OrthoPairMSA)

**AF-Cluster** — the sequence-clustering idea behind `perturb_msa`'s
`cluster_select` mode.
Wayment-Steele H.K. *et al.* (2024) "Predicting multiple conformations via
sequence clustering and AlphaFold2." *Nature*.
[10.1038/s41586-023-06832-9](https://doi.org/10.1038/s41586-023-06832-9) ·
[HWaymentSteele/AF_Cluster](https://github.com/HWaymentSteele/AF_Cluster)

---

## Conformational sampling

**AFsample** — MSA perturbation and dropout for multimer sampling.
Wallner B. (2023) "AFsample: improving multimer prediction with AlphaFold using
massive sampling." *Bioinformatics*.
[10.1093/bioinformatics/btad573](https://doi.org/10.1093/bioinformatics/btad573)

**AFsample2** — the masking and subsampling strategy `perturb_msa` implements.
Kalakoti Y. & Wallner B. (2025) "AFsample2 predicts multiple conformations and
ensembles with AlphaFold2." *Communications Biology*.
[10.1038/s42003-025-07791-9](https://doi.org/10.1038/s42003-025-07791-9) ·
preprint [10.1101/2024.05.28.596195](https://doi.org/10.1101/2024.05.28.596195)

**AFsample3** — the AF3-calibrated version, whose ~40% column masking and
`max_ali` ladder are this project's defaults.
[wallnerlab/afsample3](https://github.com/wallnerlab/afsample3) —
*paper reference not verified here.*

---

## Interface scoring

**ipSAE** — the PAE-filtered, d0-scaled interface score reimplemented in
`scoring/ipsae.py`, including the directional asymmetry this project reports.
Dunbrack R.L. Jr. (2025) "Rēs ipSAE loquuntur: What's wrong with AlphaFold's
ipTM score and how to fix it." *bioRxiv*.
[10.1101/2025.02.10.637595](https://doi.org/10.1101/2025.02.10.637595) ·
[DunbrackLab/IPSAE](https://github.com/DunbrackLab/IPSAE)

**IPSAE2** — the current implementation, source of the AF3 defaults used here
(PAE ≤ 10 Å, minimum protein d0 = 2.0 Å since v0.1.13).
[DunbrackLab/IPSAE2](https://github.com/DunbrackLab/IPSAE2)

> `scoring/ipsae.py` is **numerically cross-checked against ipsae2 0.1.13**:
> 400 directional scores agree to 0.000e+00. See `tests/test_upstream_crosscheck.py`.

**LIS / cLIS / iLIS** — the local interaction score and its contact-restricted
form, reimplemented in `scoring/lis.py`.
Kim A.R. *et al.* (2024) "Enhanced Protein-Protein Interaction Discovery via
AlphaFold-Multimer." *bioRxiv*.
[10.1101/2024.02.19.580970](https://doi.org/10.1101/2024.02.19.580970) ·
[flyark/AFM-LIS](https://github.com/flyark/AFM-LIS)

> `scoring/lis.py` is **numerically cross-checked against AFM-LIS's own
> `lis_analysis_colabfold.py`** (clone fetched 2026-12-18): 150 chain pairs
> agree to floating-point epsilon, with no LIA/cLIA count mismatches.

**Contact persistence (`avg_n_models`)** — the mean, over every inter-chain
residue pair seen in any model, of the fraction of models in which it recurs.
Reimplemented in `scoring/consensus.py`.
[anjali-nelliat/AlphaORACLE](https://github.com/anjali-nelliat/AlphaORACLE)
(`src/alphaoracle/utils/analyze_contacts.py`)

> AlphaORACLE is a classifier for true positives in AlphaFold-Multimer screens.
> Only this one structural feature is adopted here; its graph-attention
> embeddings over curated yeast and human interaction networks are prior
> knowledge of the interactome, which would be circular evidence for whether a
> predicted interface is real. `scoring/consensus.py` is **numerically
> cross-checked against AlphaORACLE's own `AvgModelsPDB`** (clone fetched
> 2026-12-20): agreement to 1e-12 on models that disagree, and exactly 1.0 on
> identical models.

**PI-score** — physics-based interface assessment; an optional plug-in.
Malhotra S. *et al.* (2021) "Assessment of protein–protein interfaces in
cryo-EM derived assemblies." *Nature Communications*.
[10.1038/s41467-021-23692-x](https://doi.org/10.1038/s41467-021-23692-x)

**SPOC / Predictomes** — structure- and omics-informed classification of
predicted interactions; an optional plug-in.
Schmid E.W. & Walter J.C. (2024) "Predictomes: A classifier-curated database of
AlphaFold-modeled protein-protein interactions." *bioRxiv*.
[10.1101/2024.04.09.588596](https://doi.org/10.1101/2024.04.09.588596) ·
[walterlab-HMS/SPOC](https://github.com/walterlab-HMS/SPOC)

**AlphaBridge** — interface analysis of predicted complexes; an optional plug-in.
Álvarez-Salmoral D. *et al.* (2024) "AlphaBridge: tools for the analysis of
predicted biomolecular complexes." *bioRxiv*.
[10.1101/2024.10.23.619601](https://doi.org/10.1101/2024.10.23.619601) ·
[PDB-REDO/AlphaBridge](https://github.com/PDB-REDO/AlphaBridge)

**AlphaJudge** — interface evaluation pipeline; an optional plug-in.
[KosinskiLab/AlphaJudge](https://github.com/KosinskiLab/AlphaJudge) —
*paper reference not verified here.*

---

## Ground truth

**DockQ** — the interface quality measure, wrapped rather than reimplemented.
Basu S. & Wallner B. (2016) "DockQ: A Quality Measure for Protein-Protein
Docking Models." *PLOS ONE*.
[10.1371/journal.pone.0161879](https://doi.org/10.1371/journal.pone.0161879)

**DockQ v2** — the current version, including multi-interface support.
Mirabello C. & Wallner B. (2024) "DockQ v2: improved automatic quality measure
for protein multimers, nucleic acids, and small molecules." *Bioinformatics*.
[10.1093/bioinformatics/btae586](https://doi.org/10.1093/bioinformatics/btae586)

> `scoring/dockq.py` wraps **DockQ 2.1.3** and is verified to return its
> numbers unchanged (0.000e+00 on DockQ, iRMSD, LRMSD and fnat).

**TM-score** — the source of the length-dependent `d0` that ipSAE scales by.
Zhang Y. & Skolnick J. (2004) "Scoring function for automated assessment of
protein structure template quality." *Proteins*.
[10.1002/prot.20264](https://doi.org/10.1002/prot.20264)

---

## Steering backends not yet wired up

`run_steered_cofold` registers these by name and reports them as unavailable
with an install hint rather than silently substituting something else:

- **Feynman–Kac particle steering** (`boltz_fk`) — *reference not verified here.*
- **AF3-ReD**, repulsive diffusion sampling (`af3_red`) — *reference not
  verified here.*
- **Restraint-guided AF3 diffusion** (`af3_guided`) — *reference not verified
  here.*

---

## Databases queried by the evaluation manifest

- **UniProt** — every accession in `eval/manifest.yaml` was resolved against the
  UniProt REST API. <https://www.uniprot.org>
- **RCSB PDB** — every reference structure and its chain-to-accession mapping
  was resolved against the RCSB data API. <https://www.rcsb.org>

Structures are downloaded by `cofold eval fetch`; none is committed here.
