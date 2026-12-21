"""``score_complex_interface`` — multi-metric, false-positive-resistant scoring.

The whole point is that no single number decides. ipTM can rise while an
interface disappears; ipSAE can look good in one direction and not the other;
PAE can be confident about chains that never touch. So every pair gets the
predictor's own numbers, ipSAE in both directions, the LIS family including the
contact-restricted cLIS, and direct physical measurement — and anything that
could not be computed is named, never left as a bare ``None`` for a gate to
misread as a low score.

Ligand and modified-residue tokens are mapped correctly (AF3 emits one token per
atom for them), so a protein+ligand complex is scored rather than crashing. For
a pair where either side is non-polymer, ipSAE's length-dependent ``d0`` does
not mean what it means for residues — IPSAE2 applies a fixed ``d0`` and no PAE
cutoff there — so that pair's ipSAE is reported unavailable rather than computed
under the wrong rule.
"""

from __future__ import annotations

import itertools
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..errors import CofoldError, InvalidInputError
from ..scoring.aggregate import (
    GlobalScores,
    PairScores,
    QualityFlag,
    ScoreProvenance,
    ScoreReport,
    resolve_cutoffs,
)
from ..scoring.confidences import read_confidences, read_summary
from ..scoring.consensus import contact_persistence
from ..scoring.dockq import compute_dockq, dockq_available
from ..scoring.ipsae import DEFAULT_MIN_D0, compute_ipsae
from ..scoring.lis import DEFAULT_CONTACT_ANGSTROM, DEFAULT_LIS_CUTOFF, compute_lis
from ..scoring.physics import DEFAULT_SASA_POINTS, contact_map, interface_physics
from ..structure.cif import parse_cif
from ..types import Predictor
from . import ToolContext, register

TINY_INTERFACE_A2 = 200.0
"""Below this buried area an "interface" is too small to carry a complex."""
LARGE_ASYMMETRY = 0.3


class ScoreIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    structure: Path
    confidences: Path | None = None
    summary: Path | None = None
    chain_pairs: tuple[tuple[str, str], ...] | None = None
    """``None`` scores every pair."""
    reference: Path | None = None
    chain_map: dict[str, str] | None = None
    residue_maps: dict[str, list[int]] | None = None
    """From ``cache_and_slice_features``: report interface residues in parent numbering."""
    models: tuple[Path, ...] = ()
    """Further structures of the same complex, for cross-model contact persistence.

    One model per seed, not per sample: five samples from one seed are not five
    independent observations. Empty leaves the metric unavailable rather than
    reporting the 1.0 a single model would trivially give.
    """

    predictor: Predictor = "af3"
    pae_cutoff: float | None = None
    dist_cutoff: float | None = None
    protein_min_d0: float = Field(default=DEFAULT_MIN_D0, gt=0)
    lis_cutoff: float = Field(default=DEFAULT_LIS_CUTOFF, gt=0)
    contact_angstrom: float = Field(default=DEFAULT_CONTACT_ANGSTROM, gt=0)
    interface_plddt_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    """pLDDT at or above which an interface residue counts as confidently placed."""

    heavy_contact_angstrom: float = Field(default=5.0, gt=0)
    """Heavy-atom distance defining an atomic contact.

    Independent of `dist_cutoff`, which parameterises ipSAE. 5 A is the usual
    heavy-atom contact definition; `contact_angstrom` (8 A on Cb) is the
    separate, residue-level definition the LIS family uses."""
    compute_physics: bool = True
    sasa_points: int = Field(default=DEFAULT_SASA_POINTS, ge=1)
    max_physics_atoms: int = Field(default=20000, ge=1)
    max_pairs: int = Field(default=64, ge=1)


@register(
    "score_complex_interface",
    ScoreIn,
    ScoreReport,
    "Score every chain-pair interface with ipSAE (both directions), LIS/cLIS/iLIS "
    "with cLIA, physical interface measurement, and DockQ against a reference when "
    "one is given and upstream DockQ is installed.",
)
def score_complex_interface(payload: ScoreIn, context: ToolContext) -> ScoreReport:
    structure_path = context.workspace.resolve_readable(payload.structure)
    structure = parse_cif(structure_path)

    pae_cutoff, dist_cutoff, cutoff_source = resolve_cutoffs(
        payload.predictor, payload.pae_cutoff, payload.dist_cutoff
    )

    report_unavailable: list[str] = []
    confidences = None
    if payload.confidences is not None:
        confidences = read_confidences(context.workspace.resolve_readable(payload.confidences))
    else:
        report_unavailable.append(
            "ipsae, lis, clis, ilis: no confidences file given, so there is no PAE matrix"
        )

    summary = None
    if payload.summary is not None:
        summary = read_summary(context.workspace.resolve_readable(payload.summary))

    reference_path = None
    if payload.reference is not None:
        reference_path = context.workspace.resolve_readable(payload.reference)

    chains = list(confidences.chains) if confidences else list(structure.chains)
    pairs = payload.chain_pairs or tuple(itertools.combinations(chains, 2))
    if len(pairs) > payload.max_pairs:
        report_unavailable.append(
            f"only the first {payload.max_pairs} of {len(pairs)} chain pairs were scored; "
            f"raise max_pairs or name chain_pairs explicitly"
        )
        pairs = tuple(pairs)[: payload.max_pairs]

    chain_order = list(confidences.chains) if confidences else list(structure.chains)
    token_atoms = None
    if confidences is not None:
        token_atoms = structure.map_tokens(confidences.token_chain_ids, confidences.token_res_ids)

    model_structures = []
    model_unavailable = ""
    for candidate in payload.models:
        try:
            model_structures.append(parse_cif(context.workspace.resolve_readable(candidate)))
        except CofoldError as exc:
            model_unavailable = f"contact_persistence: {exc.message}"
            model_structures = []
            break

    dockq_ok, dockq_impl = dockq_available()
    scored: list[PairScores] = []
    for chain_a, chain_b in pairs:
        scored.append(
            _score_pair(
                payload=payload,
                structure=structure,
                confidences=confidences,
                summary=summary,
                chain_order=chain_order,
                chain_a=str(chain_a),
                chain_b=str(chain_b),
                pae_cutoff=pae_cutoff,
                dist_cutoff=dist_cutoff,
                reference=reference_path,
                token_atoms=token_atoms,
                model_structures=model_structures,
                model_unavailable=model_unavailable,
            )
        )

    global_scores = GlobalScores(
        ptm=summary.ptm if summary else None,
        iptm=summary.iptm if summary else None,
        ranking_score=summary.ranking_score if summary else None,
        has_clash=summary.has_clash if summary else None,
        fraction_disordered=summary.fraction_disordered if summary else None,
        mean_plddt=confidences.mean_plddt() if confidences else None,
        n_chains=len(structure.chains),
        n_tokens=confidences.n_tokens if confidences else 0,
    )

    provenance = ScoreProvenance(
        predictor=payload.predictor,
        pae_cutoff=pae_cutoff,
        dist_cutoff=dist_cutoff,
        protein_min_d0=payload.protein_min_d0,
        lis_cutoff=payload.lis_cutoff,
        contact_angstrom=payload.contact_angstrom,
        interface_plddt_threshold=payload.interface_plddt_threshold,
        cutoff_source=cutoff_source,
        sasa_points=payload.sasa_points if payload.compute_physics else None,
        implementations={
            "ipsae": "cofold-agent",
            "lis": "cofold-agent",
            "physics": "cofold-agent (Shrake-Rupley)",
            "dockq": dockq_impl or "unavailable",
        },
        cross_checked={
            "ipsae": "not cross-checked in this run",
            "lis": "not cross-checked in this run",
            "dockq": dockq_impl or "not available",
        },
        structure_source=str(structure_path),
        confidences_source=str(confidences.source) if confidences else None,
    )

    return ScoreReport(
        global_scores=global_scores,
        pairs=tuple(scored),
        flags=tuple(dict.fromkeys(flag for pair in scored for flag in pair.flags)),
        provenance=provenance,
        unavailable=tuple(report_unavailable),
    )


def _remap(residue_ids: list[int], mapping: list[int] | None) -> list[int]:
    """Translate fragment numbering back to the parent chain's numbering."""
    if not mapping:
        return residue_ids
    out = []
    for residue_id in residue_ids:
        index = residue_id - 1
        out.append(mapping[index] if 0 <= index < len(mapping) else residue_id)
    return out


def _score_pair(
    *,
    payload: ScoreIn,
    structure,
    confidences,
    summary,
    chain_order: list[str],
    chain_a: str,
    chain_b: str,
    pae_cutoff: float,
    dist_cutoff: float,
    model_structures=(),
    model_unavailable: str = "",
    reference: Path | None,
    token_atoms,
) -> PairScores:
    unavailable: list[str] = []
    flags: list[QualityFlag] = []
    values: dict = {"chains": (chain_a, chain_b)}

    if summary is not None and chain_a in chain_order and chain_b in chain_order:
        first, second = chain_order.index(chain_a), chain_order.index(chain_b)
        values["iptm"] = summary.pair_iptm(first, second)
        values["pae_min"] = summary.pair_pae_min(first, second)

    residues_a = structure.residues_of(chain_a)
    residues_b = structure.residues_of(chain_b)
    polymer_pair = all(r.is_polymer for r in residues_a) and all(r.is_polymer for r in residues_b)

    # ---- contact map, shared by cLIS and the interface residue lists
    contacts = None
    kept_a: list = []
    kept_b: list = []
    if residues_a and residues_b:
        contacts, kept_a, kept_b, dropped = contact_map(
            structure, residues_a, residues_b, cutoff=payload.contact_angstrom
        )
        if dropped:
            flags.append(QualityFlag.MISSING_CONTACT_GEOMETRY)
            unavailable.append(
                f"{len(dropped)} residue(s) had neither CB nor CA and are absent from the "
                f"contact map"
            )

    # ---- ipSAE and the LIS family need the PAE matrix
    if confidences is not None:
        if not polymer_pair:
            unavailable.append(
                "ipsae: this pair includes non-polymer tokens, where AF3 emits one token "
                "per atom and IPSAE2 applies a fixed d0 with no PAE cutoff. That rule is "
                "not implemented here, so no ipSAE is reported rather than one computed "
                "under the residue rule."
            )
        else:
            pair = compute_ipsae(
                confidences.pae,
                confidences.token_chain_ids,
                chain_a,
                chain_b,
                pae_cutoff=pae_cutoff,
                min_d0=payload.protein_min_d0,
            )
            values.update(
                ipsae=round(pair.max, 6),
                ipsae_forward=round(pair.forward.ipsae, 6),
                ipsae_reverse=round(pair.reverse.ipsae, 6),
                ipsae_asymmetry=round(pair.asymmetry, 6),
                ipsae_d0chn=round(pair.max_d0chn, 6),
                d0_res=round(pair.forward.d0_res, 4),
                d0_chn=round(pair.forward.d0_chn, 4),
                n0_res=pair.forward.n0_res,
                n_pae_filtered=pair.n_pairs_passing,
            )
            if pair.asymmetry >= LARGE_ASYMMETRY:
                flags.append(QualityFlag.LARGE_DIRECTIONAL_ASYMMETRY)

        token_contacts = _token_contact_map(
            structure, confidences, token_atoms, chain_a, chain_b, payload.contact_angstrom
        )
        lis = compute_lis(
            confidences.pae,
            confidences.token_chain_ids,
            chain_a,
            chain_b,
            contact_map=token_contacts,
            pae_cutoff=payload.lis_cutoff,
            contact_angstrom=payload.contact_angstrom,
        )
        values.update(lis=round(lis.lis, 6), lia=lis.lia)
        if lis.contacts_available:
            values.update(clis=round(lis.clis, 6), ilis=round(lis.ilis, 6), clia=lis.clia)
            if lis.confident_but_not_touching:
                flags.append(QualityFlag.NO_PHYSICAL_CONTACT)
        else:
            unavailable.append(
                "clis, ilis, clia: no contact geometry for these chains, so the "
                "contact-restricted scores were not computed"
            )

    # ---- direct physical measurement
    if payload.compute_physics:
        physics = interface_physics(
            structure,
            chain_a,
            chain_b,
            contact_angstrom=payload.heavy_contact_angstrom,
            sasa_points=payload.sasa_points,
            max_atoms=payload.max_physics_atoms,
            compute_sasa=True,
        )
        values.update(
            buried_area_A2=physics.buried_area_A2,
            interface_area_A2=physics.interface_area_A2,
            n_contacts=physics.n_contacts,
            n_clashes=physics.n_clashes,
            n_polar_contacts=physics.n_polar_contacts,
            n_disulfides=physics.n_disulfides,
        )
        unavailable.extend(physics.unavailable)
        if physics.n_clashes > 0:
            flags.append(QualityFlag.CLASHING)
        if physics.n_contacts == 0:
            flags.append(QualityFlag.NO_PHYSICAL_CONTACT)
        elif 0 < physics.buried_area_A2 < TINY_INTERFACE_A2:
            flags.append(QualityFlag.TINY_INTERFACE)
    else:
        unavailable.append(
            "buried_area_A2, n_contacts, n_clashes: physics was switched off for this call"
        )

    # ---- interface residues, in parent numbering when a map was supplied
    if contacts is not None and contacts.size:
        mask_a = contacts.any(axis=1)
        mask_b = contacts.any(axis=0)
        ids_a = [kept_a[i].res_id for i in range(len(kept_a)) if mask_a[i]]
        ids_b = [kept_b[j].res_id for j in range(len(kept_b)) if mask_b[j]]
        maps = payload.residue_maps or {}
        values["interface_residues"] = {
            chain_a: _remap(ids_a, maps.get(chain_a)),
            chain_b: _remap(ids_b, maps.get(chain_b)),
        }

        # The confidently placed subset, which is what the over-cropping gate
        # measures a later crop against.
        plddts = structure.residue_plddts(
            [kept_a[i] for i in range(len(kept_a)) if mask_a[i]]
            + [kept_b[j] for j in range(len(kept_b)) if mask_b[j]]
        )
        confident: dict[str, list[int]] = {chain_a: [], chain_b: []}
        for (chain, residue_id), value in plddts.items():
            if chain in confident and value >= payload.interface_plddt_threshold:
                confident[chain].append(residue_id)
        values["high_plddt_interface_residues"] = {
            chain_a: _remap(sorted(confident[chain_a]), maps.get(chain_a)),
            chain_b: _remap(sorted(confident[chain_b]), maps.get(chain_b)),
        }
        if plddts:
            values["mean_interface_plddt"] = round(sum(plddts.values()) / len(plddts), 2)

    if (
        values.get("n_contacts")
        and values.get("ilis") is not None
        and values["ilis"] > 0
        and QualityFlag.CLASHING not in flags
    ):
        flags.append(QualityFlag.CONFIDENT_AND_CONTACTING)

    # `interface_physics` already explains this when it runs; only add the note
    # here if physics was skipped, so the reason appears exactly once.
    if not any(reason.startswith("n_hbonds") for reason in unavailable):
        unavailable.append(
            "n_hbonds: not computed; hydrogen bonds need donor-H-acceptor geometry "
            "and AF3 writes no hydrogens"
        )

    if reference is not None:
        result = compute_dockq(structure.source, reference, chain_map=payload.chain_map)
        if result.available:
            values.update(
                dockq=result.dockq, irmsd=result.irmsd, lrmsd=result.lrmsd, fnat=result.fnat
            )
        else:
            unavailable.append(f"dockq, irmsd, lrmsd, fnat: {result.reason}")

    # Cross-model agreement about which residues touch which. Measured, never
    # gated on here: changing an acceptance rule is a separate decision.
    if model_unavailable:
        unavailable.append(model_unavailable)
    elif model_structures:
        agreement = contact_persistence(
            list(model_structures), chain_a, chain_b, cutoff=payload.contact_angstrom
        )
        if agreement.available:
            values.update(
                contact_persistence=round(agreement.persistence, 6),
                n_persistent_contacts=agreement.n_core_contacts,
                n_union_contacts=agreement.n_unique_contacts,
            )
        else:
            unavailable.append(f"contact_persistence: {agreement.reason}")
    else:
        unavailable.append(
            "contact_persistence: no further models were given, and one model "
            "would score 1.0 by construction"
        )

    return PairScores(**values, flags=tuple(dict.fromkeys(flags)), unavailable=tuple(unavailable))


def _token_contact_map(
    structure, confidences, token_atoms, chain_a: str, chain_b: str, cutoff: float
):
    """Token-level Cβ contact map for the LIS family.

    Built from the token-to-atom mapping so ligand tokens, which are per-atom,
    line up with the PAE matrix rather than with residues.
    """
    import numpy as np  # noqa: PLC0415

    if token_atoms is None:
        return None
    chains = np.asarray(confidences.token_chain_ids, dtype=object)
    index_a = np.flatnonzero(chains == chain_a)
    index_b = np.flatnonzero(chains == chain_b)
    if index_a.size == 0 or index_b.size == 0:
        raise InvalidInputError(
            f"chain {chain_a if index_a.size == 0 else chain_b!r} has no tokens"
        )

    atoms_a = token_atoms[index_a]
    atoms_b = token_atoms[index_b]
    contacts = np.zeros((len(index_a), len(index_b)), dtype=bool)
    valid_a = atoms_a >= 0
    valid_b = atoms_b >= 0
    if not valid_a.any() or not valid_b.any():
        return contacts

    coords_a = structure.coords[atoms_a[valid_a]]
    coords_b = structure.coords[atoms_b[valid_b]]
    deltas = coords_a[:, None, :] - coords_b[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=2))
    block = distances < cutoff  # strict, as AFM-LIS
    contacts[np.ix_(valid_a, valid_b)] = block
    return contacts
