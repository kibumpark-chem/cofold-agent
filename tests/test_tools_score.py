"""`score_complex_interface`: the multi-metric verdict and its honesty rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cofold_agent.errors import ErrorCode
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.scoring.aggregate import QualityFlag, resolve_cutoffs
from cofold_agent.tools import ToolContext, run_tool

from .test_structure_physics import HEADER, residue_rows, row

BACKBONE = [
    ("N", "N", (0.0, 0.0, 0.0)),
    ("CA", "C", (1.4, 0.0, 0.0)),
    ("C", "C", (2.4, 1.0, 0.0)),
    ("O", "O", (2.4, 2.2, 0.0)),
]
WITH_CB = [*BACKBONE, ("CB", "C", (1.4, -1.5, 0.0))]


def build_model(tmp_path: Path, gap: float, n_residues: int = 4) -> Path:
    """Two short chains, `gap` Angstrom apart along x."""
    rows: list[str] = []
    serial = 1
    for index in range(n_residues):
        rows += residue_rows(serial, "A", index + 1, "ALA", (0, index * 4.0, 0), WITH_CB)
        serial += len(WITH_CB)
    for index in range(n_residues):
        rows += residue_rows(serial, "B", index + 1, "GLY", (gap, index * 4.0, 0), BACKBONE)
        serial += len(BACKBONE)
    path = tmp_path / f"model_{gap}.cif"
    path.write_text(HEADER + "\n".join(rows) + "\n#\n")
    return path


def build_confidences(tmp_path: Path, cross_pae: float, n_residues: int = 4) -> Path:
    n_tokens = 2 * n_residues
    pae = np.full((n_tokens, n_tokens), 0.5)
    pae[:n_residues, n_residues:] = cross_pae
    pae[n_residues:, :n_residues] = cross_pae
    document = {
        "pae": pae.tolist(),
        "token_chain_ids": ["A"] * n_residues + ["B"] * n_residues,
        "token_res_ids": list(range(1, n_residues + 1)) * 2,
        "atom_chain_ids": ["A"] * (5 * n_residues) + ["B"] * (4 * n_residues),
        "atom_plddts": [80.0] * (9 * n_residues),
    }
    path = tmp_path / f"conf_{cross_pae}.json"
    path.write_text(json.dumps(document))
    return path


def build_summary(tmp_path: Path, iptm: float = 0.9) -> Path:
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps(
            {
                "ptm": 0.8,
                "iptm": iptm,
                "ranking_score": 0.85,
                "has_clash": 0.0,
                "fraction_disordered": 0.05,
                "chain_ptm": [0.8, 0.7],
                "chain_iptm": [iptm, iptm],
                "chain_pair_iptm": [[0.8, iptm], [iptm, 0.7]],
                "chain_pair_pae_min": [[0.5, 1.0], [1.0, 0.5]],
            }
        )
    )
    return path


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = Workspace(tmp_path)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


def score(context: ToolContext, **kwargs):
    return run_tool("score_complex_interface", kwargs, context)


# --------------------------------------------------------------------------- basics
def test_scores_a_touching_confident_interface(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        summary=str(build_summary(tmp_path)),
        sasa_points=200,
    )
    assert result.ok, result.error
    report = result.data
    pair = report.pair("A", "B")

    assert pair is not None
    # Every cross pair sits at PAE 2.0 and d0 floors at 2.0, so each term is
    # 1 / (1 + (2/2)^2) = 0.5 exactly.
    assert pair.ipsae == pytest.approx(0.5)
    assert pair.d0_res == pytest.approx(2.0)
    assert pair.ilis > 0
    assert pair.clia > 0
    assert pair.n_contacts > 0
    assert pair.buried_area_A2 > 0
    assert pair.iptm == pytest.approx(0.9)
    assert QualityFlag.CONFIDENT_AND_CONTACTING in pair.flags
    assert report.global_scores.ptm == pytest.approx(0.8)
    assert report.global_scores.mean_plddt == pytest.approx(80.0)


def test_the_near_miss_is_caught_by_contact_restricted_scores(tmp_path, context):
    # Confident PAE, chains far apart: ipTM and LIS look fine, cLIA is zero and
    # iLIS collapses. This is the false positive the metric exists for.
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=40.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        summary=str(build_summary(tmp_path, iptm=0.92)),
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    assert pair.iptm == pytest.approx(0.92), "ipTM is still high"
    assert pair.lis > 0.5, "and so is LIS"
    assert pair.clia == 0
    assert pair.clis == 0.0
    assert pair.ilis == 0.0
    assert pair.n_contacts == 0
    assert QualityFlag.NO_PHYSICAL_CONTACT in pair.flags
    assert QualityFlag.CONFIDENT_AND_CONTACTING not in pair.flags


def test_scores_are_zero_not_nan_when_nothing_passes(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=40.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=29.0)),
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    for value in (pair.ipsae, pair.lis, pair.ilis):
        assert value == 0.0


def test_directional_ipsae_is_exposed(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    assert pair.ipsae_forward is not None and pair.ipsae_reverse is not None
    assert pair.ipsae == max(pair.ipsae_forward, pair.ipsae_reverse)
    assert pair.ipsae_asymmetry == pytest.approx(abs(pair.ipsae_forward - pair.ipsae_reverse))


# ---------------------------------------------------------------------- honesty rules
def test_hydrogen_bonds_are_never_silently_approximated(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    assert pair.n_hbonds is None
    assert any("n_hbonds" in reason for reason in pair.unavailable)
    assert pair.n_polar_contacts is not None


def test_dockq_without_an_implementation_is_unavailable_not_substituted(tmp_path, context):
    reference = build_model(tmp_path, gap=5.1)
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        reference=str(reference),
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    if pair.dockq is None:
        assert any("dockq" in reason for reason in pair.unavailable)
    else:  # pragma: no cover - only when upstream DockQ is installed
        assert result.data.provenance.implementations["dockq"].startswith("DockQ")


def test_without_a_pae_file_the_pae_scores_are_declared_missing(tmp_path, context):
    result = score(context, structure=str(build_model(tmp_path, gap=5.0)), sasa_points=200)
    assert result.ok, result.error
    pair = result.data.pair("A", "B")
    assert pair.ipsae is None and pair.ilis is None
    assert any("no confidences file" in reason for reason in result.data.unavailable)
    assert pair.n_contacts is not None, "physics is still measured"


def test_physics_can_be_switched_off_and_says_so(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        compute_physics=False,
    )
    pair = result.data.pair("A", "B")
    assert pair.buried_area_A2 is None
    assert any("physics was switched off" in reason for reason in pair.unavailable)


# ------------------------------------------------------------------------- cutoffs
@pytest.mark.parametrize("predictor, expected", [("af3", 10.0), ("boltz", 10.0), ("af2", 15.0)])
def test_predictor_defaults_match_the_published_conventions(predictor, expected):
    pae, dist, source = resolve_cutoffs(predictor, None, None)
    assert pae == dist == expected
    assert source == f"predictor_default:{predictor}"


def test_an_explicit_cutoff_is_recorded_as_explicit():
    pae, dist, source = resolve_cutoffs("af3", 15.0, None)
    assert (pae, dist, source) == (15.0, 10.0, "explicit")


def test_provenance_records_the_resolved_cutoffs(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        predictor="af2",
        sasa_points=200,
    )
    provenance = result.data.provenance
    assert provenance.pae_cutoff == 15.0, "AF2-multimer convention"
    assert provenance.protein_min_d0 == 2.0
    assert provenance.cutoff_source == "predictor_default:af2"
    assert provenance.implementations["ipsae"] == "cofold-agent"
    assert "not cross-checked" in provenance.cross_checked["ipsae"]


def test_a_different_cutoff_changes_the_score(tmp_path, context):
    structure = str(build_model(tmp_path, gap=5.0))
    confidences = str(build_confidences(tmp_path, cross_pae=12.0))
    tight = score(
        context, structure=structure, confidences=confidences, pae_cutoff=10.0, sasa_points=200
    ).data.pair("A", "B")
    loose = score(
        context, structure=structure, confidences=confidences, pae_cutoff=15.0, sasa_points=200
    ).data.pair("A", "B")
    assert tight.ipsae == 0.0, "nothing passes a 10 A cutoff at PAE 12"
    assert loose.ipsae > 0.0


# ------------------------------------------------------------- ligands and residue maps
def test_a_protein_ligand_complex_scores_without_crashing(tmp_path, context):
    rows = []
    serial = 1
    for index in range(3):
        rows += residue_rows(serial, "A", index + 1, "ALA", (0, index * 4.0, 0), WITH_CB)
        serial += len(WITH_CB)
    for index, atom in enumerate(("PA", "O1A", "O2A")):
        rows.append(
            row(
                serial + index,
                "O" if atom.startswith("O") else "P",
                atom,
                "ATP",
                "B",
                1,
                5.0 + index,
                0,
                0,
                group="HETATM",
            )
        )
    model = tmp_path / "lig.cif"
    model.write_text(HEADER + "\n".join(rows) + "\n#\n")

    n_tokens = 6
    pae = np.full((n_tokens, n_tokens), 2.0)
    conf = tmp_path / "lig_conf.json"
    conf.write_text(
        json.dumps(
            {
                "pae": pae.tolist(),
                "token_chain_ids": ["A", "A", "A", "B", "B", "B"],
                "token_res_ids": [1, 2, 3, 1, 1, 1],
            }
        )
    )

    result = score(context, structure=str(model), confidences=str(conf), sasa_points=200)
    assert result.ok, result.error
    pair = result.data.pair("A", "B")
    # ipSAE's length-dependent d0 does not apply to per-atom ligand tokens, so
    # it is declared missing rather than computed under the wrong rule.
    assert pair.ipsae is None
    assert any("non-polymer tokens" in reason for reason in pair.unavailable)
    # The LIS family and the physics still work.
    assert pair.lis is not None
    assert pair.n_contacts is not None


def test_interface_residues_are_reported_in_parent_numbering(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        residue_maps={"A": [101, 102, 103, 104]},
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    assert pair.interface_residues["A"], "chain A has contacting residues"
    assert all(r >= 101 for r in pair.interface_residues["A"]), "remapped to the parent"
    assert all(r <= 4 for r in pair.interface_residues["B"]), "B had no map"


# ------------------------------------------------------------------------- plumbing
def test_pairs_can_be_named_explicitly(tmp_path, context):
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        chain_pairs=[["A", "B"]],
        sasa_points=200,
    )
    assert len(result.data.pairs) == 1


def test_a_missing_structure_is_a_typed_error(tmp_path, context):
    result = score(context, structure=str(tmp_path / "absent.cif"))
    assert not result.ok
    assert result.error.code is ErrorCode.NOT_FOUND


def test_a_path_outside_the_workspace_is_refused(context):
    result = score(context, structure="/etc/passwd")
    assert not result.ok
    assert result.error.code is ErrorCode.PATH_ESCAPE


@pytest.mark.parametrize("compute_physics", [True, False])
def test_n_hbonds_is_explained_exactly_once(tmp_path, context, compute_physics: bool):
    # It was reported twice when physics ran: once by interface_physics and
    # once by an unconditional append here.
    result = score(
        context,
        structure=str(build_model(tmp_path, gap=5.0)),
        confidences=str(build_confidences(tmp_path, cross_pae=2.0)),
        compute_physics=compute_physics,
        sasa_points=200,
    )
    pair = result.data.pair("A", "B")
    reasons = [r for r in pair.unavailable if r.startswith("n_hbonds")]
    assert len(reasons) == 1, f"n_hbonds explained {len(reasons)} times: {reasons}"
    assert "hydrogens" in reasons[0]
    assert pair.n_hbonds is None


def test_dockq_cli_is_given_a_real_file_to_write_its_report_to(tmp_path, monkeypatch):
    # The bug this pins: `--json -` does not mean stdout. DockQ writes the
    # report to a file of that name and keeps its banner on stdout, so parsing
    # stdout failed and DockQ came back "unavailable" against a reference it
    # scores perfectly well -- a silent None where a real number belonged.
    import json
    import subprocess

    from cofold_agent.scoring import dockq as dockq_module

    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append(list(argv))
        target = Path(argv[argv.index("--json") + 1])
        target.write_text(
            json.dumps(
                {
                    "best_dockq": 0.668,
                    "best_result": {
                        "AE": {"DockQ": 0.668, "iRMSD": 2.3, "LRMSD": 1.88, "fnat": 0.75}
                    },
                }
            )
        )
        return subprocess.CompletedProcess(argv, 0, stdout="*** DockQ banner ***\n", stderr="")

    monkeypatch.setattr(dockq_module.shutil, "which", lambda name: "/usr/bin/DockQ")
    monkeypatch.setattr(dockq_module, "dockq_available", lambda: (True, "DockQ (command line)"))
    monkeypatch.setattr(subprocess, "run", fake_run)

    model, reference = tmp_path / "m.cif", tmp_path / "r.cif"
    model.write_text("data_m\n")
    reference.write_text("data_r\n")
    result = dockq_module.compute_dockq(model, reference, chain_map={"A": "A", "B": "E"})

    assert result.available, result.reason
    assert result.dockq == pytest.approx(0.668)
    assert result.irmsd == pytest.approx(2.3)
    argv = seen[0]
    written = argv[argv.index("--json") + 1]
    assert written != "-", "'-' is a filename to DockQ, not stdout"
    assert argv[argv.index("--mapping") + 1] == "AB:AE"


def test_dockq_says_why_when_it_writes_no_report(tmp_path, monkeypatch):
    import subprocess

    from cofold_agent.scoring import dockq as dockq_module

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout="banner only", stderr="")

    monkeypatch.setattr(dockq_module, "dockq_available", lambda: (True, "DockQ (command line)"))
    monkeypatch.setattr(dockq_module.shutil, "which", lambda name: "/usr/bin/DockQ")
    monkeypatch.setattr(subprocess, "run", fake_run)

    model, reference = tmp_path / "m.cif", tmp_path / "r.cif"
    model.write_text("data_m\n")
    reference.write_text("data_r\n")
    result = dockq_module.compute_dockq(model, reference)
    assert not result.available
    assert "no readable JSON report" in result.reason
    assert "banner only" in result.reason, "the reason carries what it did print"


_CIF_HEADER = [
    "data_x",
    "#",
    "loop_",
    "_atom_site.group_PDB",
    "_atom_site.id",
    "_atom_site.type_symbol",
    "_atom_site.label_atom_id",
    "_atom_site.label_alt_id",
    "_atom_site.label_comp_id",
    "_atom_site.label_asym_id",
    "_atom_site.label_entity_id",
    "_atom_site.label_seq_id",
    "_atom_site.pdbx_PDB_ins_code",
    "_atom_site.Cartn_x",
    "_atom_site.Cartn_y",
    "_atom_site.Cartn_z",
    "_atom_site.occupancy",
    "_atom_site.B_iso_or_equiv",
    "_atom_site.auth_seq_id",
    "_atom_site.auth_asym_id",
    "_atom_site.pdbx_PDB_model_num",
]


def _write_two_chain_cif(path: Path, b_offset: float) -> Path:
    """Chain A fixed, chain B slid along x by ``b_offset``."""
    rows = []
    serial = 1
    for chain, residues, base in (("A", 3, 0.0), ("B", 3, 5.0 + b_offset)):
        for residue in range(1, residues + 1):
            x = base + residue * 3.0
            rows.append(
                f"ATOM {serial} C CA . ALA {chain} 1 {residue} ? "
                f"{x:.3f} 0.000 0.000 1.00 80.00 {residue} {chain} 1"
            )
            serial += 1
    path.write_text("\n".join([*_CIF_HEADER, *rows, "#"]) + "\n")
    return path


def test_contact_persistence_is_measured_across_the_models_given(tmp_path, context):
    # AlphaORACLE's avg_n_models, over the per-seed models the executor already
    # enumerates. Orthogonal to the multi-seed Jaccard gate: that compares
    # interface residue *sets*, this compares which residues pair with which,
    # so a shifted register scores 1.0 there and less here.
    from cofold_agent.scoring.consensus import contact_persistence
    from cofold_agent.structure.cif import parse_cif

    main = _write_two_chain_cif(tmp_path / "m.cif", 0.0)
    shifted = _write_two_chain_cif(tmp_path / "s.cif", 4.0)
    local = ToolContext(
        workspace=Workspace(tmp_path), run_mode=context.run_mode, config=context.config
    )

    result = run_tool(
        "score_complex_interface",
        {
            "structure": str(main),
            "models": [str(main), str(shifted)],
            "chain_pairs": [["A", "B"]],
            "compute_physics": False,
        },
        local,
    )
    assert result.ok, result.error
    pair = result.data.pairs[0]
    expected = contact_persistence([parse_cif(main), parse_cif(shifted)], "A", "B")
    assert pair.contact_persistence == pytest.approx(round(expected.persistence, 6))
    assert pair.n_union_contacts == expected.n_unique_contacts
    assert pair.n_persistent_contacts == expected.n_core_contacts
    assert 0.0 < pair.contact_persistence < 1.0, "the models disagree, so it is neither"


def test_identical_models_give_full_contact_persistence(tmp_path, context):
    main = _write_two_chain_cif(tmp_path / "m.cif", 0.0)
    local = ToolContext(
        workspace=Workspace(tmp_path), run_mode=context.run_mode, config=context.config
    )
    result = run_tool(
        "score_complex_interface",
        {
            "structure": str(main),
            "models": [str(main), str(main), str(main)],
            "chain_pairs": [["A", "B"]],
            "compute_physics": False,
        },
        local,
    )
    assert result.ok, result.error
    pair = result.data.pairs[0]
    assert pair.contact_persistence == pytest.approx(1.0)
    assert pair.n_persistent_contacts == pair.n_union_contacts


def test_one_model_leaves_contact_persistence_unavailable_with_a_reason(tmp_path, context):
    # A single model agrees with itself perfectly. Reporting 1.0 would be a
    # number that looks like evidence and is not.
    main = _write_two_chain_cif(tmp_path / "m.cif", 0.0)
    local = ToolContext(
        workspace=Workspace(tmp_path), run_mode=context.run_mode, config=context.config
    )
    result = run_tool(
        "score_complex_interface",
        {"structure": str(main), "chain_pairs": [["A", "B"]], "compute_physics": False},
        local,
    )
    assert result.ok, result.error
    pair = result.data.pairs[0]
    assert pair.contact_persistence is None
    assert any("contact_persistence" in reason for reason in pair.unavailable)
