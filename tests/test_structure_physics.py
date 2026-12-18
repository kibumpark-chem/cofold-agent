"""mmCIF reading, Cβ/Gly handling, token mapping, and physical measurement.

SASA is checked against values that can be worked out analytically, so the
implementation is validated rather than merely self-consistent.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cofold_agent.errors import InvalidInputError, NotFoundError
from cofold_agent.scoring.physics import (
    PROBE_RADIUS,
    buried_area,
    contact_map,
    interface_physics,
    shrake_rupley,
)
from cofold_agent.structure.cif import VDW_RADII, Structure, parse_cif

HEADER = """\
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
"""


def row(serial, element, atom, comp, chain, seq, x, y, z, b=50.0, model=1, group="ATOM"):
    return (
        f"{group} {serial} {element} {atom} . {comp} {chain} 1 {seq} ? "
        f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b:.2f} {seq} {chain} {model} "
    )


def write_cif(tmp_path: Path, rows: list[str], name: str = "m.cif") -> Path:
    path = tmp_path / name
    path.write_text(HEADER + "\n".join(rows) + "\n#\n")
    return path


def residue_rows(serial, chain, seq, comp, origin, atoms):
    out = []
    for index, (atom, element, offset) in enumerate(atoms):
        x, y, z = (origin[0] + offset[0], origin[1] + offset[1], origin[2] + offset[2])
        out.append(row(serial + index, element, atom, comp, chain, seq, x, y, z))
    return out


BACKBONE = [
    ("N", "N", (0.0, 0.0, 0.0)),
    ("CA", "C", (1.4, 0.0, 0.0)),
    ("C", "C", (2.4, 1.0, 0.0)),
    ("O", "O", (2.4, 2.2, 0.0)),
]
WITH_CB = [*BACKBONE, ("CB", "C", (1.4, -1.5, 0.0))]


# ------------------------------------------------------------------------ parsing
def test_parses_atoms_chains_and_residues(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += residue_rows(6, "A", 2, "GLY", (5, 0, 0), BACKBONE)
    rows += residue_rows(10, "B", 1, "SER", (20, 0, 0), WITH_CB)
    structure = parse_cif(write_cif(tmp_path, rows))

    assert structure.n_atoms == 14
    assert structure.chains == ("A", "B")
    assert [r.res_name for r in structure.residues] == ["ALA", "GLY", "SER"]
    assert [r.n_atoms for r in structure.residues] == [5, 4, 5]
    assert structure.residues_of("B")[0].chain_id == "B"


def test_elements_drive_vdw_radii(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    structure = parse_cif(write_cif(tmp_path, rows))
    radii = structure.vdw_radii
    assert radii[0] == VDW_RADII["N"]
    assert radii[1] == VDW_RADII["C"]
    assert radii[3] == VDW_RADII["O"]


def test_waters_are_dropped(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += [row(6, "O", "O", "HOH", "A", 2, 9, 9, 9)]
    assert parse_cif(write_cif(tmp_path, rows)).n_atoms == 5


def test_only_the_first_model_is_read_by_default(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += [row(6, "C", "CA", "ALA", "A", 1, 50, 50, 50, model=2)]
    assert parse_cif(write_cif(tmp_path, rows)).n_atoms == 5
    assert parse_cif(write_cif(tmp_path, rows), model=2).n_atoms == 1


def test_hetatm_ligands_are_kept(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += [row(6, "MG", "MG", "MG", "C", 1, 3, 3, 3, group="HETATM")]
    structure = parse_cif(write_cif(tmp_path, rows))
    assert "C" in structure.chains
    assert not structure.residues_of("C")[0].is_polymer


def test_missing_or_empty_files_are_typed_errors(tmp_path):
    with pytest.raises(NotFoundError):
        parse_cif(tmp_path / "absent.cif")
    empty = tmp_path / "e.cif"
    empty.write_text("data_x\n#\n")
    with pytest.raises(InvalidInputError, match="no _atom_site loop"):
        parse_cif(empty)


def test_quoted_fields_are_split_correctly(tmp_path):
    rows = [row(1, "C", "'CA'", "ALA", "A", 1, 0, 0, 0)]
    structure = parse_cif(write_cif(tmp_path, rows))
    assert structure.atom_names[0] == "CA"


# --------------------------------------------------------------- Cb / Gly fallback
def test_cb_is_the_contact_atom_when_present(tmp_path):
    structure = parse_cif(write_cif(tmp_path, residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)))
    residue = structure.residues[0]
    assert structure.atom_names[structure.contact_atom(residue)] == "CB"


def test_glycine_falls_back_to_ca(tmp_path):
    # Glycine has no CB. Returning None would quietly shrink every interface
    # that happens to involve a glycine.
    structure = parse_cif(write_cif(tmp_path, residue_rows(1, "A", 1, "GLY", (0, 0, 0), BACKBONE)))
    residue = structure.residues[0]
    assert structure.atom_names[structure.contact_atom(residue)] == "CA"


def test_a_residue_with_neither_is_reported_not_hidden(tmp_path):
    rows = [row(1, "N", "N", "ALA", "A", 1, 0, 0, 0), row(2, "O", "O", "ALA", "A", 1, 1, 0, 0)]
    structure = parse_cif(write_cif(tmp_path, rows))
    residue = structure.residues[0]
    assert structure.contact_atom(residue) is None
    assert structure.residues_without_representative([residue]) == [residue]


def test_contact_atoms_skips_and_reports(tmp_path):
    rows = residue_rows(1, "A", 1, "GLY", (0, 0, 0), BACKBONE)
    rows += [row(5, "N", "N", "ALA", "A", 2, 9, 0, 0)]
    structure = parse_cif(write_cif(tmp_path, rows))
    coords, kept = structure.contact_atoms(structure.residues)
    assert len(kept) == 1 and kept[0].res_name == "GLY"
    assert coords.shape == (1, 3)


# -------------------------------------------------------------------- token mapping
def test_one_token_per_residue_for_polymers(tmp_path):
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += residue_rows(6, "A", 2, "GLY", (5, 0, 0), BACKBONE)
    structure = parse_cif(write_cif(tmp_path, rows))
    atoms = structure.map_tokens(["A", "A"], [1, 2])
    assert structure.atom_names[atoms[0]] == "CB"
    assert structure.atom_names[atoms[1]] == "CA", "glycine token maps to CA"


def test_ligand_tokens_are_per_atom(tmp_path):
    # AF3 emits one token per heavy atom for a ligand; scoring that assumed one
    # token per residue would mis-index the PAE matrix from here on.
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += [
        row(6, "P", "PA", "ATP", "B", 1, 10, 0, 0, group="HETATM"),
        row(7, "O", "O1A", "ATP", "B", 1, 11, 0, 0, group="HETATM"),
        row(8, "O", "O2A", "ATP", "B", 1, 12, 0, 0, group="HETATM"),
    ]
    structure = parse_cif(write_cif(tmp_path, rows))
    atoms = structure.map_tokens(["A", "B", "B", "B"], [1, 1, 1, 1])
    assert structure.atom_names[atoms[0]] == "CB"
    assert [structure.atom_names[i] for i in atoms[1:]] == ["PA", "O1A", "O2A"]


def test_unmatched_tokens_are_marked_rather_than_guessed(tmp_path):
    structure = parse_cif(write_cif(tmp_path, residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)))
    atoms = structure.map_tokens(["A", "Z"], [1, 99])
    assert atoms[0] >= 0
    assert atoms[1] == -1


def test_token_arrays_must_be_the_same_length(tmp_path):
    structure = parse_cif(write_cif(tmp_path, residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)))
    with pytest.raises(InvalidInputError, match="token_chain_ids"):
        structure.map_tokens(["A", "A"], [1])


# ---------------------------------------------------------------------------- SASA
def test_an_isolated_atom_returns_its_analytic_area():
    radius = 1.7
    expected = 4 * math.pi * (radius + PROBE_RADIUS) ** 2
    area = shrake_rupley(np.zeros((1, 3)), np.array([radius]), n_points=4000)[0]
    assert area == pytest.approx(expected, rel=1e-9)


def test_two_far_apart_atoms_are_independent():
    coords = np.array([[0.0, 0, 0], [50.0, 0, 0]])
    radii = np.array([1.7, 1.7])
    areas = shrake_rupley(coords, radii, n_points=2000)
    expected = 4 * math.pi * (1.7 + PROBE_RADIUS) ** 2
    assert areas[0] == pytest.approx(expected, rel=1e-9)
    assert areas[1] == pytest.approx(expected, rel=1e-9)


def test_two_overlapping_spheres_match_the_analytic_lens():
    # For equal spheres of radius R a distance d apart (d < 2R), each loses a
    # cap of area 2*pi*R*(R - d/2).
    radius, separation, points = 1.7, 3.0, 20000
    expanded = radius + PROBE_RADIUS
    coords = np.array([[0.0, 0, 0], [separation, 0, 0]])
    areas = shrake_rupley(coords, np.array([radius, radius]), n_points=points)

    cap = 2 * math.pi * expanded * (expanded - separation / 2)
    expected = 4 * math.pi * expanded**2 - cap
    assert areas[0] == pytest.approx(expected, rel=0.01)
    assert areas[1] == pytest.approx(expected, rel=0.01)


def test_a_fully_engulfed_atom_has_no_accessible_surface():
    coords = np.array([[0.0, 0, 0], [0.01, 0, 0]])
    areas = shrake_rupley(coords, np.array([1.0, 6.0]), n_points=2000)
    assert areas[0] == pytest.approx(0.0, abs=1e-6)


def test_more_points_converge_on_the_analytic_value():
    expected = 4 * math.pi * (1.7 + PROBE_RADIUS) ** 2
    coarse = shrake_rupley(np.zeros((1, 3)), np.array([1.7]), n_points=20)[0]
    fine = shrake_rupley(np.zeros((1, 3)), np.array([1.7]), n_points=5000)[0]
    assert abs(fine - expected) <= abs(coarse - expected)


def test_empty_input_is_an_empty_result():
    assert shrake_rupley(np.zeros((0, 3)), np.zeros(0)).shape == (0,)


def test_mismatched_radii_are_refused():
    with pytest.raises(InvalidInputError, match="different lengths"):
        shrake_rupley(np.zeros((2, 3)), np.zeros(1))


# ------------------------------------------------------------------ interface physics
def two_chain_structure(tmp_path, separation: float = 4.0) -> Structure:
    rows = residue_rows(1, "A", 1, "ALA", (0, 0, 0), WITH_CB)
    rows += residue_rows(6, "B", 1, "SER", (separation, 0, 0), WITH_CB)
    return parse_cif(write_cif(tmp_path, rows, f"pair_{separation}.cif"))


def test_touching_chains_bury_area_and_make_contacts(tmp_path):
    physics = interface_physics(two_chain_structure(tmp_path, 4.0), "A", "B", sasa_points=500)
    assert physics.buried_area_A2 > 0
    assert physics.interface_area_A2 == pytest.approx(physics.buried_area_A2 / 2)
    assert physics.n_contacts > 0


def test_distant_chains_bury_nothing(tmp_path):
    physics = interface_physics(two_chain_structure(tmp_path, 60.0), "A", "B", sasa_points=500)
    assert physics.buried_area_A2 == pytest.approx(0.0, abs=1e-6)
    assert physics.n_contacts == 0


def test_hydrogen_bonds_are_declared_unavailable_not_approximated(tmp_path):
    physics = interface_physics(two_chain_structure(tmp_path, 4.0), "A", "B", sasa_points=200)
    reasons = " ".join(physics.unavailable)
    assert "n_hbonds" in reasons
    assert "no hydrogens" in reasons
    assert physics.n_polar_contacts >= 0, "the heavy-atom count is reported under its own name"


def test_an_interchain_disulfide_is_a_bond_not_a_clash(tmp_path):
    rows = [row(1, "S", "SG", "CYS", "A", 1, 0, 0, 0)]
    rows += [row(2, "S", "SG", "CYS", "B", 1, 2.05, 0, 0)]
    structure = parse_cif(write_cif(tmp_path, rows, "ss.cif"))
    physics = interface_physics(structure, "A", "B", sasa_points=200)
    assert physics.n_disulfides == 1
    assert physics.n_clashes == 0, "a disulfide at 2.05 A is a real bond"


def test_genuinely_overlapping_atoms_are_clashes(tmp_path):
    rows = [row(1, "C", "CB", "ALA", "A", 1, 0, 0, 0)]
    rows += [row(2, "C", "CB", "ALA", "B", 1, 1.2, 0, 0)]
    structure = parse_cif(write_cif(tmp_path, rows, "clash.cif"))
    assert interface_physics(structure, "A", "B", sasa_points=200).n_clashes == 1


def test_sasa_is_skipped_above_the_atom_guard(tmp_path):
    physics = interface_physics(
        two_chain_structure(tmp_path, 4.0), "A", "B", max_atoms=2, sasa_points=200
    )
    assert physics.buried_area_A2 == 0.0
    assert any("max_atoms" in reason for reason in physics.unavailable)


def test_sasa_can_be_switched_off(tmp_path):
    physics = interface_physics(two_chain_structure(tmp_path, 4.0), "A", "B", compute_sasa=False)
    assert any("not requested" in reason for reason in physics.unavailable)


def test_an_absent_chain_is_a_typed_error(tmp_path):
    with pytest.raises(InvalidInputError, match="no atoms"):
        interface_physics(two_chain_structure(tmp_path), "A", "Z")


# ------------------------------------------------------------------------ contact map
def test_contact_map_uses_cb_with_gly_fallback(tmp_path):
    rows = residue_rows(1, "A", 1, "GLY", (0, 0, 0), BACKBONE)
    rows += residue_rows(5, "B", 1, "ALA", (6, 0, 0), WITH_CB)
    structure = parse_cif(write_cif(tmp_path, rows, "cm.cif"))
    contacts, kept_a, kept_b, dropped = contact_map(
        structure, structure.residues_of("A"), structure.residues_of("B"), cutoff=8.0
    )
    assert contacts.shape == (1, 1)
    assert dropped == []
    assert contacts[0, 0]


def test_contact_map_reports_residues_it_could_not_place(tmp_path):
    rows = [row(1, "N", "N", "ALA", "A", 1, 0, 0, 0)]
    rows += residue_rows(2, "B", 1, "ALA", (3, 0, 0), WITH_CB)
    structure = parse_cif(write_cif(tmp_path, rows, "cm2.cif"))
    contacts, kept_a, _, dropped = contact_map(
        structure, structure.residues_of("A"), structure.residues_of("B")
    )
    assert kept_a == []
    assert len(dropped) == 1
    assert contacts.shape == (0, 1)


# ------------------------------------------------- exact probe-horizon pruning
def _full_buried_area(coords_a, radii_a, coords_b, radii_b, n_points):
    """The naive three-call calculation, for comparison."""
    sasa_a = shrake_rupley(coords_a, radii_a, n_points=n_points).sum()
    sasa_b = shrake_rupley(coords_b, radii_b, n_points=n_points).sum()
    sasa_ab = shrake_rupley(
        np.concatenate([coords_a, coords_b]),
        np.concatenate([radii_a, radii_b]),
        n_points=n_points,
    ).sum()
    return float(sasa_a + sasa_b - sasa_ab)


def random_chain(n_atoms, origin, seed, spread=9.0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-spread, spread, size=(n_atoms, 3)) + np.asarray(origin)
    radii = rng.choice([1.52, 1.55, 1.70, 1.80], size=n_atoms)
    return coords, radii


@pytest.mark.parametrize("offset", [6.0, 9.0, 12.0, 16.0])
def test_pruned_buried_area_matches_the_full_calculation_exactly(offset):
    # The acceptance criterion for the optimisation: identical answers, not
    # merely close ones. Pruning drops atoms that provably cancel.
    coords_a, radii_a = random_chain(90, (0, 0, 0), seed=1)
    coords_b, radii_b = random_chain(90, (offset, 0, 0), seed=2)

    pruned, evaluated = buried_area(coords_a, radii_a, coords_b, radii_b, n_points=300)
    full = _full_buried_area(coords_a, radii_a, coords_b, radii_b, n_points=300)

    assert pruned == pytest.approx(full, abs=1e-9)
    # Two passes per side, so the unpruned cost is about 3x the pair size.
    assert evaluated <= 3 * (len(coords_a) + len(coords_b))


def test_separated_chains_are_zero_without_any_sasa_call():
    coords_a, radii_a = random_chain(60, (0, 0, 0), seed=3)
    coords_b, radii_b = random_chain(60, (200.0, 0, 0), seed=4)
    buried, evaluated = buried_area(coords_a, radii_a, coords_b, radii_b, n_points=300)
    assert buried == 0.0
    assert evaluated == 0, "no Shrake-Rupley call is needed when nothing is in reach"


def test_pruning_evaluates_far_fewer_atoms_than_the_pair_holds():
    # Two large chains touching over a small patch: the saving is the point.
    coords_a, radii_a = random_chain(400, (0, 0, 0), seed=5, spread=22.0)
    coords_b, radii_b = random_chain(400, (46.0, 0, 0), seed=6, spread=22.0)
    buried, evaluated = buried_area(coords_a, radii_a, coords_b, radii_b, n_points=200)
    assert buried > 0.0, "the chains do touch"
    unpruned = 3 * (len(coords_a) + len(coords_b))
    assert evaluated < unpruned / 3, (
        f"pruning evaluated {evaluated} atom-passes against an unpruned {unpruned}"
    )


def test_the_horizon_is_derived_from_radii_not_a_magic_constant():
    # Two atoms just outside r_i + r_j + 2*probe bury nothing; just inside, they do.
    radii = np.array([1.70])
    horizon = 1.70 + 1.70 + 2 * PROBE_RADIUS
    outside, evaluated_out = buried_area(
        np.zeros((1, 3)), radii, np.array([[horizon + 0.01, 0.0, 0.0]]), radii, n_points=500
    )
    assert (outside, evaluated_out) == (0.0, 0)

    inside, evaluated_in = buried_area(
        np.zeros((1, 3)), radii, np.array([[horizon - 0.1, 0.0, 0.0]]), radii, n_points=500
    )
    assert evaluated_in > 0
    assert inside >= 0.0


def test_interface_physics_reports_what_pruning_saved(tmp_path):
    physics = interface_physics(two_chain_structure(tmp_path, 4.0), "A", "B", sasa_points=200)
    assert physics.n_pair_atoms == 10
    assert physics.n_sasa_atoms > 0
    assert not physics.sasa_skipped_no_contact

    far = interface_physics(two_chain_structure(tmp_path, 60.0), "A", "B", sasa_points=200)
    assert far.buried_area_A2 == 0.0
    assert far.n_sasa_atoms == 0
    assert far.sasa_skipped_no_contact
