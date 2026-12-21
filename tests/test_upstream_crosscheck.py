"""Numerical cross-checks against the upstream reference implementations.

Everything else in this suite validates the scoring against hand-computed and
analytic values. That proves the arithmetic is what the docstring says; it does
not prove the docstring matches the reference. These tests do.

They are skipped unless the reference is installed, which is why the README
distinguishes "implemented from the published definition" from "numerically
checked against the reference" — and why running this file is what moves a row
of that table.

    # ipSAE and the LIS family (ipsae2 needs numpy >= 2)
    uv venv .venv-ipsae && uv pip install --python .venv-ipsae/bin/python \\
        -e ".[dev]" "git+https://github.com/DunbrackLab/IPSAE2" biopython scipy
    git clone https://github.com/flyark/AFM-LIS /tmp/AFM-LIS
    COFOLD_AFM_LIS_DIR=/tmp/AFM-LIS .venv-ipsae/bin/pytest -m needs_upstream

    # DockQ needs numpy < 2, so it gets its own environment
    uv venv .venv-dockq && uv pip install --python .venv-dockq/bin/python \\
        -e ".[dev]" "numpy<2" DockQ
    .venv-dockq/bin/pytest -m needs_upstream

``ipsae2`` and ``DockQ`` cannot share an environment: DockQ's compiled
extension requires numpy 1.x and ipsae2's pandas requires numpy 2.x. Each test
below skips independently, so either environment runs the subset it can.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from cofold_agent.scoring.ipsae import compute_d0, compute_ipsae
from cofold_agent.scoring.lis import compute_lis

pytestmark = pytest.mark.needs_upstream

AFM_LIS_ENV = "COFOLD_AFM_LIS_DIR"


def _require_ipsae():
    """Import ipsae2's scoring module, or skip.

    `importorskip` is not enough here: ipsae2 pulls in pandas, which raises a
    bare ImportError about an unbuilt C extension when it meets the numpy 1.x
    that DockQ requires. Catching everything is deliberate -- a reference that
    cannot import is a reference that is not installed, however it says so.
    """
    try:
        from ipsae import scores
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ipsae2 is not usable in this environment: {type(exc).__name__}")
    return scores


# --------------------------------------------------------------------- helpers
def _ipsae_tokens(n_a: int, n_b: int):
    """The token frame ipsae2's `score_direction` expects."""
    pd = pytest.importorskip("pandas")
    rows = []
    for index in range(n_a + n_b):
        chain = "A" if index < n_a else "B"
        rows.append(
            {
                "chain": chain,
                "type": "prot",
                "frame_valid": True,
                "unit_key": f"{chain}:{index}",
                "resnum": index,
                "resname": "ALA",
                "atom_name": "CA",
            }
        )
    return pd.DataFrame(rows)


def _upstream_directions(pae, n_a, n_b, cutoff, min_d0):
    score_direction = _require_ipsae().score_direction

    tokens = _ipsae_tokens(n_a, n_b)
    index_a = np.arange(n_a)
    index_b = np.arange(n_a, n_a + n_b)
    units_b = [tokens.iloc[int(j)]["unit_key"] for j in index_b]
    units_a = [tokens.iloc[int(j)]["unit_key"] for j in index_a]
    forward = score_direction(
        pae,
        tokens,
        index_a,
        index_b,
        "prot",
        units_b,
        pae_cutoff=cutoff,
        protein_min_d0=min_d0,
    )
    reverse = score_direction(
        pae,
        tokens,
        index_b,
        index_a,
        "prot",
        units_a,
        pae_cutoff=cutoff,
        protein_min_d0=min_d0,
    )
    return forward, reverse


def _load_afm_lis():
    """Import AFM-LIS from a clone, by path, without putting it on sys.path."""
    directory = os.environ.get(AFM_LIS_ENV)
    if not directory:
        pytest.skip(f"set {AFM_LIS_ENV} to a clone of flyark/AFM-LIS")
    script = Path(directory) / "lis_analysis_colabfold.py"
    if not script.is_file():
        pytest.skip(f"{script} not found")
    pytest.importorskip("Bio", reason="AFM-LIS needs biopython")
    pytest.importorskip("scipy", reason="AFM-LIS needs scipy")

    import importlib.util

    spec = importlib.util.spec_from_file_location("afm_lis_upstream", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =============================================================== ipSAE vs ipsae2
def test_ipsae_version_is_the_one_the_defaults_came_from():
    _require_ipsae()
    import importlib.metadata as metadata

    version = metadata.version("ipsae2")
    # The AF3 defaults this project records (PAE <= 10, min protein d0 2.0) are
    # the v0.1.13 values; d0 changed from 1.0 in that release.
    assert version >= "0.1.13", f"cross-checked against ipsae2 {version}"


@pytest.mark.parametrize("min_d0", [1.0, 2.0])
def test_d0_matches_upstream_exactly(min_d0: float):
    protein_d0 = _require_ipsae().protein_d0

    for n in (0, 1, 2, 5, 14, 15, 16, 20, 30, 50, 60, 100, 200, 400, 1000, 5000):
        assert float(compute_d0(n, min_d0)) == pytest.approx(protein_d0(n, min_d0), abs=1e-12), (
            f"d0 differs at n={n}"
        )


def test_ipsae_includes_a_pair_sitting_exactly_on_the_cutoff():
    # ipsae2 masks with `sub <= pae_cutoff`. An exclusive test disagrees for
    # every pair on the boundary, which is how this was originally wrong.
    _require_ipsae()
    pae = np.full((12, 12), 10.0)
    forward, _ = _upstream_directions(pae, 6, 6, 10.0, 2.0)
    ours = compute_ipsae(pae, ["A"] * 6 + ["B"] * 6, "A", "B", pae_cutoff=10.0)
    assert ours.forward.n0_res == int(forward.n0) == 6
    assert ours.forward.ipsae == pytest.approx(float(forward.score), abs=1e-12)


def test_ipsae_matches_upstream_across_randomised_pairs():
    """200 random chain pairs, both directions, including boundary-heavy ones."""
    _require_ipsae()
    rng = np.random.default_rng(20261218)
    worst = 0.0
    compared = 0

    for trial in range(200):
        n_a = int(rng.integers(2, 40))
        n_b = int(rng.integers(2, 40))
        cutoff = float(rng.choice([10.0, 15.0]))
        min_d0 = float(rng.choice([1.0, 2.0]))
        total = n_a + n_b

        style = trial % 3
        if style == 0:
            pae = rng.uniform(0.2, 30.0, size=(total, total))
        elif style == 1:
            pae = rng.uniform(0.2, cutoff * 1.05, size=(total, total))
        else:
            pae = rng.uniform(0.2, 30.0, size=(total, total))
            pae[rng.random((total, total)) < 0.25] = cutoff

        forward, reverse = _upstream_directions(pae, n_a, n_b, cutoff, min_d0)
        ours = compute_ipsae(
            pae,
            ["A"] * n_a + ["B"] * n_b,
            "A",
            "B",
            pae_cutoff=cutoff,
            min_d0=min_d0,
        )
        for upstream, mine in ((forward, ours.forward), (reverse, ours.reverse)):
            value = 0.0 if upstream.score is None else float(upstream.score)
            worst = max(worst, abs(value - mine.ipsae))
            compared += 1
            if upstream.n0 is not None:
                assert int(upstream.n0) == mine.n0_res
                assert float(upstream.d0) == pytest.approx(mine.d0_res, abs=1e-12)

    assert compared == 400
    assert worst == pytest.approx(0.0, abs=1e-12), f"max |diff| was {worst:.3e}"


# ============================================================ LIS vs AFM-LIS
def test_lis_excludes_a_pair_sitting_exactly_on_the_cutoff():
    # AFM-LIS masks with `pae_matrix < pae_cutoff`, strictly -- the opposite
    # convention to ipSAE. Each is matched to its own reference.
    upstream = _load_afm_lis()
    transformed = upstream.transform_pae_matrix(np.full((4, 4), 12.0), 12.0)
    assert transformed.sum() == 0.0

    ours = compute_lis(np.full((4, 4), 12.0), ["A", "A", "B", "B"], "A", "B")
    assert ours.lia == 0
    assert ours.lis == 0.0


def test_lis_family_matches_upstream_across_randomised_pairs():
    """150 random chain pairs against AFM-LIS's own transform and mean."""
    upstream = _load_afm_lis()
    rng = np.random.default_rng(7)
    worst = {"LIS": 0.0, "cLIS": 0.0, "iLIS": 0.0}
    count_mismatches = 0
    cutoff = 12.0

    for trial in range(150):
        n_a = int(rng.integers(2, 25))
        n_b = int(rng.integers(2, 25))
        total = n_a + n_b

        style = trial % 3
        if style == 0:
            pae = rng.uniform(0.2, 30.0, size=(total, total))
        elif style == 1:
            pae = rng.uniform(0.2, 13.0, size=(total, total))
        else:
            pae = rng.uniform(0.2, 30.0, size=(total, total))
            pae[rng.random((total, total)) < 0.2] = cutoff

        contact = (rng.random((total, total)) < 0.35).astype(int)
        contact = ((contact + contact.T) > 0).astype(int)

        transformed = upstream.transform_pae_matrix(pae, cutoff)
        lia_map = (transformed > 0).astype(int)
        clia_map = ((transformed > 0) & (contact == 1)).astype(int)
        lengths = [n_a, n_b]
        mean_lis = upstream.calculate_mean_lis(transformed, lengths)
        mean_clis = upstream.calculate_mean_lis(np.where(clia_map > 0, transformed, 0), lengths)
        # Upstream emits one row per direction and averages the rows, so iLIS
        # is the mean of per-direction square roots, not the root of the means.
        expected = {
            "LIS": (mean_lis[0, 1] + mean_lis[1, 0]) / 2.0,
            "cLIS": (mean_clis[0, 1] + mean_clis[1, 0]) / 2.0,
            "iLIS": (
                np.sqrt(mean_lis[0, 1] * mean_clis[0, 1])
                + np.sqrt(mean_lis[1, 0] * mean_clis[1, 0])
            )
            / 2.0,
        }

        ours = compute_lis(
            pae,
            ["A"] * n_a + ["B"] * n_b,
            "A",
            "B",
            contact_map=contact[:n_a, n_a:].astype(bool),
            pae_cutoff=cutoff,
        )
        for key, value in (("LIS", ours.lis), ("cLIS", ours.clis), ("iLIS", ours.ilis)):
            worst[key] = max(worst[key], abs(expected[key] - value))
        if int(lia_map[:n_a, n_a:].sum()) != ours.lia:
            count_mismatches += 1
        if int(clia_map[:n_a, n_a:].sum()) != ours.clia:
            count_mismatches += 1

    assert count_mismatches == 0, "LIA/cLIA counts disagree with upstream"
    for key, value in worst.items():
        assert value == pytest.approx(0.0, abs=1e-12), f"{key} max |diff| {value:.3e}"


# ================================================================ DockQ adapter
def test_dockq_adapter_returns_upstream_numbers(tmp_path):
    """Our adapter must report exactly what upstream computed, or nothing."""
    pytest.importorskip("DockQ", reason="DockQ is not installed")
    from DockQ.DockQ import load_PDB, run_on_all_native_interfaces

    from cofold_agent.scoring.dockq import compute_dockq

    model, reference = _two_chain_pair(tmp_path, displacement=0.6)
    chain_map = {"A": "A", "B": "B"}

    upstream, _ = run_on_all_native_interfaces(
        load_PDB(str(model)), load_PDB(str(reference)), chain_map=chain_map
    )
    best = max(upstream.values(), key=lambda item: item["DockQ"])

    ours = compute_dockq(model, reference, chain_map=chain_map)
    assert ours.available, ours.reason
    assert ours.dockq == pytest.approx(best["DockQ"], abs=1e-12)
    assert ours.irmsd == pytest.approx(best["iRMSD"], abs=1e-12)
    assert ours.lrmsd == pytest.approx(best["LRMSD"], abs=1e-12)
    assert ours.fnat == pytest.approx(best["fnat"], abs=1e-12)


def test_dockq_recovers_a_known_rigid_displacement(tmp_path):
    """A 0.6 A rigid shift of one chain should come back as LRMSD ~ 0.6."""
    pytest.importorskip("DockQ", reason="DockQ is not installed")
    from cofold_agent.scoring.dockq import compute_dockq

    model, reference = _two_chain_pair(tmp_path, displacement=0.6)
    result = compute_dockq(model, reference, chain_map={"A": "A", "B": "B"})
    assert result.available, result.reason
    assert result.lrmsd == pytest.approx(0.6, abs=0.01)
    assert result.dockq > 0.9, "a sub-angstrom shift is a near-perfect model"


def _two_chain_pair(tmp_path: Path, *, displacement: float) -> tuple[Path, Path]:
    """A two-chain mmCIF and a copy with chain B rigidly displaced."""
    header = [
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
    rng = np.random.default_rng(3)

    def rows(shift: float) -> list[str]:
        out = []
        serial = 1
        for chain, offset in (("A", 0.0), ("B", 4.5)):  # < 5 A so the chains interface
            for residue in range(1, 13):
                centre = np.array([offset, residue * 3.1, 0.0]) + rng.normal(0, 0.25, 3)
                if chain == "B":
                    centre = centre + np.array([shift, 0.0, 0.0])
                for name, element, delta in (
                    ("N", "N", (0.0, 0.0, 0.0)),
                    ("CA", "C", (1.3, 0.2, 0.1)),
                    ("C", "C", (2.2, 1.1, 0.0)),
                    ("O", "O", (2.3, 2.3, 0.2)),
                    ("CB", "C", (1.4, -1.4, 0.3)),
                ):
                    x, y, z = centre + np.array(delta)
                    out.append(
                        f"ATOM {serial} {element} {name} . ALA {chain} 1 {residue} ? "
                        f"{x:.3f} {y:.3f} {z:.3f} 1.00 80.00 {residue} {chain} 1"
                    )
                    serial += 1
        return out

    model = tmp_path / "model.cif"
    reference = tmp_path / "ref.cif"
    body = rows(0.0)
    model.write_text("\n".join(header + body) + "\n#\n")
    rng = np.random.default_rng(3)
    reference.write_text("\n".join(header + rows(displacement)) + "\n#\n")
    return model, reference


# ------------------------------------------------- AlphaORACLE: avg_n_models
def _alphaoracle_analyzer():
    """AlphaORACLE's own contact analyser, or a skip.

        git clone https://github.com/anjali-nelliat/AlphaORACLE /tmp/AlphaORACLE
        COFOLD_ALPHAORACLE_DIR=/tmp/AlphaORACLE .venv/bin/pytest -m needs_upstream

    Its module imports a sibling by bare name, so the utils directory has to be
    on the path rather than the package root.
    """
    root = os.environ.get("COFOLD_ALPHAORACLE_DIR")
    if not root:
        pytest.skip("set COFOLD_ALPHAORACLE_DIR to a clone of anjali-nelliat/AlphaORACLE")
    utils = Path(root) / "src" / "alphaoracle" / "utils"
    if not (utils / "analyze_contacts.py").is_file():
        pytest.skip(f"no analyze_contacts.py under {utils}")
    import sys

    sys.path.insert(0, str(utils))
    try:
        from analyze_contacts import AvgModelsPDB  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - biopython may be absent
        pytest.skip(f"cannot import AlphaORACLE's analyser: {exc}")
    return AvgModelsPDB


def _write_pdb(path, residues) -> None:
    """A minimal PDB with chains B and C, which is what AlphaORACLE reads."""
    lines = []
    serial = 1
    for chain, resid, (x, y, z) in residues:
        lines.append(
            f"ATOM  {serial:>5d}  CA  ALA {chain}{resid:>4d}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C"
        )
        serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _as_structure(residues):
    """The same coordinates as a cofold `Structure`."""
    import numpy as np  # noqa: PLC0415

    from cofold_agent.structure.cif import Structure  # noqa: PLC0415

    return Structure(
        coords=np.array([xyz for _, _, xyz in residues], dtype=float),
        chain_ids=np.array([c for c, _, _ in residues]),
        res_ids=np.array([r for _, r, _ in residues]),
        res_names=np.array(["ALA"] * len(residues)),
        atom_names=np.array(["CA"] * len(residues)),
        elements=np.array(["C"] * len(residues)),
        b_factors=np.zeros(len(residues)),
    )


def test_contact_persistence_matches_alphaoracle_avg_n_models(tmp_path):
    # AlphaORACLE's `avg_n_models`: the mean over every inter-chain residue
    # pair seen in any model of the fraction of models containing it.
    from cofold_agent.scoring.consensus import contact_persistence

    analyzer_cls = _alphaoracle_analyzer()

    # Three models that disagree, so the metric is strictly between 0 and 1 and
    # a sign error or an off-by-one in the denominator would show.
    models = [
        [
            ("B", 1, (0.0, 0.0, 0.0)),
            ("B", 2, (3.0, 0.0, 0.0)),
            ("C", 1, (5.0, 0.0, 0.0)),
            ("C", 2, (20.0, 0.0, 0.0)),
        ],
        [
            ("B", 1, (0.0, 0.0, 0.0)),
            ("B", 2, (3.0, 0.0, 0.0)),
            ("C", 1, (5.0, 0.0, 0.0)),
            ("C", 2, (9.0, 0.0, 0.0)),
        ],
        [
            ("B", 1, (0.0, 0.0, 0.0)),
            ("B", 2, (3.0, 0.0, 0.0)),
            ("C", 1, (40.0, 0.0, 0.0)),
            ("C", 2, (41.0, 0.0, 0.0)),
        ],
    ]
    paths = []
    for index, residues in enumerate(models):
        path = tmp_path / f"ranked_{index}.pdb"
        _write_pdb(path, residues)
        paths.append(str(path))

    analyzer = analyzer_cls(distance_cutoff=8.0, pdb_indices=list(range(len(models))))
    _, _, upstream_unique, upstream_metric = analyzer.analyze_contacts_across_structures(paths)

    ours = contact_persistence([_as_structure(m) for m in models], "B", "C", cutoff=8.0)

    assert ours.n_unique_contacts == upstream_unique
    assert ours.persistence == pytest.approx(upstream_metric, abs=1e-12)


def test_contact_persistence_matches_alphaoracle_on_identical_models(tmp_path):
    # The degenerate case worth pinning: identical models must give exactly 1.0
    # in both implementations, not 1.0 +/- a rounding error.
    from cofold_agent.scoring.consensus import contact_persistence

    analyzer_cls = _alphaoracle_analyzer()
    residues = [
        ("B", 1, (0.0, 0.0, 0.0)),
        ("B", 2, (3.0, 0.0, 0.0)),
        ("C", 1, (5.0, 0.0, 0.0)),
        ("C", 2, (7.5, 0.0, 0.0)),
    ]
    paths = []
    for index in range(4):
        path = tmp_path / f"ranked_{index}.pdb"
        _write_pdb(path, residues)
        paths.append(str(path))

    analyzer = analyzer_cls(distance_cutoff=8.0, pdb_indices=list(range(4)))
    _, _, upstream_unique, upstream_metric = analyzer.analyze_contacts_across_structures(paths)
    ours = contact_persistence([_as_structure(residues)] * 4, "B", "C", cutoff=8.0)

    assert upstream_metric == pytest.approx(1.0)
    assert ours.persistence == pytest.approx(upstream_metric, abs=1e-12)
    assert ours.n_unique_contacts == upstream_unique
