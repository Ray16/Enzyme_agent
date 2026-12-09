"""TDD tests for Opt #4: deterministic MD prep operator & RDKit-graph-verified barrier prep."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def test_sampling_deterministic_prep_operator_structure_inventory_and_cache(tmp_path):
    from structural_modeling_agent.sampling import preparation

    assert hasattr(preparation, "run_deterministic_operator")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 90.00           C\n"
        "HETATM    3  PA  ATP B   1       4.000   0.000   0.000  1.00 90.00           P\n"
        "HETATM    4  MG  MG  C   1       4.000   2.100   0.000  1.00 90.00          MG\n"
        "END\n"
    )
    sha = hashlib.sha256(pdb.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    res1 = preparation.run_deterministic_operator(
        "structure_inventory",
        tmp_path / "op1",
        inputs=[{"path": str(pdb), "sha256": sha, "name": "complex.pdb"}],
        params={},
        authorize=lambda p: Path(p).resolve(),
        cache_dir=cache,
    )
    assert res1["status"] == "operator_complete_requires_review"
    assert res1["cached"] is False
    inv = json.loads(Path(res1["artifacts"][0]["path"]).read_text())
    assert inv["protein_chains"] == ["A"]
    assert "ATP" in inv["het_resnames"] and "MG" in inv["het_resnames"]

    # Second call with identical inputs hits cache deterministically
    res2 = preparation.run_deterministic_operator(
        "structure_inventory",
        tmp_path / "op2",
        inputs=[{"path": str(pdb), "sha256": sha, "name": "complex.pdb"}],
        params={},
        authorize=lambda p: Path(p).resolve(),
        cache_dir=cache,
    )
    assert res2["cached"] is True

    # Unknown operator must fail closed
    with pytest.raises(ValueError, match="Unsupported deterministic operator"):
        preparation.run_deterministic_operator(
            "nonexistent_op", tmp_path / "op3", inputs=[], params={}, authorize=lambda p: Path(p)
        )


def test_prep_cofold_rdkit_graph_verification_catches_charge_and_graph_mutation(tmp_path):
    from structural_modeling_agent.barrier import prep_cofold

    assert hasattr(prep_cofold, "verify_rdkit_substrate_graph")
    # Minimal acetate [O-]C(=O)C: 4 heavy atoms (C, C, O, O), net charge -1
    good_mol2 = tmp_path / "good.mol2"
    good_mol2.write_text(
        "@<TRIPOS>MOLECULE\nSUB\n7 6 1 0 0\nSMALL\nbcc\n\n"
        "@<TRIPOS>ATOM\n"
        "1 C1  0.000 0.000 0.000 c3 1 SUB -0.100\n"
        "2 C2  1.500 0.000 0.000 c  1 SUB  0.800\n"
        "3 O1  2.100 1.100 0.000 o  1 SUB -0.850\n"
        "4 O2  2.100 -1.100 0.000 o 1 SUB -0.850\n"
        "5 H1 -0.350 0.900 0.000 hc 1 SUB  0.000\n"
        "6 H2 -0.350 -0.450 0.800 hc 1 SUB 0.000\n"
        "7 H3 -0.350 -0.450 -0.800 hc 1 SUB 0.000\n"
        "@<TRIPOS>BOND\n"
        "1 1 2 1\n2 2 3 2\n3 2 4 1\n4 1 5 1\n5 1 6 1\n6 1 7 1\n"
    )
    rep = prep_cofold.verify_rdkit_substrate_graph(
        good_mol2, expected_net_charge=-1, smiles="CC(=O)[O-]"
    )
    assert rep["verified"] is True
    assert rep["heavy_atom_count"] == 4

    # Wrong charge (-2 instead of -1) must fail closed
    with pytest.raises(ValueError, match="charge"):
        prep_cofold.verify_rdkit_substrate_graph(
            good_mol2, expected_net_charge=-2, smiles="CC(=O)[O-]"
        )

    # Wrong SMILES graph (propionate vs acetate -> heavy atom count mismatch) must fail closed
    with pytest.raises(ValueError, match="heavy-atom|formula|graph|composition"):
        prep_cofold.verify_rdkit_substrate_graph(
            good_mol2, expected_net_charge=-1, smiles="CCC(=O)[O-]"
        )


def test_prep_cofold_build_tleap_fails_closed_on_unsupported_cofactor(tmp_path):
    from structural_modeling_agent.barrier import prep_cofold

    with pytest.raises(ValueError, match="Unsupported cofactor"):
        prep_cofold.build_tleap(tmp_path, "SUB", cofactor_resname="UNSUPPORTED_COF_XYZ")
