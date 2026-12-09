"""TDD regression tests for follow-up review checks:
1. Heavy-atom-only steric clash filter in family/pose_analysis.py
2. Boltz --recycling_steps / --sampling_steps pinning in cofold/lambda_backend.py + coarse triage helper
3. Fail-closed multi-substrate detection & water-model/metal-free guards in barrier/prep_cofold.py
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest


def test_pose_clash_metrics_ignores_hydrogens():
    from structural_modeling_agent.family.pose_analysis import _pose_clash_metrics

    # Protein H at 1.1 A from substrate O (typical H-bond distance) must NOT trigger steric_clash!
    atoms = {
        ("A", "1", "O"): {"protein": True, "resname": "SER", "element": "O", "xyz": np.array([0.0, 0.0, 2.8])},
        ("A", "1", "HG"): {"protein": True, "resname": "SER", "element": "H", "xyz": np.array([0.0, 0.0, 1.1])},
        ("B", "1", "O1"): {"protein": False, "resname": "LIG", "element": "O", "xyz": np.array([0.0, 0.0, 0.0])},
        ("B", "1", "H1"): {"protein": False, "resname": "LIG", "element": "H", "xyz": np.array([0.0, 0.0, 1.8])},
    }
    by_chain = {
        "A": [(k, v) for k, v in atoms.items() if k[0] == "A"],
        "B": [(k, v) for k, v in atoms.items() if k[0] == "B"],
    }
    res = _pose_clash_metrics(atoms, by_chain, {"substrate": "B"}, {"B": {}}, attack_distance=3.0)
    assert res["steric_clash"] is False
    assert res["min_substrate_protein_A"] == pytest.approx(2.8, abs=0.05)


def test_lambda_backend_supports_recycling_and_sampling_steps():
    from structural_modeling_agent.cofold import lambda_backend

    src = inspect.getsource(lambda_backend.worker)
    assert "--recycling_steps" in src
    assert "--sampling_steps" in src


def test_family_cofold_triage_passed_helper():
    from structural_modeling_agent.family import cofold

    assert hasattr(cofold, "triage_passed")
    good = {
        "identity_pass_poses": 10,
        "valid_poses": 10,
        "holo_seating": {"status": "pass"},
        "geometry": {"valid_poses": 10, "near_attack_fraction": 0.3, "mean_iptm": 0.8, "mean_plddt": 0.85},
    }
    bad_low_naf = {
        "identity_pass_poses": 10,
        "valid_poses": 10,
        "holo_seating": {"status": "pass"},
        "geometry": {"valid_poses": 10, "near_attack_fraction": 0.0, "mean_iptm": 0.8, "mean_plddt": 0.85},
    }
    bad_low_conf = {
        "identity_pass_poses": 10,
        "valid_poses": 10,
        "holo_seating": {"status": "pass"},
        "geometry": {"valid_poses": 10, "near_attack_fraction": 0.3, "mean_iptm": 0.3, "mean_plddt": 0.4},
    }
    assert cofold.triage_passed(good) is True
    assert cofold.triage_passed(bad_low_naf) is False
    assert cofold.triage_passed(bad_low_conf) is False


def test_prep_cofold_rejects_silent_multi_substrate_merge_and_matches_water_model(tmp_path):
    from structural_modeling_agent.barrier import prep_cofold

    # Two distinct substrate chains (D and E) must NOT be silently concatenated into one SUB residue
    pdb = tmp_path / "two_sub.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
        "HETATM    2  PA  ATP B   1       3.000   0.000   0.000  1.00 90.00           P\n"
        "HETATM    3  PG  ATP B   1       5.000   0.000   0.000  1.00 90.00           P\n"
        "HETATM    4  MG  MG  C   1       4.000   1.000   0.000  1.00 90.00          MG\n"
        "HETATM    5  O1  LG1 D   1       6.000   0.000   0.000  1.00 90.00           O\n"
        "HETATM    6  N1  LG2 E   1       7.000   0.000   0.000  1.00 90.00           N\n"
        "END\n"
    )
    with pytest.raises(ValueError, match="Multiple.*substrate"):
        prep_cofold.split_cofold(pdb, tmp_path / "out")

    # build_tleap should not hardcode tip3p for non-tip3p water models and should skip install_c4 when has_metal=False
    src = inspect.getsource(prep_cofold.build_tleap)
    assert "if ion_set == \"1264\" and has_metal:" in src or "if has_metal and ion_set == \"1264\":" in src
    assert "frcmod.ions234lm_1264_{" in src and "water_model.lower()" in src
