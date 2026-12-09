"""TDD regression tests for Milestone 4: deterministic stage gating, multi-site evaluation & benchmark de-hardcoding."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def test_pose_analysis_evaluates_all_cofactor_copies_in_multisite_oligomer(tmp_path):
    from structural_modeling_agent.family.pose_analysis import analyze_outputs

    pdir = tmp_path / "preds"
    pdir.mkdir()
    seq = "G"
    seq_sha = hashlib.sha256(seq.encode()).hexdigest()

    atp_cif = tmp_path / "ATP.cif"
    atp_cif.write_text(
        "data_ATP\n_chem_comp.id ATP\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nATP PA P\nATP O3A O\n"
    )
    # Homodimer (chains A, B) with TWO ATP copies (chains C and D) and substrate (chain E).
    # Substrate is far (20 A) from site C, but in near-attack geometry (3.0 A, 180 deg) with site D!
    pdb = pdir / "pred_model_0.pdb"
    lines = [
        "ATOM      1  N   GLY A   1       0.000   0.000   2.500  1.00 90.00           N",
        "ATOM      2  CA  GLY A   1       1.450   0.000   2.500  1.00 90.00           C",
        "ATOM      3  C   GLY A   1       2.450   1.000   2.500  1.00 90.00           C",
        "ATOM      4  O   GLY A   1       2.450   2.200   2.500  1.00 90.00           O",
        "ATOM      5  N   GLY B   1      20.000   0.000   2.500  1.00 90.00           N",
        "ATOM      6  CA  GLY B   1      21.450   0.000   2.500  1.00 90.00           C",
        "ATOM      7  C   GLY B   1      22.450   1.000   2.500  1.00 90.00           C",
        "ATOM      8  O   GLY B   1      22.450   2.200   2.500  1.00 90.00           O",
        # Site 0 (chain C): at origin
        "HETATM    9  PA  ATP C   1       0.000   0.000   0.000  1.00 90.00           P",
        "HETATM   10  O3A ATP C   1      -1.500   0.000   0.000  1.00 90.00           O",
        # Site 1 (chain D): at x=20
        "HETATM   11  PA  ATP D   1      20.000   0.000   0.000  1.00 90.00           P",
        "HETATM   12  O3A ATP D   1      18.500   0.000   0.000  1.00 90.00           O",
        # Substrate (chain E): at x=23.0 -> 3.0 A and 180 deg from site D, 23.0 A from site C
        "HETATM   13  O1  LIG E   1      23.000   0.000   0.000  1.00 90.00           O",
        "END",
    ]
    pdb.write_text("\n".join(lines) + "\n")
    sha = hashlib.sha256(pdb.read_bytes()).hexdigest()
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({
        "input_sha256": "abc",
        "predictions": [{"path": str(pdb), "sha256": sha}],
        "chemical_component_sources": {"ATP": {"path": str(atp_cif), "sha256": hashlib.sha256(atp_cif.read_bytes()).hexdigest()}},
        "ligand_atom_maps": {"E": {"atoms": {"0": {"name": "O1", "element": "O"}}}},
    }))
    job = {
        "id": "j1", "accession": "A1", "step": 1, "input_sha256": "abc",
        "sequence_sha256": seq_sha, "expected_predictions": 1,
        "entities": {"ATP": ["C", "D"], "substrate": "E"},
        "modeling_input": {
            "enzyme_state": {"chains": [{"source": "primary"}, {"source": "primary"}]},
            "geometry": {
                "electrophile": {"kind": "cofactor", "ccd": "ATP", "atom": "PA"},
                "leaving_group": {"kind": "cofactor", "ccd": "ATP", "atom": "O3A"},
                "nucleophile": {"kind": "substrate", "role": "substrate", "reactive_atom_indices": [0]},
                "ideal_angle": 180.0,
            },
        },
    }
    res = analyze_outputs(job, {"prediction_manifest": str(manifest)}, max_workers=1)
    # Must discover the active site on chain D (3.0 A), NOT be blind to it and report 23.0 A on chain C!
    assert res["poses"][0]["distance_A"] == pytest.approx(3.0, abs=0.05)
    assert res["poses"][0]["active_site_chain"] == "D"
    assert res["poses"][0]["n_evaluated_sites"] == 2


def test_step2_gated_on_failed_step1(tmp_path):
    from structural_modeling_agent.family import cofold

    assert hasattr(cofold, "step1_gate_reason")
    # Write a completed Step-1 job with 0% near-attack fraction / seating artifact
    s1_dir = tmp_path / "jobs" / "job_step1"
    s1_dir.mkdir(parents=True)
    (s1_dir / "complete.json").write_text(json.dumps({
        "job": {"accession": "ACC1", "step": 1},
        "analysis": {
            "identity_pass_poses": 50,
            "valid_poses": 50,
            "holo_seating": {"status": "warning_seating_artifact"},
            "geometry": {"valid_poses": 50, "near_attack_fraction": 0.0},
        },
    }))
    reason = cofold.step1_gate_reason(tmp_path, "ACC1")
    assert reason is not None and ("seating" in reason.lower() or "near_attack" in reason.lower())

    # Viable Step 1 should return None (not gated out)
    s1_ok = tmp_path / "jobs" / "job_step1_ok"
    s1_ok.mkdir(parents=True)
    (s1_ok / "complete.json").write_text(json.dumps({
        "job": {"accession": "ACC2", "step": 1},
        "analysis": {
            "identity_pass_poses": 50,
            "valid_poses": 50,
            "holo_seating": {"status": "pass"},
            "geometry": {"valid_poses": 50, "near_attack_fraction": 0.4},
        },
    }))
    assert cofold.step1_gate_reason(tmp_path, "ACC2") is None


def test_barrier_workflow_enforces_preparation_and_protonation_audit_gate():
    from structural_modeling_agent.barrier import workflow as bw

    assert hasattr(bw, "check_preparation_gate")
    with pytest.raises(ValueError, match="physical"):
        bw.check_preparation_gate({"status": "parameterized_PHYSICAL_CHECK_FAILED_review"}, {})
    with pytest.raises(ValueError, match="protonation"):
        bw.check_preparation_gate(
            {"status": "inputs_prepared_requires_chemical_review", "protonation_audit": {"verdict": "protonation_REVIEW_REQUIRED"}},
            {"protonation_reviewed": True},
        )
    # Explicitly resolving the protonation discrepancy clears the gate
    bw.check_preparation_gate(
        {"status": "inputs_prepared_requires_chemical_review", "protonation_audit": {"verdict": "protonation_REVIEW_REQUIRED"}},
        {"protonation_reviewed": True, "protonation_discrepancy_resolution": "Paired HIP/HIE arms declared"},
    )


def test_sampling_workflow_enforces_preparation_study_gate():
    from structural_modeling_agent.sampling import workflow as sw

    assert hasattr(sw, "check_preparation_gate")
    with pytest.raises(ValueError, match="preparation"):
        sw.check_preparation_gate(
            {"preparation_studies": {"prep1": {"status": "failed"}}},
            objective="prepare_sampling",
        )
    # Passing preparation study clears the gate
    sw.check_preparation_gate(
        {"preparation_studies": {"prep1": {"status": "ready_for_sampling"}}},
        objective="prepare_sampling",
    )


def test_paired_analysis_has_no_hardcoded_as9_benchmark_literal():
    src = (Path(__file__).resolve().parents[1] / "family" / "paired_analysis.py").read_text()
    assert "AS9 benchmark" not in src
