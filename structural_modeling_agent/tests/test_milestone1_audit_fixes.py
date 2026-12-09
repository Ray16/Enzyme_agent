"""TDD regression tests for Milestone 1: scoring/promotion false positives & chemical/gate bugs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def _write_pdb(
    path: Path,
    *,
    donor_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    leaving_xyz: tuple[float, float, float] = (-1.5, 0.0, 0.0),
    protein_shift: tuple[float, float, float] = (0.0, 0.0, 4.0),
    missing_protein_atom: bool = False,
) -> Path:
    lines = []
    serial = 1
    px, py, pz = protein_shift
    prot_atoms = [
        ("N", "N", (px, py, pz)),
        ("CA", "C", (px + 1.45, py, pz)),
        ("C", "C", (px + 2.45, py + 1.0, pz)),
    ]
    if not missing_protein_atom:
        prot_atoms.append(("O", "O", (px + 2.45, py + 2.2, pz)))
    for name, elem, (x, y, z) in prot_atoms:
        lines.append(
            f"ATOM  {serial:5d}  {name:<3s} GLY A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00          {elem:>2s}"
        )
        serial += 1
    for name, elem, (x, y, z) in [("PA", "P", center_xyz), ("O3A", "O", leaving_xyz)]:
        lines.append(
            f"HETATM{serial:5d}  {name:<3s} ATP B   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00          {elem:>2s}"
        )
        serial += 1
    dx, dy, dz = donor_xyz
    lines.append(
        f"HETATM{serial:5d}  {'O1':<3s} LIG C   1    {dx:8.3f}{dy:8.3f}{dz:8.3f}  1.00 90.00          {'O':>2s}"
    )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_minimal_atp_cif(path: Path) -> Path:
    path.write_text(
        "data_ATP\n"
        "_chem_comp.id ATP\n"
        "loop_\n"
        "_chem_comp_atom.comp_id\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "ATP PA P\n"
        "ATP O3A O\n"
    )
    return path


def test_pose_analysis_parses_confidence_and_excludes_clashes_and_identity_fails(tmp_path):
    from structural_modeling_agent.family.pose_analysis import analyze_outputs

    pdir = tmp_path / "preds"
    pdir.mkdir()
    seq = "G"
    seq_sha = hashlib.sha256(seq.encode()).hexdigest()
    atp_cif = _write_minimal_atp_cif(tmp_path / "ATP.cif")

    # Pose 0: genuine Burgi-Dunitz (~107 deg, 3.0 A) + high confidence
    p0 = _write_pdb(pdir / "pred_model_0.pdb", donor_xyz=(0.877, 2.869, 0.0))
    (pdir / "confidence_pred_model_0.json").write_text(
        json.dumps({"confidence_score": 0.91, "ptm": 0.90, "iptm": 0.87, "complex_plddt": 0.93})
    )
    # Pose 1: clashing 0.4 A / 175 deg
    p1 = _write_pdb(pdir / "pred_model_1.pdb", donor_xyz=(0.398, 0.035, 0.0))
    (pdir / "confidence_pred_model_1.json").write_text(
        json.dumps({"confidence_score": 0.85, "ptm": 0.85, "iptm": 0.82, "complex_plddt": 0.88})
    )
    # Pose 2: identity failure (missing protein O)
    p2 = _write_pdb(pdir / "pred_model_2.pdb", donor_xyz=(2.9, 0.1, 0.0), missing_protein_atom=True)
    (pdir / "confidence_pred_model_2.json").write_text(
        json.dumps({"confidence_score": 0.90, "ptm": 0.90, "iptm": 0.90, "complex_plddt": 0.90})
    )

    manifest = tmp_path / "prediction_manifest.json"
    manifest.write_text(json.dumps({
        "input_sha256": "abc",
        "predictions": [{"path": str(p), "sha256": _sha(p)} for p in (p0, p1, p2)],
        "chemical_component_sources": {"ATP": {"path": str(atp_cif), "sha256": _sha(atp_cif)}},
        "ligand_atom_maps": {"C": {"atoms": {"0": {"name": "O1", "element": "O"}}}},
    }))
    job = {
        "id": "j1",
        "accession": "A1",
        "step": 2,
        "input_sha256": "abc",
        "sequence_sha256": seq_sha,
        "expected_predictions": 3,
        "entities": {"ATP": ["B"], "substrate": "C"},
        "modeling_input": {
            "enzyme_state": {"chains": [{"source": "primary"}]},
            "geometry": {
                "electrophile": {"kind": "cofactor", "ccd": "ATP", "atom": "PA"},
                "leaving_group": {"kind": "cofactor", "ccd": "ATP", "atom": "O3A"},
                "nucleophile": {"kind": "substrate", "role": "substrate", "reactive_atom_indices": [0]},
                "ideal_angle": 107.0,
            },
        },
    }
    res = analyze_outputs(job, {"prediction_manifest": str(manifest)}, max_workers=1)
    assert res["poses"][0]["iptm"] == pytest.approx(0.87)
    assert res["poses"][0]["complex_plddt"] == pytest.approx(0.93)
    assert res["poses"][1]["steric_clash"] is True
    assert res["poses"][2]["identity_issues"]
    # Only pose 0 is valid (not clashing, identity pass) -> weighted angle must reflect pose 0 (~107 deg), NOT 175 deg
    assert res["geometry"]["valid_poses"] == 1
    assert res["geometry"]["weighted_attack_angle_deg"] == pytest.approx(107.0, abs=1.0)
    assert res["geometry"]["weighted_angle_deviation_deg"] == pytest.approx(0.0, abs=1.0)


def test_promote_rejects_identity_failed_and_ranks_burgi_dunitz_over_decoys(tmp_path):
    from structural_modeling_agent.family.promote import _select_best_pose, promote_family_cofold

    # Identity-failed ensemble must raise ValueError in _select_best_pose
    bad_pdb = _write_pdb(tmp_path / "bad.pdb", donor_xyz=(1.0, 0.0, 0.0), missing_protein_atom=True)
    bad_complete = tmp_path / "bad_complete.json"
    bad_complete.write_text(json.dumps({
        "analysis": {
            "poses": [{"path": str(bad_pdb), "distance_A": 1.0, "angle_deg": 175.0, "identity_issues": ["protein_heavy_atoms:A"]}]
        }
    }))
    with pytest.raises(ValueError):
        _select_best_pose(bad_complete)

    # Ranking: genuine BD 107 deg beats surface 20 A / 172 deg, seating artifact, and low-confidence decoy
    good_pdb = _write_pdb(tmp_path / "good.pdb", donor_xyz=(0.877, 2.869, 0.0))
    good_complete = tmp_path / "good_complete.json"
    good_complete.write_text(json.dumps({
        "analysis": {
            "ideal_angle": 107.0,
            "poses": [{"path": str(good_pdb), "distance_A": 3.0, "angle_deg": 107.0, "identity_issues": [], "steric_clash": False, "iptm": 0.88, "complex_plddt": 0.91}]
        }
    }))
    surf_pdb = _write_pdb(tmp_path / "surf.pdb", donor_xyz=(19.8, 2.8, 0.0))
    surf_complete = tmp_path / "surf_complete.json"
    surf_complete.write_text(json.dumps({
        "analysis": {
            "ideal_angle": 107.0,
            "poses": [{"path": str(surf_pdb), "distance_A": 20.0, "angle_deg": 172.0, "identity_issues": [], "steric_clash": False, "iptm": 0.88, "complex_plddt": 0.91}]
        }
    }))
    report_dir = tmp_path / "analysis"
    report_dir.mkdir()
    (report_dir / "family_modeling_report.json").write_text(json.dumps({
        "schema_version": "family-cofold-1.0",
        "kind": "family_cofold_report",
        "source_discovery_run": str(tmp_path),
        "candidates": [
            {
                "accession": "SURFACE_20A",
                "enzyme_name": "Surf",
                "family_id": "F1",
                "steps": [{
                    "step": 2, "analysis_arm": "unrestrained",
                    "weighted_attack_angle_deg": 172.0, "harmonic_distance_A": 20.0,
                    "near_attack_fraction": 0.0, "ideal_angle": 107.0,
                    "weighted_angle_deviation_deg": 65.0,
                    "holo_seating_status": "pass", "identity_pass_poses": 50, "valid_poses": 50,
                    "mean_iptm": 0.88, "mean_plddt": 0.91,
                    "result_path": str(surf_complete), "result_sha256": _sha(surf_complete),
                }],
            },
            {
                "accession": "LOW_CONF",
                "enzyme_name": "LowC",
                "family_id": "F1",
                "steps": [{
                    "step": 2, "analysis_arm": "unrestrained",
                    "weighted_attack_angle_deg": 107.0, "harmonic_distance_A": 2.9,
                    "near_attack_fraction": 1.0, "ideal_angle": 107.0,
                    "weighted_angle_deviation_deg": 0.0,
                    "holo_seating_status": "pass", "identity_pass_poses": 50, "valid_poses": 50,
                    "mean_iptm": 0.22, "mean_plddt": 0.35,
                    "result_path": str(good_complete), "result_sha256": _sha(good_complete),
                }],
            },
            {
                "accession": "SEATING_ARTIFACT",
                "enzyme_name": "Seat",
                "family_id": "F1",
                "steps": [{
                    "step": 2, "analysis_arm": "unrestrained",
                    "weighted_attack_angle_deg": 107.0, "harmonic_distance_A": 2.9,
                    "near_attack_fraction": 1.0, "ideal_angle": 107.0,
                    "weighted_angle_deviation_deg": 0.0,
                    "holo_seating_status": "warning_seating_artifact", "identity_pass_poses": 50, "valid_poses": 50,
                    "mean_iptm": 0.88, "mean_plddt": 0.91,
                    "result_path": str(good_complete), "result_sha256": _sha(good_complete),
                }],
            },
            {
                "accession": "GOOD_BD107",
                "enzyme_name": "Good",
                "family_id": "F1",
                "steps": [{
                    "step": 2, "analysis_arm": "unrestrained",
                    "weighted_attack_angle_deg": 107.0, "harmonic_distance_A": 3.0,
                    "near_attack_fraction": 1.0, "ideal_angle": 107.0,
                    "weighted_angle_deviation_deg": 0.0,
                    "holo_seating_status": "pass", "identity_pass_poses": 50, "valid_poses": 50,
                    "mean_iptm": 0.88, "mean_plddt": 0.91,
                    "result_path": str(good_complete), "result_sha256": _sha(good_complete),
                }],
            },
        ],
    }))
    promo = promote_family_cofold(tmp_path, top_k=2, step=2, arm="unrestrained")
    manifest = json.loads(Path(promo["md_promotion_path"]).read_text())
    accs = [c["accession"] for c in manifest["candidates"]]
    assert accs[0] == "GOOD_BD107"
    assert "LOW_CONF" not in accs
    assert "SEATING_ARTIFACT" not in accs


def test_mlmm_gate_ignores_peptide_and_disulfide_bonds_but_catches_real_clash():
    from structural_modeling_agent.mlmm.gate import GateReport, _check_clashes
    from structural_modeling_agent.mlmm.spec import AtomRef, MLMMSpec, ReactionStep
    from structural_modeling_agent.mlmm.structure import Atom, Structure

    spec = MLMMSpec(
        system_id="sys",
        net_charge=0,
        step=ReactionStep(
            step_id="s1",
            nucleophile=AtomRef("O1", 1, "LIG", "C"),
            electrophile=AtomRef("PA", 1, "ATP", "B"),
        ),
        active_site_radius=6.0,
    )
    # Peptide bond C(1)-N(2) at 1.33 A and disulfide SG(10)-SG(20) at 1.85 A -> PASS
    atoms_ok = [
        Atom(1, "C", "ALA", "A", 1, "", "C", np.array([0.0, 0.0, 0.0]), 1.0, ""),
        Atom(2, "N", "GLY", "A", 2, "", "N", np.array([1.33, 0.0, 0.0]), 1.0, ""),
        Atom(3, "SG", "CYX", "A", 10, "", "S", np.array([0.0, 3.0, 0.0]), 1.0, ""),
        Atom(4, "SG", "CYX", "A", 20, "", "S", np.array([1.85, 3.0, 0.0]), 1.0, ""),
        Atom(5, "PA", "ATP", "B", 1, "", "P", np.array([4.0, 0.0, 0.0]), 1.0, ""),
    ]
    rep_ok = GateReport(system_id="sys", step_id="s1")
    _check_clashes(Structure(atoms=atoms_ok, path=Path("ok.pdb")), spec, rep_ok)
    assert rep_ok.checks[0].status == "PASS"

    # Non-bonded overlap CA(1)-CA(5) at 1.20 A -> FAIL
    atoms_bad = list(atoms_ok) + [
        Atom(6, "CA", "VAL", "A", 5, "", "C", np.array([0.0, 1.20, 0.0]), 1.0, ""),
    ]
    rep_bad = GateReport(system_id="sys", step_id="s1")
    _check_clashes(Structure(atoms=atoms_bad, path=Path("bad.pdb")), spec, rep_bad)
    assert rep_bad.checks[0].status == "FAIL"


def test_validation_phosphate_diester_chirality_and_substrate_cofactor_clash():
    from structural_modeling_agent.validation import _check_ligand_environment, _substrate_spec

    # Phosphate diester monoanion has resonance-equivalent O-/=O; must not raise unspecified chirality
    spec = _substrate_spec({
        "component_index": 0,
        "role": "substrate",
        "modeling_smiles": "COP(=O)([O-])OCC",
    })
    assert spec["modeling_smiles"]

    # Substrate-cofactor clash (< 1.5 A) must fail _check_ligand_environment even when protein is fine
    atoms = {
        ("A", "1", "CA"): {"protein": True, "resname": "ALA", "element": "C", "xyz": np.array([0.0, 0.0, 3.5])},
        ("B", "1", "PA"): {"protein": False, "resname": "ATP", "element": "P", "xyz": np.array([0.0, 0.0, 0.0])},
        ("C", "1", "O1"): {"protein": False, "resname": "LIG", "element": "O", "xyz": np.array([0.4, 0.0, 0.0])},
    }
    by_chain = {
        "A": [(("A", "1", "CA"), atoms[("A", "1", "CA")])],
        "B": [(("B", "1", "PA"), atoms[("B", "1", "PA")])],
        "C": [(("C", "1", "O1"), atoms[("C", "1", "O1")])],
    }
    entities = [
        {"chain": "A", "kind": "protein"},
        {"chain": "B", "kind": "cofactor", "ccd": "ATP"},
        {"chain": "C", "kind": "substrate"},
    ]
    plan = {"ligand_environment": {"contact_radius_A": 5.0, "clash_distance_A": 1.5, "minimum_contact_atoms": 1, "maximum_clashing_atoms": 0}}
    checks = _check_ligand_environment(by_chain, plan, entities)
    assert any(c["status"] == "fail" for c in checks)


def test_msa_valid_csv_accepts_orphan_protein(tmp_path):
    from structural_modeling_agent.msa import digest, valid_csv

    seq = "ACDEFGHIKLMNPQRSTVWY"
    csv_path = tmp_path / "orphan.csv"
    content = f"key,sequence\n-1,{seq}\n"
    csv_path.write_text(content)
    csv_path.with_suffix(".json").write_text(json.dumps({
        "alignment_policy": "full_server_alignment_v1",
        "csv_sha256": digest(content.encode()),
        "sequence_sha256": digest(seq.encode()),
    }))
    assert valid_csv(csv_path, seq) is True


def test_protonation_audit_parses_chain_and_keys_by_chain_resid(tmp_path):
    from structural_modeling_agent.barrier.protonation_audit import parse_pka

    pka = tmp_path / "test.pka"
    pka.write_text(
        "SUMMARY OF THIS PREDICTION\n"
        "       Group      pKa  model-pKa   ligand atom-type\n"
        "   ASP  42 A     3.80       3.80\n"
        "   ASP  42 B     6.90       3.80\n"
        "----------------------------------------\n"
    )
    rows = parse_pka(pka)
    assert len(rows) == 2
    # Must preserve chain distinction between A:42 and B:42
    assert rows[0][2] == "A" and rows[1][2] == "B"


def test_barrier_fullsystem_propagates_multiplicity(monkeypatch, tmp_path):
    import inspect
    from structural_modeling_agent.barrier import fullsystem

    src = inspect.getsource(fullsystem.full_system_barrier)
    assert "spin=1" not in src
    assert "multiplicity" in src


def test_barrier_prepare_passes_cofactor_and_metal_to_protonation_audit():
    import inspect
    from structural_modeling_agent.barrier import prepare

    src = inspect.getsource(prepare._protonation_audit)
    assert "cofactor_resn" in src
    assert "metal_resn" in src
