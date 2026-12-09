#!/usr/bin/env python3
"""Offline deterministic before/after benchmark for structural_modeling_agent audit fixes.

Runs purely on synthetic in-memory / temp-dir fixtures with zero live GPU, network,
MD, or QM/MM execution. Prints a JSON summary and human-readable PASS/FAIL table.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_minimal_pdb(
    path: Path,
    *,
    donor_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    leaving_xyz: tuple[float, float, float] = (-1.5, 0.0, 0.0),
    protein_shift: tuple[float, float, float] = (0.0, -1.5, 2.5),
    missing_protein_atom: bool = False,
) -> Path:
    """Write a minimal valid 1-residue protein (GLY) + cofactor (ATP) + substrate (LIG) PDB."""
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
    # Cofactor chain B (ATP minimal atoms: PA, O3A)
    for name, elem, (x, y, z) in [
        ("PA", "P", center_xyz),
        ("O3A", "O", leaving_xyz),
    ]:
        lines.append(
            f"HETATM{serial:5d}  {name:<3s} ATP B   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00          {elem:>2s}"
        )
        serial += 1
    # Substrate chain C (O1)
    dx, dy, dz = donor_xyz
    lines.append(
        f"HETATM{serial:5d}  {'O1':<3s} LIG C   1    {dx:8.3f}{dy:8.3f}{dz:8.3f}  1.00 90.00          {'O':>2s}"
    )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bench_cofold_scoring_and_promotion() -> dict[str, dict]:
    """Benchmark 1: Cofold scoring & promotion false-positive separation."""
    from structural_modeling_agent.family.pose_analysis import analyze_outputs
    from structural_modeling_agent.family.promote import promote_family_cofold

    results = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        seq = "G"
        seq_sha = hashlib.sha256(seq.encode()).hexdigest()
        atp_cif = root / "ATP.cif"
        atp_cif.write_text(
            "data_ATP\n_chem_comp.id ATP\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nATP PA P\nATP O3A O\n"
        )

        def build_candidate(
            acc: str,
            pose_specs: list[dict],
            *,
            step: int = 2,
            ideal_angle: float = 107.0,
        ):
            cdir = root / "jobs" / acc
            pdir = cdir / "preds"
            pdir.mkdir(parents=True, exist_ok=True)
            preds = []
            for idx, ps in enumerate(pose_specs):
                pdb = pdir / f"pred_model_{idx}.pdb"
                _write_minimal_pdb(
                    pdb,
                    donor_xyz=ps["donor_xyz"],
                    protein_shift=ps.get("protein_shift", (0.0, -1.5, 2.5)),
                    missing_protein_atom=ps.get("missing_protein_atom", False),
                )
                if "confidence" in ps:
                    conf_path = pdir / f"confidence_pred_model_{idx}.json"
                    conf_path.write_text(json.dumps(ps["confidence"]))
                preds.append({"path": str(pdb), "sha256": _sha256(pdb)})
            manifest_path = cdir / "prediction_manifest.json"
            manifest = {
                "input_sha256": f"in_{acc}",
                "predictions": preds,
                "chemical_component_sources": {"ATP": {"path": str(atp_cif), "sha256": _sha256(atp_cif)}},
                "ligand_atom_maps": {"C": {"atoms": {"0": {"name": "O1", "element": "O"}}}},
            }
            manifest_path.write_text(json.dumps(manifest))
            job = {
                "id": acc,
                "accession": acc,
                "enzyme_name": acc,
                "family_id": "FAM1",
                "step": step,
                "input_sha256": f"in_{acc}",
                "sequence_sha256": seq_sha,
                "expected_predictions": len(preds),
                "entities": {"ATP": ["B"], "substrate": "C"},
                "modeling_input": {
                    "enzyme_state": {"chains": [{"source": "primary"}]},
                    "geometry": {
                        "electrophile": {"kind": "cofactor", "ccd": "ATP", "atom": "PA"},
                        "leaving_group": {"kind": "cofactor", "ccd": "ATP", "atom": "O3A"},
                        "nucleophile": {"kind": "substrate", "role": "substrate", "reactive_atom_indices": [0]},
                        "ideal_angle": ideal_angle,
                    },
                },
            }
            receipt = {
                "prediction_manifest": str(manifest_path),
                "prediction_dir": str(pdir),
                "numerical_profile": "exact",
            }
            analysis = analyze_outputs(job, receipt, max_workers=1)
            complete_path = cdir / "complete.json"
            complete_path.write_text(json.dumps({"job": job, "receipt": receipt, "analysis": analysis}))
            return complete_path, analysis

        # Genuine active-site Burgi-Dunitz (~107 deg, 3.0 A) pose
        # leaving = (-1.5, 0, 0), center = (0,0,0) -> vector center->leaving is (-1, 0, 0).
        # For angle ~107 deg, cos(107) ~ -0.2924 -> donor at (+0.88, 2.87, 0) gives d=3.0, angle=107.0 deg.
        good_conf = {"confidence_score": 0.90, "ptm": 0.90, "iptm": 0.88, "complex_plddt": 0.92, "complex_iplddt": 0.89}
        low_conf = {"confidence_score": 0.25, "ptm": 0.30, "iptm": 0.20, "complex_plddt": 0.35, "complex_iplddt": 0.25}

        c_good, a_good = build_candidate(
            "GOOD_BD107",
            [{"donor_xyz": (0.877, 2.869, 0.0), "confidence": good_conf} for _ in range(4)],
        )
        # Surface-drifting 20 A / 172 deg decoy
        c_surf, a_surf = build_candidate(
            "DECOY_SURFACE_20A",
            [{"donor_xyz": (19.805, 2.783, 0.0), "confidence": good_conf} for _ in range(4)],
        )
        # Clashing 0.4 A / 175 deg decoy
        c_clash, a_clash = build_candidate(
            "DECOY_CLASH_04A",
            [{"donor_xyz": (0.398, 0.035, 0.0), "confidence": good_conf} for _ in range(4)],
        )
        # Identity-failed decoy (missing protein O atom, close distance)
        c_ident, a_ident = build_candidate(
            "DECOY_IDENTITY_FAIL",
            [{"donor_xyz": (0.877, 2.869, 0.0), "missing_protein_atom": True, "confidence": good_conf} for _ in range(4)],
        )
        # Low-pLDDT / ipTM decoy (good geometry, awful confidence)
        c_lowc, a_lowc = build_candidate(
            "DECOY_LOW_CONF",
            [{"donor_xyz": (0.877, 2.869, 0.0), "confidence": low_conf} for _ in range(4)],
        )

        # Check 1a: confidence parsed in pose_analysis
        has_conf = all("iptm" in p or "complex_plddt" in p for p in a_good["poses"])
        results["pose_analysis_parses_confidence"] = {"pass": bool(has_conf)}

        # Check 1b: identity-failed poses excluded from valid geometry summary or flagged
        ident_excluded = (a_ident["geometry"].get("valid_poses") == 0) or (a_ident["identity_pass_poses"] == 0 and a_ident["geometry"].get("n_valid_poses") == 0)
        results["identity_fail_excluded_from_score"] = {"pass": bool(ident_excluded)}

        # Check 1c: promote_family_cofold ranks GOOD_BD107 #1 over all 4 decoys
        analysis_dir = root / "analysis"
        analysis_dir.mkdir(exist_ok=True)
        cands = []
        for acc, cpath, ana in [
            ("DECOY_SURFACE_20A", c_surf, a_surf),
            ("DECOY_CLASH_04A", c_clash, a_clash),
            ("DECOY_IDENTITY_FAIL", c_ident, a_ident),
            ("DECOY_LOW_CONF", c_lowc, a_lowc),
            ("GOOD_BD107", c_good, a_good),
        ]:
            geom = ana["geometry"]
            cands.append({
                "accession": acc,
                "enzyme_name": acc,
                "family_id": "FAM1",
                "steps": [{
                    "step": 2,
                    "analysis_arm": "unrestrained",
                    "weighted_attack_angle_deg": geom.get("weighted_attack_angle_deg"),
                    "harmonic_distance_A": geom.get("harmonic_distance_A"),
                    "n_poses": geom.get("n_poses"),
                    "near_attack_fraction": geom.get("near_attack_fraction", 1.0 if acc != "DECOY_SURFACE_20A" else 0.0),
                    "ideal_angle": ana.get("ideal_angle"),
                    "holo_seating_status": (ana.get("holo_seating") or {}).get("status"),
                    "identity_pass_poses": ana.get("identity_pass_poses"),
                    "mean_iptm": geom.get("mean_iptm"),
                    "mean_plddt": geom.get("mean_plddt"),
                    "valid_poses": geom.get("valid_poses"),
                    "result_path": str(cpath),
                    "result_sha256": _sha256(cpath),
                }],
            })
        report_path = analysis_dir / "family_modeling_report.json"
        report_path.write_text(json.dumps({
            "schema_version": "family-cofold-1.0",
            "kind": "family_cofold_report",
            "source_discovery_run": str(root),
            "candidates": cands,
        }))
        try:
            promo = promote_family_cofold(root, top_k=1, step=2, arm="unrestrained")
            md_manifest = json.loads(Path(promo["md_promotion_path"]).read_text())
            top_acc = md_manifest["candidates"][0]["accession"] if md_manifest["candidates"] else None
            results["promotion_ranks_good_bd107_first"] = {
                "pass": top_acc == "GOOD_BD107",
                "top_accession": top_acc,
            }
        except Exception as exc:
            results["promotion_ranks_good_bd107_first"] = {"pass": False, "error": str(exc)}

        # Check 1d: _select_best_pose refuses identity-failed ensemble
        from structural_modeling_agent.family.promote import _select_best_pose
        try:
            _select_best_pose(c_ident)
            results["select_best_pose_rejects_identity_fail"] = {"pass": False}
        except ValueError:
            results["select_best_pose_rejects_identity_fail"] = {"pass": True}

    return results


def bench_chemical_and_gate_integrity() -> dict[str, dict]:
    """Benchmark 2: Chemical & gate integrity checks."""
    results = {}

    # 2a: 27+ chain oligomer YAML generation
    from structural_modeling_agent.scripts.build_step1_inputs import yaml_for
    try:
        chains = [{"sequence": "ACDEFGHIK", "msa": "/tmp/a.csv"} for _ in range(24)]
        cofactors = [{"ccd": "ATP", "count": 2}, {"ccd": "MG", "count": 2}]
        substrates = [{"role": "sub1", "modeling_smiles": "CC(=O)[O-]"}]
        y = yaml_for(chains, cofactors, substrates)
        results["chain_ids_gt_26_yaml"] = {"pass": "id: AA" in y and "id: AC" in y}
    except Exception as exc:
        results["chain_ids_gt_26_yaml"] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}

    # 2b: Multi-substrate role handling in family/queue.py
    from structural_modeling_agent.family.queue import render_jobs
    try:
        src = inspect.getsource(render_jobs)
        # Check whether duplicate substrate roles overwrite vs preserve list or raise/handle
        multi_ok = 'entities[substrate["role"]] = next(labels)' not in src
        results["multi_substrate_role_preserved"] = {"pass": multi_ok}
    except Exception as exc:
        results["multi_substrate_role_preserved"] = {"pass": False, "error": str(exc)}

    # 2c: mlmm/gate.py peptide C(i)-N(i+1) clash check
    from structural_modeling_agent.mlmm.gate import _check_clashes, GateReport
    from structural_modeling_agent.mlmm.structure import Atom, Structure
    from structural_modeling_agent.mlmm.spec import AtomRef, MLMMSpec, ReactionStep
    import numpy as np
    try:
        atoms = [
            Atom(1, "C", "ALA", "A", 1, "", "C", np.array([0.0, 0.0, 0.0]), 1.0, ""),
            Atom(2, "N", "GLY", "A", 2, "", "N", np.array([1.33, 0.0, 0.0]), 1.0, ""),
            Atom(3, "PA", "ATP", "B", 1, "", "P", np.array([4.0, 0.0, 0.0]), 1.0, ""),
        ]
        st = Structure(atoms=atoms, path=Path("synthetic.pdb"))
        spec = MLMMSpec(
            system_id="synthetic",
            net_charge=0,
            step=ReactionStep(
                step_id="test",
                nucleophile=AtomRef("O", 1, "LIG", "C"),
                electrophile=AtomRef("PA", 1, "ATP", "B"),
                leaving_group=AtomRef("O3A", 1, "ATP", "B"),
            ),
            active_site_radius=6.0,
        )
        rep = GateReport(system_id="synthetic", step_id="test")
        _check_clashes(st, spec, rep)
        clash_check = next(c for c in rep.checks if c.name == "steric_clashes")
        results["mlmm_gate_ignores_peptide_bond_clash"] = {
            "pass": clash_check.status == "PASS",
            "status": clash_check.status,
            "detail": clash_check.detail,
        }
    except Exception as exc:
        results["mlmm_gate_ignores_peptide_bond_clash"] = {"pass": False, "error": str(exc)}

    # 2d: open-shell multiplicity propagation in barrier/fullsystem.py
    from structural_modeling_agent.barrier import fullsystem
    fs_src = inspect.getsource(fullsystem.full_system_barrier)
    results["barrier_fullsystem_propagates_multiplicity"] = {
        "pass": "spin=1" not in fs_src and "multiplicity" in fs_src,
    }

    # 2e: (chain, resid) keying in barrier/protonation_audit.py
    from structural_modeling_agent.barrier import protonation_audit
    pa_src = inspect.getsource(protonation_audit)
    results["protonation_audit_chain_resid_keying"] = {
        "pass": "{r.resid: r.resname for r in u.residues}" not in pa_src,
    }

    # 2f: orphan-protein MSA handling in msa.py
    from structural_modeling_agent.msa import valid_csv, digest
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "orphan.csv"
        seq = "ACDEFGHIKLMNPQRSTVWY"
        content = f"key,sequence\n-1,{seq}\n"
        p.write_text(content)
        p.with_suffix(".json").write_text(json.dumps({
            "alignment_policy": "full_server_alignment_v1",
            "csv_sha256": digest(content.encode()),
            "sequence_sha256": digest(seq.encode()),
        }))
        results["msa_accepts_orphan_protein"] = {"pass": bool(valid_csv(p, seq))}

    return results


def bench_orchestration_reuse_and_bloat() -> dict[str, dict]:
    """Benchmark 3: Orchestration, reuse & checkpoint/token bloat."""
    results = {}

    # 3a: check_cofold not in _REPEATABLE_READER_NAMES
    from structural_modeling_agent.controller.tool_registry import _REPEATABLE_READER_NAMES
    poll_tools = {"check_cofold", "check_sampling", "check_barrier_calculation"}
    results["polling_tools_not_stalled"] = {
        "pass": not bool(poll_tools & set(_REPEATABLE_READER_NAMES)),
        "still_present": sorted(poll_tools & set(_REPEATABLE_READER_NAMES)),
    }

    # 3b: _protein_completeness payload size on 500-aa fixture
    from structural_modeling_agent.validation import _protein_completeness
    import numpy as np
    atoms = {}
    for resnum in range(1, 501):
        for aname, elem in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            atoms[("A", str(resnum), aname)] = {
                "protein": True,
                "resname": "GLY",
                "element": elem,
                "xyz": np.zeros(3),
            }
    checks = _protein_completeness(atoms, "A", {})
    single_pose_bytes = len(json.dumps(checks))
    est_50_poses_kb = round((single_pose_bytes * 50) / 1024.0, 1)
    results["protein_completeness_500aa_x50_under_100kb"] = {
        "pass": est_50_poses_kb < 100.0,
        "est_50_poses_kb": est_50_poses_kb,
        "n_checks_per_pose": len(checks),
    }

    # 3c: reuse cache key checks expected_predictions / seed / numerical_profile
    from structural_modeling_agent.family.queue import find_reusable
    fr_src = inspect.getsource(find_reusable)
    has_reuse_guards = (
        "expected_predictions" in fr_src
        and "numerical_profile" in fr_src
        and "msa_sha256" in fr_src
    )
    results["reuse_checks_samples_profile_msa"] = {"pass": has_reuse_guards}

    # 3d: executor polling timeout & barrier queue retry cap
    from structural_modeling_agent.family.executor import execute_job
    from structural_modeling_agent.barrier import queue as barrier_queue
    ex_src = inspect.getsource(execute_job)
    bq_src = inspect.getsource(barrier_queue)
    results["executor_has_poll_timeout_and_liveness"] = {
        "pass": ("deadline" in ex_src or "max_wait" in ex_src or "poll_timeout" in ex_src) and "check_owner" in ex_src.split("while receipt.get")[1][:1400] if "while receipt.get" in ex_src else False,
    }
    results["barrier_queue_caps_retries"] = {
        "pass": "max_retries" in bq_src or "retry_limit" in bq_src,
    }

    return results


def main() -> int:
    report = {
        "cofold_scoring_and_promotion": bench_cofold_scoring_and_promotion(),
        "chemical_and_gate_integrity": bench_chemical_and_gate_integrity(),
        "orchestration_reuse_and_bloat": bench_orchestration_reuse_and_bloat(),
    }
    passed = 0
    total = 0
    print("=" * 72)
    print("OFFLINE AUDIT BENCHMARK SUMMARY")
    print("=" * 72)
    for group, checks in report.items():
        print(f"\n[{group}]")
        for name, info in checks.items():
            total += 1
            ok = bool(info.get("pass"))
            if ok:
                passed += 1
            tag = "PASS" if ok else "FAIL"
            extra = {k: v for k, v in info.items() if k != "pass"}
            print(f"  {tag:4s}  {name}" + (f"  {extra}" if extra else ""))
    print(f"\nTOTAL: {passed}/{total} checks passing")
    print("=" * 72)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
