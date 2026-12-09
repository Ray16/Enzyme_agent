"""Opt #2 TDD tests: relaxed triage_passed gate, incremental 15 -> +35 disjoint-seed expansion, pose merging, and direct 50-pose config flag."""
import json
from pathlib import Path

import pytest

from structural_modeling_agent.family import cofold as family_cofold
from structural_modeling_agent.family import queue as family_queue


def test_triage_passed_uses_relaxed_pocket_gate_not_strict_nac_zero():
    # Low-NAC active enzyme: 0% NAC in 15 poses, but well-seated cofactor, high confidence, substrate in pocket (4.8 A)
    low_nac_active = {
        "identity_pass_poses": 15,
        "geometry": {
            "valid_poses": 15,
            "near_attack_fraction": 0.0,
            "min_distance_A": 4.8,
            "harmonic_distance_A": 6.2,
            "mean_iptm": 0.84,
            "mean_plddt": 0.91,
        },
        "holo_seating": {"status": "pass"},
    }
    assert family_cofold.triage_passed(low_nac_active) is True, (
        "Relaxed triage gate must NOT drop low-NAC actives with 0% NAC at 15 poses when pocket/cofactor/confidence are good"
    )

    # Surface-drifting decoy: substrate 17.9 A away
    surface_decoy = {
        "identity_pass_poses": 15,
        "geometry": {
            "valid_poses": 15,
            "near_attack_fraction": 0.0,
            "min_distance_A": 17.9,
            "harmonic_distance_A": 19.2,
            "mean_iptm": 0.81,
            "mean_plddt": 0.90,
        },
        "holo_seating": {"status": "pass"},
    }
    assert family_cofold.triage_passed(surface_decoy) is False

    # Seating artifact decoy
    unseated_decoy = {
        "identity_pass_poses": 15,
        "geometry": {
            "valid_poses": 15,
            "near_attack_fraction": 0.2,
            "min_distance_A": 3.5,
            "harmonic_distance_A": 4.0,
            "mean_iptm": 0.85,
            "mean_plddt": 0.90,
        },
        "holo_seating": {"status": "warning_seating_artifact"},
    }
    assert family_cofold.triage_passed(unseated_decoy) is False


def test_incremental_15_plus_35_expansion_and_merge(tmp_path):
    triage_job = {
        "id": "triage_job_abc",
        "accession": "Q9KZC7",
        "step": 1,
        "input_yaml": str(tmp_path / "input.yaml"),
        "input_sha256": "a" * 64,
        "msa_sha256": "b" * 64,
        "expected_predictions": 15,
        "target_predictions": 50,
        "seed": 42,
        "numerical_profile": "exact",
        "stage": "triage",
    }
    (tmp_path / "input.yaml").write_text("version: 1\nsequences: []\n")

    passing_analysis = {
        "identity_pass_poses": 15,
        "geometry": {
            "valid_poses": 15,
            "near_attack_fraction": 0.0,
            "min_distance_A": 5.1,
            "harmonic_distance_A": 6.5,
            "mean_iptm": 0.80,
            "mean_plddt": 0.88,
        },
        "holo_seating": {"status": "pass"},
    }
    failing_analysis = {
        "identity_pass_poses": 15,
        "geometry": {
            "valid_poses": 15,
            "near_attack_fraction": 0.0,
            "min_distance_A": 18.0,
            "harmonic_distance_A": 20.0,
            "mean_iptm": 0.80,
            "mean_plddt": 0.88,
        },
        "holo_seating": {"status": "pass"},
    }

    assert family_queue.build_expansion_job(triage_job, failing_analysis) is None

    exp_job = family_queue.build_expansion_job(triage_job, passing_analysis)
    assert exp_job is not None
    assert exp_job["expected_predictions"] == 35
    assert exp_job["seed"] != triage_job["seed"]
    assert exp_job["stage"] == "expansion"
    assert exp_job["parent_triage_job_id"] == triage_job["id"]
    assert exp_job["id"] != triage_job["id"]

    # Create fake 15 triage poses + 35 expansion poses and merge them into 50
    def _make_ensemble(base: Path, n: int, seed: int) -> Path:
        ens = base / "ensemble"
        ens.mkdir(parents=True, exist_ok=True)
        preds = []
        for i in range(n):
            pdb = ens / f"model_{i}.pdb"
            pdb.write_text(f"REMARK seed={seed} idx={i}\nEND\n")
            conf = ens / f"confidence_model_{i}.json"
            conf.write_text(json.dumps({"iptm": 0.85, "complex_plddt": 0.90}))
            preds.append({"path": str(pdb), "sha256": family_queue.file_hash(pdb)})
        manifest_path = base / "prediction_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "input_sha256": "a" * 64,
                    "seed": seed,
                    "mode": "exact",
                    "predictions": preds,
                }
            )
        )
        return manifest_path

    m1 = _make_ensemble(tmp_path / "triage_run", 15, seed=42)
    m2 = _make_ensemble(tmp_path / "expansion_run", 35, seed=exp_job["seed"])
    merged = family_queue.merge_pose_ensembles(m1, m2, tmp_path / "merged_50")

    assert merged["total_predictions"] == 50
    assert merged["seeds"] == [42, exp_job["seed"]]
    assert len(list((tmp_path / "merged_50" / "ensemble").glob("*.pdb"))) == 50
    assert len(list((tmp_path / "merged_50" / "ensemble").glob("confidence_*.json"))) == 50


def test_render_jobs_supports_triage_mode_and_direct_full_50_flag(tmp_path):
    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR"
    id_path = tmp_path / "P12345.json"
    id_path.write_text(json.dumps({"primaryAccession": "P12345", "sequence": {"value": seq}}))
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    msa_path = msa_dir / "P12345.csv"
    msa_path.write_text(f"key,sequence\n-1,{seq}\n-1,{seq}\n")
    import hashlib
    msa_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "alignment_policy": "full_server_alignment_v1",
                "csv_sha256": hashlib.sha256(msa_path.read_bytes()).hexdigest(),
                "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
            }
        )
    )

    candidates = {
        "P12345": {
            "accession": "P12345",
            "sequence": seq,
            "evidence": {
                "identity_source_path": str(id_path),
                "identity_source_sha256": family_queue.file_hash(id_path),
                "msa_path": str(msa_path),
            },
        }
    }
    handoff = {
        "families": [{"family_id": "fam1", "protocol_id": "proto1", "members": [{"accession": "P12345", "enzyme_name": "E1"}]}],
        "protocols": {
            "proto1": {
                "steps": {
                    "1": {
                        "enzyme_state": {"chains": [{"source": "full_sequence"}]},
                        "cofactors": [],
                        "target_substrates": [{"role": "sub", "modeling_smiles": "CCO", "include_in_model": True}],
                        "geometry": {"mode": "test"},
                    }
                }
            }
        },
    }

    triage_jobs, _ = family_queue.render_jobs(
        tmp_path, handoff, tmp_path / "in_triage", candidates, triage_samples=15, full_samples_mode=False
    )
    assert len(triage_jobs) == 1
    assert triage_jobs[0]["expected_predictions"] == 15
    assert triage_jobs[0]["target_predictions"] == 50
    assert triage_jobs[0]["stage"] == "triage"

    full_jobs, _ = family_queue.render_jobs(
        tmp_path, handoff, tmp_path / "in_full", candidates, triage_samples=15, full_samples_mode=True
    )
    assert len(full_jobs) == 1
    assert full_jobs[0]["expected_predictions"] == 50
    assert full_jobs[0]["stage"] == "full"
