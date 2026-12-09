"""Milestone 3 TDD regression tests: unified lineage ledger, diversity clustering, pocket/campaign upgrades."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enzyme_design_agent.tests.benchmark_audit_fixes import _write_minimal_pdb


class TestUnifiedLineageLedger(unittest.TestCase):
    def test_ledger_append_read_and_promote_bridge(self):
        from enzyme_design_agent.ledger import append_design_records, read_design_ledger
        from structural_modeling_agent.family.promote import build_design_validation_task

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "design_run"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(json.dumps({
                "agent": "enzyme_design_agent",
                "status": "completed",
                "strategy": "generative",
            }))
            append_design_records(run_dir, [
                {
                    "design_id": "rfd4_000",
                    "parent_id": "P00001",
                    "round": 1,
                    "method": "rfd4-proteina",
                    "sequence": "ASGVT",
                    "structure_path": "/tmp/d0.cif",
                    "metrics": {"backbone_rmsd_A": 0.4},
                },
                {
                    "design_id": "sat_S2T",
                    "parent_id": "P00001",
                    "round": 1,
                    "method": "saturation",
                    "sequence": "ATGVT",
                    "structure_path": "/tmp/s2t.pdb",
                    "metrics": {"delta_distance_A": -0.3},
                },
            ])
            recs = read_design_ledger(run_dir)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["design_id"], "rfd4_000")
            self.assertEqual(len(recs[0]["sequence_sha256"]), 64)

            # promote.py::build_design_validation_task must auto-extract from designs.jsonl
            task = build_design_validation_task(run_dir, target={"reaction": "test"})
            self.assertEqual(task["n_candidates"], 2)
            task_doc = json.loads(Path(task["task_path"]).read_text())
            accs = {c["accession"]: c["sequence"] for c in task_doc["candidates"]}
            self.assertEqual(accs["rfd4_000"], "ASGVT")
            self.assertEqual(accs["sat_S2T"], "ATGVT")


class TestDiversityClustering(unittest.TestCase):
    def test_sequence_clustering_deduplicates_and_picks_best_representative(self):
        from enzyme_design_agent.clustering import cluster_sequences

        records = [
            {"design_id": "d1", "sequence": "ACDEFGHIKLMNPQRSTVWY", "score": 0.6},
            {"design_id": "d2", "sequence": "ACDEFGHIKLMNPQRSTVWF", "score": 0.9},  # 95% identical to d1
            {"design_id": "d3", "sequence": "WWWWWWWWWWWWWWWWWWWW", "score": 0.7},  # distinct cluster
        ]
        res = cluster_sequences(records, identity_threshold=0.85, score_key="score", higher_is_better=True)
        self.assertEqual(res["n_input"], 3)
        self.assertEqual(res["n_clusters"], 2)
        rep_ids = [r["design_id"] for r in res["representatives"]]
        self.assertEqual(rep_ids, ["d2", "d3"])

    def test_backbone_clustering_groups_similar_folds(self):
        from enzyme_design_agent.clustering import cluster_backbones

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p1 = _write_minimal_pdb(tmp / "b1.pdb", seq="ASGVT", ca_shift=0.0)
            p2 = _write_minimal_pdb(tmp / "b2.pdb", seq="ATGVT", ca_shift=0.0)
            p3 = _write_minimal_pdb(tmp / "b3.pdb", seq="AAGVT", ca_shift=5.0)
            recs = [
                {"design_id": "b1", "structure_path": str(p1)},
                {"design_id": "b2", "structure_path": str(p2)},
                {"design_id": "b3", "structure_path": str(p3)},
            ]
            res = cluster_backbones(recs, tm_threshold=0.8, protein_chain="A")
            self.assertEqual(res["n_clusters"], 2)

    def test_cluster_tool_registered_in_bootstrap(self):
        from enzyme_design_agent.bootstrap import design_tool_names

        self.assertIn("cluster_and_select_designs", set(design_tool_names()))


class TestPocketControlAndMultiRoundUpgrades(unittest.TestCase):
    def test_pocket_cofactor_does_not_exclude_substrate_and_adds_shell_and_orientation(self):
        from enzyme_design_agent.saturation.pocket import define_pocket
        from enzyme_design_agent.structure import load_structure

        with tempfile.TemporaryDirectory() as td:
            pdb = Path(td) / "cof_sub.pdb"
            lines = [
                # Residue 1: CA at (0,0,0), CB pointing INWARD toward ligands at (0, +1.5, 0)
                "ATOM      1  N   ALA A   1      -1.000   0.000   0.000  1.00  0.00           N",
                "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C",
                "ATOM      3  C   ALA A   1       1.000   0.000   0.000  1.00  0.00           C",
                "ATOM      4  CB  ALA A   1       0.000   1.500   0.000  1.00  0.00           C",
                # Residue 2: CA at (0, -3.5, 0), CB pointing OUTWARD away from ligands at (0, -5.0, 0)
                "ATOM      5  N   SER A   2      -1.000  -3.500   0.000  1.00  0.00           N",
                "ATOM      6  CA  SER A   2       0.000  -3.500   0.000  1.00  0.00           C",
                "ATOM      7  C   SER A   2       1.000  -3.500   0.000  1.00  0.00           C",
                "ATOM      8  CB  SER A   2       0.000  -5.000   0.000  1.00  0.00           C",
                # Residue 3: GLY (no CB)
                "ATOM      9  N   GLY A   3      -1.000   2.000   2.000  1.00  0.00           N",
                "ATOM     10  CA  GLY A   3       0.000   2.000   2.000  1.00  0.00           C",
                "ATOM     11  C   GLY A   3       1.000   2.000   2.000  1.00  0.00           C",
            ]
            # Large cofactor COF on chain C (12 atoms around x=-3.5, y=3.0)
            serial = 12
            for k in range(12):
                lines.append(
                    f"HETATM{serial:5d} C{k:<3d} COF C   1    {-3.5 - 0.5 * k:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
                )
                serial += 1
            # Small substrate SUB on chain S (2 atoms around x=+3.2, y=3.0 -> 6.7 A from COF, both contact Res 1!)
            lines.append(f"HETATM{serial:5d} {'C1':^4s} SUB S   1    {3.2:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00  0.00           C")
            serial += 1
            lines.append(f"HETATM{serial:5d} {'O1':^4s} SUB S   1    {4.2:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00  0.00           O")
            serial += 1
            # Stray surface ion far away (50 A)
            lines.append(f"HETATM{serial:5d} {'MG':^4s}  MG Z   1    {50.0:8.3f}{50.0:8.3f}{0.0:8.3f}  1.00  0.00          MG")
            lines.append("END")
            pdb.write_text("\n".join(lines) + "\n")

            pk = define_pocket(load_structure(pdb), cutoff=5.0, link_cutoff=5.0)
            self.assertIn("C", pk.admitted)
            self.assertIn("S", pk.admitted)
            self.assertEqual(["Z"], [e.component for e in pk.excluded])
            by_rn = {r["resnum"]: r for r in pk.to_rows()}
            self.assertEqual(by_rn[1]["sidechain_orientation"], "inward")
            self.assertIn(by_rn[1]["shell"], ("1st", "2nd"))
            self.assertEqual(by_rn[3]["sidechain_orientation"], "glycine")

    def test_targeted_knockout_controls_and_combinatorial_variants(self):
        from enzyme_design_agent.saturation.variants import build_combinatorial_variants, build_variants

        seq = "ASGVT"
        # Position 2 is a catalytic control -> only 1-2 knockouts instead of 19; position 3 gets full 19
        vs = build_variants(seq, [(2, "S"), (3, "G")], label="E1", control_positions={2})
        pos2 = [v for v in vs if v.resnum == 2]
        pos3 = [v for v in vs if v.resnum == 3]
        self.assertLessEqual(len(pos2), 2)
        self.assertEqual(len(pos3), 19)

        # Round-2 combinatorial double mutants with parent_id lineage
        combos = build_combinatorial_variants(
            seq,
            [[(2, "S", "T"), (5, "T", "V")]],
            label="E1",
            parent_id="E1_S2T",
            round_num=2,
        )
        self.assertEqual(len(combos), 1)
        self.assertEqual(combos[0].kind, "multi")
        self.assertEqual(combos[0].mutation, "S2T+T5V")
        self.assertEqual(combos[0].seq, "ATGVV")
        self.assertEqual(combos[0].parent_id, "E1_S2T")
        self.assertEqual(combos[0].round, 2)

    def test_build_design_spec_and_two_stage_folding(self):
        from enzyme_design_agent.saturation.campaign import build_design_spec, prepare

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdb = _write_minimal_pdb(tmp / "p.pdb", seq="ASGVT")
            spec = build_design_spec(
                pdb,
                candidate_id="C1",
                selection_evidence={"reason": "test"},
                metrics={"distance": "A"},
                seed=17,
                n_samples=10,
                coarse_samples=1,
            )
            sp = tmp / "spec.json"
            sp.write_text(json.dumps(spec))
            manifest = prepare(sp, tmp / "camp_out")
            self.assertEqual(manifest["seed"], 17)
            self.assertEqual(manifest["stage_plan"]["coarse_samples"], 1)
            self.assertEqual(manifest["stage_plan"]["confirm_samples"], 10)
            self.assertEqual(manifest["stage_plan"]["active_stage"], 1)

            from enzyme_design_agent.saturation.campaign import (
                promote_stage2, target_samples_for_job,
            )
            wt_job = next(j for j in manifest["jobs"] if j["mutation"] == "WT")
            mut_jobs = [j for j in manifest["jobs"] if j["mutation"] != "WT"]
            self.assertEqual(target_samples_for_job(manifest, wt_job), 1)
            self.assertEqual(target_samples_for_job(manifest, mut_jobs[0]), 1)

            promoted = promote_stage2(tmp / "camp_out" / "manifest.json", [mut_jobs[0]["id"]])
            self.assertEqual(promoted["stage_plan"]["active_stage"], 2)
            self.assertEqual(target_samples_for_job(promoted, wt_job), 10)
            self.assertEqual(target_samples_for_job(promoted, mut_jobs[0]), 10)
            if len(mut_jobs) > 1:
                self.assertEqual(target_samples_for_job(promoted, mut_jobs[1]), 1)

    def test_async_polling_deduplicates_ledger_and_apnovo_logs_designs(self):
        from enzyme_design_agent.ledger import (
            append_design_records, read_design_ledger, records_from_tool_result,
        )
        from enzyme_design_agent.tools.alphaprotein_novo import get_de_novo_design_status

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Polling a completed DISCO/RFD4 job twice must not duplicate rows
            disco_res = {
                "status": "success",
                "data": {
                    "designs": [
                        {"design_id": "d1", "sequence": "ACDEFGHIKLM", "pdb": "/tmp/d1.pdb"},
                    ],
                },
            }
            recs = records_from_tool_result("get_disco_design_status", disco_res)
            self.assertEqual(len(recs), 1)
            append_design_records(tmp, recs)
            append_design_records(tmp, recs)  # second poll
            rows = read_design_ledger(tmp)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["design_id"], "d1")

            # 2. AP Novo get_de_novo_design_status extracts designs from CIFs and deduplicates
            job_dir = tmp / "apnovo_job"
            gen_dir = job_dir / "01_generation"
            gen_dir.mkdir(parents=True)
            (job_dir / "state.json").write_text(json.dumps({"pid": 99999999, "start_ticks": "0"}))
            cif_text = (
                "data_ap1\n"
                "loop_\n"
                "_atom_site.group_PDB\n"
                "_atom_site.id\n"
                "_atom_site.label_atom_id\n"
                "_atom_site.label_comp_id\n"
                "_atom_site.auth_asym_id\n"
                "_atom_site.auth_seq_id\n"
                "_atom_site.Cartn_x\n"
                "_atom_site.Cartn_y\n"
                "_atom_site.Cartn_z\n"
                "ATOM 1 N ALA A 1 0.0 0.0 0.0\n"
                "ATOM 2 CA ALA A 1 1.4 0.0 0.0\n"
                "ATOM 3 C ALA A 1 2.0 1.3 0.0\n"
                "ATOM 4 N GLY A 2 3.3 1.3 0.0\n"
                "ATOM 5 CA GLY A 2 4.0 2.5 0.0\n"
                "ATOM 6 C GLY A 2 5.4 2.5 0.0\n"
            )
            (gen_dir / "ap1.cif").write_text(cif_text)
            status = get_de_novo_design_status(str(job_dir))
            self.assertEqual(status["status"], "success")
            self.assertEqual(len(status["data"]["designs"]), 1)
            self.assertEqual(status["data"]["designs"][0]["sequence"], "AG")
            ap_recs = records_from_tool_result("get_de_novo_design_status", status)
            append_design_records(tmp, ap_recs)
            append_design_records(tmp, ap_recs)  # second poll
            rows_after = read_design_ledger(tmp)
            self.assertEqual(len(rows_after), 2)
            self.assertEqual({r["design_id"] for r in rows_after}, {"d1", "ap1"})

    def test_worker_batches_yamls_by_target_samples_and_promotes_outputs(self):
        from enzyme_design_agent.saturation.worker import (
            _claim_ready_batch,
            _promote_batch_outputs,
        )

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for d in ("inputs", "claims", "attempts", "results", "msa"):
                (out / d).mkdir()
            import hashlib
            jobs = [
                {"id": "j1", "mutation": "WT", "sequence": "ASGVT", "sequence_sha256": hashlib.sha256(b"ASGVT").hexdigest()},
                {"id": "j2", "mutation": "S2T", "sequence": "ATGVT", "sequence_sha256": hashlib.sha256(b"ATGVT").hexdigest()},
                {"id": "j3", "mutation": "S2C", "sequence": "ACGVT", "sequence_sha256": hashlib.sha256(b"ACGVT").hexdigest()},
            ]
            for j in jobs:
                msa = out / "msa" / f"{j['sequence_sha256']}.csv"
                msa.write_text(f"key,sequence\n-1,{j['sequence']}\n")
                (out / "inputs" / f"{j['id']}.yaml").write_text(
                    json.dumps({"sequences": [{"protein": {"id": "A", "sequence": j["sequence"], "msa": str(msa)}}]})
                )

            # Stage 2: j1 (WT) and j2 (promoted) need 5 samples; j3 needs 1 sample -> batch groups j1+j2 only
            manifest = {
                "n_samples": 5,
                "stage_plan": {"active_stage": 2, "coarse_samples": 1, "confirm_samples": 5, "promoted_ids": ["j2"]},
                "jobs": jobs,
            }
            claimed, cooldown = _claim_ready_batch(jobs, manifest, out, {"pid": 1}, batch_size=8)
            self.assertFalse(cooldown)
            self.assertEqual([c[0]["id"] for c in claimed], ["j1", "j2"])
            self.assertEqual({c[4] for c in claimed}, {5})

            # Promote batched outputs into canonical per-variant result path
            batch_out = out / "batch_tmp"
            pred_src = batch_out / "boltz_results_inputs" / "predictions" / "j1"
            pred_src.mkdir(parents=True)
            (pred_src / "j1_model_0.pdb").write_text("ATOM\n")
            self.assertTrue(_promote_batch_outputs(batch_out, "inputs", "j1", out))
            self.assertTrue(
                (out / "results" / "j1" / "boltz_results_j1" / "predictions" / "j1" / "j1_model_0.pdb").is_file()
            )


if __name__ == "__main__":
    unittest.main()
