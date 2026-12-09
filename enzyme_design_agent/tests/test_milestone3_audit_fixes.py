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


if __name__ == "__main__":
    unittest.main()
