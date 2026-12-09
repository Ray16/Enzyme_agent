"""Milestone 1 TDD regression tests: handoff integrity, indexing/format bugs, pre-flight guardrails."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enzyme_design_agent.tests.benchmark_audit_fixes import (
    _write_minimal_mmcif,
    _write_minimal_pdb,
)


class TestHandoffIntegrity(unittest.TestCase):
    def test_load_design_handoff_validates_schema_and_strict_json(self):
        from enzyme_design_agent.agent import _load_design_handoff

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            bad_kind = p / "bad_kind.json"
            bad_kind.write_text(json.dumps({"kind": "unknown_handoff", "target": {}}))
            with self.assertRaises(ValueError):
                _load_design_handoff(bad_kind)

            dup = p / "dup.json"
            dup.write_text('{"kind": "enzyme_design_request", "kind": "enzyme_design_request"}')
            with self.assertRaises(ValueError):
                _load_design_handoff(dup)

            nan_file = p / "nan.json"
            nan_file.write_text('{"kind": "enzyme_design_request", "score": NaN}')
            with self.assertRaises(ValueError):
                _load_design_handoff(nan_file)

    def test_format_handoff_preserves_reference_model_and_candidates(self):
        from enzyme_design_agent.agent import _format_handoff_context

        single = {
            "kind": "enzyme_design_request",
            "reference_model": {"sequence": "ASGVT", "structure_path": "/tmp/p.pdb"},
            "source_report": {"path": "/tmp/rep.json", "sha256": "a" * 64},
            "reference_candidates": [{"accession": "P1", "selected_pose": "/tmp/p.pdb"}],
        }
        ctx = _format_handoff_context(single)
        self.assertIn("reference_model", ctx)
        self.assertIn("reference_candidates", ctx)
        self.assertIn("source_report", ctx)

        from enzyme_design_agent.agent import _extract_handoff_scaffold
        promoted_style = {
            "kind": "enzyme_design_request",
            "reference_candidates": [
                {"accession": "P1", "selected_pose": {"pose_path": "/tmp/promoted_pose.cif", "iptm": 0.8}}
            ],
        }
        self.assertEqual(_extract_handoff_scaffold(promoted_style), "/tmp/promoted_pose.cif")

    def test_run_auto_populates_scaffold_from_handoff(self):
        from enzyme_design_agent.agent import EnzymeDesignAgent

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pose = _write_minimal_pdb(tmp / "pose.pdb")
            hpath = tmp / "handoff.json"
            hpath.write_text(json.dumps({
                "kind": "enzyme_design_request",
                "purpose": "enzyme_design",
                "recipient": "enzyme_design_agent",
                "reference_candidates": [{"accession": "P1", "selected_pose": str(pose)}],
            }))
            seen = []

            class _FakeLLM:
                def __init__(self, *a, **kw):
                    pass

                def call(self, messages, tools=None, timeout=None):
                    seen.extend(messages)
                    return None

            with mock.patch("enzyme_design_agent.agent.LLMClient", _FakeLLM):
                ag = EnzymeDesignAgent(output_dir=tmp / "runs", query="q")
                ag.run(query="q", handoff_path=hpath)
            user_txt = "\n".join(m.get("content", "") for m in seen if m.get("role") == "user")
            self.assertIn(str(pose), user_txt)
            self.assertNotIn("No scaffold has been supplied.", user_txt)


class TestIndexingAndFormatSafety(unittest.TestCase):
    def test_parse_positions_enforces_chain_and_wt_aa(self):
        from enzyme_design_agent.tools.saturation_scan import build_saturation_library

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdb = _write_minimal_pdb(tmp / "p.pdb", seq="ASGVT")

            bad_chain = tmp / "bad_chain.tsv"
            bad_chain.write_text("chain\tresnum\tresname\twt_aa\td_complex\nB\t2\tSER\tS\t3.0\n")
            r1 = build_saturation_library(str(pdb), str(bad_chain), protein_chain="A", run_dir=str(tmp / "o1"))
            self.assertEqual(r1["status"], "error")

            bad_wt = tmp / "bad_wt.tsv"
            bad_wt.write_text("chain\tresnum\tresname\twt_aa\td_complex\nA\t2\tTYR\tY\t3.0\n")
            r2 = build_saturation_library(str(pdb), str(bad_wt), protein_chain="A", run_dir=str(tmp / "o2"))
            self.assertEqual(r2["status"], "error")

    def test_campaign_prepare_requires_integer_seed(self):
        from enzyme_design_agent.saturation.campaign import prepare

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdb = _write_minimal_pdb(tmp / "p.pdb", seq="ASGVT")
            spec = {
                "schema_version": "saturation-1",
                "selection_evidence": {"reason": "test"},
                "metrics": {"distance": "A"},
                "n_samples": 1,
                "candidates": [{
                    "id": "c1", "sequence": "ASGVT", "structure_path": str(pdb),
                    "protein_chain": "A", "components": ["B", "C"], "anchor": "B",
                    "selection_reason": "test", "assembly_status": "monomer",
                    "boltz_input": {"sequences": [{"protein": {"id": "A", "sequence": "ASGVT"}}]},
                }],
            }
            sp = tmp / "spec.json"
            sp.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                prepare(sp, tmp / "out")

    def test_interface_group_coordinates_mmcif(self):
        from enzyme_design_agent.saturation.interface import group_coordinates

        with tempfile.TemporaryDirectory() as td:
            cif = _write_minimal_mmcif(Path(td) / "iface.cif")
            coords = group_coordinates(cif, {"chain": "B", "atom_names": ["N1"]})
            self.assertEqual(coords.shape, (1, 3))

    def test_structure_mmcif_dot_hetatm_and_pdb_icode(self):
        from enzyme_design_agent.structure import load_structure

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cif = _write_minimal_mmcif(tmp / "two_mg.cif", two_dot_ligands=True)
            st = load_structure(cif)
            mg_comps = [c for c in st.components if c.chain == "L" and c.resname == "MG"]
            self.assertEqual(len(mg_comps), 2)

            # PDB HETATM with distinct insertion codes on same chain/resnum/resname
            pdb = tmp / "icodes.pdb"
            pdb.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                "HETATM    2  MG   MG L   1A     10.000   0.000   0.000  1.00  0.00          MG\n"
                "HETATM    3  MG   MG L   1B     20.000   0.000   0.000  1.00  0.00          MG\n"
                "END\n"
            )
            st2 = load_structure(pdb)
            mg2 = [c for c in st2.components if c.chain == "L" and c.resname == "MG"]
            self.assertEqual(len(mg2), 2)

    def test_genzyme_verify_protein_endmdl_and_altloc(self):
        from enzyme_design_agent.tools.genzyme_design import _verify_protein

        with tempfile.TemporaryDirectory() as td:
            pdb = Path(td) / "multi.pdb"
            pdb.write_text(
                "MODEL        1\n"
                "ATOM      1  N  AALA A   1       0.000   0.000   0.000  0.50  0.00           N\n"
                "ATOM      2  N  BALA A   1       0.100   0.000   0.000  0.50  0.00           N\n"
                "ATOM      3  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
                "ATOM      4  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
                "ENDMDL\n"
                "MODEL        2\n"
                "ATOM      5  N   GLY A   2       3.000   0.000   0.000  1.00  0.00           N\n"
                "ATOM      6  CA  GLY A   2       4.000   0.000   0.000  1.00  0.00           C\n"
                "ATOM      7  C   GLY A   2       5.000   0.000   0.000  1.00  0.00           C\n"
                "ENDMDL\n"
            )
            # Should only read model 1 -> "A", not "AG"
            self.assertEqual(_verify_protein(pdb, sequence="A"), "A")


class TestGenerativePreflightAndVerification(unittest.TestCase):
    def test_apnovo_preflight_checks_before_gpu(self):
        from enzyme_design_agent.tools.alphaprotein_novo import design_de_novo_enzyme

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cif = _write_minimal_mmcif(tmp / "motif.cif")
            with mock.patch("enzyme_design_agent.tools.alphaprotein_novo._readiness", return_value={"ready": True, "blocking": [], "optional": []}):
                # Missing partial_diffusion_input_file
                r1 = design_de_novo_enzyme(
                    motif_cif_path=str(cif), motif_str="A1,A2/B1",
                    partial_diffusion_input_file=str(tmp / "missing.cif"),
                    partial_diffusion_num_steps=10, num_sampling_steps=50,
                    fold_apo_monomer=False, resequence=False, run_dir=str(tmp / "r1"),
                )
                self.assertEqual(r1["status"], "error")
                self.assertIn("partial_diffusion", r1["summary"].lower())

                # partial_diffusion_num_steps > num_sampling_steps
                r2 = design_de_novo_enzyme(
                    motif_cif_path=str(cif), motif_str="A1,A2/B1",
                    partial_diffusion_input_file=str(cif),
                    partial_diffusion_num_steps=600, num_sampling_steps=50,
                    fold_apo_monomer=False, resequence=False, run_dir=str(tmp / "r2"),
                )
                self.assertEqual(r2["status"], "error")
                self.assertIn("partial_diffusion", r2["summary"].lower())

                # Missing motif residue A99
                r3 = design_de_novo_enzyme(
                    motif_cif_path=str(cif), motif_str="A99/B1",
                    num_sampling_steps=50,
                    fold_apo_monomer=False, resequence=False, run_dir=str(tmp / "r3"),
                )
                self.assertEqual(r3["status"], "error")
                self.assertIn("a99", r3["summary"].lower())

    def test_disco_collect_designs_rejects_invalid_and_empty_sequences(self):
        from enzyme_design_agent.tools.disco_design import _collect_designs

        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            (dd / "pdbs").mkdir()
            (dd / "sequences").mkdir()
            # Invalid AA + wrong length
            (dd / "pdbs" / "job_len5_sample_0.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
            (dd / "sequences" / "job_len5_sample_0.txt").write_text(">d0\nABZ9!\n")
            # Missing sequence file
            (dd / "pdbs" / "job_len5_sample_1.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
            # Valid sequence of expected length 5
            (dd / "pdbs" / "job_len5_sample_2.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
            (dd / "sequences" / "job_len5_sample_2.txt").write_text(">d2\nASGVT\n")
            rows, n_designs, n_errors = _collect_designs(dd)
            self.assertEqual(n_designs, 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sequence"], "ASGVT")
            self.assertGreaterEqual(n_errors, 2)

    def test_rfd4_verify_extracts_sequence_and_checks_validity(self):
        from enzyme_design_agent.tools._rfd4_worker import _verify

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            sdir = out / "inference_samples"
            sdir.mkdir(parents=True)
            _write_minimal_mmcif(sdir / "d0_generated.cif")
            designs = _verify(out, expected=1, required_ligand_chains={"B"})
            self.assertEqual(len(designs), 1)
            self.assertEqual(designs[0]["sequence"], "AS")
            with self.assertRaises(ValueError):
                _verify(out, expected=1, required_ligand_chains={"Z"})


if __name__ == "__main__":
    unittest.main()
