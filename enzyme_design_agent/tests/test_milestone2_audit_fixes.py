"""Milestone 2 TDD regression tests: anti-hallucination scoring, context hygiene, deterministic tools, async orchestration."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enzyme_design_agent.tests.benchmark_audit_fixes import (
    _write_minimal_mmcif,
    _write_minimal_pdb,
)


class TestContextHygieneAndSorting(unittest.TestCase):
    def test_compact_for_llm_caps_design_keys_and_preserves_discovery_keys(self):
        from enzyme_discovery_agent.context import CAP_LIST_KEYS, compact_for_llm

        for k in ("papers", "results", "entries", "hits", "genes", "authors", "reasoning"):
            self.assertIn(k, CAP_LIST_KEYS)
        for k in ("positions", "contacts", "collapsed_contacts", "summary_rows",
                  "geometry_rows", "evaluation_rows", "designs"):
            self.assertIn(k, CAP_LIST_KEYS)

        payload = {
            "data": {
                "contacts": [{"i": i} for i in range(200)],
                "positions": [{"r": i} for i in range(200)],
                "summary_rows": [{"id": f"v{i}"} for i in range(200)],
                "designs": [{"id": f"d{i}"} for i in range(200)],
            }
        }
        out = compact_for_llm(payload)["data"]
        for k in ("contacts", "positions", "summary_rows", "designs"):
            self.assertLess(len(out[k]), 60)

    def test_audit_design_contacts_writes_full_contacts_to_disk_and_drops_rejected_inline(self):
        from enzyme_design_agent.tools.design_evaluation import audit_design_contacts

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdb = _write_minimal_pdb(tmp / "p.pdb", seq="ASGVT")
            res = audit_design_contacts(
                structure_path=str(pdb),
                target_groups=[{
                    "group_id": "don",
                    "chain": "B",
                    "resi": "1",
                    "acceptors": ["N1"],
                    "formal_charge": 0,
                    "provenance": "test",
                }],
                run_dir=str(tmp / "run"),
            )
            self.assertEqual(res["status"], "success")
            data = res["data"]
            self.assertIn("contacts_path", data)
            self.assertTrue(Path(data["contacts_path"]).is_file())
            # Inline contacts should exclude rejected pairs
            for c in data.get("contacts", []):
                self.assertTrue(c.get("accepted") or c.get("conditional"))


class TestAntiHallucinationScoringAndFleet(unittest.TestCase):
    def test_decomposed_validation_vector_and_sorted_summary(self):
        from enzyme_design_agent.saturation.evaluate import evaluate
        from enzyme_design_agent.tools.design_evaluation import summarize_saturation_campaign

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "camp"
            out.mkdir()
            wt_pdb = _write_minimal_pdb(out / "wt.pdb", seq="ASGVT",
                                        donor_xyz=(16.5, 3.0, 0.0),
                                        elec_xyz=(16.5, 6.5, 0.0),
                                        leave_xyz=(16.5, 7.9, 0.0))

            def _place(vid, seq, **kw):
                d = out / "results" / vid / f"boltz_results_{vid}" / "predictions" / vid
                d.mkdir(parents=True)
                _write_minimal_pdb(d / f"{vid}_model_0.pdb", seq=seq, **kw)
                (d / f"confidence_{vid}_model_0.json").write_text(json.dumps({
                    "iptm": 0.8, "ligand_iptm": 0.77, "complex_plddt": 0.86,
                    "pair_chains_iptm": {"0": {"1": 0.70}, "1": {"0": 0.88}},
                }))

            _place("C1_WT", "ASGVT", donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 6.5, 0.0), leave_xyz=(16.5, 7.9, 0.0))
            _place("C1_S2A", "AAGVT", ca_shift=4.0, donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 5.6, 0.0), leave_xyz=(16.5, 7.0, 0.0), clash_protein_xyz=(16.5, 3.5, 0.0))
            _place("C1_S2T", "ATGVT", ca_shift=0.0, donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 6.1, 0.0), leave_xyz=(16.5, 7.5, 0.0))

            manifest = {
                "schema_version": "saturation-1",
                "output_dir": str(out),
                "n_samples": 1,
                "seed": 11,
                "candidates": [{
                    "id": "C1", "protein_chain": "A", "structure_path": str(wt_pdb),
                    "geometry": {
                        "donor": {"chain": "B", "atom_names": ["N1"]},
                        "electrophile": {"chain": "C", "atom_names": ["C1"]},
                        "leaving": {"chain": "C", "atom_names": ["O1"]},
                    },
                }],
                "jobs": [
                    {"id": "C1_WT", "candidate": "C1", "mutation": "WT", "sequence": "ASGVT"},
                    {"id": "C1_S2A", "candidate": "C1", "mutation": "S2A", "sequence": "AAGVT"},
                    {"id": "C1_S2T", "candidate": "C1", "mutation": "S2T", "sequence": "ATGVT"},
                ],
            }
            (out / "manifest.json").write_text(json.dumps(manifest))
            (out / "evaluation.json").write_text(json.dumps({"C1": manifest["candidates"][0]["geometry"]}))
            evaluate(out / "manifest.json", n_bootstrap=20)

            with (out / "variant_metrics.csv").open() as fh:
                rows = {r["id"]: r for r in csv.DictReader(fh)}
            adv = rows["C1_S2A"]
            good = rows["C1_S2T"]
            self.assertEqual(str(adv["has_steric_clash"]), "1")
            self.assertEqual(str(adv["fold_preserved"]), "0")
            self.assertEqual(str(adv["passes_anti_hallucination"]), "0")
            self.assertEqual(str(good["has_steric_clash"]), "0")
            self.assertEqual(str(good["fold_preserved"]), "1")
            self.assertEqual(str(good["passes_anti_hallucination"]), "1")
            self.assertAlmostEqual(float(good["ligand_iptm_mean"]), 0.77, places=2)
            self.assertAlmostEqual(float(good["min_pair_chains_iptm_mean"]), 0.70, places=2)

            summ = summarize_saturation_campaign(str(out), run_geometry_evaluation=True, max_rows=2)
            top_ids = [r["id"] for r in summ["data"]["geometry_rows"]]
            self.assertIn("C1_S2T", top_ids)
            self.assertEqual(top_ids[0], "C1_S2T")

    def test_expression_screen_skips_over_1022_individually(self):
        from enzyme_design_agent.expression_screen import add_netsolp

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ndir = tmp / "netsolp"
            (ndir / "models").mkdir(parents=True)
            (ndir / "predict.py").write_text("# stub\n")
            for name in ("Solubility", "Usability"):
                (ndir / "models" / f"{name}_ESM1b_distilled_quantized.onnx").write_bytes(b"stub")

            records = [
                {"id": "short1", "sequence": "ACDEFGHIKL"},
                {"id": "long1", "sequence": "A" * 1050},
            ]
            rows = [{"id": "short1"}, {"id": "long1"}]

            def _fake_run(cmd, **kw):
                out_csv = Path(cmd[cmd.index("--OUTPUT_PATH") + 1])
                out_csv.write_text("sid,fasta,predicted_solubility,predicted_usability\nshort1,ACDEFGHIKL,0.75,0.62\n")
                return mock.MagicMock(returncode=0)

            with mock.patch("enzyme_design_agent.expression_screen.subprocess.run", side_effect=_fake_run):
                prov = add_netsolp(records, rows, tmp / "out", ndir, "python3")

            self.assertEqual(prov["status"], "complete")
            self.assertAlmostEqual(rows[0]["NetSolP_solubility"], 0.75)
            self.assertIsNone(rows[1]["NetSolP_solubility"])
            self.assertIn("1022", rows[1]["NetSolP_note"])

    def test_fleet_fatal_slot_check_and_missing_msa_launch_helper(self):
        from enzyme_design_agent.saturation import fleet

        self.assertFalse(fleet._is_fatal_slot_log("Traceback (most recent call last):\nValueError: bad pose"))
        self.assertTrue(fleet._is_fatal_slot_log("RuntimeError: CUDA out of memory"))
        self.assertTrue(fleet._is_fatal_slot_log("CIRCUIT_BREAK triggered on gpu 0"))
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(fleet._msa_producer_live(Path(td)))


class TestDeterministicToolsAndAsyncOrchestration(unittest.TestCase):
    def test_new_deterministic_tools_registered_in_bootstrap(self):
        from enzyme_design_agent.bootstrap import design_tool_names

        names = set(design_tool_names())
        for expected in (
            "inspect_structure",
            "screen_design_expression",
            "build_validation_handoff",
            "score_campaign_groups",
            "get_de_novo_design_status",
            "get_disco_design_status",
        ):
            self.assertIn(expected, names)

    def test_inspect_structure_returns_chains_and_ligand_atoms(self):
        from enzyme_design_agent.tools.design_evaluation import inspect_structure

        with tempfile.TemporaryDirectory() as td:
            cif = _write_minimal_mmcif(Path(td) / "s.cif")
            res = inspect_structure(str(cif))
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["data"]["protein_chains"][0]["chain"], "A")
            self.assertEqual(res["data"]["protein_chains"][0]["n_residues"], 2)
            comp_chains = {c["chain"] for c in res["data"]["components"]}
            self.assertIn("B", comp_chains)

    def test_apnovo_and_disco_async_launch_and_status(self):
        from enzyme_design_agent.tools import alphaprotein_novo as apn
        from enzyme_design_agent.tools import disco_design as dc

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cif = _write_minimal_mmcif(tmp / "motif.cif")
            fake_popen = mock.MagicMock(pid=42424)
            with mock.patch.object(apn, "_readiness", return_value={"ready": True, "blocking": [], "optional": []}), \
                 mock.patch.object(apn, "_local_gpu_capability", return_value=9.0), \
                 mock.patch.object(apn, "_acquire_gpus", return_value=["0"]), \
                 mock.patch.object(apn.subprocess, "Popen", return_value=fake_popen):
                r_ap = apn.design_de_novo_enzyme(
                    motif_cif_path=str(cif), motif_str="A1,A2/B1",
                    num_sampling_steps=50, fold_apo_monomer=False, resequence=False,
                    wait=False, run_dir=str(tmp / "ap_run"),
                )
            self.assertEqual(r_ap["status"], "running")
            self.assertEqual(r_ap["data"]["status_tool"], "get_de_novo_design_status")

            with mock.patch.object(dc, "_readiness", return_value={"ready": True, "blocking": [], "optional": []}), \
                 mock.patch.object(dc, "_local_gpu_capability", return_value=7.0), \
                 mock.patch.object(dc, "_acquire_gpus", return_value=["1"]), \
                 mock.patch.object(dc.subprocess, "Popen", return_value=fake_popen):
                r_dc = dc.design_enzyme_with_disco(
                    ligands=[{"ccd_code": "ATP"}], lengths=[100], num_seeds=1,
                    wait=False, run_dir=str(tmp / "dc_run"),
                )
            self.assertEqual(r_dc["status"], "running")
            self.assertEqual(r_dc["data"]["status_tool"], "get_disco_design_status")

    def test_agent_refuses_completed_status_while_async_jobs_pending(self):
        from enzyme_design_agent.agent import EnzymeDesignAgent

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            class _LLM:
                def __init__(self, *a, **kw):
                    self.calls = 0

                def call(self, messages, tools=None, timeout=None):
                    self.calls += 1
                    msg = mock.MagicMock()
                    msg.model_dump.return_value = {"role": "assistant", "content": "Done!"}
                    resp = mock.MagicMock()
                    resp.choices = [mock.MagicMock(message=msg)]
                    resp.usage = None
                    return resp

                def extract_tool_calls(self, assistant):
                    if self.calls == 1:
                        tc = mock.MagicMock()
                        tc.id = "c1"
                        tc.function.name = "design_enzyme_with_rfd4"
                        tc.function.arguments = json.dumps({"input_path": "/tmp/x.cif"})
                        return [tc], "", False
                    return [], "Done!", False

            with mock.patch("enzyme_design_agent.agent.LLMClient", _LLM), \
                 mock.patch("enzyme_design_agent.agent.execute_tool", return_value={
                     "status": "running", "summary": "submitted",
                     "data": {"job_dir": str(tmp / "j1"), "status_tool": "get_rfd4_design_status"},
                 }):
                ag = EnzymeDesignAgent(output_dir=tmp / "runs", max_iterations=4, query="q")
                ag.run(query="q")
            manifest = json.loads((ag.run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "pending_async_jobs")
            self.assertTrue(manifest.get("pending_async_jobs"))


if __name__ == "__main__":
    unittest.main()
