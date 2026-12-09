"""Offline deterministic before/after benchmark for enzyme_design_agent audit fixes.

Zero live GPU calls, zero network calls. Exercises all 4 benchmark suites:
  1. Handoff ingestion (single-candidate design_request + family-cofold handoff)
  2. Indexing & format safety (_parse_positions, campaign seed, mmCIF interface, mmCIF HETATM)
  3. Anti-hallucination scoring & context hygiene (clash/fold-collapse, sorted summaries, capping)
  4. Generative guardrails & async stopping (AP Novo, GENzyme, DISCO, RFD4, async pending gate)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_minimal_pdb(
    path: Path,
    seq: str = "ASGVT",
    *,
    ca_shift: float = 0.0,
    donor_xyz: tuple[float, float, float] = (16.5, 3.0, 0.0),
    elec_xyz: tuple[float, float, float] = (16.5, 6.2, 0.0),
    leave_xyz: tuple[float, float, float] = (16.5, 7.6, 0.0),
    clash_protein_xyz: tuple[float, float, float] | None = None,
) -> Path:
    aa3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    lines: list[str] = []
    serial = 1
    for idx, aa in enumerate(seq, start=1):
        rn = aa3[aa]
        for aname, elem, off in (("N", "N", 0.0), ("CA", "C", 1.0), ("C", "C", 2.0), ("CB", "C", 1.5)):
            x = idx * 8.0 + off + (ca_shift * idx if ca_shift else 0.0)
            y = 0.0 + (ca_shift * (idx % 2) if ca_shift else 0.0)
            z = 0.0
            if clash_protein_xyz is not None and idx == 2 and aname == "CB":
                x, y, z = clash_protein_xyz
            lines.append(
                f"ATOM  {serial:5d} {aname:^4s} {rn:>3s} A{idx:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
            )
            serial += 1
    # Donor ligand on chain B, electrophile+leaving on chain C
    lines.append(
        f"HETATM{serial:5d} {'N1':^4s} {'DON':>3s} B{1:4d}    "
        f"{donor_xyz[0]:8.3f}{donor_xyz[1]:8.3f}{donor_xyz[2]:8.3f}  1.00  0.00           N"
    )
    serial += 1
    lines.append(
        f"HETATM{serial:5d} {'C1':^4s} {'ELC':>3s} C{1:4d}    "
        f"{elec_xyz[0]:8.3f}{elec_xyz[1]:8.3f}{elec_xyz[2]:8.3f}  1.00  0.00           C"
    )
    serial += 1
    lines.append(
        f"HETATM{serial:5d} {'O1':^4s} {'ELC':>3s} C{1:4d}    "
        f"{leave_xyz[0]:8.3f}{leave_xyz[1]:8.3f}{leave_xyz[2]:8.3f}  1.00  0.00           O"
    )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_minimal_mmcif(path: Path, *, two_dot_ligands: bool = False) -> Path:
    rows = [
        "ATOM 1 N N . ALA A 1 1 ? 8.000 0.000 0.000 1.00 0.00 ? 1 ALA A N 1",
        "ATOM 2 C CA . ALA A 1 1 ? 9.000 0.000 0.000 1.00 0.00 ? 1 ALA A CA 1",
        "ATOM 3 C C . ALA A 1 1 ? 10.000 0.000 0.000 1.00 0.00 ? 1 ALA A C 1",
        "ATOM 4 N N . SER A 1 2 ? 16.000 0.000 0.000 1.00 0.00 ? 2 SER A N 1",
        "ATOM 5 C CA . SER A 1 2 ? 17.000 0.000 0.000 1.00 0.00 ? 2 SER A CA 1",
        "ATOM 6 C C . SER A 1 2 ? 18.000 0.000 0.000 1.00 0.00 ? 2 SER A C 1",
        "HETATM 7 N N1 . DON B 2 . ? 16.500 2.000 0.000 1.00 0.00 ? . DON B N1 1",
        "HETATM 8 C C1 . ELC C 3 . ? 17.500 2.500 0.000 1.00 0.00 ? . ELC C C1 1",
    ]
    if two_dot_ligands:
        # Two distinct HETATM instances on chain L with '.' auth_seq_id and distinct label_entity_id / pdbx_PDB_model_num / atom names
        rows.append("HETATM 9 MG MG . MG L 4 . ? 16.000 3.000 0.000 1.00 0.00 ? . MG L MG 1")
        rows.append("HETATM 10 MG MG . MG L 5 . ? 30.000 3.000 0.000 1.00 0.00 ? . MG L MG 1")
    text = "\n".join([
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
        *rows,
    ]) + "\n"
    path.write_text(text)
    return path


def check_handoff_ingestion(tmp: Path) -> list[tuple[str, bool, str]]:
    from enzyme_design_agent.agent import _format_handoff_context, _load_design_handoff

    results = []
    pose = _write_minimal_pdb(tmp / "pose.pdb")

    # 1a. Single-candidate design_request.json with reference_model
    single = {
        "kind": "enzyme_design_request",
        "purpose": "enzyme_design",
        "recipient": "enzyme_design_agent",
        "source_accession": "P00001",
        "target": {"reaction": "test_reaction"},
        "reference_model": {"sequence": "ASGVT", "structure_path": str(pose)},
        "cofold_evidence": {"harmonic_distance_A": 3.2},
    }
    p_single = tmp / "design_request.json"
    p_single.write_text(json.dumps(single))
    loaded, _ = _load_design_handoff(p_single)
    ctx_single = _format_handoff_context(loaded)
    ok_single = "reference_model" in ctx_single and "ASGVT" in ctx_single
    results.append(("handoff_single_reference_model", ok_single, "reference_model preserved" if ok_single else "reference_model dropped"))

    # 1b. Family-cofold design_handoff_step*.json with reference_candidates + source_report + auto scaffold_path
    fam = {
        "kind": "enzyme_design_request",
        "purpose": "enzyme_design",
        "recipient": "enzyme_design_agent",
        "source_report": {"path": str(tmp / "report.json"), "sha256": "0" * 64},
        "target": {"reaction": "test_reaction"},
        "reference_candidates": [
            {
                "accession": "P00001",
                "enzyme_name": "SynthEnzyme",
                "selected_pose": str(pose),
                "weighted_attack_angle_deg": 105.0,
                "harmonic_distance_A": 3.2,
            }
        ],
    }
    p_fam = tmp / "design_handoff_step1_arm.json"
    p_fam.write_text(json.dumps(fam))
    loaded_fam, _ = _load_design_handoff(p_fam)
    ctx_fam = _format_handoff_context(loaded_fam)
    ok_fam = "reference_candidates" in ctx_fam and "source_report" in ctx_fam and str(pose) in ctx_fam
    results.append(("handoff_family_candidates_preserved", ok_fam, "family fields preserved" if ok_fam else "reference_candidates/source_report dropped"))

    # 1c. Auto-populate scaffold_path in EnzymeDesignAgent.run() when handoff has selected_pose
    from enzyme_design_agent.agent import EnzymeDesignAgent

    captured_messages = []

    class _FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def call(self, messages, tools=None, timeout=None):
            captured_messages.extend(messages)
            return None

    with mock.patch("enzyme_design_agent.agent.LLMClient", _FakeLLM):
        ag = EnzymeDesignAgent(output_dir=tmp / "runs_handoff", query="test")
        ag.run(query="test", handoff_path=p_fam)
    user_text = "\n".join(m.get("content", "") for m in captured_messages if m.get("role") == "user")
    ok_auto = (str(pose) in user_text) and ("No scaffold has been supplied." not in user_text)
    results.append(("handoff_auto_scaffold_path", ok_auto, "scaffold_path auto-populated" if ok_auto else "emitted 'No scaffold has been supplied.'"))
    return results


def check_indexing_and_format(tmp: Path) -> list[tuple[str, bool, str]]:
    from enzyme_design_agent.saturation.campaign import prepare
    from enzyme_design_agent.saturation.interface import group_coordinates
    from enzyme_design_agent.structure import load_structure
    from enzyme_design_agent.tools.saturation_scan import build_saturation_library

    results = []
    pdb = _write_minimal_pdb(tmp / "idx.pdb", seq="ASGVT")

    # 2a. _parse_positions with intentional WT mismatch & wrong chain must fail loudly
    bad_tsv = tmp / "bad_positions.tsv"
    bad_tsv.write_text("chain\tresnum\tresname\twt_aa\td_complex\nB\t2\tTYR\tY\t3.1\n")
    res = build_saturation_library(
        structure_path=str(pdb),
        positions=str(bad_tsv),
        protein_chain="A",
        run_dir=str(tmp / "sat_out"),
    )
    ok_wt = res.get("status") == "error"
    results.append(("indexing_parse_positions_wt_chain_guard", ok_wt, res.get("summary", "")))

    # 2b. saturation/campaign.py::prepare() missing seed must fail loudly
    spec = {
        "schema_version": "saturation-1",
        "selection_evidence": {"reason": "test"},
        "metrics": {"distance": "A"},
        "n_samples": 1,
        "candidates": [
            {
                "id": "cand1",
                "sequence": "ASGVT",
                "structure_path": str(pdb),
                "protein_chain": "A",
                "components": ["B", "C"],
                "anchor": "B",
                "selection_reason": "test",
                "assembly_status": "monomer",
                "boltz_input": {"sequences": [{"protein": {"id": "A", "sequence": "ASGVT"}}]},
            }
        ],
    }
    sp = tmp / "spec_no_seed.json"
    sp.write_text(json.dumps(spec))
    try:
        prepare(sp, tmp / "camp_no_seed")
        ok_seed = False
        msg_seed = "prepare() accepted missing seed"
    except ValueError as exc:
        ok_seed = "seed" in str(exc).lower()
        msg_seed = str(exc)
    results.append(("indexing_campaign_requires_seed", ok_seed, msg_seed))

    # 2c. saturation/interface.py::group_coordinates on mmCIF
    cif = _write_minimal_mmcif(tmp / "iface.cif")
    try:
        coords = group_coordinates(cif, {"chain": "B", "atom_names": ["N1"]})
        ok_cif = coords.shape == (1, 3)
        msg_cif = f"shape={coords.shape}"
    except Exception as exc:
        ok_cif = False
        msg_cif = f"failed: {exc}"
    results.append(("format_interface_mmcif_support", ok_cif, msg_cif))

    # 2d. structure.py mmCIF with multiple HETATM ligands lacking integer auth_seq_id
    cif2 = _write_minimal_mmcif(tmp / "two_mg.cif", two_dot_ligands=True)
    st = load_structure(cif2)
    mg_comps = [c for c in st.components if c.chain == "L" and c.resname == "MG"]
    ok_het = len(mg_comps) == 2
    results.append(("format_mmcif_hetatm_no_collision", ok_het, f"MG components on L: {len(mg_comps)} (expected 2)"))
    return results


def check_scoring_and_context(tmp: Path) -> list[tuple[str, bool, str]]:
    from enzyme_design_agent.saturation.evaluate import evaluate
    from enzyme_design_agent.tools.design_evaluation import summarize_saturation_campaign
    from enzyme_discovery_agent.context import compact_for_llm

    results = []
    out = tmp / "eval_camp"
    out.mkdir(parents=True, exist_ok=True)
    wt_pdb = _write_minimal_pdb(out / "wt_ref.pdb", seq="ASGVT", donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 6.5, 0.0), leave_xyz=(16.5, 7.9, 0.0))

    # Build manifest with WT, good variant, and clashing/unfolded adversarial variant
    def _place(vid: str, seq: str, **pdb_kw):
        d = out / "results" / vid / f"boltz_results_{vid}" / "predictions" / vid
        d.mkdir(parents=True, exist_ok=True)
        _write_minimal_pdb(d / f"{vid}_model_0.pdb", seq=seq, **pdb_kw)
        (d / f"confidence_{vid}_model_0.json").write_text(
            json.dumps({"iptm": 0.8, "ligand_iptm": 0.75, "complex_plddt": 0.85, "pair_chains_iptm": {"0": {"1": 0.72}, "1": {"0": 0.88}}})
        )

    _place("C1_WT", "ASGVT", donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 6.5, 0.0), leave_xyz=(16.5, 7.9, 0.0))
    # Adversarial: short attack distance (2.6 A) but huge backbone distortion (ca_shift=4.0) + steric clash (0.5 A from donor)
    _place("C1_S2A", "AAGVT", ca_shift=4.0, donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 5.6, 0.0), leave_xyz=(16.5, 7.0, 0.0), clash_protein_xyz=(16.5, 3.5, 0.0))
    # Good: improved distance (3.1 A) with preserved fold and no clash
    _place("C1_S2T", "ATGVT", ca_shift=0.0, donor_xyz=(16.5, 3.0, 0.0), elec_xyz=(16.5, 6.1, 0.0), leave_xyz=(16.5, 7.5, 0.0))

    manifest = {
        "schema_version": "saturation-1",
        "output_dir": str(out),
        "n_samples": 1,
        "seed": 7,
        "candidates": [
            {
                "id": "C1",
                "protein_chain": "A",
                "structure_path": str(wt_pdb),
                "geometry": {
                    "donor": {"chain": "B", "atom_names": ["N1"]},
                    "electrophile": {"chain": "C", "atom_names": ["C1"]},
                    "leaving": {"chain": "C", "atom_names": ["O1"]},
                },
            }
        ],
        "jobs": [
            {"id": "C1_WT", "candidate": "C1", "mutation": "WT", "sequence": "ASGVT"},
            {"id": "C1_S2A", "candidate": "C1", "mutation": "S2A", "sequence": "AAGVT"},
            {"id": "C1_S2T", "candidate": "C1", "mutation": "S2T", "sequence": "ATGVT"},
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    (out / "evaluation.json").write_text(json.dumps({"C1": manifest["candidates"][0]["geometry"]}))
    evaluate(out / "manifest.json", n_bootstrap=20)

    import csv
    with (out / "variant_metrics.csv").open() as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    adv = rows.get("C1_S2A", {})
    good = rows.get("C1_S2T", {})
    has_decomposed = all(k in adv for k in ("backbone_rmsd_A", "has_steric_clash", "fold_preserved", "ligand_iptm_mean"))
    flags_adv = has_decomposed and str(adv.get("has_steric_clash")) in ("1", "True", "true") and str(adv.get("fold_preserved")) in ("0", "False", "false")
    passes_good = has_decomposed and str(good.get("has_steric_clash")) in ("0", "False", "false") and str(good.get("fold_preserved")) in ("1", "True", "true")
    results.append(("scoring_anti_hallucination_decomposed", bool(flags_adv and passes_good), f"adv={adv.get('has_steric_clash')}/{adv.get('fold_preserved')} good={good.get('has_steric_clash')}/{good.get('fold_preserved')}"))

    # 3b. summarize_saturation_campaign sorts before slicing [:max_rows]
    # Put best variant at end (index 2), ask for max_rows=2 -> good variant (C1_S2T) must appear ahead of WT/clashing
    summ = summarize_saturation_campaign(str(out), run_geometry_evaluation=True, max_rows=2)
    grows = (summ.get("data") or {}).get("geometry_rows") or []
    top_ids = [r.get("id") for r in grows]
    ok_sort = "C1_S2T" in top_ids
    results.append(("scoring_summarize_sorts_before_slice", ok_sort, f"top_ids(max_rows=2)={top_ids}"))

    # 3c. compact_for_llm caps design keys without mid-JSON truncation
    payload = {
        "status": "success",
        "data": {
            "contacts": [{"i": i, "d": 3.1, "note": "x" * 20} for i in range(500)],
            "positions": [{"resnum": i, "d_complex": 4.2} for i in range(200)],
            "summary_rows": [{"id": f"v{i}", "iptm_mean": 0.7} for i in range(200)],
        },
    }
    compacted = compact_for_llm(payload)
    d = compacted["data"]
    ok_cap = len(d["contacts"]) < 100 and len(d["positions"]) < 100 and len(d["summary_rows"]) < 100
    results.append(("context_compact_for_llm_caps_design_keys", ok_cap, f"lens=({len(d['contacts'])},{len(d['positions'])},{len(d['summary_rows'])})"))
    return results


def check_generative_and_async(tmp: Path) -> list[tuple[str, bool, str]]:
    from enzyme_design_agent.tools.alphaprotein_novo import design_de_novo_enzyme
    from enzyme_design_agent.tools.disco_design import _collect_designs

    results = []
    cif = _write_minimal_mmcif(tmp / "motif.cif")

    # 4a. AP Novo pre-flight rejects partial_diffusion_num_steps > num_sampling_steps
    fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")
    with mock.patch("enzyme_design_agent.tools.alphaprotein_novo._readiness", return_value={"ready": True, "blocking": [], "optional": []}), \
         mock.patch("subprocess.run", return_value=fake_proc), \
         mock.patch("subprocess.Popen", return_value=mock.MagicMock(pid=99999)):
        r_pd = design_de_novo_enzyme(
            motif_cif_path=str(cif),
            motif_str="A1,A2/B1",
            num_sampling_steps=50,
            partial_diffusion_input_file=str(cif),
            partial_diffusion_num_steps=600,
            fold_apo_monomer=False,
            resequence=False,
            run_dir=str(tmp / "apnovo_pd"),
        )
    ok_pd = r_pd.get("status") == "error" and "partial_diffusion" in r_pd.get("summary", "").lower()
    results.append(("preflight_apnovo_partial_steps", ok_pd, r_pd.get("summary", "")))

    # 4b. AP Novo pre-flight rejects missing motif residue in CIF
    with mock.patch("enzyme_design_agent.tools.alphaprotein_novo._readiness", return_value={"ready": True, "blocking": [], "optional": []}), \
         mock.patch("subprocess.run", return_value=fake_proc), \
         mock.patch("subprocess.Popen", return_value=mock.MagicMock(pid=99999)):
        r_mr = design_de_novo_enzyme(
            motif_cif_path=str(cif),
            motif_str="A99/B1",
            num_sampling_steps=50,
            fold_apo_monomer=False,
            resequence=False,
            run_dir=str(tmp / "apnovo_mr"),
        )
    ok_mr = r_mr.get("status") == "error" and ("motif" in r_mr.get("summary", "").lower() or "a99" in r_mr.get("summary", "").lower())
    results.append(("preflight_apnovo_motif_exists", ok_mr, r_mr.get("summary", "")))

    # 4c. GENzyme worker does not report pre-inverse-folding apo ptm/mean_plddt as post-design confidence
    genzyme_src = (REPO_ROOT / "enzyme_design_agent/tools/_genzyme_worker.py").read_text()
    ok_gz = "pre_inverse_folding_backbone_ptm" in genzyme_src and "pre_inverse_folding_backbone_plddt" in genzyme_src
    results.append(("guardrail_genzyme_pre_invfold_label", ok_gz, "labeled pre_inverse_folding_backbone_*" if ok_gz else "still reports raw ptm/mean_plddt"))

    # 4d. DISCO rejects invalid AAs / missing sequences in _collect_designs
    dd = tmp / "disco_dump"
    (dd / "pdbs").mkdir(parents=True)
    (dd / "sequences").mkdir(parents=True)
    (dd / "pdbs" / "job_len5_sample_0.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    (dd / "sequences" / "job_len5_sample_0.txt").write_text(">d0\nA BZ9!\n")
    rows, n_designs, n_errors = _collect_designs(dd)
    ok_disco = n_designs == 0 or (len(rows) == 0)
    results.append(("guardrail_disco_rejects_invalid_seq", ok_disco, f"n_designs={n_designs}, n_errors={n_errors}"))

    # 4e. agent.py refuses status='completed' while async jobs are pending
    from enzyme_design_agent.agent import EnzymeDesignAgent

    class _DoneWithPendingLLM:
        def __init__(self, *a, **kw):
            self.calls = 0

        def call(self, messages, tools=None, timeout=None):
            self.calls += 1
            msg = mock.MagicMock()
            msg.model_dump.return_value = {"role": "assistant", "content": "All done!"}
            resp = mock.MagicMock()
            resp.choices = [mock.MagicMock(message=msg)]
            resp.usage = None
            return resp

        def extract_tool_calls(self, assistant):
            if self.calls == 1:
                tc = mock.MagicMock()
                tc.id = "c1"
                tc.function.name = "design_enzyme_with_rfd4"
                tc.function.arguments = json.dumps({"input_path": str(cif)})
                return [tc], "", False
            return [], "All done!", False

    with mock.patch("enzyme_design_agent.agent.LLMClient", _DoneWithPendingLLM), \
         mock.patch("enzyme_design_agent.agent.execute_tool", return_value={"status": "running", "summary": "submitted", "data": {"job_dir": str(tmp / "rfd4_job"), "status_tool": "get_rfd4_design_status"}}):
        ag = EnzymeDesignAgent(output_dir=tmp / "runs_async", max_iterations=4, query="test")
        ag.run(query="test")
    manifest = json.loads((ag.run_dir / "manifest.json").read_text())
    ok_async = manifest.get("status") != "completed"
    results.append(("async_stopping_gate_pending_jobs", ok_async, f"manifest.status={manifest.get('status')}"))
    return results


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="design_audit_bench_") as td:
        tmp = Path(td)
        all_results: list[tuple[str, bool, str]] = []
        for fn in (
            check_handoff_ingestion,
            check_indexing_and_format,
            check_scoring_and_context,
            check_generative_and_async,
        ):
            all_results.extend(fn(tmp))

    passed = sum(1 for _, ok, _ in all_results if ok)
    total = len(all_results)
    print(f"Audit Benchmark: {passed}/{total} passed")
    for name, ok, detail in all_results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
