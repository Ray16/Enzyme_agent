"""TDD regression tests for Milestone 3: token/checkpoint bloat, deterministic reference parsers & fleet caps."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest


def test_protein_completeness_summarizes_passing_residues_without_losing_failures():
    from structural_modeling_agent.validation import _protein_completeness

    atoms = {}
    for resnum in range(1, 501):
        for aname, elem in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            if resnum == 250 and aname == "O":
                continue  # deliberate missing atom at residue 250
            atoms[("A", str(resnum), aname)] = {
                "protein": True,
                "resname": "GLY",
                "element": elem,
                "xyz": np.zeros(3),
            }
    checks = _protein_completeness(atoms, "A", {})
    # Must be tiny (1 failing residue check + 1 passing summary), NOT 500 dicts
    assert len(checks) <= 5
    est_50_poses_kb = (len(json.dumps(checks)) * 50) / 1024.0
    assert est_50_poses_kb < 100.0
    # Must still report the failing residue A.250 with missing_atoms == ["O"]
    failing = [c for c in checks if c["check"] == "protein_completeness.A.250"]
    assert len(failing) == 1
    assert failing[0]["status"] == "abstain"
    assert failing[0]["missing_atoms"] == ["O"]


def test_production_cofold_uses_compact_prompt_and_compacts_context_gracefully():
    from structural_modeling_agent.controller import context

    src = inspect.getsource(context.build_context)
    # production_cofold should NOT force full SYSTEM_PROMPT + BARRIER_GUIDANCE when progressive_tool_disclosure is True
    assert 'agent.task.get("workflow_mode") != "production_cofold"' not in src


def test_deterministic_reference_extractors_parse_uniprot_and_pdb():
    from structural_modeling_agent import agent as agent_mod

    assert hasattr(agent_mod, "_extract_uniprot_summary")
    assert hasattr(agent_mod, "_extract_pdb_summary")

    uniprot_entry = {
        "primaryAccession": "P12345",
        "proteinDescription": {"recommendedName": {"fullName": {"value": "Demo ligase"}}},
        "organism": {"scientificName": "Escherichia coli"},
        "sequence": {"value": "ACDEFGHIK", "length": 9},
        "comments": [
            {"commentType": "CATALYTIC ACTIVITY", "reaction": {"name": "ATP + A + B = AMP + PPi + AB", "ecNumber": "6.3.2.1"}},
            {"commentType": "COFACTOR", "cofactors": [{"name": "Mg(2+)"}]},
            {"commentType": "SUBUNIT", "texts": [{"value": "Homodimer."}]},
        ],
        "features": [
            {"type": "Active site", "location": {"start": {"value": 5}}, "description": "Proton acceptor"},
            {"type": "Binding site", "location": {"start": {"value": 3}}, "ligand": {"name": "ATP"}},
        ],
        "uniProtKBCrossReferences": [
            {"database": "PDB", "id": "1ABC", "properties": [{"key": "Method", "value": "X-ray"}, {"key": "Resolution", "value": "2.0 A"}]},
        ],
    }
    summary = agent_mod._extract_uniprot_summary(uniprot_entry)
    assert summary["accession"] == "P12345"
    assert summary["length"] == 9
    assert "Mg(2+)" in str(summary["cofactors"])
    assert "Homodimer" in str(summary["subunit"])
    assert any(f["position"] == 5 for f in summary["active_and_binding_sites"])
    assert any(p["id"] == "1ABC" for p in summary["pdb_structures"])

    pdb_entry = {
        "rcsb_id": "1ABC",
        "struct": {"title": "Crystal structure of Demo ligase with ATP"},
        "exptl": [{"method": "X-RAY DIFFRACTION"}],
        "rcsb_entry_info": {"resolution_combined": [2.0], "polymer_entity_count": 1, "nonpolymer_bound_components": ["ATP", "MG"]},
    }
    pdb_summary = agent_mod._extract_pdb_summary(pdb_entry)
    assert pdb_summary["pdb_id"] == "1ABC"
    assert pdb_summary["resolution_A"] == [2.0]
    assert "ATP" in pdb_summary["bound_ligands"]


def test_fleet_enforces_cluster_free_gpu_courtesy_and_finite_ensemble_budget():
    from structural_modeling_agent.family import fleet

    src = inspect.getsource(fleet.launch)
    assert "min_free_gpus" in src
    assert "'max_candidate_ensembles': None" not in src
