"""Agent-invoked CPU evaluation tools for saturation campaigns and design contacts.

Closes the design -> inspect -> evaluate loop so the design agent can inspect
landed saturation outputs (via ``saturation.results`` / ``saturation.evaluate``)
and audit protein-donor / ligand-acceptor contacts on PDB or mmCIF structures
(via ``contact_analysis``) without touching a GPU.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from enzyme_core.state_store import atomic_write_json
from enzyme_discovery_agent.tool_registry import tool

from ..contact_analysis import (
    Atom,
    ContactPolicy,
    TargetGroup,
    collapse_for_display,
    distinct_residue_count,
    evaluate_contacts,
)
from ..saturation.evaluate import evaluate as evaluate_saturation_manifest
from ..saturation.results import aggregate, discover, long_rows
from ..structure import load_structure


@tool(
    description=(
        "Inspect and summarize a saturation-mutagenesis campaign directory on disk: "
        "discovers landed models across layouts without double-counting, reports "
        "completion counts (n_models and complete flag), provenance confidence "
        "aggregates, and any manifest-based catalytic geometry evaluation. "
        "CPU-only and fast. Raw predictor confidences are provenance, not activity "
        "measurements; incomplete variants are never treated as low-scoring."
    ),
    category="structure",
    parallel_safe=True,
    params={
        "results_dir": {
            "type": "string",
            "description": (
                "Root directory of the saturation campaign (containing results/ "
                "and optionally manifest.json / evaluation.json)."
            ),
        },
        "modes": {
            "type": "string",
            "description": (
                "Optional comma-separated condition labels (e.g. 'apo,holo') "
                "used as path segments under results_dir."
            ),
            "default": "",
        },
        "value_key": {
            "type": "string",
            "description": (
                "Numeric confidence provenance column to aggregate per (id, mode), "
                "e.g. 'iptm', 'ligand_iptm', 'complex_plddt', 'confidence_score'."
            ),
            "default": "iptm",
        },
        "expect_models": {
            "type": "integer",
            "description": (
                "Expected models per (variant, mode) for marking completeness. "
                "0 omits the completeness flag unless manifest.json specifies n_samples."
            ),
            "default": 0,
        },
        "run_geometry_evaluation": {
            "type": "boolean",
            "description": (
                "If true and both manifest.json and evaluation.json exist in "
                "results_dir, run the manifest catalytic-geometry evaluator and "
                "return its status and top rows."
            ),
            "default": False,
        },
        "max_rows": {
            "type": "integer",
            "description": "Maximum aggregated rows to return.",
            "default": 50,
        },
    },
)
def summarize_saturation_campaign(
    results_dir: str,
    modes: str = "",
    value_key: str = "iptm",
    expect_models: int = 0,
    run_geometry_evaluation: bool = False,
    max_rows: int = 50,
) -> dict:
    """Summarize landed saturation predictions and optional geometry evaluation."""
    root = Path(results_dir).expanduser()
    if not root.is_dir():
        return {
            "status": "error",
            "summary": f"No such saturation campaign directory: {root}",
            "data": None,
            "suggestions": ["Pass the campaign output_dir or results directory."],
        }

    mode_tuple = tuple(m.strip() for m in modes.split(",") if m.strip())
    manifest_path = root / "manifest.json"
    known_ids: set[str] | None = None
    expect: int | None = expect_models if expect_models > 0 else None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
            if isinstance(manifest.get("jobs"), list) and manifest["jobs"]:
                known_ids = {j["id"] for j in manifest["jobs"] if isinstance(j, dict) and "id" in j}
            if expect is None and isinstance(manifest.get("n_samples"), int) and manifest["n_samples"] > 0:
                expect = manifest["n_samples"]
        except (OSError, json.JSONDecodeError):
            manifest = None
    else:
        manifest = None

    camp = discover(root, modes=mode_tuple, known_ids=known_ids)
    rows = long_rows(camp)
    agg = aggregate(rows, value_key=value_key, expect=expect)
    val_col = f"{value_key}_mean"
    agg.sort(
        key=lambda r: (
            int(r.get("complete") or 0),
            float(r[val_col]) if isinstance(r.get(val_col), (int, float)) else float("-inf"),
        ),
        reverse=True,
    )

    def _geom_sort_key(r: dict) -> tuple:
        def _f(key: str, default: float) -> float:
            try:
                v = float(r[key])
                return v if v == v else default
            except (KeyError, TypeError, ValueError):
                return default

        def _i(key: str, default: int) -> int:
            try:
                return int(float(r[key]))
            except (KeyError, TypeError, ValueError):
                return default

        passes = _i("passes_anti_hallucination", 1)
        is_eval = 1 if r.get("status") == "evaluated" else 0
        is_mut = 1 if str(r.get("mutation", "")).upper() != "WT" else 0
        delta_d = _f("delta_distance_A", 0.0)
        delta_a = _f("delta_angle_deg", 0.0)
        return (-passes, -is_eval, delta_d, -delta_a, -is_mut)

    geom_status = None
    geom_rows: list[dict] = []
    if run_geometry_evaluation and manifest_path.is_file() and (root / "evaluation.json").is_file():
        try:
            geom_status = evaluate_saturation_manifest(manifest_path)
            metrics_csv = root / "variant_metrics.csv"
            if metrics_csv.is_file():
                with metrics_csv.open(newline="") as fh:
                    all_geom = list(csv.DictReader(fh))
                all_geom.sort(key=_geom_sort_key)
                geom_rows = all_geom[:max_rows]
        except (OSError, ValueError, KeyError) as exc:
            geom_status = {"error": str(exc)}
    elif (root / "evaluation_status.json").is_file():
        try:
            geom_status = json.loads((root / "evaluation_status.json").read_text())
        except (OSError, json.JSONDecodeError):
            geom_status = None

    n_complete = (
        sum(1 for r in agg if r.get("complete") == 1)
        if expect is not None
        else None
    )
    summary = (
        f"Discovered {len(camp.models)} model(s) across {len(agg)} group(s) "
        f"in {root.name}"
    )
    if n_complete is not None:
        summary += f" ({n_complete}/{len(agg)} complete at n={expect})"
    if camp.duplicates:
        summary += f"; {camp.duplicates} duplicate(s) skipped"
    if camp.unknown_ids:
        summary += f"; {len(camp.unknown_ids)} unknown id(s) excluded"

    return {
        "status": "success",
        "summary": summary,
        "data": {
            "results_dir": str(root),
            "n_models": len(camp.models),
            "n_groups": len(agg),
            "n_complete_groups": n_complete,
            "expect_models": expect,
            "modes": list(camp.modes),
            "duplicates": camp.duplicates,
            "unknown_ids": list(camp.unknown_ids)[:20],
            "value_key": value_key,
            "summary_rows": agg[:max_rows],
            "geometry_evaluation": geom_status,
            "geometry_rows": geom_rows,
        },
        "suggestions": [
            "Confidence aggregates are predictor provenance, not activity scores.",
            "Check n_models and complete before comparing variants; verify negative controls.",
        ],
    }


def _structure_to_atoms(structure_path: Path) -> list[Atom]:
    st = load_structure(structure_path)
    atoms: list[Atom] = []
    for r in st.residues:
        resi = f"{r.resnum}{r.icode}"
        for idx, xyz in enumerate(r.xyz):
            name = r.atom_names[idx] if idx < len(r.atom_names) else f"A{idx}"
            elem = r.elements[idx] if idx < len(r.elements) else name[:1]
            atoms.append(Atom(
                chain=r.chain, residue=r.resname, resi=resi,
                name=name, element=elem,
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            ))
    for c in st.components:
        resi = str(c.resnum)
        for idx, xyz in enumerate(c.xyz):
            name = c.atom_names[idx] if idx < len(c.atom_names) else f"H{idx}"
            elem = c.elements[idx] if idx < len(c.elements) else name[:1]
            atoms.append(Atom(
                chain=c.chain, residue=c.resname, resi=resi,
                name=name, element=elem,
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            ))
    return atoms


@tool(
    description=(
        "Audit hydrogen-free protein-sidechain donor to ligand-acceptor contacts "
        "in a PDB or mmCIF structure using the versioned contact policy. "
        "Classifies compatible polar and potential ionic contacts, quarantines "
        "clashing or anomalously short residue-group pairs, and separates "
        "ambiguous His/Cys protonation states. CPU-only and fast."
    ),
    category="structure",
    parallel_safe=True,
    params={
        "structure_path": {
            "type": "string",
            "description": "Path to a PDB or mmCIF structure file.",
        },
        "target_groups": {
            "type": "array",
            "description": (
                "Ligand acceptor groups from the chemical graph. Each object needs: "
                "'group_id' (string), 'chain' (ligand chain id), 'resi' (residue number "
                "as string), 'acceptors' (list of exact acceptor atom names, e.g. ['O1','O2']), "
                "'formal_charge' (integer, e.g. -1 for carboxylate, 0 for neutral), and "
                "'provenance' (non-empty string explaining chemical origin)."
            ),
            "items": {"type": "object"},
        },
        "protein_chain": {
            "type": "string",
            "description": "Protein chain id to audit.",
            "default": "A",
        },
        "polar_max_A": {
            "type": "number",
            "description": "Maximum heavy-atom distance for polar donor-acceptor contacts (A).",
            "default": 3.5,
        },
        "ionic_max_A": {
            "type": "number",
            "description": "Maximum heavy-atom distance for potential ionic contacts (A).",
            "default": 4.0,
        },
        "audit_max_A": {
            "type": "number",
            "description": "Outer distance cutoff for reporting audited pairs (A).",
            "default": 4.5,
        },
        "minimum_contact_A": {
            "type": "number",
            "description": "Minimum non-anomalous contact distance (A).",
            "default": 2.4,
        },
        "run_dir": {"type": "string", "description": "Agent run directory (injected)."},
    },
    injected_params=["run_dir"],
)
def audit_design_contacts(
    structure_path: str,
    target_groups: list[dict],
    protein_chain: str = "A",
    polar_max_A: float = 3.5,
    ionic_max_A: float = 4.0,
    audit_max_A: float = 4.5,
    minimum_contact_A: float = 2.4,
    run_dir: str | None = None,
) -> dict:
    """Run versioned heavy-atom donor/acceptor contact analysis on a design."""
    path = Path(structure_path).expanduser()
    if not path.is_file():
        return {
            "status": "error",
            "summary": f"No such structure file: {path}",
            "data": None,
            "suggestions": ["Provide an existing PDB or mmCIF structure."],
        }
    if not target_groups:
        return {
            "status": "error",
            "summary": "target_groups must be a non-empty list of acceptor group definitions.",
            "data": None,
            "suggestions": ["Specify chain, resi, acceptors, formal_charge, and provenance."],
        }

    try:
        policy = ContactPolicy(
            minimum_contact_A=float(minimum_contact_A),
            polar_max_A=float(polar_max_A),
            ionic_max_A=float(ionic_max_A),
            audit_max_A=float(audit_max_A),
        )
        groups = [
            TargetGroup(
                group_id=str(g["group_id"]),
                chain=str(g["chain"]),
                resi=str(g["resi"]),
                acceptors=tuple(str(a) for a in g["acceptors"]),
                formal_charge=int(g["formal_charge"]),
                provenance=str(g["provenance"]),
            )
            for g in target_groups
        ]
        atoms = _structure_to_atoms(path)
        contacts = evaluate_contacts(atoms, groups, policy=policy, protein_chain=protein_chain)
        collapsed = collapse_for_display(contacts)
        n_residues = distinct_residue_count(contacts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "status": "error",
            "summary": f"Contact audit failed: {exc}",
            "data": None,
            "suggestions": [
                "Verify chain, resi, and exact acceptor atom names against the structure.",
            ],
        }

    accepted = [c for c in contacts if c["accepted"]]
    conditional = [c for c in contacts if c["conditional"]]
    rejected = [c for c in contacts if not c["accepted"] and not c["conditional"]]
    out_dir = (
        Path(run_dir) / "artifacts" / "contact_audit"
        if run_dir
        else path.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    contacts_path = out_dir / f"{path.stem}_contacts.json"
    contacts_path.write_text(json.dumps({
        "structure_path": str(path),
        "policy": policy.to_dict(),
        "contacts": contacts,
        "collapsed_contacts": collapsed,
    }, indent=2) + "\n")
    non_rejected = accepted + conditional
    return {
        "status": "success",
        "summary": (
            f"{len(accepted)} accepted contact(s) from {n_residues} distinct residue(s), "
            f"{len(conditional)} conditional/quarantined, {len(rejected)} rejected "
            f"(policy {policy.version}). Full audit written to {contacts_path.name}."
        ),
        "data": {
            "structure_path": str(path),
            "contacts_path": str(contacts_path),
            "policy": policy.to_dict(),
            "distinct_accepted_residues": n_residues,
            "n_accepted": len(accepted),
            "n_conditional": len(conditional),
            "n_rejected": len(rejected),
            "collapsed_contacts": collapsed,
            "contacts": non_rejected,
        },
        "suggestions": [
            "Heavy-atom contacts are geometric compatibility checks, not hydrogen-bond energies.",
            "Inspect conditional contacts for unresolved His/Cys states or compressed geometries.",
        ],
    }


@tool(
    description=(
        "Record an auditable enzyme-design strategy decision BEFORE launching GPU "
        "generation or saturation campaigns. Captures the chosen strategy, backend, "
        "scientific rationale, residue-by-residue motif or mutable-set specification, "
        "negative controls, and falsification criteria to agent_state/design_strategy.json. "
        "Revisions append to the decision log rather than overwriting prior choices."
    ),
    category="design",
    parallel_safe=False,
    injected_params=["run_dir"],
    params={
        "strategy": {
            "type": "string",
            "enum": ["generative", "redesign", "both"],
            "description": "Chosen design strategy family.",
        },
        "backend": {
            "type": "string",
            "description": (
                "Planned tool/backend (e.g. 'rfd4-proteina', 'alphaprotein-novo', "
                "'disco', 'genzyme', 'saturation_redesign', or 'combined')."
            ),
        },
        "rationale": {
            "type": "string",
            "description": (
                "Why this strategy fits the target chemistry, available scaffold/handoff "
                "evidence, and why alternative strategies were not chosen."
            ),
        },
        "motif_or_mutable_spec": {
            "type": "string",
            "description": (
                "Residue-by-residue catalytic motif roles (for generative) or pocket/"
                "interface mutable-set definition and cutoff (for redesign)."
            ),
        },
        "falsification_criteria": {
            "type": "string",
            "description": (
                "Explicit geometric, refolding, or contact criteria that would reject "
                "the resulting designs."
            ),
        },
        "negative_controls": {
            "type": "string",
            "description": (
                "Optional negative controls (e.g. catalytic knockouts, apo/native "
                "controls, or decoy substrates)."
            ),
            "default": "",
        },
    },
)
def declare_design_strategy(
    strategy: str,
    backend: str,
    rationale: str,
    motif_or_mutable_spec: str,
    falsification_criteria: str,
    negative_controls: str = "",
    run_dir: str = "",
) -> dict:
    """Persist a structured, versioned strategy decision record before compute."""
    if strategy not in {"generative", "redesign", "both"}:
        return {
            "status": "error",
            "summary": f"Invalid strategy {strategy!r}; expected 'generative', 'redesign', or 'both'.",
            "data": None,
            "suggestions": ["Choose one of 'generative', 'redesign', or 'both'."],
        }
    missing = [
        name
        for name, val in (
            ("backend", backend),
            ("rationale", rationale),
            ("motif_or_mutable_spec", motif_or_mutable_spec),
            ("falsification_criteria", falsification_criteria),
        )
        if not isinstance(val, str) or not val.strip()
    ]
    if missing:
        return {
            "status": "error",
            "summary": f"declare_design_strategy requires non-empty fields: {', '.join(missing)}.",
            "data": None,
            "suggestions": ["State concrete scientific rationale, motif/mutable spec, and falsification criteria."],
        }

    entry = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "backend": backend.strip(),
        "rationale": rationale.strip(),
        "motif_or_mutable_spec": motif_or_mutable_spec.strip(),
        "falsification_criteria": falsification_criteria.strip(),
        "negative_controls": (negative_controls or "").strip(),
    }

    ledger_path: Path | None = None
    revision = 1
    if run_dir:
        ledger_path = Path(run_dir) / "agent_state" / "design_strategy.json"
        existing: list[dict] = []
        if ledger_path.is_file():
            try:
                loaded = json.loads(ledger_path.read_text())
                if isinstance(loaded, dict) and isinstance(loaded.get("decisions"), list):
                    existing = loaded["decisions"]
            except (OSError, json.JSONDecodeError):
                existing = []
        revision = len(existing) + 1
        entry["revision"] = revision
        existing.append(entry)
        atomic_write_json(ledger_path, {"current": entry, "decisions": existing})
    else:
        entry["revision"] = revision

    return {
        "status": "success",
        "summary": (
            f"Recorded design strategy revision {revision}: strategy={strategy}, "
            f"backend={entry['backend']}."
        ),
        "data": {
            **entry,
            "ledger_path": str(ledger_path) if ledger_path else None,
        },
        "suggestions": [
            "Check backend readiness before launching GPU jobs.",
            "Keep falsification criteria and negative controls intact when evaluating outputs.",
        ],
    }


@tool(
    description=(
        "Deterministically inspect a PDB or mmCIF structure without GPU or LLM transcription: "
        "reports protein chains (residue count, numbering range, gaps/insertion codes, sequence "
        "validity) and non-polymer components (component IDs, chain IDs, residue names/numbers, "
        "elements, and exact heavy-atom names). Use before specifying motif_str, target_groups, "
        "or saturation campaign selectors."
    ),
    category="structure",
    parallel_safe=True,
    params={
        "structure_path": {
            "type": "string",
            "description": "Path to a PDB or mmCIF structure file.",
        },
    },
)
def inspect_structure(structure_path: str) -> dict:
    """Return exact chains, residue numbering diagnostics, and ligand atom names."""
    path = Path(structure_path).expanduser()
    if not path.is_file():
        return {
            "status": "error",
            "summary": f"No such structure file: {path}",
            "data": None,
            "suggestions": ["Provide an existing PDB or mmCIF file path."],
        }
    try:
        st = load_structure(path)
    except (OSError, ValueError) as exc:
        return {
            "status": "error",
            "summary": f"Failed to parse {path.name}: {exc}",
            "data": None,
            "suggestions": ["Verify the file is a valid PDB or mmCIF structure."],
        }

    protein_chains: list[dict] = []
    for chain in st.protein_chains():
        rs = [r for r in st.residues if r.chain == chain]
        nums = [r.resnum for r in rs]
        icodes = [f"{r.resnum}{r.icode}" for r in rs if r.icode]
        gaps = [b for a, b in zip(nums, nums[1:]) if b != a + 1]
        seq_ok = True
        seq_err = ""
        try:
            st.sequence(chain)
        except ValueError as exc:
            seq_ok = False
            seq_err = str(exc)
        protein_chains.append({
            "chain": chain,
            "n_residues": len(rs),
            "first_resnum": nums[0] if nums else None,
            "last_resnum": nums[-1] if nums else None,
            "has_gaps": bool(gaps),
            "gaps_preview": gaps[:10],
            "has_icodes": bool(icodes),
            "icodes_preview": icodes[:10],
            "numbering_valid_for_saturation": seq_ok,
            "numbering_error": seq_err or None,
        })

    components: list[dict] = []
    for comp in st.components:
        components.append({
            "id": comp.id,
            "chain": comp.chain,
            "resname": comp.resname,
            "resnum": comp.resnum,
            "icode": comp.icode,
            "n_atoms": comp.n_atoms,
            "elements": sorted(set(comp.elements)),
            "atom_names": list(comp.atom_names)[:40],
            "atom_names_truncated": len(comp.atom_names) > 40,
        })

    return {
        "status": "success",
        "summary": (
            f"{path.name}: {len(protein_chains)} protein chain(s), "
            f"{len(components)} non-polymer component(s)."
        ),
        "data": {
            "structure_path": str(path),
            "protein_chains": protein_chains,
            "components": components,
        },
        "suggestions": [
            "Use exact component chain IDs and atom_names for motif_str, target_groups, and pocket scans.",
        ],
    }


@tool(
    description=(
        "Screen designed enzyme sequences for sequence-level expression and solubility proxies "
        "(length, molecular weight, net charge at pH 7, pI, GRAVY, aromaticity, max 19-aa "
        "hydrophobic window, low-complexity/Cys flags, and optional CPU NetSolP-1.0 when installed). "
        "CPU-only and deterministic; proxy scores do not establish wet-lab expression."
    ),
    category="evaluation",
    parallel_safe=True,
    injected_params=["run_dir"],
    params={
        "sequences_json": {
            "type": "string",
            "description": (
                "JSON mapping {design_id: sequence} or list of {id, sequence} objects, "
                "or path to a FASTA/JSON file."
            ),
        },
        "run_netsolp": {
            "type": "boolean",
            "description": "Whether to run local CPU NetSolP-1.0 if installed (default false).",
            "default": False,
        },
        "netsolp_dir": {
            "type": "string",
            "description": "Optional path to local NetSolP-1.0 directory (used when run_netsolp=true).",
            "default": "",
        },
        "run_dir": {"type": "string", "description": "Agent run directory (injected)."},
    },
)
def screen_design_expression(
    sequences_json: str,
    run_netsolp: bool = False,
    netsolp_dir: str = "",
    run_dir: str | None = None,
) -> dict:
    """Compute deterministic protein expression/solubility proxies for design candidates."""
    from ..expression_screen import add_netsolp, protein_features

    records: list[dict] = []
    raw_in = sequences_json.strip()
    p = Path(raw_in).expanduser() if raw_in and not raw_in.startswith(("{", "[")) else None
    try:
        if p is not None and p.is_file():
            text = p.read_text()
            if p.suffix.lower() in (".fa", ".fasta", ".faa"):
                cur_id, cur_seq = None, []
                for line in text.splitlines():
                    line = line.strip()
                    if line.startswith(">"):
                        if cur_id is not None:
                            records.append({"id": cur_id, "sequence": "".join(cur_seq)})
                        cur_id = line[1:].split()[0]
                        cur_seq = []
                    elif line and cur_id is not None:
                        cur_seq.append(line)
                if cur_id is not None:
                    records.append({"id": cur_id, "sequence": "".join(cur_seq)})
            else:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    records = [{"id": str(k), "sequence": str(v)} for k, v in parsed.items()]
                elif isinstance(parsed, list):
                    records = [{"id": str(r["id"]), "sequence": str(r["sequence"])} for r in parsed]
        else:
            parsed = json.loads(raw_in)
            if isinstance(parsed, dict):
                records = [{"id": str(k), "sequence": str(v)} for k, v in parsed.items()]
            elif isinstance(parsed, list):
                records = [{"id": str(r["id"]), "sequence": str(r["sequence"])} for r in parsed]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "status": "error",
            "summary": f"Could not parse sequences_json: {exc}",
            "data": None,
            "suggestions": ["Pass a JSON object {id: seq}, a list of {id, sequence}, or a FASTA path."],
        }

    if not records:
        return {
            "status": "error",
            "summary": "No sequences provided to screen_design_expression.",
            "data": None,
            "suggestions": ["Supply at least one {id, sequence} entry."],
        }

    rows: list[dict] = []
    for rec in records:
        seq = rec["sequence"].strip().upper()
        feats = protein_features(seq)
        rows.append({"id": rec["id"], **feats})

    netsolp_prov = None
    if run_netsolp and netsolp_dir:
        import sys as _sys
        out_dir = (Path(run_dir) / "artifacts" / "expression_screen") if run_dir else Path.cwd() / "expression_screen"
        netsolp_prov = add_netsolp(records, rows, out_dir, netsolp_dir, _sys.executable)

    out_path = None
    if run_dir:
        out_dir = Path(run_dir) / "artifacts" / "expression_screen"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "expression_screen.json"
        out_path.write_text(json.dumps({"rows": rows, "netsolp": netsolp_prov}, indent=2) + "\n")

    return {
        "status": "success",
        "summary": f"Screened {len(rows)} sequence(s) for expression/solubility proxies.",
        "data": {
            "n_sequences": len(rows),
            "results_path": str(out_path) if out_path else None,
            "netsolp_provenance": netsolp_prov,
            "evaluation_rows": rows[:50],
        },
        "suggestions": [
            "Sequence-level solubility/hydropathy proxies are pre-filters, not measured expression yields.",
        ],
    }


@tool(
    description=(
        "Build a downstream structural_modeling_agent validation task JSON from an "
        "enzyme_design_agent run directory (reading designs.jsonl or artifacts/design/*.json). "
        "Prepares independent holo co-folding validation without launching GPU compute."
    ),
    category="evaluation",
    parallel_safe=False,
    injected_params=["run_dir"],
    params={
        "design_run_dir": {
            "type": "string",
            "description": "Path to the enzyme_design_agent run directory (defaults to current run_dir).",
            "default": "",
        },
        "target_json": {
            "type": "string",
            "description": "JSON object describing the target reaction/substrates for ModelingAgent.",
        },
        "sequences_json": {
            "type": "string",
            "description": "Optional explicit JSON mapping {design_id: sequence} overriding auto-extraction.",
            "default": "",
        },
        "out_path": {
            "type": "string",
            "description": "Optional output path for the validation task JSON.",
            "default": "",
        },
        "run_dir": {"type": "string", "description": "Agent run directory (injected)."},
    },
)
def build_validation_handoff(
    target_json: str,
    design_run_dir: str = "",
    sequences_json: str = "",
    out_path: str = "",
    run_dir: str | None = None,
) -> dict:
    """Wrap structural_modeling_agent.family.promote.build_design_validation_task."""
    from structural_modeling_agent.family.promote import build_design_validation_task

    target_dir = Path(design_run_dir or run_dir or ".").expanduser()
    try:
        target = json.loads(target_json)
        if not isinstance(target, dict):
            raise ValueError("target_json must decode to a JSON object")
        sequences = None
        if sequences_json.strip():
            sequences = json.loads(sequences_json)
            if not isinstance(sequences, dict):
                raise ValueError("sequences_json must decode to a JSON object {id: sequence}")
        else:
            # Also support unified designs.jsonl ledger if present
            ledger = target_dir / "designs.jsonl"
            if ledger.is_file():
                extracted: dict[str, str] = {}
                for line in ledger.read_text().splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    did = rec.get("design_id") or rec.get("id")
                    seq = rec.get("sequence")
                    if isinstance(did, str) and did and isinstance(seq, str) and seq:
                        extracted[did] = seq
                if extracted:
                    sequences = extracted
        res = build_design_validation_task(
            target_dir,
            target=target,
            sequences=sequences,
            out_path=out_path or None,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "status": "error",
            "summary": f"Failed to build validation handoff: {exc}",
            "data": None,
            "suggestions": ["Ensure target_json is valid and designs.jsonl or sequences_json has sequences."],
        }
    return {
        "status": "success",
        "summary": (
            f"Built ModelingAgent validation task for {res['n_candidates']} design(s) "
            f"at {res['task_path']}."
        ),
        "data": res,
        "suggestions": [
            "Run independent holo co-folding in structural_modeling_agent before claiming catalytic competence.",
        ],
    }


@tool(
    description=(
        "Score landed saturation campaign poses with structural_modeling_agent.proxies "
        "via saturation/results.py::score_groups. Returns sorted per-variant group proxy aggregates."
    ),
    category="evaluation",
    parallel_safe=True,
    params={
        "results_dir": {
            "type": "string",
            "description": "Path to the saturation campaign directory or results directory.",
        },
        "proxy_name": {
            "type": "string",
            "description": "Name of the registered structural proxy in structural_modeling_agent.proxies.",
        },
        "modes": {
            "type": "string",
            "description": "Optional comma-separated mode names (e.g. 'apo,holo').",
            "default": "",
        },
        "max_rows": {
            "type": "integer",
            "description": "Maximum scored rows to return.",
            "default": 50,
        },
    },
)
def score_campaign_groups(
    results_dir: str,
    proxy_name: str,
    modes: str = "",
    max_rows: int = 50,
) -> dict:
    """Apply a registered structural proxy across all discovered saturation poses."""
    from ..saturation.results import score_groups

    root = Path(results_dir).expanduser()
    if not root.is_dir():
        return {
            "status": "error",
            "summary": f"No such campaign directory: {root}",
            "data": None,
            "suggestions": ["Pass an existing saturation campaign directory."],
        }
    mode_tuple = tuple(m.strip() for m in modes.split(",") if m.strip())
    try:
        camp = discover(root, modes=mode_tuple)
        rows = score_groups(camp, proxy_name)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        return {
            "status": "error",
            "summary": f"Proxy group scoring failed: {exc}",
            "data": None,
            "suggestions": ["Check that proxy_name is registered in structural_modeling_agent.proxies."],
        }
    return {
        "status": "success",
        "summary": f"Scored {len(rows)} group(s) with proxy {proxy_name!r}.",
        "data": {
            "results_dir": str(root),
            "proxy_name": proxy_name,
            "n_groups": len(rows),
            "summary_rows": rows[:max_rows],
        },
        "suggestions": [
            "Structural proxy scores are geometric heuristics, not experimental activity measurements.",
        ],
    }


@tool(
    description=(
        "Cluster designed variants by sequence identity and/or backbone TM-score to "
        "prevent mode collapse before final candidate selection. Reads designs.jsonl "
        "from the current run_dir (or a supplied JSON/JSONL file) and returns diverse "
        "cluster representatives."
    ),
    category="evaluation",
    parallel_safe=True,
    injected_params=["run_dir"],
    params={
        "ledger_path": {
            "type": "string",
            "description": "Optional path to designs.jsonl or a JSON list of design dicts (defaults to <run_dir>/designs.jsonl).",
            "default": "",
        },
        "identity_threshold": {
            "type": "number",
            "description": "Sequence-identity clustering threshold in (0, 1] (default 0.85).",
            "default": 0.85,
        },
        "tm_threshold": {
            "type": "number",
            "description": "Optional backbone TM-score clustering threshold in (0, 1] (set 0 to skip structural clustering).",
            "default": 0.0,
        },
        "score_key": {
            "type": "string",
            "description": "Optional numeric metric key used to pick the best representative per cluster.",
            "default": "",
        },
        "higher_is_better": {
            "type": "boolean",
            "description": "Whether higher score_key values are preferred (default true).",
            "default": True,
        },
        "run_dir": {"type": "string", "description": "Agent run directory (injected)."},
    },
)
def cluster_and_select_designs(
    ledger_path: str = "",
    identity_threshold: float = 0.85,
    tm_threshold: float = 0.0,
    score_key: str = "",
    higher_is_better: bool = True,
    run_dir: str | None = None,
) -> dict:
    """Deterministically deduplicate and cluster designs by sequence and/or structure."""
    from ..clustering import cluster_backbones, cluster_sequences
    from ..ledger import read_design_ledger

    records: list[dict] = []
    if ledger_path.strip():
        p = Path(ledger_path).expanduser()
        if not p.is_file():
            return {
                "status": "error",
                "summary": f"No such design ledger file: {p}",
                "data": None,
                "suggestions": ["Provide an existing designs.jsonl or JSON file."],
            }
        if p.suffix.lower() == ".jsonl":
            records = read_design_ledger(p.parent) if p.name == "designs.jsonl" else [
                json.loads(line) for line in p.read_text().splitlines() if line.strip()
            ]
        else:
            loaded = json.loads(p.read_text())
            records = loaded if isinstance(loaded, list) else []
    elif run_dir:
        records = read_design_ledger(run_dir)

    if not records:
        return {
            "status": "error",
            "summary": "No design records found to cluster.",
            "data": None,
            "suggestions": ["Generate or collect designs into designs.jsonl first."],
        }

    try:
        seq_res = cluster_sequences(
            records,
            identity_threshold=float(identity_threshold),
            score_key=score_key or None,
            higher_is_better=bool(higher_is_better),
        )
        struct_res = None
        final_reps = seq_res["representatives"]
        if tm_threshold and float(tm_threshold) > 0.0:
            struct_res = cluster_backbones(
                final_reps,
                tm_threshold=float(tm_threshold),
                score_key=score_key or None,
                higher_is_better=bool(higher_is_better),
            )
            if struct_res["representatives"]:
                final_reps = struct_res["representatives"]
    except (OSError, ValueError) as exc:
        return {
            "status": "error",
            "summary": f"Design clustering failed: {exc}",
            "data": None,
            "suggestions": ["Check thresholds are in (0, 1] and structure paths are valid."],
        }

    return {
        "status": "success",
        "summary": (
            f"Clustered {len(records)} design(s) into {seq_res['n_clusters']} sequence cluster(s)"
            + (f" and {struct_res['n_clusters']} structural cluster(s)." if struct_res else ".")
        ),
        "data": {
            "n_input": len(records),
            "n_sequence_clusters": seq_res["n_clusters"],
            "n_structural_clusters": struct_res["n_clusters"] if struct_res else None,
            "sequence_clusters": seq_res["clusters"][:30],
            "structural_clusters": struct_res["clusters"][:30] if struct_res else None,
            "designs": final_reps[:30],
        },
        "suggestions": [
            "Carry diverse cluster representatives into holo refolding and expression screening.",
        ],
    }
