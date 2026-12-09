"""Prepare reproducible redesign campaigns from explicit discovery evidence.

Selection, chemistry, assembly assumptions and measurement definitions belong
in the input manifest. This module never guesses them from a protein name.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from .pocket import define_pocket
from .interface import interface_positions
from .variants import build_variants, write_variants_fasta, write_variants_tsv
from ..structure import load_structure


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_design_spec(
    structure_path: str | Path,
    *,
    candidate_id: str,
    selection_evidence,
    metrics: dict,
    seed: int = 42,
    n_samples: int = 1,
    coarse_samples: int | None = None,
    protein_chain: str | None = None,
    components: list[str] | None = None,
    anchor: str | None = None,
    cutoff_A: float = 5.0,
    selection_reason: str = "promoted_from_structural_modeling",
    assembly_status: str = "monomer",
    boltz_ligands: list[dict] | None = None,
    control_positions: list[int] | None = None,
) -> dict:
    """Deterministically build a valid ``saturation-1`` spec from a structure file.

    Eliminates LLM transcription of full protein sequences and ``boltz_input``
    blocks, and optionally configures a 2-stage folding funnel
    (``coarse_samples -> confirm_samples``).
    """
    resolved = Path(structure_path).expanduser().resolve(strict=True)
    st = load_structure(resolved)
    chain = protein_chain or (st.protein_chains() or ("",))[0]
    seq = st.sequence(chain)
    comp_ids = list(components) if components is not None else [c.id for c in st.components]
    if not comp_ids:
        raise ValueError(f"{resolved}: no non-polymer components found")
    if anchor is None:
        pk = define_pocket(st, cutoff=cutoff_A, components=comp_ids, protein_chain=chain)
        anchor = pk.anchor
    boltz_seqs: list[dict] = [{"protein": {"id": chain, "sequence": seq}}]
    for lig in (boltz_ligands or []):
        boltz_seqs.append({"ligand": dict(lig)})
    cand: dict = {
        "id": candidate_id,
        "sequence": seq,
        "structure_path": str(resolved),
        "protein_chain": chain,
        "components": comp_ids,
        "anchor": anchor,
        "selection_reason": selection_reason,
        "assembly_status": assembly_status,
        "boltz_input": {"version": 1, "sequences": boltz_seqs},
    }
    if control_positions:
        cand["control_positions"] = [int(p) for p in control_positions]
    spec: dict = {
        "schema_version": "saturation-1",
        "selection_evidence": selection_evidence,
        "metrics": metrics,
        "n_samples": int(n_samples),
        "seed": int(seed),
        "cutoff_A": float(cutoff_A),
        "candidates": [cand],
    }
    import os as _os
    full_fidelity = _os.environ.get("ENZYME_AGENT_FULL_FIDELITY", "0").strip().lower() in {"1", "true", "yes"}
    effective_coarse = coarse_samples
    if effective_coarse is None and not full_fidelity and int(n_samples) >= 5:
        effective_coarse = 1
    if effective_coarse is not None and effective_coarse != 0:
        if type(effective_coarse) is not int or effective_coarse < 1 or effective_coarse > int(n_samples):
            raise ValueError("coarse_samples must be an integer in [1, n_samples]")
        spec["stage_plan"] = {
            "active_stage": 1,
            "coarse_samples": effective_coarse,
            "confirm_samples": int(n_samples),
        }
    return spec


def target_samples_for_job(manifest: dict, job: dict) -> int:
    """Return the required Boltz-2 diffusion sample count for *job* under ``manifest``.

    When ``stage_plan`` is absent, falls back to ``manifest['n_samples']``.
    When ``stage_plan`` is present:
    - Stage 1 (default): all jobs use ``coarse_samples``.
    - Stage 2 (``active_stage >= 2``): jobs in ``promoted_ids`` (plus WT
      controls) use ``confirm_samples``, while unpromoted jobs remain satisfied
      at ``coarse_samples`` (or all jobs use ``confirm_samples`` if
      ``promoted_ids`` is omitted).
    """
    plan = manifest.get("stage_plan")
    if not isinstance(plan, dict):
        return int(manifest["n_samples"])
    coarse = int(plan.get("coarse_samples", manifest["n_samples"]))
    confirm = int(plan.get("confirm_samples", manifest["n_samples"]))
    active_stage = int(plan.get("active_stage", 1))
    if active_stage < 2:
        return coarse
    promoted = plan.get("promoted_ids")
    if promoted is None:
        return confirm
    if job.get("id") in set(promoted) or job.get("mutation") == "WT":
        return confirm
    return coarse


def promote_stage2(
    manifest_path: str | Path,
    promoted_ids: list[str] | None = None,
) -> dict:
    """Advance a 2-stage saturation manifest from Stage 1 (coarse) to Stage 2 (confirm)."""
    mp = Path(manifest_path).expanduser().resolve(strict=True)
    manifest = json.loads(mp.read_text())
    plan = manifest.get("stage_plan")
    if not isinstance(plan, dict):
        raise ValueError(f"{mp}: manifest has no stage_plan configured")
    plan = dict(plan)
    plan["active_stage"] = 2
    if promoted_ids is not None:
        known = {j["id"] for j in manifest.get("jobs", [])}
        unknown = sorted(set(promoted_ids) - known)
        if unknown:
            raise ValueError(f"Unknown promoted job id(s): {', '.join(unknown[:10])}")
        plan["promoted_ids"] = sorted(set(promoted_ids))
    manifest["stage_plan"] = plan
    manifest["expected_models"] = sum(
        target_samples_for_job(manifest, j) for j in manifest.get("jobs", [])
    )
    tmp = mp.with_name(mp.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(mp)
    return manifest


def prepare(spec_path, output_dir):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get('schema_version') != 'saturation-1':
        raise ValueError('Expected saturation-1 schema')
    if not spec.get('selection_evidence') or not spec.get('metrics'):
        raise ValueError('Selection evidence and separate metric definitions are required')
    candidates = spec.get('candidates', [])
    if not isinstance(spec.get('n_samples'), int) or isinstance(spec.get('n_samples'), bool) or spec['n_samples'] < 1:
        raise ValueError('n_samples must be a positive integer')
    if type(spec.get('seed')) is not int:
        raise ValueError('seed must be an integer')
    if not candidates:
        raise ValueError('No candidates supplied')
    out = Path(output_dir).resolve()
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old['spec_sha256'] != fingerprint(spec_path):
            raise ValueError('Output belongs to another specification; use a new directory')
        for p, digest in old['input_sha256'].items():
            if fingerprint(p) != digest:
                raise ValueError(f'Input changed: {p}')
        return old
    validated = []
    seen = set()
    for c in candidates:
        label = c['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or label in seen:
            raise ValueError('Candidate ids must be unique, safe identifiers')
        seen.add(label)
        if not c.get('selection_reason') or not c.get('assembly_status'):
            raise ValueError('Each candidate needs selection and assembly provenance')
        st = load_structure(c['structure_path'])
        chain = c['protein_chain']
        seq = st.sequence(chain)
        if seq != c['sequence']:
            raise ValueError(f'{label}: source structure and sequence disagree')
        proteins = [e['protein'] for e in c['boltz_input']['sequences'] if 'protein' in e]
        if len(proteins) != 1 or proteins[0]['sequence'] != seq or proteins[0]['id'] != chain:
            raise ValueError('This campaign builder currently requires one matching protein chain')
        pocket = define_pocket(st, cutoff=spec.get('cutoff_A', 5.0),
                               anchor=c['anchor'], components=c['components'],
                               protein_chain=chain)
        if pocket.excluded:
            raise ValueError(f'{label}: required components disconnected; review scaffold')
        if not pocket.positions:
            raise ValueError(f'{label}: empty design pocket')
        rows = pocket.to_rows()
        if 'interface' in c:
            interface = c['interface']
            rows = interface_positions(c['ensemble_paths'], chain,
                interface['fragment_a'], interface['fragment_b'],
                cutoff=spec.get('cutoff_A', 5.0),
                min_contact_poses=interface.get('min_contact_poses', 1))
        if not rows:
            raise ValueError(f'{label}: no positions satisfy the contact rule')
        ctrl_pos = set(c.get('control_positions', [])) if c.get('control_positions') else None
        variants = build_variants(seq, [(r['resnum'],r['wt_aa']) for r in rows],
                                  label=label, modes=('holo',), control_positions=ctrl_pos)
        validated.append((c, pocket, rows, variants))
    out.mkdir(parents=True, exist_ok=True)
    all_variants, records, jobs, hashes = [], [], [], {}
    for c, pocket, rows, variants in validated:
        d = out / c['id']; d.mkdir(exist_ok=True)
        with (d / 'positions.tsv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader(); w.writerows(rows)
        write_variants_tsv(variants, d / 'variants.tsv', modes=('holo',))
        write_variants_fasta(variants, d / 'variants.fasta')
        hashes[str(Path(c['structure_path']).resolve())] = fingerprint(c['structure_path'])
        for path in c.get('ensemble_paths', []):
            hashes[str(Path(path).resolve())] = fingerprint(path)
        records.append({**c, 'n_positions': len(rows), 'n_variants': len(variants),
                        'admitted_components': pocket.admitted})
        for v in variants:
            jobs.append({'id': v.id, 'candidate': c['id'], 'mutation': v.mutation,
                         'sequence': v.seq, 'sequence_sha256': hashlib.sha256(v.seq.encode()).hexdigest()})
        all_variants.extend(variants)
    write_variants_fasta(all_variants, out / 'variants.fasta')
    manifest = {**spec, 'spec_path': str(spec_path), 'spec_sha256': fingerprint(spec_path),
                'input_sha256': hashes, 'candidates': records, 'jobs': jobs,
                'n_variants': len(jobs), 'expected_models': len(jobs)*spec['n_samples'],
                'status': 'prepared', 'output_dir': str(out)}
    if all(c.get('geometry') for c in records):
        (out / 'evaluation.json').write_text(json.dumps(
            {c['id']: c['geometry'] for c in records}, indent=2)+'\n')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest
