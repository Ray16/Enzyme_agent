"""Family cofold job rendering, prioritization, cross-run reuse indexing, and result publishing."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import string

from enzyme_core.state_store import atomic_write_json
from ..msa import valid_csv
from ..scripts.build_step1_inputs import chain_id_generator, enzyme_chains, modeled_substrates, yaml_for
from .pose_analysis import analyze_outputs
from .protocol import COFOLD_ARM_NAMES, DEFAULT_SAMPLES, DEFAULT_SEED, digest, file_hash


def _prepared_candidates(root):
    result = {}
    for path in (root / "agent_state/production_modeling").glob("*/item.json"):
        item = json.loads(path.read_text())
        task_path = Path(item.get("task", ""))
        if task_path.is_file():
            task = json.loads(task_path.read_text())
            for candidate in task.get("candidates", []):
                result[candidate["accession"]] = candidate
    return result


def prioritize_modeling_jobs(jobs):
    """Order cofold jobs round-robin across families, prioritizing reviewed/annotated leads first."""
    by_family = defaultdict(list)
    seen_member = {}
    for job in jobs:
        fam = job.get("family_id") or "unresolved"
        acc = job.get("accession") or ""
        key = (fam, acc)
        if key not in seen_member:
            seen_member[key] = {
                "is_swissprot": bool(job.get("is_swissprot")),
                "has_reaction": bool(job.get("recorded_activities")),
                "rank": int(job.get("rank") or 999999),
                "accession": acc,
                "jobs": [],
            }
            by_family[fam].append(seen_member[key])
        seen_member[key]["jobs"].append(job)

    for fam in by_family:
        by_family[fam].sort(
            key=lambda m: (
                0 if m["is_swissprot"] else 1,
                0 if m["has_reaction"] else 1,
                m["rank"],
                m["accession"],
            )
        )
        for m in by_family[fam]:
            m["jobs"].sort(key=lambda j: int(j.get("step") or 0))

    family_order = sorted(
        by_family,
        key=lambda f: (
            0 if by_family[f][0]["is_swissprot"] else 1,
            0 if by_family[f][0]["has_reaction"] else 1,
            by_family[f][0]["rank"],
            f,
        ),
    )
    ordered = []
    max_depth = max((len(v) for v in by_family.values()), default=0)
    for slot in range(max_depth):
        for fam in family_order:
            if slot < len(by_family[fam]):
                ordered.extend(by_family[fam][slot]["jobs"])
    return ordered


DEFAULT_TRIAGE_SAMPLES = 15
DEFAULT_EXPANSION_SEED_OFFSET = 1000


def render_jobs(
    run_dir,
    handoff,
    directory,
    candidates=None,
    *,
    samples=None,
    seed=None,
    profile=None,
    triage_samples=None,
    full_samples_mode: bool = False,
):
    """Only sequence/identity/MSA expansion is per member; no scientific replanning.

    When `triage_samples` (e.g. 15) is supplied and `full_samples_mode` is False,
    Step-1 jobs are rendered at `triage_samples` with `stage="triage"` and
    `target_predictions=50` so passing candidates can be expanded incrementally
    (+35 disjoint-seed poses) via `build_expansion_job`. Set `full_samples_mode=True`
    (or `triage_samples=None`) to run full 50-pose mode directly.
    """
    root = Path(run_dir)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    candidates = candidates if candidates is not None else _prepared_candidates(root)
    jobs = []
    pending = []
    target_samples = int(samples if samples is not None else handoff.get("expected_predictions", DEFAULT_SAMPLES))
    run_seed = int(seed if seed is not None else handoff.get("seed", DEFAULT_SEED))
    run_profile = str(profile if profile is not None else handoff.get("numerical_profile", "exact"))
    use_triage = (
        not full_samples_mode
        and triage_samples is not None
        and 0 < int(triage_samples) < target_samples
    )
    for family in handoff["families"]:
        protocol = handoff["protocols"][family["protocol_id"]]
        for member in family["members"]:
            accession = member["accession"]
            candidate = candidates.get(accession)
            try:
                if not candidate:
                    raise ValueError("Exact sequence/MSA preparation pending")
                evidence = candidate["evidence"]
                sequence = candidate["sequence"]
                identity = Path(evidence["identity_source_path"])
                if file_hash(identity) != evidence["identity_source_sha256"]:
                    raise ValueError("Sequence source changed")
                record = json.loads(identity.read_text())
                if record.get("primaryAccession") != accession or record.get("sequence", {}).get("value") != sequence:
                    raise ValueError("Sequence identity mismatch")
                msa = Path(evidence["msa_path"])
                if not valid_csv(msa, sequence):
                    raise ValueError("A validated exact-sequence MSA is required")
                for step, model in protocol["steps"].items():
                    step_int = int(step)
                    n_samples = int(triage_samples) if (use_triage and step_int == 1) else target_samples
                    stage = "triage" if (use_triage and step_int == 1) else "full"
                    chains = enzyme_chains(sequence, str(msa), model["enzyme_state"]["chains"])
                    text = yaml_for(chains, model["cofactors"], modeled_substrates(model))
                    job_id = digest({"yaml": text, "msa_sha256": file_hash(msa), "samples": n_samples, "profile": run_profile, "seed": run_seed})
                    path = directory / (job_id + ".yaml")
                    if not path.exists():
                        tmp_yaml = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                        tmp_yaml.write_text(text)
                        os.replace(tmp_yaml, path)
                    if path.read_text() != text:
                        raise ValueError("Existing rendered input changed")
                    labels = chain_id_generator()
                    entities = {}
                    for _ in chains:
                        next(labels)
                    for cofactor in model["cofactors"]:
                        for _ in range(cofactor["count"]):
                            entities.setdefault(cofactor["ccd"], []).append(next(labels))
                    for substrate in modeled_substrates(model):
                        role = substrate["role"]
                        chain_id = next(labels)
                        if role in entities:
                            existing = entities[role]
                            entities[role] = existing + [chain_id] if isinstance(existing, list) else [existing, chain_id]
                        else:
                            entities[role] = chain_id
                    jobs.append({
                        **member,
                        "id": job_id,
                        "family_id": family["family_id"],
                        "protocol_id": family["protocol_id"],
                        "discovery_run_id": root.name,
                        "discovery_run_dir": str(root.resolve()),
                        "step": step_int,
                        "stage": stage,
                        "input_yaml": str(path.resolve()),
                        "input_sha256": file_hash(path),
                        "msa_path": str(msa),
                        "msa_sha256": file_hash(msa),
                        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                        "expected_predictions": n_samples,
                        "target_predictions": target_samples,
                        "seed": run_seed,
                        "numerical_profile": run_profile,
                        "entities": entities,
                        "modeling_input": model,
                    })
            except (KeyError, ValueError, OSError) as exc:
                pending.append({**member, "reason": str(exc)})
    return jobs, pending


def build_expansion_job(
    triage_job: dict,
    triage_analysis: dict,
    *,
    target_samples: int | None = None,
    seed_offset: int = DEFAULT_EXPANSION_SEED_OFFSET,
    triage_gate_fn=None,
) -> dict | None:
    """Create an incremental (+35) disjoint-seed expansion job when a triage job passes.

    Returns None if the candidate fails the relaxed triage gate or already has
    >= target_samples predictions.
    """
    if triage_gate_fn is None:
        from .cofold import triage_passed as triage_gate_fn
    if not triage_gate_fn(triage_analysis):
        return None
    target = int(target_samples if target_samples is not None else triage_job.get("target_predictions", DEFAULT_SAMPLES))
    done_samples = int(triage_job.get("expected_predictions", DEFAULT_TRIAGE_SAMPLES))
    remaining = target - done_samples
    if remaining <= 0:
        return None
    triage_seed = int(triage_job.get("seed", DEFAULT_SEED))
    expansion_seed = triage_seed + int(seed_offset)
    if expansion_seed == triage_seed:
        expansion_seed = triage_seed + 1
    yaml_text = Path(triage_job["input_yaml"]).read_text()
    expansion_id = digest({
        "yaml": yaml_text,
        "msa_sha256": triage_job.get("msa_sha256", ""),
        "samples": remaining,
        "profile": triage_job.get("numerical_profile", "exact"),
        "seed": expansion_seed,
        "parent_triage_job_id": triage_job["id"],
    })
    return {
        **triage_job,
        "id": expansion_id,
        "stage": "expansion",
        "parent_triage_job_id": triage_job["id"],
        "expected_predictions": remaining,
        "target_predictions": target,
        "seed": expansion_seed,
    }


def merge_pose_ensembles(triage_manifest_path, expansion_manifest_path, merged_dir) -> dict:
    """Merge a 15-pose triage ensemble and a +35 disjoint-seed expansion ensemble into 50 poses."""
    m1_path = Path(triage_manifest_path)
    m2_path = Path(expansion_manifest_path)
    m1 = json.loads(m1_path.read_text())
    m2 = json.loads(m2_path.read_text())
    if m1.get("input_sha256") != m2.get("input_sha256"):
        raise ValueError("Cannot merge ensembles with different input_sha256")
    seed1, seed2 = int(m1["seed"]), int(m2["seed"])
    if seed1 == seed2:
        raise ValueError("Cannot merge triage and expansion ensembles with identical seeds")

    out_root = Path(merged_dir)
    ens_dir = out_root / "ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)

    merged_predictions = []
    idx = 0
    for manifest in (m1, m2):
        for entry in manifest.get("predictions") or []:
            src_pdb = Path(entry["path"])
            if not src_pdb.is_file() or file_hash(src_pdb) != entry["sha256"]:
                raise ValueError(f"Source PDB missing or SHA-256 mismatch: {src_pdb}")
            dst_pdb = ens_dir / f"merged_model_{idx:02d}.pdb"
            if not dst_pdb.exists() and not dst_pdb.is_symlink():
                dst_pdb.symlink_to(src_pdb.resolve())
            src_conf = src_pdb.with_name(f"confidence_{src_pdb.stem}.json")
            if src_conf.is_file():
                dst_conf = ens_dir / f"confidence_merged_model_{idx:02d}.json"
                if not dst_conf.exists() and not dst_conf.is_symlink():
                    dst_conf.symlink_to(src_conf.resolve())
            merged_predictions.append({
                "path": str(dst_pdb),
                "sha256": entry["sha256"],
                "source_path": str(src_pdb),
                "source_seed": int(manifest["seed"]),
            })
            idx += 1

    merged_manifest = {
        "input_sha256": m1["input_sha256"],
        "mode": m1.get("mode", "exact"),
        "seeds": [seed1, seed2],
        "total_predictions": len(merged_predictions),
        "sources": [str(m1_path.resolve()), str(m2_path.resolve())],
        "predictions": merged_predictions,
    }
    atomic_write_json(out_root / "prediction_manifest.json", merged_manifest)
    return merged_manifest


def write_input_index(jobs, directory):
    """Expose readable member/stage aliases without changing fingerprinted inputs."""
    from rdkit import Chem

    directory = Path(directory)
    rows = []
    for job in jobs:
        name = job["accession"] if re.fullmatch("[A-Za-z0-9_.-]+", job["accession"]) else digest(job["accession"])[:20]
        folder = directory / "inputs/by_accession" / name
        folder.mkdir(parents=True, exist_ok=True)
        alias = folder / ("step_" + str(job["step"]) + ".yaml")
        temporary = alias.with_name(alias.name + "." + str(os.getpid()) + ".tmp")
        temporary.symlink_to(Path(job["input_yaml"]).resolve())
        os.replace(temporary, alias)
        model = job["modeling_input"]
        rows.append({
            "discovery_run_id": job.get("discovery_run_id", directory.parent.name),
            "enzyme_name": job["enzyme_name"],
            "accession": job["accession"],
            "family_id": job["family_id"],
            "step": job["step"],
            "input_yaml": str(alias),
            "cofactors": "; ".join(f"{v['ccd']} x {v['count']}" for v in model["cofactors"]),
            "ligands": "; ".join(
                f"{v['role']}: {v['modeling_smiles']} (charge {Chem.GetFormalCharge(Chem.MolFromSmiles(v['modeling_smiles']))})"
                for v in model["target_substrates"]
                if v.get("include_in_model")
            ),
        })
    if rows:
        path = directory / "input_index.csv"
        temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
        with temporary.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)


_REUSABLE_ENTRY_CACHE: dict[str, dict] = {}


def clear_reusable_index_cache() -> None:
    """Clear the in-memory (path, mtime, size) sibling YAML reuse index cache."""
    _REUSABLE_ENTRY_CACHE.clear()


def build_reusable_index(run):
    """Scan completed sibling runs once and index valid entries by physical_system_key.

    Caches parsed (complete.json, input.yaml) entries by (path, mtime_ns, size)
    so repeated watch cycles skip re-hashing and re-parsing unchanged sibling files.
    """
    import yaml
    from campaign_catalog.lookup import physical_system_key

    index = defaultdict(list)
    parent = Path(run).parent
    seen_paths: set[str] = set()
    for arm in COFOLD_ARM_NAMES:
        for path in parent.glob("*/" + arm + "/jobs/*/complete.json"):
            resolved = path.resolve()
            resolved_key = str(resolved)
            seen_paths.add(resolved_key)
            try:
                c_stat = resolved.stat()
                c_sig = (c_stat.st_mtime_ns, c_stat.st_size)
                cached = _REUSABLE_ENTRY_CACHE.get(resolved_key)
                if cached is not None and cached["complete_sig"] == c_sig:
                    input_path = Path(cached["input_yaml"])
                    if input_path.is_file():
                        i_stat = input_path.stat()
                        if (i_stat.st_mtime_ns, i_stat.st_size) == cached["input_sig"]:
                            index[cached["key"]].append((resolved, cached["saved"], cached["old"]))
                            continue

                saved = json.loads(resolved.read_text())
                old = saved.get("reuse_source_job") or saved["job"]
                old.setdefault("discovery_run_id", Path(saved.get("reuse_source") or path).parents[3].name)
                input_path = Path(old["input_yaml"])
                if not input_path.is_file() or file_hash(input_path) != old["input_sha256"]:
                    _REUSABLE_ENTRY_CACHE.pop(resolved_key, None)
                    continue
                i_stat = input_path.stat()
                key = physical_system_key(yaml.safe_load(input_path.read_text()))
                _REUSABLE_ENTRY_CACHE[resolved_key] = {
                    "complete_sig": c_sig,
                    "input_yaml": str(input_path),
                    "input_sig": (i_stat.st_mtime_ns, i_stat.st_size),
                    "key": key,
                    "saved": saved,
                    "old": old,
                }
            except (OSError, ValueError, KeyError):
                _REUSABLE_ENTRY_CACHE.pop(resolved_key, None)
                continue
            index[key].append((resolved, saved, old))
    # Prune deleted sibling paths under this parent directory
    parent_prefix = str(parent.resolve()) + os.sep
    for cached_key in list(_REUSABLE_ENTRY_CACHE):
        if cached_key.startswith(parent_prefix) and cached_key not in seen_paths:
            _REUSABLE_ENTRY_CACHE.pop(cached_key, None)
    return index


def find_reusable(job, run, specification, *, reusable_index=None, analyzer=None):
    """Consult completed family results and the existing registered prediction pools."""
    import yaml
    from campaign_catalog.lookup import lookup_exact_system, physical_system_key

    document = yaml.safe_load(Path(job["input_yaml"]).read_text())
    wanted = physical_system_key(document)
    self_paths = {(Path(run) / arm / "jobs" / job["id"] / "complete.json").resolve() for arm in COFOLD_ARM_NAMES}
    candidates = reusable_index.get(wanted, ()) if reusable_index is not None else build_reusable_index(run).get(wanted, ())
    job_geom_digest = digest(job["modeling_input"]["geometry"])
    analyze_fn = analyzer or analyze_outputs
    for resolved, saved, old in candidates:
        if resolved in self_paths:
            continue
        req_samples = int(job.get("expected_predictions", DEFAULT_SAMPLES))
        old_samples = int(old.get("expected_predictions", DEFAULT_SAMPLES))
        if old_samples < req_samples:
            continue
        req_profile = job.get("numerical_profile")
        old_profile = (saved.get("receipt") or {}).get("numerical_profile") or old.get("numerical_profile")
        if req_profile and old_profile and req_profile != old_profile:
            continue
        if job.get("msa_sha256") and old.get("msa_sha256") and job["msa_sha256"] != old["msa_sha256"]:
            continue
        if job.get("seed") is not None and old.get("seed") is not None and int(job["seed"]) != int(old["seed"]):
            continue
        if digest(old["modeling_input"]["geometry"]) != job_geom_digest:
            return {"status": "exact_coordinates_available_analysis_pending", "source": str(resolved), "saved": saved}
        analysis = analyze_fn(old, saved["receipt"])
        return {"status": "reused", "source": str(resolved), "job": old, "receipt": saved["receipt"], "analysis": analysis}
    for pool in specification.get("prediction_pools", []):
        if not (Path(pool) / "catalog/current.json").is_file():
            continue
        result = lookup_exact_system(pool, document)
        if result["exact_system_matches"]:
            return {
                "status": "exact_coordinates_available_analysis_pending",
                "pool": str(pool),
                "matches": result["exact_system_matches"],
                "physical_system_key": wanted,
            }
    return None


def publish_results(directory, jobs):
    directory = Path(directory)
    rows = []
    for job in jobs:
        folder = directory / "jobs" / job["id"]
        complete = folder / "complete.json"
        pending = folder / "reuse_pending_analysis.json"
        saved = json.loads(complete.read_text()) if complete.exists() else {}
        score = (saved.get("analysis") or {}).get("geometry") or {}
        rows.append({
            "discovery_run_id": job.get("discovery_run_id", directory.parent.name),
            "producer_discovery_run_id": (saved.get("reuse_source_job") or job).get("discovery_run_id", directory.parent.name),
            "enzyme_name": job["enzyme_name"],
            "accession": job["accession"],
            "family_id": job["family_id"],
            "step": job["step"],
            "status": "complete" if saved else "cached_analysis_pending" if pending.exists() else "pending",
            "n_poses": score.get("n_poses"),
            "weighted_attack_angle_deg": score.get("weighted_attack_angle_deg"),
            "harmonic_distance_A": score.get("harmonic_distance_A"),
            "reused": bool(saved.get("reuse_source")),
            "numerical_profile": saved.get("receipt", {}).get("numerical_profile"),
            "input_yaml": job["input_yaml"],
            "result": str(complete) if saved else str(pending) if pending.exists() else "",
        })
    if rows:
        path = directory / "family_results.csv"
        temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
        with temporary.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    from .analysis import refresh

    try:
        refresh(directory)
    except ImportError as exc:
        atomic_write_json(
            directory / "analysis_backend_pending.json",
            {"error": str(exc), "scope": "Plotting unavailable on this frontend; completed coordinates remain available for the central analyzer."},
        )
