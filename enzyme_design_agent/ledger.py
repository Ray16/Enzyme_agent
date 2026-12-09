"""Unified append-only design lineage ledger (``designs.jsonl``).

Every generative and saturation tool records normalized design entries here so
downstream validation (``structural_modeling_agent.family.promote``), diversity
clustering, and multi-round lineage tracking work uniformly across RFD4,
AlphaProtein Novo, DISCO, GENzyme, and saturation mutagenesis.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

_LEDGER_LOCK = threading.Lock()


def normalize_design_record(rec: dict) -> dict:
    """Normalize a raw design/variant dict into the canonical ledger schema."""
    seq = "".join(str(rec.get("sequence") or rec.get("seq") or "").split()).upper()
    design_id = str(
        rec.get("design_id") or rec.get("id") or rec.get("design") or rec.get("name") or ""
    ).strip()
    sha = rec.get("sequence_sha256")
    if not sha and seq:
        sha = hashlib.sha256(seq.encode("ascii")).hexdigest()
    metrics = rec.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    return {
        "design_id": design_id,
        "parent_id": str(rec.get("parent_id") or ""),
        "round": int(rec.get("round") or 1),
        "method": str(rec.get("method") or ""),
        "sequence": seq,
        "sequence_sha256": sha or "",
        "structure_path": str(
            rec.get("structure_path") or rec.get("cif") or rec.get("pdb") or rec.get("protein_pdb") or ""
        ),
        "metrics": metrics,
        "recorded_at": float(rec.get("recorded_at") or time.time()),
    }


def _dedup_key(entry: dict) -> tuple[str, str, str, str]:
    return (
        str(entry.get("design_id") or ""),
        str(entry.get("method") or ""),
        str(entry.get("sequence_sha256") or ""),
        str(entry.get("structure_path") or ""),
    )


def append_design_records(run_dir: str | Path, records: list[dict]) -> Path:
    """Append normalized design records to ``<run_dir>/designs.jsonl`` (idempotent).

    Skips any record whose ``(design_id, method, sequence_sha256, structure_path)``
    is already present on disk or earlier in the same batch so repeated status
    polling of a completed async job never writes duplicate rows.
    """
    dest = Path(run_dir).expanduser() / "designs.jsonl"
    normalized = [normalize_design_record(r) for r in records if isinstance(r, dict)]
    normalized = [r for r in normalized if r["design_id"] or r["sequence"] or r["structure_path"]]
    if not normalized:
        return dest
    with _LEDGER_LOCK:
        dest.parent.mkdir(parents=True, exist_ok=True)
        seen: set[tuple[str, str, str, str]] = set()
        if dest.is_file():
            for line in dest.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(existing, dict):
                    seen.add(_dedup_key(existing))
        to_write: list[dict] = []
        for entry in normalized:
            key = _dedup_key(entry)
            if key in seen:
                continue
            seen.add(key)
            to_write.append(entry)
        if to_write:
            with dest.open("a", encoding="utf-8") as fh:
                for entry in to_write:
                    fh.write(json.dumps(entry, default=str) + "\n")
    return dest


def read_design_ledger(run_dir: str | Path) -> list[dict]:
    """Read all valid JSONL records from ``<run_dir>/designs.jsonl``."""
    src = Path(run_dir).expanduser() / "designs.jsonl"
    if not src.is_file():
        return []
    out: list[dict] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def extract_design_sequences(run_dir: str | Path) -> dict[str, str]:
    """Return ``{design_id: sequence}`` from ``<run_dir>/designs.jsonl``."""
    seqs: dict[str, str] = {}
    for rec in read_design_ledger(run_dir):
        did = str(rec.get("design_id") or "").strip()
        seq = "".join(str(rec.get("sequence") or "").split()).upper()
        if did and seq:
            seqs[did] = seq
    return seqs


def records_from_tool_result(tool_name: str, result: dict) -> list[dict]:
    """Extract normalized design records from a design agent tool's result dict."""
    if not isinstance(result, dict) or result.get("status") != "success":
        return []
    data = result.get("data")
    if not isinstance(data, dict):
        return []

    records: list[dict] = []
    method_map = {
        "get_rfd4_design_status": "rfd4-proteina",
        "get_genzyme_design_status": "genzyme",
        "design_enzyme_with_disco": "disco",
        "get_disco_design_status": "disco",
        "summarize_disco_campaign": "disco",
        "design_de_novo_enzyme": "alphaprotein-novo",
        "get_de_novo_design_status": "alphaprotein-novo",
        "summarize_de_novo_campaign": "alphaprotein-novo",
        "build_saturation_library": "saturation",
        "prepare_saturation_campaign": "saturation",
    }
    method = method_map.get(tool_name, tool_name)

    for key in ("designs", "variants"):
        rows = data.get(key)
        if isinstance(rows, list):
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                struct_path = str(
                    row.get("structure_path") or row.get("cif") or row.get("pdb") or row.get("protein_pdb") or ""
                )
                did = str(
                    row.get("design_id") or row.get("id") or row.get("design")
                    or (Path(struct_path).stem if struct_path else f"{method}_{idx}")
                )
                metrics = {
                    k: v for k, v in row.items()
                    if k not in ("design_id", "id", "design", "sequence", "seq", "cif", "pdb", "protein_pdb", "structure_path")
                    and isinstance(v, (int, float, bool, str))
                }
                records.append({
                    "design_id": did,
                    "parent_id": str(row.get("parent_id") or ""),
                    "round": int(row.get("round") or 1),
                    "method": method,
                    "sequence": row.get("sequence") or row.get("seq") or "",
                    "structure_path": struct_path,
                    "metrics": metrics,
                })

    # Saturation library writes variants_tsv; read sequences if present
    tsv_path = data.get("variants_tsv")
    if not records and isinstance(tsv_path, str) and Path(tsv_path).is_file():
        import csv
        with Path(tsv_path).open(newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                records.append({
                    "design_id": row.get("id") or "",
                    "parent_id": row.get("parent_id") or row.get("label") or "",
                    "round": int(row.get("round") or 1) if str(row.get("round") or "").isdigit() else 1,
                    "method": "saturation",
                    "sequence": row.get("seq") or "",
                    "structure_path": "",
                    "metrics": {
                        "mutation": row.get("mutation") or "",
                        "kind": row.get("kind") or "",
                        "annotation": row.get("annotation") or "",
                    },
                })
    return records
