"""Opt #3 TDD tests: pre-MSA >=85%-identity deduplication and (path, mtime, size) reuse index cache."""
import json
import os
import time
from pathlib import Path

import pytest

from structural_modeling_agent.family import queue as family_queue
from structural_modeling_agent.family import sequences as family_sequences
from structural_modeling_agent.family.protocol import deduplicate_handoff_orthologs


def _seq_variant(base: str, diffs: int) -> str:
    """Return a sequence of the same length with `diffs` point substitutions."""
    chars = list(base)
    for i in range(diffs):
        chars[i] = "A" if chars[i] != "A" else "G"
    return "".join(chars)


def test_pre_msa_deduplication_skips_duplicate_uniprot_and_colabfold(tmp_path, monkeypatch):
    base_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR"
    near_dup_1 = _seq_variant(base_seq, 2)  # 98% identical to base_seq
    near_dup_2 = _seq_variant(base_seq, 3)  # 97% identical to base_seq
    distinct_seq = "ACDEFGHIKLMNPQRSTVWY" * 5  # completely distinct

    handoff = {
        "families": [
            {
                "family_id": "fam_test",
                "members": [
                    {
                        "accession": "Q99999",
                        "enzyme_name": "dup_trembl_rank1",
                        "is_swissprot": False,
                        "rank": 1,
                        "_sequence": near_dup_1,
                    },
                    {
                        "accession": "P12345",
                        "enzyme_name": "rep_swissprot_rank2",
                        "is_swissprot": True,
                        "rank": 2,
                        "_sequence": base_seq,
                    },
                    {
                        "accession": "A0A001",
                        "enzyme_name": "dup_unfetched_rank3",
                        "is_swissprot": False,
                        "rank": 3,
                    },
                    {
                        "accession": "P54321",
                        "enzyme_name": "distinct_rank4",
                        "is_swissprot": False,
                        "rank": 4,
                    },
                ],
            }
        ]
    }

    fetched_accessions = []
    seq_db = {
        "P12345": base_seq,
        "Q99999": near_dup_1,
        "A0A001": near_dup_2,
        "P54321": distinct_seq,
    }

    def fake_fetch(acc):
        fetched_accessions.append(acc)
        return {"primaryAccession": acc, "sequence": {"value": seq_db[acc]}}

    msa_submitted_ids = []

    def fake_prepare(fasta_path, out_dir, cache_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        lines = Path(fasta_path).read_text().splitlines()
        results = []
        for line in lines:
            if line.startswith(">"):
                acc = line[1:].strip()
                msa_submitted_ids.append(acc)
                csv_path = out_dir / f"{acc}.csv"
                csv_path.write_text("key,sequence\n0,AAAA\n-1,AAAA\n")
                results.append({"id": acc, "csv": str(csv_path)})
        return results

    monkeypatch.setattr(family_sequences, "prepare", fake_prepare)

    candidates = family_sequences.prepare_members(
        handoff,
        {},
        tmp_path / "sequences",
        tmp_path / "msa_cache",
        fetch=fake_fetch,
        identity_threshold=0.85,
    )

    # Q99999 already had _sequence and was >=85% identical to Swiss-Prot P12345 -> never fetched from UniProt!
    assert "Q99999" not in fetched_accessions, f"Should skip UniProt fetch for pre-known duplicate: {fetched_accessions}"
    # Only surviving deduplicated representatives hit ColabFold MSA!
    assert set(msa_submitted_ids) == {"P12345", "P54321"}, f"Expected only 2 unique MSA jobs, got {msa_submitted_ids}"
    assert "A0A001" not in msa_submitted_ids
    assert "Q99999" not in msa_submitted_ids

    # Deterministic representative selection: Swiss-Prot P12345 wins over rank-1 TrEMBL Q99999
    kept_accs = [m["accession"] for m in handoff["families"][0]["members"]]
    assert kept_accs == ["P12345", "P54321"]
    collapsed_accs = {c["accession"] for c in handoff.get("collapsed_orthologs", [])}
    assert {"Q99999", "A0A001"}.issubset(collapsed_accs)
    assert candidates["P12345"]["evidence"]["msa_path"].endswith("P12345.csv")
    assert candidates["P54321"]["evidence"]["msa_path"].endswith("P54321.csv")


def test_build_reusable_index_caches_by_path_mtime_size(tmp_path, monkeypatch):
    parent = tmp_path / "runs"
    run_cur = parent / "run_current"
    run_cur.mkdir(parents=True)
    sibling_job = parent / "run_prev" / "family_cofold" / "jobs" / "job_1"
    sibling_job.mkdir(parents=True)

    input_yaml = sibling_job / "input.yaml"
    input_yaml.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAK\n")
    input_hash = family_queue.file_hash(input_yaml)

    complete_json = sibling_job / "complete.json"
    complete_json.write_text(
        json.dumps(
            {
                "job": {
                    "id": "job_1",
                    "input_yaml": str(input_yaml),
                    "input_sha256": input_hash,
                    "modeling_input": {"geometry": {"mode": "test"}},
                },
                "receipt": {"numerical_profile": "exact"},
            }
        )
    )

    # Clear cache before test
    if hasattr(family_queue, "clear_reusable_index_cache"):
        family_queue.clear_reusable_index_cache()

    hash_calls = []
    orig_file_hash = family_queue.file_hash

    def counting_hash(path):
        hash_calls.append(str(path))
        return orig_file_hash(path)

    monkeypatch.setattr(family_queue, "file_hash", counting_hash)

    idx1 = family_queue.build_reusable_index(run_cur)
    assert len(idx1) == 1
    assert len(hash_calls) == 1

    # Second call with unchanged files: 0 file_hash / YAML re-reads
    idx2 = family_queue.build_reusable_index(run_cur)
    assert len(idx2) == 1
    assert len(hash_calls) == 1, f"Expected cached index hit with 0 re-hashes, got {len(hash_calls)}"

    # Mutate input_yaml size/mtime -> cache must invalidate and re-check
    input_yaml.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAKGGG\n")
    new_hash = orig_file_hash(input_yaml)
    complete_json.write_text(
        json.dumps(
            {
                "job": {
                    "id": "job_1",
                    "input_yaml": str(input_yaml),
                    "input_sha256": new_hash,
                    "modeling_input": {"geometry": {"mode": "test"}},
                },
                "receipt": {"numerical_profile": "exact"},
            }
        )
    )
    idx3 = family_queue.build_reusable_index(run_cur)
    assert len(idx3) == 1
    assert len(hash_calls) == 2, f"Expected cache invalidation after file update, got {len(hash_calls)}"
