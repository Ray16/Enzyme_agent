"""TDD regression tests for Milestone 2: crashes, deadlocks, reuse integrity, concurrency & provenance."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest


def test_chain_ids_exceeding_26_do_not_crash_yaml_or_entity_map():
    from structural_modeling_agent.scripts.build_step1_inputs import yaml_for
    from structural_modeling_agent.validation import entity_map_for

    chains = [{"sequence": "ACDEFGHIK", "msa": "/tmp/a.csv"} for _ in range(24)]
    cofactors = [{"ccd": "ATP", "count": 2}, {"ccd": "MG", "count": 2}]
    substrates = [{"component_index": 0, "role": "sub1", "modeling_smiles": "CC(=O)[O-]"}]

    y = yaml_for(chains, cofactors, substrates)
    assert "id: Z" in y
    assert "id: AA" in y
    assert "id: AC" in y

    emap = entity_map_for(chains, cofactors, substrates)
    assert len(emap) == 29
    assert emap[25]["chain"] == "Z"
    assert emap[26]["chain"] == "AA"
    assert emap[28]["chain"] == "AC"


def test_polling_tools_not_in_repeatable_readers():
    from structural_modeling_agent.controller.tool_registry import _REPEATABLE_READER_NAMES

    for name in ("check_cofold", "check_sampling", "check_barrier_calculation"):
        assert name not in _REPEATABLE_READER_NAMES


def test_executor_polling_aborts_on_timeout_or_dead_worker(tmp_path, monkeypatch):
    from structural_modeling_agent.family import executor

    monkeypatch.setattr(executor.time, "sleep", lambda _: None)
    job_dir = tmp_path / "cohort" / "jobs" / "j1"
    job_dir.mkdir(parents=True)
    provider_dir = tmp_path / "provider"
    live_dir = provider_dir / "backend_jobs" / "j1"
    live_dir.mkdir(parents=True)
    receipt = {
        "status": "running",
        "idempotency_key": "j1",
        "host": "synthetic_host",
        "pid": 999999,
        "process_start_ticks": "123",
        "provider_state_dir": str(provider_dir),
    }
    (job_dir / "receipt.json").write_text(json.dumps(receipt))
    (live_dir / "receipt.json").write_text(json.dumps(receipt))

    job = {
        "id": "j1",
        "input_yaml": str(tmp_path / "in.yaml"),
        "input_sha256": "abc",
        "msa_path": str(tmp_path / "a.csv"),
        "msa_sha256": "def",
        "expected_predictions": 10,
        "seed": 42,
    }
    backend = {
        "argv": ["provider", "--state-dir", str(provider_dir)],
        "resource_policy": {"execution_host": "synthetic_host", "poll_timeout_seconds": 1},
    }
    # Dead worker (owner_live_fn returns False) must NOT hang forever
    with pytest.raises(RuntimeError, match="died|timeout"):
        executor.execute_job(job, backend, job_dir, owner_live_fn=lambda r: False)
    saved_receipt = json.loads((job_dir / "receipt.json").read_text())
    assert saved_receipt["status"] == "failed"


def test_barrier_queue_caps_retries_and_uses_frozen_module_path():
    from structural_modeling_agent.barrier import queue as bq

    src = inspect.getsource(bq)
    assert "max_retries" in src or "retry_limit" in src
    assert "structural_modeling_agent.barrier.worker" in src
    assert "'enzyme_barrier.worker'" not in src


def test_reuse_rejects_mismatched_sample_count_profile_seed_or_msa(tmp_path):
    from structural_modeling_agent.family.queue import find_reusable, file_hash

    yaml_text = "version: 1\nsequences:\n- protein:\n    id: A\n    sequence: \"ACDE\"\n    msa: \"/tmp/m.csv\"\n"
    y_path = tmp_path / "in.yaml"
    y_path.write_text(yaml_text)
    h = file_hash(y_path)

    geom = {"electrophile": {"kind": "cofactor", "ccd": "ATP", "atom": "PA"}}
    old_job = {
        "id": "old",
        "input_yaml": str(y_path),
        "input_sha256": h,
        "msa_sha256": "msa_old",
        "expected_predictions": 5,
        "seed": 42,
        "modeling_input": {"geometry": geom},
    }
    saved = {
        "job": old_job,
        "receipt": {"numerical_profile": "stock_fp32_serial", "prediction_manifest": str(tmp_path / "m.json")},
    }
    from campaign_catalog.lookup import physical_system_key
    import yaml

    key = physical_system_key(yaml.safe_load(yaml_text))
    reusable_index = {key: [(tmp_path / "other" / "complete.json", saved, old_job)]}

    # Request 50 predictions -> 5-prediction cached run must NOT be reused
    wanted_job = {
        "id": "new",
        "input_yaml": str(y_path),
        "input_sha256": h,
        "msa_sha256": "msa_old",
        "expected_predictions": 50,
        "seed": 42,
        "numerical_profile": "exact",
        "modeling_input": {"geometry": geom},
    }
    res = find_reusable(
        wanted_job,
        tmp_path / "run",
        {"prediction_pools": []},
        reusable_index=reusable_index,
        analyzer=lambda o, r: {"ok": True},
    )
    assert res is None


def test_host_ram_sigkill_classified_as_memory_failure():
    from structural_modeling_agent.cofold.lambda_backend import memory_failure
    from structural_modeling_agent.family.memory_retry import is_memory_failure

    assert memory_failure("", "Incomplete prediction: rc=-9, coordinates=0, confidence=0")
    assert is_memory_failure({"status": "failed", "error": "Incomplete prediction: rc=-9, coordinates=0, confidence=0"})


def test_barrier_path_and_sampler_cleanup_and_atomic_json():
    from structural_modeling_agent.barrier import ee_barrier, path as bpath

    assert "finally:" in inspect.getsource(bpath.explore)
    root = Path(__file__).resolve().parents[1]
    sampler_src = (root / "barrier" / "sampler.py").read_text()
    scan_src = (root / "barrier" / "scan.py").read_text()
    westpa_src = (root / "sampling" / "westpa_gpu_worker.py").read_text()
    assert "def close(" in sampler_src and "shutil.rmtree" in sampler_src
    assert "atomic_json" in inspect.getsource(ee_barrier.ee_dft_barrier)
    assert "atomic_json" in scan_src
    assert "Lock(" in westpa_src


def test_lambda_backend_pid_suffixed_ccd_tmp_and_pool_hit_status():
    from structural_modeling_agent.cofold import lambda_backend

    ccd_src = inspect.getsource(lambda_backend.chemical_component_sources)
    assert "getpid" in ccd_src
    adapter_src = inspect.getsource(lambda_backend.adapter)
    assert "existing_in_pool" in adapter_src
