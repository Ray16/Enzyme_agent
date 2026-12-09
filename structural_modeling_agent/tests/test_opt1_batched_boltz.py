"""Opt #1 TDD tests: directory-batched boltz2-fast (--keep_on_gpu 1), per-YAML provenance/error isolation, CUDA cache cleanup, and OOM single-YAML fallback."""
import json
from pathlib import Path

import pytest

from structural_modeling_agent.cofold import lambda_backend


def _make_request(tmp_path: Path, key: str, seq: str = "MKTAYIAK", n_preds: int = 2) -> dict:
    yaml_path = tmp_path / f"{key}.yaml"
    yaml_path.write_text(
        f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n"
    )
    job_dir = tmp_path / "jobs" / key
    job_dir.mkdir(parents=True, exist_ok=True)
    return {
        "idempotency_key": key,
        "input_yaml": str(yaml_path),
        "input_sha256": lambda_backend.sha(yaml_path),
        "execution_sha256": "e" * 64,
        "expected_predictions": n_preds,
        "seed": 42,
        "recycling_steps": 3,
        "sampling_steps": 50,
        "job_dir": str(job_dir),
    }


def _emit_fake_boltz_outputs(out_dir: Path, stem: str, n_preds: int) -> None:
    pred_dir = out_dir / "predictions" / stem
    pred_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_preds):
        (pred_dir / f"{stem}_model_{i}.pdb").write_text(f"ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n")
        (pred_dir / f"confidence_{stem}_model_{i}.json").write_text(json.dumps({"iptm": 0.9, "complex_plddt": 0.92}))


def test_directory_batched_boltz2_fast_command_and_per_yaml_isolation(tmp_path):
    req_ok = _make_request(tmp_path, "a" * 64, n_preds=2)
    req_bad = _make_request(tmp_path, "b" * 64, n_preds=2)

    seen_commands = []
    cache_clears = []

    def fake_batch_runner(batch_input_dir: Path, batch_out_dir: Path, cmd: list[str]):
        seen_commands.append(cmd)
        # Verify both YAMLs were staged in the batch input directory
        staged = sorted(p.stem for p in batch_input_dir.glob("*.yaml"))
        assert staged == ["a" * 64, "b" * 64]
        # Only req_ok succeeds; req_bad produces 1/2 poses (partial/error)
        _emit_fake_boltz_outputs(batch_out_dir, "a" * 64, 2)
        _emit_fake_boltz_outputs(batch_out_dir, "b" * 64, 1)
        return 0, "ok"

    results = lambda_backend.run_boltz_batch(
        [req_ok, req_bad],
        tmp_path / "batch_run",
        runner=fake_batch_runner,
        clear_cache_fn=lambda: cache_clears.append("cleared"),
    )

    # Verify --keep_on_gpu 1 and --mode exact are passed to boltz2-fast
    assert len(seen_commands) == 1
    cmd = seen_commands[0]
    assert "--keep_on_gpu" in cmd and cmd[cmd.index("--keep_on_gpu") + 1] == "1"
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "exact"

    # Per-YAML provenance & error isolation: req_ok is complete with its own manifest, req_bad is failed
    by_key = {r["idempotency_key"]: r for r in results}
    assert by_key["a" * 64]["status"] == "complete"
    assert by_key["b" * 64]["status"] == "failed"
    manifest_ok = json.loads((Path(req_ok["job_dir"]) / "prediction_manifest.json").read_text())
    assert manifest_ok["input_sha256"] == req_ok["input_sha256"]
    assert len(manifest_ok["predictions"]) == 2
    assert manifest_ok["batch_mode"] == "directory_keep_on_gpu"
    assert not (Path(req_bad["job_dir"]) / "prediction_manifest.json").exists()
    assert len(cache_clears) >= 1


def test_batch_oom_falls_back_to_single_yaml_preserving_completed_items(tmp_path):
    req1 = _make_request(tmp_path, "1" * 64, n_preds=2)
    req2 = _make_request(tmp_path, "2" * 64, n_preds=2)

    single_calls = []
    cache_clears = []

    def oom_batch_runner(batch_input_dir: Path, batch_out_dir: Path, cmd: list[str]):
        # req1 finished before OOM hit on req2
        _emit_fake_boltz_outputs(batch_out_dir, "1" * 64, 2)
        return 1, "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB"

    def fake_single_runner(req: dict, single_out_dir: Path, cmd: list[str]):
        single_calls.append(req["idempotency_key"])
        _emit_fake_boltz_outputs(single_out_dir, Path(req["input_yaml"]).stem, req["expected_predictions"])
        return 0, "single_ok"

    results = lambda_backend.run_boltz_batch(
        [req1, req2],
        tmp_path / "batch_oom",
        runner=oom_batch_runner,
        single_runner=fake_single_runner,
        clear_cache_fn=lambda: cache_clears.append("cleared"),
    )

    # req1 was preserved from the batch; ONLY req2 ran in single-YAML fallback!
    assert single_calls == ["2" * 64]
    by_key = {r["idempotency_key"]: r for r in results}
    assert by_key["1" * 64]["status"] == "complete"
    assert by_key["2" * 64]["status"] == "complete"
    assert by_key["2" * 64].get("fallback_from_batch_oom") is True
    # CUDA cache cleanup invoked after batch OOM and between/after single fallback jobs
    assert len(cache_clears) >= 2
