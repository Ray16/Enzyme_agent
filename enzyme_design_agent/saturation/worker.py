"""Reservation-owned resumable folding worker with output-based completion."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from .campaign import target_samples_for_job
from .evaluate import verified_paths, verify_outputs
from .msa import valid_cache


def atomic_json(path,data):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def _promote_batch_outputs(batch_out: Path, batch_name: str, ident: str, out: Path) -> bool:
    """Move one variant's predictions from a batched ``boltz predict`` directory into its canonical slot."""
    src = batch_out / f'boltz_results_{batch_name}' / 'predictions' / ident
    if not src.is_dir():
        return False
    dst_parent = out / 'results' / ident / f'boltz_results_{ident}' / 'predictions'
    dst_parent.mkdir(parents=True, exist_ok=True)
    dst = dst_parent / ident
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(src), str(dst))
    return True


def _claim_ready_batch(
    jobs: list[dict],
    manifest: dict,
    out: Path,
    owner: dict,
    batch_size: int,
) -> tuple[list[tuple[dict, Path, Path, int, int]], bool]:
    """Claim up to ``batch_size`` ready jobs sharing the same target ``n_samples``.

    Returns ``(claimed_items, cooldown_seen)`` where each item is
    ``(job, config_path, claim_dir, attempt_num, n_samples)``.
    """
    claimed: list[tuple[dict, Path, Path, int, int]] = []
    cooldown = False
    target_n: int | None = None
    max_items = max(1, int(batch_size))
    for job in jobs:
        if len(claimed) >= max_items:
            break
        ident = job['id']
        config = out / 'inputs' / (ident + '.yaml')
        n_samples = target_samples_for_job(manifest, job)
        if target_n is not None and n_samples != target_n:
            continue
        if verified_paths(out, job, n_samples) is not None:
            continue
        if not config.exists():
            continue
        cfg = json.loads(config.read_text())
        protein = next(e['protein'] for e in cfg['sequences'] if 'protein' in e)
        if protein['sequence'] != job['sequence'] or not valid_cache(Path(protein['msa']), job['sequence']):
            raise RuntimeError('Invalid sequence-specific input')
        ap = out / 'attempts' / (ident + '.json')
        previous = json.loads(ap.read_text()) if ap.exists() else {'count': 0, 'retry_after': 0}
        if previous['count'] >= 3:
            continue
        if previous['retry_after'] > time.time():
            cooldown = True
            continue
        claim = out / 'claims' / ident
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        atomic_json(claim / 'owner.json', owner)
        target_n = n_samples
        claimed.append((job, config, claim, previous['count'] + 1, n_samples))
    return claimed, cooldown


def run(manifest_path, cache, max_sequence_length=None, batch_size=None):
    from .predict import capped_source
    import inspect,textwrap
    from boltz.model.modules.diffusionv2 import AtomDiffusion
    import torch
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count()!=1:
        raise RuntimeError('Worker must run inside a single-GPU reservation')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    capped_source(textwrap.dedent(inspect.getsource(AtomDiffusion.sample)))
    m=json.loads(Path(manifest_path).read_text());out=Path(m['output_dir'])
    effective_batch = int(batch_size if batch_size is not None else m.get('worker_batch_size', 8))
    for name in ('claims','attempts','logs','results','archive','workers','batches'):(out/name).mkdir(exist_ok=True)
    owner={'host':socket.gethostname(),'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],
           'cpu_affinity':sorted(os.sched_getaffinity(0)),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],
           'python':sys.executable,'manifest_sha256':hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
           'torch_version':torch.__version__,'sampler_source_sha256':hashlib.sha256(inspect.getsource(AtomDiffusion.sample).encode()).hexdigest()}
    worker_record=out/'workers'/f"{owner['host']}_{owner['gpu']}_{owner['pid']}.json"
    atomic_json(worker_record,owner)
    child=None;current_claims=[]
    def stop(sig,frame):
        nonlocal child
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
        for cl in list(current_claims):
            if cl.exists():
                (cl/'owner.json').unlink(missing_ok=True)
                try:cl.rmdir()
                except OSError:pass
        current_claims.clear()
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    jobs=sorted(m['jobs'],key=lambda j:(j['mutation']!='WT',j['id'].split('_',1)[-1],j['candidate']))
    if max_sequence_length is not None:
        jobs = [j for j in jobs if len(j['sequence']) <= max_sequence_length]
    candidates = {c['id']: c for c in m['candidates']}
    failures=0
    while True:
        claimed, cooldown = _claim_ready_batch(jobs, m, out, owner, effective_batch)
        if not claimed:
            # Release the GPU; a coordinator may retry cooled-down or newly ready work.
            atomic_json(worker_record,{**owner,'status':'idle_exit','cooldown':cooldown,'time':time.time()})
            return 0
        current_claims = [c[2] for c in claimed]
        try:
            todo = []
            for job, config, claim, attempt, n_samples in claimed:
                if verify_outputs(out, job, candidates[job['candidate']], n_samples):
                    continue
                result = out / 'results' / job['id']
                if result.exists():
                    archive = out / 'archive' / f"{job['id']}_before_attempt{attempt}_{time.time_ns()}"
                    result.rename(archive)
                    atomic_json(archive / 'replacement_reason.json', {'reason': 'Incomplete output set', 'next_attempt': attempt})
                todo.append((job, config, claim, attempt, n_samples))
            if not todo:
                continue
            n_samples = todo[0][4]
            if len(todo) == 1:
                job, config, _claim, attempt, n_samples = todo[0]
                ident = job['id']
                result = out / 'results' / ident
                input_target = str(config)
                out_target = str(result)
                log_path = out / 'logs' / f'{ident}.attempt{attempt}.log'
                batch_dir = None
                batch_name = None
            else:
                batch_name = f"batch_{owner['host']}_{owner['gpu']}_{os.getpid()}_{time.time_ns()}"
                batch_dir = out / 'batches' / batch_name
                batch_inputs = batch_dir / 'inputs'
                batch_out = batch_dir / 'out'
                batch_inputs.mkdir(parents=True, exist_ok=True)
                batch_out.mkdir(parents=True, exist_ok=True)
                for job, config, _claim, _attempt, _ns in todo:
                    shutil.copy2(config, batch_inputs / config.name)
                input_target = str(batch_inputs)
                out_target = str(batch_out)
                log_path = out / 'logs' / f'{batch_name}.log'

            argv=[sys.executable,'-u','-m','enzyme_design_agent.saturation.predict','predict',input_target,
                  '--out_dir',out_target,'--cache',cache,'--diffusion_samples',str(n_samples),
                  '--max_parallel_samples','1','--output_format','pdb','--accelerator','gpu','--devices','1',
                  '--num_workers','0','--preprocessing-threads','1','--seed',str(m['seed']),
                  '--recycling_steps','3','--sampling_steps','200']
            records = []
            for job, config, _claim, attempt, _ns in todo:
                ap = out / 'attempts' / (job['id'] + '.json')
                rec = {**owner, 'count': attempt, 'argv': argv, 'started': time.time(), 'retry_after': 0,
                       'batch_size': len(todo),
                       'input_sha256': hashlib.sha256(config.read_bytes()).hexdigest()}
                atomic_json(ap, rec)
                records.append((job, ap, rec))
            print('START_BATCH' if len(todo) > 1 else 'START', ','.join(j['id'] for j, _, _ in records), flush=True)
            with log_path.open('w') as log:
                child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                for _job, ap, rec in records:
                    rec['predictor_pid'] = child.pid
                    atomic_json(ap, rec)
                rc=child.wait()
            child=None
            for job, ap, rec in records:
                ident = job['id']
                if batch_dir is not None:
                    _promote_batch_outputs(batch_dir / 'out', 'inputs', ident, out)
                complete = verify_outputs(out, job, candidates[job['candidate']], n_samples)
                rec.update(finished=time.time(), returncode=rc, complete=complete,
                           retry_after=0 if complete else time.time() + 120)
                atomic_json(ap, rec)
                failures = 0 if complete else failures + 1
                print('DONE' if complete else 'FAILED', ident, 'rc', rc, flush=True)
            if batch_dir is not None:
                shutil.rmtree(batch_dir, ignore_errors=True)
            if failures>=3:
                print('CIRCUIT_BREAK',flush=True)
                atomic_json(worker_record,{**owner,'status':'circuit_break','time':time.time()})
                return 4
        finally:
            for cl in list(current_claims):
                if cl.exists():
                    (cl/'owner.json').unlink(missing_ok=True)
                    try:cl.rmdir()
                    except OSError:pass
            current_claims.clear()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--cache',required=True)
    p.add_argument('--max-sequence-length',type=int)
    p.add_argument('--batch-size',type=int,default=None,help='Max variants per boltz predict invocation (default: 8)')
    a=p.parse_args();sys.exit(run(a.manifest,a.cache,a.max_sequence_length,a.batch_size))
