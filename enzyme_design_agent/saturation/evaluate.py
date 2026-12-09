"""Separate ensemble geometry and WT deltas with pose-sampling diagnostics."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .interface import group_coordinates


def geometry(path, selectors):
    donor=group_coordinates(path,selectors['donor'])
    center=group_coordinates(path,selectors['electrophile'])
    leaving=group_coordinates(path,selectors['leaving'])
    if len(center)!=1 or len(leaving)!=1:
        raise ValueError('Electrophile and leaving selectors must each identify one atom')
    center=center[0]; leaving=leaving[0]
    distances=np.linalg.norm(donor-center,axis=1)
    # Atom-selector order resolves exact ties reproducibly.
    index=int(np.argmin(distances)); d=float(distances[index])
    a,b=donor[index]-center,leaving-center
    norm=float(np.linalg.norm(a)*np.linalg.norm(b))
    if norm<=0:raise ValueError('Degenerate reactive geometry')
    angle=math.degrees(math.acos(float(np.clip(np.dot(a,b)/norm,-1,1))))
    return d,angle


def summarize(poses):
    from structural_modeling_agent.proxies.ensemble_geometry import proximity_weighted_angle_and_distance
    return proximity_weighted_angle_and_distance(poses)


def prediction_paths(out, identifier, expect):
    p=Path(out)/'results'/identifier/('boltz_results_'+identifier)/'predictions'/identifier
    paths=[p/f'{identifier}_model_{i}.pdb' for i in range(expect)]
    for i,path in enumerate(paths):
        confidence=p/f'confidence_{identifier}_model_{i}.json'
        if not path.is_file() or path.stat().st_size < 100 or not confidence.is_file():return None
        try:
            data=json.loads(confidence.read_text())
            if not isinstance(data,dict) or not data:return None
        except (ValueError,OSError):return None
    return paths


def verified_paths(out, job, expect):
    marker = Path(out)/'results'/job['id']/'verified.json'
    try:
        data = json.loads(marker.read_text())
        if data.get('sequence_sha256') != job['sequence_sha256'] or data.get('n_models') != expect:
            return None
    except (ValueError, OSError):
        return None
    return prediction_paths(out, job['id'], expect)


def verify_outputs(out, job, candidate, expect):
    """Verify sequence, component identity and required atoms before completion."""
    from ..structure import load_structure
    paths = prediction_paths(out, job['id'], expect)
    if paths is None:
        return False
    source = load_structure(candidate['structure_path'])
    expected_components = {c.id: sorted(c.elements) for c in source.components}
    try:
        for p in paths:
            st = load_structure(p)
            if st.protein_chains() != (candidate['protein_chain'],):
                return False
            if st.sequence(candidate['protein_chain']) != job['sequence']:
                return False
            if {c.id: sorted(c.elements) for c in st.components} != expected_components:
                return False
            if not all(np.all(np.isfinite(r.xyz)) for r in st.residues):
                return False
            geometry(p, candidate['geometry'])
    except (ValueError, OSError):
        return False
    marker = Path(out)/'results'/job['id']/'verified.json'
    marker.write_text(json.dumps({'sequence_sha256': job['sequence_sha256'],
                                 'n_models': expect, 'qc': 'sequence_components_reactive_atoms'})+'\n')
    return True


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (RMSD, per-atom aligned distances) after Kabsch superposition of p onto q."""
    if p.shape != q.shape or p.size == 0:
        return float('nan'), np.array([], dtype=float)
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    h = pc.T @ qc
    u, _s, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    aligned = pc @ rot.T
    dists = np.linalg.norm(aligned - qc, axis=1)
    return float(np.sqrt(np.mean(dists ** 2))), dists


def _tm_score_from_dists(dists: np.ndarray) -> float:
    L = int(dists.size)
    if L == 0:
        return 0.0
    d0 = max(0.5, 1.24 * ((L - 15) ** (1.0 / 3.0)) - 1.8) if L > 15 else 0.5
    return float(np.mean(1.0 / (1.0 + (dists / d0) ** 2)))


def _ca_coords(st, chain: str) -> dict[int, np.ndarray]:
    coords: dict[int, np.ndarray] = {}
    for r in st.residues:
        if r.chain != chain:
            continue
        if 'CA' in r.atom_names:
            idx = r.atom_names.index('CA')
            coords[r.resnum] = r.xyz[idx]
        elif r.xyz.shape[0] > 0:
            coords[r.resnum] = r.xyz[0]
    return coords


def _pocket_resnums(st, chain: str, cutoff_A: float = 6.0) -> set[int]:
    from ..structure import min_distance
    if not st.components:
        return set()
    lig_xyz = np.vstack([c.xyz for c in st.components if c.xyz.size > 0])
    return {
        r.resnum for r in st.residues
        if r.chain == chain and min_distance(r.xyz, lig_xyz) <= cutoff_A
    }


def _min_protein_ligand_distance(st, chain: str) -> float:
    from ..structure import min_distance
    prot_pts = [r.xyz for r in st.residues if r.chain == chain and r.xyz.size > 0]
    lig_pts = [c.xyz for c in st.components if c.xyz.size > 0]
    if not prot_pts or not lig_pts:
        return float('inf')
    return min_distance(np.vstack(prot_pts), np.vstack(lig_pts))


def _confidence_metrics(model_path: Path, identifier: str, idx: int) -> dict[str, float]:
    conf_path = model_path.parent / f'confidence_{identifier}_model_{idx}.json'
    out: dict[str, float] = {}
    if not conf_path.is_file():
        return out
    try:
        data = json.loads(conf_path.read_text())
    except (OSError, ValueError):
        return out
    for key in ('ligand_iptm', 'complex_plddt', 'iptm'):
        val = data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            out[key] = float(val)
    pci = data.get('pair_chains_iptm')
    if isinstance(pci, dict):
        vals = []
        for k1, sub in pci.items():
            if isinstance(sub, dict):
                for k2, v in sub.items():
                    if k1 != k2 and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                        vals.append(float(v))
        if vals:
            out['min_pair_chains_iptm'] = min(vals)
    return out


def _model_validation_metrics(paths: list[Path], identifier: str, chain: str, ref_ca: dict[int, np.ndarray], pocket_rns: set[int]) -> dict:
    from ..structure import load_structure
    bb_rmsds, tm_scores, site_rmsds, min_dists = [], [], [], []
    lig_iptms, pair_iptms, plddts = [], [], []
    for i, p in enumerate(paths):
        st = load_structure(p)
        ca = _ca_coords(st, chain)
        shared = sorted(set(ref_ca) & set(ca))
        if shared:
            P = np.asarray([ca[r] for r in shared], dtype=float)
            Q = np.asarray([ref_ca[r] for r in shared], dtype=float)
            rmsd, dists = _kabsch_rmsd(P, Q)
            bb_rmsds.append(rmsd)
            tm_scores.append(_tm_score_from_dists(dists))
        site_shared = sorted(set(shared) & pocket_rns)
        if len(site_shared) >= 3:
            Ps = np.asarray([ca[r] for r in site_shared], dtype=float)
            Qs = np.asarray([ref_ca[r] for r in site_shared], dtype=float)
            s_rmsd, _ = _kabsch_rmsd(Ps, Qs)
            site_rmsds.append(s_rmsd)
        elif bb_rmsds:
            site_rmsds.append(bb_rmsds[-1])
        dmin = _min_protein_ligand_distance(st, chain)
        if math.isfinite(dmin):
            min_dists.append(dmin)
        cm = _confidence_metrics(p, identifier, i)
        if 'ligand_iptm' in cm:
            lig_iptms.append(cm['ligand_iptm'])
        if 'min_pair_chains_iptm' in cm:
            pair_iptms.append(cm['min_pair_chains_iptm'])
        if 'complex_plddt' in cm:
            plddts.append(cm['complex_plddt'])

    bb_mean = float(np.mean(bb_rmsds)) if bb_rmsds else float('nan')
    tm_mean = float(np.mean(tm_scores)) if tm_scores else float('nan')
    site_mean = float(np.mean(site_rmsds)) if site_rmsds else float('nan')
    min_dist = float(min(min_dists)) if min_dists else float('inf')
    has_clash = int(min_dist < 2.0)
    n_ca = len(ref_ca)
    fold_ok = int(
        math.isfinite(bb_mean)
        and bb_mean <= 2.5
        and (n_ca < 15 or (math.isfinite(tm_mean) and tm_mean >= 0.7))
    )
    return {
        'backbone_rmsd_A': round(bb_mean, 4) if math.isfinite(bb_mean) else None,
        'tm_score_approx': round(tm_mean, 4) if math.isfinite(tm_mean) else None,
        'active_site_rmsd_A': round(site_mean, 4) if math.isfinite(site_mean) else None,
        'min_protein_ligand_dist_A': round(min_dist, 4) if math.isfinite(min_dist) else None,
        'has_steric_clash': has_clash,
        'fold_preserved': fold_ok,
        'passes_anti_hallucination': int(fold_ok == 1 and has_clash == 0),
        'ligand_iptm_mean': round(float(np.mean(lig_iptms)), 4) if lig_iptms else None,
        'min_pair_chains_iptm_mean': round(float(np.mean(pair_iptms)), 4) if pair_iptms else None,
        'complex_plddt_mean': round(float(np.mean(plddts)), 4) if plddts else None,
    }


def evaluate(manifest_path, n_bootstrap=2000):
    m=json.loads(Path(manifest_path).read_text());out=Path(m['output_dir'])
    specs=json.loads((out/'evaluation.json').read_text())
    candidates={c['id']:c for c in m['candidates']}
    from ..structure import load_structure
    ref_info = {}
    for cid, c in candidates.items():
        chain = c['protein_chain']
        ref_ca: dict[int, np.ndarray] = {}
        pocket_rns: set[int] = set()
        sp = c.get('structure_path')
        if sp and Path(sp).is_file():
            try:
                ref_st = load_structure(sp)
                ref_ca = _ca_coords(ref_st, chain)
                pocket_rns = _pocket_resnums(ref_st, chain)
            except (OSError, ValueError):
                pass
        ref_info[cid] = (ref_ca, pocket_rns)
    poses={}; val_metrics={}; counts={}; errors={}
    for job in m['jobs']:
        paths=prediction_paths(out,job['id'],m['n_samples'])
        if paths is None:continue
        try:
            chain = candidates[job['candidate']]['protein_chain']
            for p in paths:
                if load_structure(p).sequence(chain)!=job['sequence']:
                    raise ValueError('Predicted sequence differs from requested variant')
            poses[job['id']]=np.array([geometry(p,specs[job['candidate']]) for p in paths])
            ref_ca, pocket_rns = ref_info[job['candidate']]
            val_metrics[job['id']] = _model_validation_metrics(paths, job['id'], chain, ref_ca, pocket_rns)
        except (ValueError,OSError) as e:errors[job['id']]=str(e)
    rows=[];raw=[]
    rng=np.random.default_rng(m['seed'])
    for job in m['jobs']:
        key=job['id'];wt=job['candidate']+'_WT'
        row={'id':key,'candidate':job['candidate'],'mutation':job['mutation'],
             'status':'pending','n_models':0}
        if key in errors:row.update(status='qc_failed',error=errors[key])
        elif key in poses:
            x=poses[key];s=summarize(x)
            row.update(status='awaiting_matched_wt',n_models=len(x),angle_deg=float(s[0]),harmonic_distance_A=float(s[1]))
            row.update(val_metrics.get(key, {}))
            for i,(d,a) in enumerate(x):raw.append({'id':key,'sample':i,'distance_A':d,'angle_deg':a})
            if wt in poses:
                ref=poses[wt];delta=s-summarize(ref)
                if key==wt:
                    ci=np.zeros((2,2));support=0.
                else:
                    # Independent ensemble resampling: same seed does not establish paired poses.
                    bs=summarize(x[rng.integers(len(x),size=(n_bootstrap,len(x)))])-summarize(ref[rng.integers(len(ref),size=(n_bootstrap,len(ref)))])
                    ci=np.percentile(bs,[5,95],axis=0)
                    support=float(np.mean(bs[:,0]>0))
                row.update(status='evaluated',delta_angle_deg=float(delta[0]),delta_distance_A=float(delta[1]),
                           delta_angle_p05=float(ci[0,0]),delta_angle_p95=float(ci[1,0]),
                           delta_distance_p05=float(ci[0,1]),delta_distance_p95=float(ci[1,1]),
                           angle_improvement_resampling_fraction=support,
                           improves_angle_point_estimate=int(delta[0]>0),
                           distance_increased=int(delta[1]>0))
        rows.append(row);counts[row['status']]=counts.get(row['status'],0)+1
    def table(path,items):
        fields=list(dict.fromkeys(k for r in items for k in r))
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
        tmp.replace(path)
    table(out/'variant_metrics.csv',rows);table(out/'pose_geometry.csv',raw)
    status={'counts':counts,'expected_variants':len(m['jobs']),'complete':counts.get('evaluated',0)==len(m['jobs']),
            'interpretation':'Pose-resampling intervals are not biological confidence or multiplicity-adjusted significance. Improvements are structural hypotheses under the specified assembly.'}
    status_path = out / 'evaluation_status.json'
    tmp_status = status_path.with_suffix('.tmp')
    tmp_status.write_text(json.dumps(status,indent=2)+'\n')
    tmp_status.replace(status_path)
    return status

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('manifest');a=ap.parse_args()
    print(json.dumps(evaluate(a.manifest),indent=2))
