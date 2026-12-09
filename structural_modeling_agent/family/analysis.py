"""Rolling ensemble tables and plots from saved family-cofold results, without LLMs."""
import csv
import hashlib
import json
import os
import re
import textwrap
from collections import Counter,defaultdict
from pathlib import Path

from enzyme_core.state_store import atomic_write_json,state_lock
from ..proxies.attack_angle import near_attack_mode, weighted_attack_angle


def _short_name(raw,genes=(),literature=None):
    """Prefer an explicit enzyme symbol; never turn a family into an enzyme."""
    if literature:return str(literature).strip()
    for gene in genes or []:
        value=gene.get('value','') if isinstance(gene,dict) else str(gene)
        if re.fullmatch(r'[A-Za-z][A-Za-z0-9-]{1,12}',value) and not value.isupper():
            return value[0].upper()+value[1:]
    first=re.split(r'\s+@\s+|,',str(raw or ''))[0].strip()
    if 'family' in first.lower() or 'superfamily' in first.lower():return 'Unassigned enzyme'
    symbols=re.findall(r'\b[A-Z][a-z]{2,5}[A-Z][0-9]*\b',str(raw or ''))
    if symbols:return symbols[0]
    if len(first)>50 and '/' in first:return 'Unassigned enzyme'
    if first.lower().endswith('synthetase component'):return 'Unassigned enzyme'
    first=re.sub(r'\s+monomer$','',first,flags=re.I)
    return first or 'Unnamed enzyme'


def display_labels(directory,jobs):
    from enzyme_discovery_agent.models.candidate_registry import load_candidate_registry
    directory=Path(directory)
    try:registry=load_candidate_registry(directory.parent,strict=True)['candidates']
    except (OSError,ValueError,KeyError):registry={}
    override_path=directory/'analysis/display_names.json'
    overrides=json.loads(override_path.read_text()) if override_path.exists() else {}
    names={};organisms={}
    for job in jobs:
        accession=job['accession'];meta=(registry.get(accession) or {}).get('metadata') or {}
        evidence=meta.get('evaluation_data') or {}
        override=overrides.get(accession)
        name=override.get('name') if isinstance(override,dict) else override
        names[accession]=name or _short_name(job['enzyme_name'],meta.get('gene_names') or evidence.get('gene_names'),meta.get('literature_name'))
        organism=meta.get('organism') or evidence.get('organism') or ''
        if isinstance(organism,dict):organism=organism.get('scientificName','')
        organism=re.sub(r'\s*\(.*$', '',str(organism))
        words=str(organism).split()
        if len(words)>=2:organism=words[0][0]+'. '+' '.join(words[1:])
        organisms[accession]=str(organism)
    counts=Counter(names.values());labels={}
    for accession,name in names.items():
        labels[accession]=name+(' · '+organisms[accession] if counts[name]>1 and organisms[accession] else '')
    repeated=defaultdict(list)
    for accession,label in labels.items():repeated[label].append(accession)
    for label,accessions in repeated.items():
        if len(accessions)>1:
            for number,accession in enumerate(sorted(accessions),1):labels[accession]=label+f' · sequence {number}'
    return labels


_MIN_PROMOTION_IPTM = 0.5
_MIN_PROMOTION_PLDDT = 0.5


def is_viable_candidate(row: dict) -> bool:
    """Return False when a candidate has explicit identity, clash, seating, or confidence failure."""
    if row.get("weighted_attack_angle_deg") is None:
        return False
    if row.get("valid_poses") is not None and int(row["valid_poses"]) <= 0:
        return False
    if row.get("identity_pass_poses") is not None and int(row["identity_pass_poses"]) <= 0:
        return False
    if row.get("holo_seating_status") == "warning_seating_artifact":
        return False
    if row.get("mean_iptm") is not None and float(row["mean_iptm"]) < _MIN_PROMOTION_IPTM:
        return False
    if row.get("mean_plddt") is not None and float(row["mean_plddt"]) < _MIN_PROMOTION_PLDDT:
        return False
    return True


def candidate_rank_key(row: dict, label: str = "") -> tuple:
    """Rank viable, near-attack, ideal-angle-aligned ensembles ahead of decoys."""
    viable = 0 if is_viable_candidate(row) else 1
    naf = row.get("near_attack_fraction")
    hdist = row.get("harmonic_distance_A")
    if naf is not None:
        near_rank = 0 if float(naf) > 0.0 else 1
    elif hdist is not None:
        near_rank = 0 if float(hdist) <= 6.0 else 1
    else:
        near_rank = 1

    dev = row.get("weighted_angle_deviation_deg")
    ideal = row.get("ideal_angle")
    angle = row.get("weighted_attack_angle_deg")
    if dev is not None:
        angle_term = float(dev)
    elif ideal is not None and angle is not None:
        angle_term = abs(float(angle) - float(ideal))
    elif angle is not None:
        angle_term = -float(angle)
    else:
        angle_term = 999.0

    dist_term = float(hdist) if hdist is not None else 999.0
    return (viable, near_rank, angle_term, dist_term, label)


def comparison_figure(rows,labels,step):
    """One named enzyme per row; no text annotations can shrink the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
    rows=[r for r in rows if r.get('weighted_attack_angle_deg') is not None and r.get('harmonic_distance_A') is not None]
    rows=sorted(rows,key=lambda row:candidate_rank_key(row,labels[row['accession']]))
    count=len(rows);height=max(5,2.5+.43*count)
    fig,(angles,distances)=plt.subplots(1,2,figsize=(14,height),sharey=True,gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.36,right=.97,top=1-.95/height,bottom=.8/height,wspace=.22)
    colors={'exact':'#0072B2','stock_fp32_serial':'#D55E00'}
    wrapped=['\n'.join(textwrap.wrap(labels[row['accession']],42)) for row in rows]
    angles.set_yticks(range(count),wrapped,fontsize=9)
    distances.tick_params(axis='y',left=False,labelleft=False)
    maximum=max(row['harmonic_distance_A'] for row in rows)
    minimum=min(row['harmonic_distance_A'] for row in rows)
    distances.set_xscale('log');distances.set_xlim(max(.1,minimum*.75),maximum*2.1)
    ticks=[v for v in [1,2,3,5,10,20,50,100,200] if minimum*.75<=v<=maximum*2.1]
    distances.xaxis.set_major_locator(FixedLocator(ticks));distances.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:g}'))
    distances.xaxis.set_minor_formatter(NullFormatter())
    for y,row in enumerate(rows):
        color=colors.get(row.get('numerical_profile'),'#666666')
        for ax in [angles,distances]:ax.axhspan(y-.42,y+.42,color='#F4F6F8' if y%2==0 else 'white',zorder=0)
        angles.scatter(row['weighted_attack_angle_deg'],y,s=42,color=color,zorder=3)
        distances.scatter(row['harmonic_distance_A'],y,s=42,color=color,zorder=3)
        angles.text(204,y,f"{row['weighted_attack_angle_deg']:.1f}°",ha='right',va='center',fontsize=9)
        distances.text(maximum*1.95,y,f"{row['harmonic_distance_A']:.2f}",ha='right',va='center',fontsize=9)
    angles.set(xlim=(0,210),xticks=[0,30,60,90,120,150,180],xlabel='Proximity-weighted attack angle (°)')
    distances.set_xlabel('Harmonic attack distance (Å; log scale)')
    for ax in [angles,distances]:
        ax.set_ylim(count-.5,-.5);ax.grid(axis='x',color='#DDE2E6',linewidth=.7,zorder=1)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0,pad=10)
    fig.suptitle(f'Reaction step {step} — {count} completed enzyme ensembles',y=1-.18/height,fontsize=15,fontweight='bold')
    fig.text(.36,1-.58/height,'Each row is one ensemble; ordered by weighted angle. Distance is shown separately.',fontsize=10,color='#555555')
    profiles=sorted({row.get('numerical_profile') for row in rows if row.get('numerical_profile')})
    if len(profiles)>1:
        from matplotlib.lines import Line2D
        legend=[Line2D([],[],marker='o',linestyle='',color=colors.get(p,'#666666'),label=p.replace('_',' ')) for p in profiles]
        fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.36,.005),ncol=len(legend),frameon=False,fontsize=8)
    return fig


def refresh_family_analysis(directory):
    directory=Path(directory);out=directory/'analysis';out.mkdir(exist_ok=True)
    files=sorted(directory.glob('jobs/*/complete.json'))
    overrides=out/'display_names.json'
    analyzer_sources=[Path(__file__)]+[Path(__file__).with_name(name) for name in ('paired_analysis.py',)]+[Path(__file__).resolve().parents[1]/'proxies'/'attack_angle.py']
    signature=hashlib.sha256(json.dumps({'files':[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in files],
        'labels':overrides.read_text() if overrides.exists() else '',
        'analyzer':[hashlib.sha256(source.read_bytes()).hexdigest() for source in analyzer_sources]}).encode()).hexdigest()
    with state_lock(out/'refresh'):
        status=out/'status.json'
        if status.exists() and json.loads(status.read_text()).get('signature')==signature:return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        poses=[];summaries=[]
        queue=directory/'queue.json'
        jobs=json.loads(queue.read_text())['items'] if queue.exists() else [json.loads(p.read_text())['job'] for p in files]
        known={job['accession'] for job in jobs}
        jobs += [json.loads(p.read_text())['job'] for p in files if json.loads(p.read_text())['job']['accession'] not in known]
        labels=display_labels(directory,jobs)
        for path in files:
            result=json.loads(path.read_text());job=result['job'];analysis=result['analysis'];raw=analysis['poses']
            valid_raw=[p for p in raw if not p.get('identity_issues') and not p.get('steric_clash')]
            geom_saved=analysis.get('geometry') or {}
            ideal_angle=analysis.get('ideal_angle')
            if valid_raw:
                score=weighted_attack_angle([p['distance_A'] for p in valid_raw],[p['angle_deg'] for p in valid_raw])
                mode=near_attack_mode([p['distance_A'] for p in valid_raw],[p['angle_deg'] for p in valid_raw])
                score['n_poses']=len(raw)
                score['valid_poses']=len(valid_raw)
                score['clashing_poses']=sum(bool(p.get('steric_clash')) for p in raw)
                if ideal_angle is not None:
                    inv_tot=sum(1/p['distance_A'] for p in valid_raw)
                    score['weighted_angle_deviation_deg']=sum(abs(p['angle_deg']-float(ideal_angle))/p['distance_A'] for p in valid_raw)/inv_tot
                else:
                    score['weighted_angle_deviation_deg']=geom_saved.get('weighted_angle_deviation_deg')
                mode['near_attack_fraction']=mode['n_near_attack_poses']/len(raw) if raw else 0.0
            else:
                score={'weighted_attack_angle_deg':None,'harmonic_distance_A':None,'weighted_angle_deviation_deg':None,
                       'n_poses':len(raw),'valid_poses':0,'clashing_poses':sum(bool(p.get('steric_clash')) for p in raw)}
                mode={'near_attack_threshold_A':4.0,'n_near_attack_poses':0,'near_attack_fraction':0.0,
                      'near_mode_weighted_angle_deg':None,'near_mode_harmonic_distance_A':None}
            conf_pool=valid_raw or raw
            iptms=[p['iptm'] for p in conf_pool if 'iptm' in p]
            plddts=[p['complex_plddt'] for p in conf_pool if 'complex_plddt' in p]
            score['mean_iptm']=round(sum(iptms)/len(iptms),4) if iptms else geom_saved.get('mean_iptm')
            score['mean_plddt']=round(sum(plddts)/len(plddts),4) if plddts else geom_saved.get('mean_plddt')
            label=labels[job['accession']];step=job['step']
            discovery_run_id=job.get('discovery_run_id',directory.parent.name)
            total=sum(1/p['distance_A'] for p in raw)
            for number,pose in enumerate(raw):
                poses.append({'discovery_run_id':discovery_run_id,'enzyme_name':job['enzyme_name'],'accession':job['accession'],'family_id':job['family_id'],
                    'step':step,'pose':int(re.search(r'_model_(\d+)',Path(pose['path']).name)[1]),'distance_A':pose['distance_A'],'angle_deg':pose['angle_deg'],
                    'normalized_inverse_distance_weight':(1/pose['distance_A'])/total,
                    'nucleophile_to_pocket_A':pose.get('nucleophile_to_pocket_A'),
                    'ligand_to_pocket_A':pose.get('ligand_to_pocket_A'),'pocket_localized':pose.get('pocket_localized'),
                    'steric_clash':bool(pose.get('steric_clash',False)),
                    'iptm':pose.get('iptm'),'complex_plddt':pose.get('complex_plddt'),
                    'identity_pass':not pose['identity_issues'],'path':pose['path']})
            holo = analysis.get('holo_seating') or {}
            summaries.append({'discovery_run_id':discovery_run_id,'enzyme_name':job['enzyme_name'],'accession':job['accession'],'family_id':job['family_id'],
                'analysis_arm':job.get('analysis_arm','unrestrained'),
                'step':step,'ideal_angle':ideal_angle,**score,
                'near_attack_threshold_A':mode['near_attack_threshold_A'],'n_near_attack_poses':mode['n_near_attack_poses'],
                'near_attack_fraction':mode['near_attack_fraction'],
                'near_mode_weighted_angle_deg':mode['near_mode_weighted_angle_deg'],
                'near_mode_harmonic_distance_A':mode['near_mode_harmonic_distance_A'],
                'holo_seating_status':holo.get('status'),
                'cofactor_seated_fraction':holo.get('cofactor_seated_fraction'),
                'metal_coordinated_fraction':holo.get('metal_coordinated_fraction'),
                'metal_cofactor_coordinated_fraction':holo.get('metal_cofactor_coordinated_fraction'),
                'identity_pass_poses':analysis['identity_pass_poses'],
                'numerical_profile':result['receipt'].get('numerical_profile'),'result':str(path)})
            folder=out/'ensembles'/job['accession'];folder.mkdir(parents=True,exist_ok=True)
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            near=[p['distance_A']<=mode['near_attack_threshold_A'] for p in raw]
            axes[0].scatter([p['distance_A'] for p in raw],[p['angle_deg'] for p in raw],s=25,alpha=.7,
                color=['#0072B2' if n else '#BBBBBB' for n in near])
            axes[0].axvline(mode['near_attack_threshold_A'],color='#D55E00',linestyle='--',linewidth=1)
            axes[0].set(xlabel='Attack distance (Å)',ylabel='Attack angle (°)',ylim=(0,180))
            axes[1].hist([p['distance_A'] for p in raw],bins=12,color='#009E73',edgecolor='white')
            axes[1].axvline(mode['near_attack_threshold_A'],color='#D55E00',linestyle='--',linewidth=1)
            axes[1].set(xlabel='Attack distance (Å)',ylabel='Predictions')
            mode_angle=mode['near_mode_weighted_angle_deg']
            mode_text=(f"first-mode angle {mode_angle:.2f}° (n={mode['n_near_attack_poses']})" if mode_angle is not None
                else f"no near-attack mode (n={mode['n_near_attack_poses']})")
            w_ang = f"{score['weighted_attack_angle_deg']:.2f}°" if score.get('weighted_attack_angle_deg') is not None else "n/a"
            h_dst = f"{score['harmonic_distance_A']:.2f} Å" if score.get('harmonic_distance_A') is not None else "n/a"
            fig.suptitle(f"{label} — step {step}\nWeighted angle {w_ang}; harmonic distance {h_dst}; valid={score.get('valid_poses', len(raw))}/{len(raw)}\n"
                f"near-attack fraction (≤{mode['near_attack_threshold_A']:.0f} Å) {mode['near_attack_fraction']:.0%}; {mode_text}",fontsize=9)
            for extension in ['png','svg']:
                target=folder/('step_'+str(step)+'.'+extension)
                temporary=target.with_name(target.stem+'.'+str(os.getpid())+'.tmp'+target.suffix)
                fig.savefig(temporary,dpi=180);os.replace(temporary,target)
            plt.close(fig)
            view=directory/'results'/job['accession']/('step_'+str(step));view.mkdir(parents=True,exist_ok=True)
            for name,target in [('structures',Path(result['receipt']['prediction_dir'])),('full_result.json',path)]:
                alias=view/name
                if not alias.exists():alias.symlink_to(target.resolve())
            atomic_write_json(view/'analysis.json',analysis)
        for name,rows in [('pose_geometry.csv',poses),('ensemble_summary.csv',summaries)]:
            if not rows:continue
            path=out/name;temporary=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
            with temporary.open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            os.replace(temporary,path)
        for step in sorted({row['step'] for row in summaries}):
            rows=[r for r in summaries if r['step']==step]
            fig=comparison_figure(rows,labels,step)
            for extension in ['png','svg']:
                target=out/('step_'+str(step)+'_comparison.'+extension);temporary=target.with_name(target.stem+'.tmp.'+extension)
                fig.savefig(temporary,dpi=180);os.replace(temporary,target)
            plt.close(fig)
        from .paired_analysis import write_paired_analysis
        write_paired_analysis(summaries,labels,out)
        report_path = export_family_report(directory, summaries)
        synced = _sync_to_discovery_registry(directory.parent, report_path)
        atomic_write_json(status,{'discovery_run_id':directory.parent.name,'signature':signature,'completed_ensembles':len(summaries),'poses':len(poses),
            'family_report':str(report_path),'discovery_registry_synced':synced,
            'metric':'sum(angle/distance) / sum(1/distance)','scope':'Step-specific structural geometry, not demonstrated activity; no cutoffs fitted.'})


def _sync_to_discovery_registry(discovery_run: Path, report_path: Path) -> bool:
    """Best-effort auto-import of ``family_modeling_report.json`` into Discovery's registry."""
    has_registry = (
        (discovery_run / "agent_state" / "candidate_registry.json").is_file()
        or (discovery_run / "candidate_registry.json").is_file()
    )
    if not has_registry:
        return False
    try:
        from enzyme_discovery_agent.import_structural_evidence import import_structural_evidence

        import_structural_evidence(discovery_run, report_path)
        return True
    except Exception:
        return False


def export_family_report(directory: Path, summaries: list[dict]) -> Path:
    """Write a unified ``family-cofold-1.0`` report convertible to schema-3.0 evidence."""
    directory = Path(directory).resolve()
    out = directory / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    by_accession: dict[str, dict] = {}
    for row in summaries:
        acc = row["accession"]
        result_path = Path(row["result"]).resolve()
        result_sha256 = (
            hashlib.sha256(result_path.read_bytes()).hexdigest()
            if result_path.is_file()
            else None
        )
        entry = by_accession.setdefault(
            acc,
            {
                "accession": acc,
                "enzyme_name": row.get("enzyme_name"),
                "family_id": row.get("family_id"),
                "steps": [],
            },
        )
        entry["steps"].append(
            {
                "step": row["step"],
                "analysis_arm": row.get("analysis_arm", "unrestrained"),
                "weighted_attack_angle_deg": row.get("weighted_attack_angle_deg"),
                "weighted_angle_deviation_deg": row.get("weighted_angle_deviation_deg"),
                "ideal_angle": row.get("ideal_angle"),
                "harmonic_distance_A": row.get("harmonic_distance_A"),
                "n_poses": row.get("n_poses"),
                "valid_poses": row.get("valid_poses"),
                "clashing_poses": row.get("clashing_poses"),
                "mean_iptm": row.get("mean_iptm"),
                "mean_plddt": row.get("mean_plddt"),
                "near_attack_threshold_A": row.get("near_attack_threshold_A"),
                "n_near_attack_poses": row.get("n_near_attack_poses"),
                "near_attack_fraction": row.get("near_attack_fraction"),
                "near_mode_weighted_angle_deg": row.get("near_mode_weighted_angle_deg"),
                "near_mode_harmonic_distance_A": row.get("near_mode_harmonic_distance_A"),
                "holo_seating_status": row.get("holo_seating_status"),
                "cofactor_seated_fraction": row.get("cofactor_seated_fraction"),
                "metal_coordinated_fraction": row.get("metal_coordinated_fraction"),
                "identity_pass_poses": row.get("identity_pass_poses"),
                "numerical_profile": row.get("numerical_profile"),
                "result_path": str(result_path),
                "result_sha256": result_sha256,
            }
        )
    report_path = out / "family_modeling_report.json"
    atomic_write_json(
        report_path,
        {
            "schema_version": "family-cofold-1.0",
            "kind": "family_cofold_report",
            "source_discovery_run": str(directory.parent),
            "discovery_run_id": directory.parent.name,
            "decision_origin": "family_cofold",
            "candidates": [by_accession[acc] for acc in sorted(by_accession)],
            "note": (
                "Step-specific family-cofold geometry observations for discovery review; "
                "structural poses do not establish enzymatic activity."
            ),
        },
        allow_nan=False,
    )
    return report_path


# Backward-compatible alias for legacy callers.
refresh = refresh_family_analysis


if __name__=='__main__':
    import argparse
    import time
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    parser.add_argument('--watch-seconds',type=int,default=0)
    args=parser.parse_args()
    while True:
        refresh(args.directory)
        if not args.watch_seconds:break
        time.sleep(args.watch_seconds)
