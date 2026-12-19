#!/usr/bin/env python3
"""Descriptive stability of frozen Stage-8 comparisons across the two LM conditions."""
from __future__ import annotations
import argparse
import csv
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from analyze_stage8_tradeoffs import ROOT, DATA, MODELS, load, number, read_json, write_json, digest, ranks, coefficients, text, line
from analyze_stage8_pareto import write_csv

SPEC = Path('configs/stage8/cross_model.json')
OUT = DATA / 'cross_model'

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def identity(r):
    return r['method_id'] + '/' + r['method_point_id']

def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else None

def delta(a, b):
    if a is None or b is None: return None, 'missing'
    if math.isfinite(a) and math.isfinite(b): return b-a, 'finite'
    if a == b: return None, 'both_infinite'
    return None, 'llama_infinite' if math.isinf(a) else 'qwen_infinite'

def rank_comparison(a, b, direction):
    ids = sorted(set(a) & set(b))
    valid = [i for i in ids if a[i] is not None and b[i] is not None]
    x, y = [a[i] for i in valid], [b[i] for i in valid]
    rx = ranks([-v if direction == 'max' else v for v in x]); ry = ranks([-v if direction == 'max' else v for v in y])
    pairs = dict(zip(valid, zip(rx, ry)))
    counts = Counter()
    for i, j in itertools.combinations(range(len(valid)), 2):
        s = (x[i]>x[j])-(x[i]<x[j]); t = (y[i]>y[j])-(y[i]<y[j])
        counts['concordant' if s*t>0 else 'discordant' if s*t<0 else 'both_tied' if s==t==0 else 'one_tied'] += 1
    diffs = [abs(v-u) for u,v in pairs.values()]
    return dict(**coefficients(list(zip(x,y))), n_expected=len(ids), n_missing=len(ids)-len(valid),
                **{k:counts[k] for k in ('concordant','discordant','both_tied','one_tied')},
                mean_abs_rank_change=mean(diffs) if diffs else None, max_abs_rank_change=max(diffs) if diffs else None), pairs

def aggregate(rr, field, mode):
    if not rr: raise ValueError('Empty run group')
    if mode in ('exact_rate','hard_rate','soft_rate'):
        outcome = {'exact_rate':'exact','hard_rate':'hard_failure','soft_rate':'soft_failure'}[mode]
        return sum(r['decode_outcome']==outcome for r in rr)/len(rr)
    if mode=='token_rate':
        if any(r[field] not in ('True','False') for r in rr): raise ValueError('Unknown token exactness')
        return sum(r[field]=='True' for r in rr)/len(rr)
    vals=[number(r[field]) for r in rr if r['status']=='ok']; vals=[v for v in vals if v is not None]
    if not vals: return None
    if mode=='infinite_rate': return sum(math.isinf(v) for v in vals)/len(vals)
    if mode=='full_mean': return math.inf if any(math.isinf(v) for v in vals) else mean(vals)
    vals=[v for v in vals if math.isfinite(v)]
    return (median(vals) if mode=='median' else mean(vals)) if vals else None

def set_comparison(a,b):
    return dict(n_llama=len(a),n_qwen=len(b),n_common=len(a&b),n_union=len(a|b),jaccard=jaccard(a,b))

def dominance_comparison(a,b):
    return {**set_comparison(a,b), 'n_reversed':sum((v,u) in b for u,v in a),
            'n_llama_only':len(a-b),'n_qwen_only':len(b-a)}

def verify_layer(root, layer, manifest, config, script, previous):
    m=read_json(manifest)
    for k,p in [('config_sha256',config),('script_sha256',script),*previous]:
        if m[k]!=digest(root/p): raise ValueError(f'{layer}: {k} mismatch')
    for f,h in m['output_sha256'].items():
        if digest(manifest.parent/f)!=h: raise ValueError(f'{layer}: {f} mismatch')
    return m

def output_csv(out,name,rows):
    write_csv(out/name, rows, list(rows[0]))

def svg_bars(path, rows, title, foot, field, label, signed=False):
    width=920; height=100+26*len(rows); x0=350; x1=850; origin=(x0+x1)/2 if signed else x0; scale=(x1-x0)/2 if signed else x1-x0
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',f'<rect width="{width}" height="{height}" fill="white"/>',text(20,25,title,19,weight='bold')]
    for t in ([-1,-.5,0,.5,1] if signed else [0,.25,.5,.75,1]):
        x=origin+t*scale; parts.extend([line(x,47,x,height-42),text(x,42,str(t),11,'middle')])
    for i,r in enumerate(rows):
        y=64+i*26; v=r[field]; parts.append(text(20,y+4,r[label],12))
        if v is None: parts.append(text(origin+5,y+4,'undefined',11)); continue
        x=origin+v*scale; parts.append(f'<rect x="{min(x,origin):.2f}" y="{y-8}" width="{abs(x-origin):.2f}" height="16" rx="2" fill="{"#0072b2" if v>=0 else "#d55e00"}"/>'); parts.append(text(x+(5 if v>=0 else -5),y+4,f'{v:.3f}',11,'start' if v>=0 else 'end'))
    parts.extend([text(20,height-15,foot,11),'</svg>']); path.write_text('\n'.join(parts)+'\n',encoding='utf-8')

def rank_heatmap(path, rows, ids, metrics):
    # Signed movement in within-model ranks, not raw cross-model metric levels.
    w=1260; h=120+30*len(metrics); x0=340; step=58
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',f'<rect width="{w}" height="{h}" fill="white"/>',text(20,25,'Rank changes: Qwen minus Llama (positive = larger rank number)',19,weight='bold')]
    look={(r['metric'],r['point']):r['rank_delta'] for r in rows if r['scope']=='all' and r['variant']=='primary'}
    for i,k in enumerate(ids): p.append(text(x0+i*step+25,53,str(i+1),12,'middle'))
    for j,(f,label,*_) in enumerate(metrics):
        y=65+j*30; p.append(text(20,y+18,label,12))
        for i,k in enumerate(ids):
            v=look.get((f,k)); x=x0+i*step; c='#e5e7eb' if v is None else '#0072b2' if v<0 else '#d55e00' if v>0 else '#f1f5f9'; alpha=1 if v is None else min(.85,.12+abs(v)/10)
            p.append(f'<rect x="{x}" y="{y}" width="50" height="25" rx="2" fill="{c}" fill-opacity="{alpha:.3f}"/>'); p.append(text(x+25,y+17,'NA' if v is None else f'{v:+g}',11,'middle',color='white' if v is not None and alpha>.65 else '#18212f'))
    p.extend([text(20,h-15,'Point numbers: point_key.csv. For non-objectives ranks are ascending descriptive, not preference.',12),'</svg>']); path.write_text('\n'.join(p)+'\n',encoding='utf-8')

def generate(root,out):
    rows,_,registry=load(root)
    cfg=read_json(root/SPEC); metrics=cfg['metrics']
    if tuple(cfg['models'])!=MODELS: raise ValueError('Unexpected model order')
    dm=DATA/'dataset_v2.0_manifest.json'; tm=DATA/'tradeoffs/manifest.json'; pm=DATA/'pareto/manifest.json'
    verify_layer(root,'tradeoffs',root/tm,Path('configs/stage8/tradeoffs.json'),Path('scripts/analyze_stage8_tradeoffs.py'), [('dataset_manifest_sha256',dm)])
    verify_layer(root,'pareto',root/pm,Path('configs/stage8/pareto.json'),Path('scripts/analyze_stage8_pareto.py'), [('dataset_manifest_sha256',dm),('tradeoff_manifest_sha256',tm)])
    point={m:{identity(r):r for r in rows if r['model_id']==m} for m in MODELS}; ids=sorted(point[MODELS[0]])
    for i in ids:
        for f in ('method_params_json','termination_json','family'):
            if point[MODELS[0]][i][f]!=point[MODELS[1]][i][f]: raise ValueError(f'Parameter mismatch: {i}/{f}')
    runs=read_csv(root/DATA/'canonical_runs_v2.csv'); groups=defaultdict(list); runkeys={m:set() for m in MODELS}
    for r in runs:
        m=r['model_id']; k=(identity(r),r['article_id'],r['prompt_id'],r['replicate_id'])
        if k in runkeys[m]: raise ValueError('Duplicate run identity')
        runkeys[m].add(k); groups[m,identity(r)].append(r)
    shared=runkeys[MODELS[0]] & runkeys[MODELS[1]]
    if len(shared)!=720 or shared!=runkeys[MODELS[1]] or len(runs)!=1800: raise ValueError('Unexpected shared run keys')
    if {k[-1] for k in shared}!={'r01','r02'}: raise ValueError('Unexpected common replicate labels')
    matched={k:[r for r in rr if (identity(r),r['article_id'],r['prompt_id'],r['replicate_id']) in shared] for k,rr in groups.items()}
    if any(len(matched[m,i])!=48 or len(groups[m,i])!=(72 if m==MODELS[0] else 48) for m in MODELS for i in ids): raise ValueError('Run coverage')
    summaries=[]; deltas=[]
    for f,label,direction,run_field,agg in metrics:
        if f not in registry and f not in ('hard_failure_rate','soft_failure_rate','token_exact_rate'): raise ValueError(f)
        vals={m:{i:aggregate(groups[m,i],run_field,agg) if f not in registry else number(point[m][i][f]) for i in ids} for m in MODELS}
        if run_field:
            # Confirm per-run reconstruction of full point estimate before subset comparison.
            for m in MODELS:
                for i in ids:
                    v=aggregate(groups[m,i],run_field,agg); w=vals[m][i]
                    if v!=w and (v is None or w is None or not math.isclose(v,w,rel_tol=1e-10,abs_tol=1e-12)): raise ValueError(f'Run aggregation mismatch {m}/{i}/{f}: {v}, {w}')
        variants=[('primary',vals)]
        if run_field: variants.append(('common_repeats',{m:{i:aggregate(matched[m,i],run_field,agg) for i in ids} for m in MODELS}))
        if f=='tvd_mean_median': variants.append(('near_zero_tied',{m:{i:0. if v is not None and 0<=v<=1e-9 else v for i,v in vals[m].items()} for m in MODELS}))
        for variant,vv in variants:
            for scope in ('all','streaming_only'):
                a,b=({i:v for i,v in vv[m].items() if scope=='all' or not i.startswith('rrc/')} for m in MODELS)
                stats,rr=rank_comparison(a,b,direction); ds=[]
                for i in sorted(a):
                    dv,st=delta(a[i],b[i]); ra,rb=rr.get(i,(None,None)); rd=rb-ra if ra is not None else None
                    unit=registry[f]['unit'] if f in registry else 'ratio'
                    prefix={'roberta_e4_roc_auc':'roberta_e4','tfidf_logreg_roc_auc':'tfidf_logreg'}.get(f)
                    ci={name+'_raw_auc_ci95_'+side:number(point[m][i][prefix+'_ci95_'+side]) if prefix else None for name,m in zip(('llama','qwen'),MODELS) for side in ('lower','upper')}
                    ds.append(dict(metric=f,label=label,unit=unit,direction=direction,scope=scope,variant=variant,point=i,llama_value=a[i],qwen_value=b[i],qwen_minus_llama=dv,delta_status=st,llama_rank=ra,qwen_rank=rb,rank_delta=rd,**ci))
                finite=[abs(d['qwen_minus_llama']) for d in ds if d['delta_status']=='finite']
                summaries.append(dict(metric=f,label=label,direction=direction,scope=scope,variant=variant,**stats,median_abs_delta=median(finite) if finite else None,n_finite_deltas=len(finite),n_both_infinite=sum(d['delta_status']=='both_infinite' for d in ds)))
                deltas+=ds
    # Frozen front memberships and directed dominance witnesses.
    pf=read_json(root/DATA/'pareto/pareto_fronts.json'); fs={(x['model_id'],x['front']):x for x in pf['fronts']}; edges=defaultdict(set)
    for e in read_csv(root/DATA/'pareto/dominance_pairs.csv'):
        edges[e['model_id'],e['front']].add((e['dominator_method']+'/'+e['dominator_point'], e['dominated_method']+'/'+e['dominated_point']))
    fronts=[]; dominance=[]; edge_details=[]
    for spec in pf['front_definitions']:
        f=spec['id']; a,b=(fs[m,f] for m in MODELS); eligible={i for i in ids if spec['scope']=='all' or not i.startswith('rrc/')}
        if any(s['n_missing'] or s['n_provisional'] or s['n_selected']!=len(eligible) for s in (a,b)): raise ValueError('Incomplete front '+f)
        aa,bb=set(a['members']),set(b['members']); ea,eb=(edges[m,f] for m in MODELS)
        if not aa<=eligible or not bb<=eligible or any(u not in eligible or v not in eligible for u,v in ea|eb) or len(ea)!=a['n_edges'] or len(eb)!=b['n_edges']: raise ValueError('Front/edge mismatch')
        fronts.append(dict(front=f,scope=spec['scope'],n_eligible=len(eligible),**set_comparison(aa,bb),n_same_status=len(eligible)-len(aa^bb),common=';'.join(sorted(aa&bb)),llama_only=';'.join(sorted(aa-bb)),qwen_only=';'.join(sorted(bb-aa))))
        dominance.append(dict(front=f,scope=spec['scope'],**dominance_comparison(ea,eb)))
        for u,v in sorted(ea|eb): edge_details.append(dict(front=f,dominator=u,dominated=v,llama=(u,v) in ea,qwen=(u,v) in eb,reversed_on_qwen=(u,v) in ea and (v,u) in eb))
    # Compare exactly matching trade-off scopes and variants, retaining undefined results.
    ts=defaultdict(dict)
    for r in read_csv(root/DATA/'tradeoffs/relationships.csv'):
        k=(r['relationship'],r['scope'],r['variant'],r['x'],r['y'])
        if r['model_id'] in ts[k]: raise ValueError('Duplicate correlation row')
        ts[k][r['model_id']]=r
    stability=[]
    for k,mm in sorted(ts.items()):
        a,b=(mm[m] for m in MODELS); x,y=number(a['spearman']),number(b['spearman']); ka,kb=number(a['kendall_tau_b']),number(b['kendall_tau_b'])
        sign=lambda v:(v>0)-(v<0)
        stability.append(dict(**dict(zip(('relationship','scope','variant','x','y'),k)),llama_n=int(a['n']),qwen_n=int(b['n']),llama_spearman=x,qwen_spearman=y,spearman_delta=None if x is None or y is None else y-x,llama_kendall=ka,qwen_kendall=kb,kendall_delta=None if ka is None or kb is None else kb-ka,sign_relation='undefined' if x is None or y is None else 'same' if sign(x)==sign(y) else 'changed',llama_status=a['status'],qwen_status=b['status']))
    diagnostics=[]
    for m in MODELS:
        for i in ['ALL',*ids]:
            rr=[r for r in runs if r['model_id']==m and (i=='ALL' or identity(r)==i)]; p=point[m].get(i)
            diagnostics.append(dict(model_id=m,point=i,n_total=len(rr),n_exact=sum(r['decode_outcome']=='exact' for r in rr),n_soft=sum(r['decode_outcome']=='soft_failure' for r in rr),n_hard=sum(r['decode_outcome']=='hard_failure' for r in rr),n_token_mismatch=sum(r['token_roundtrip_exact']=='False' for r in rr),n_exact_despite_token_mismatch=sum(r['token_roundtrip_exact']=='False' and r['decode_outcome']=='exact' for r in rr),token_exact_rate=aggregate(rr,'token_roundtrip_exact','token_rate'),exact_rate=aggregate(rr,'decode_outcome','exact_rate'),stego_detector_truncation_rate=number(p['stego_roberta_truncation_rate']) if p else None))
    out.mkdir(parents=True,exist_ok=True); figures=out/'figures'; figures.mkdir(exist_ok=True)
    for name,rr in [('metric_stability.csv',summaries),('point_deltas.csv',deltas),('front_stability.csv',fronts),('dominance_stability.csv',dominance),('dominance_edges.csv',edge_details),('tradeoff_stability.csv',stability),('implementation_context.csv',diagnostics)]: output_csv(out,name,rr)
    output_csv(out,'point_key.csv',[dict(point_number=i+1,point=k) for i,k in enumerate(ids)])
    primary=[r for r in summaries if r['scope']=='all' and r['variant']=='primary']
    svg_bars(figures/'metric_rank_stability.svg',primary,'Cross-model rank stability','Spearman rho; 15 matched configurations; descriptive, not causal.','spearman','label',True)
    svg_bars(figures/'front_overlap.svg',fronts,'Pareto membership overlap','Jaccard of nondominated identities; saturated fronts can have high overlap.','jaccard','front')
    svg_bars(figures/'dominance_overlap.svg',dominance,'Dominance edge overlap','Jaccard of ordered dominance pairs; undefined if both edge sets empty.','jaccard','front')
    rank_heatmap(figures/'rank_changes.svg',deltas,ids,metrics)
    def safe(v):
        if isinstance(v,float) and math.isinf(v): return '+inf'
        if isinstance(v,dict): return {k:safe(x) for k,x in v.items()}
        if isinstance(v,list): return [safe(x) for x in v]
        return v
    write_json(out/'cross_model_stability.json',safe(dict(policy=cfg['policy'],metric_stability=summaries,front_stability=fronts,dominance_stability=dominance,tradeoff_stability=stability,implementation_context=diagnostics,common_repeat_pairs=len(shared))))
    sources=[dm,tm,pm,SPEC,Path('scripts/analyze_stage8_cross_model.py'),Path('scripts/analyze_stage8_tradeoffs.py'),Path('scripts/analyze_stage8_pareto.py'),Path('docs/stages/stage7/stage7_final_report.md'),Path('docs/stages/stage7/stage7_rrc_nontermination_diagnostic.md')]
    write_json(out/'manifest.json',dict(schema_version=cfg['schema_version'],base_checkpoint=cfg['base_checkpoint'],input_sha256={str(p):digest(root/p) for p in sources},output_sha256={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'},counts=dict(metric_rows=len(summaries),delta_rows=len(deltas),fronts=len(fronts),tradeoff_rows=len(stability),edge_rows=len(edge_details),common_repeat_pairs=len(shared)),inference_repeated=False))
    return primary,fronts,dominance

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--verify',action='store_true'); a=p.parse_args();root=a.root.resolve();out=root/OUT
    if a.verify:
        with TemporaryDirectory() as d:
            temp=Path(d);generate(root,temp)
            files=lambda path:{str(p.relative_to(path)):digest(p) for p in path.rglob('*') if p.is_file()}
            if files(temp)!=files(out): raise ValueError('Cross-model artifact mismatch')
    else: generate(root,out)
    print('Stage 8.4 cross-model stability '+('verified' if a.verify else 'built'))
if __name__=='__main__': main()
