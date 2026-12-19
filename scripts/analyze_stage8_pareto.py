#!/usr/bin/env python3
"""Frozen point-estimate Pareto fronts, dominance witnesses and sensitivity."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from analyze_stage8_tradeoffs import (ROOT, DATA, KEY, MODELS, COLORS, LABELS,
    load, number, read_json, write_json, digest, text, line, esc, render)

SPEC=Path('configs/stage8/pareto.json')
OUT=DATA/'pareto'

def dominates(a,b):
    if len(a)!=len(b) or not a or any(math.isnan(x) for x in (*a,*b)):
        raise ValueError('Invalid objective vectors')
    return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))

def vector(row, spec, directions):
    values=[]
    for field in spec['fields']:
        x=number(row[field])
        if x is None: return None
        if not math.isfinite(x) and field!='kl_ref_to_stego_full_mean_bits': raise ValueError(field)
        if spec['near_zero_tvd'] and field.startswith('tvd_mean_') and 0<=x<=1e-9: x=0.
        values.append(x if directions[field]=='min' else -x)
    return tuple(values)

def classify(rows,spec,directions):
    selected=[r for r in rows if spec['scope']=='all' or r['method_id']!='rrc']
    vectors={tuple(r[k] for k in KEY):vector(r,spec,directions) for r in selected}
    complete={k:v for k,v in vectors.items() if v is not None}
    missing=len(vectors)-len(complete)
    members=[]; edges=[]
    for k,v in vectors.items():
        ds=[] if v is None else [j for j,w in complete.items() if dominates(w,v)]
        for j in ds:
            edges.append(dict(front=spec['id'],model_id=k[0],dominator_method=j[1],dominator_point=j[2],dominated_method=k[1],dominated_point=k[2],strict_fields=';'.join(f for f,x,y in zip(spec['fields'],complete[j],v) if x<y)))
        state='missing' if v is None else 'dominated' if ds else 'provisional_nondominated' if missing else 'nondominated'
        members.append(dict(front=spec['id'],**dict(zip(KEY,k)),status=state,n_dominators=len(ds),front_complete=not missing))
    return members,edges

def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(rows)

def matrix_svg(rows,members,specs):
    ids=sorted({(r['method_id'],r['method_point_id']) for r in rows})
    lookup={(m['front'],m['model_id'],m['method_id'],m['method_point_id']):m['status'] for m in members}
    width=1250; height=105+25*len(specs)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',f'<rect width="{width}" height="{height}" fill="white"/>',text(625,25,'Pareto membership | frozen point estimates',20,'middle',weight='bold')]
    for j,model in enumerate(MODELS):
        start=300+j*470
        parts.append(text(start+210,49,model.split('/')[-1],15,'middle',weight='bold'))
        for i in range(15): parts.append(text(start+i*29,70,i+1,11,'middle'))
        for y,s in enumerate(specs):
            for i,(m,p) in enumerate(ids):
                state=lookup.get((s['id'],model,m,p),'excluded'); color={'nondominated':'#0072b2','dominated':'#d6dbe2','excluded':'#ffffff','missing':'#d55e00','provisional_nondominated':'#e69f00'}[state]
                parts.append(f'<rect x="{start+i*29-10}" y="{78+y*25}" width="20" height="19" rx="3" fill="{color}" stroke="#64748b" stroke-width=".5"><title>{esc(m+"/"+p+": "+state)}</title></rect>')
    for y,s in enumerate(specs): parts.append(text(12,92+y*25,s['id'],12))
    parts.append(text(12,height-10,'Blue = nondominated; gray = dominated; white = excluded; orange = incomplete/missing. IDs follow point_key.csv.',12));parts.append('</svg>')
    return '\n'.join(parts)+'\n'

def generate(root,out):
    rows,trade_cfg,registry=load(root)
    trade=root/DATA/'tradeoffs'; tm=read_json(trade/'manifest.json')
    if tm['dataset_manifest_sha256']!=digest(root/DATA/'dataset_v2.0_manifest.json'): raise ValueError('Trade-off dataset mismatch')
    for name,h in tm['output_sha256'].items():
        if digest(trade/name)!=h: raise ValueError('Trade-off hash mismatch: '+name)
    cfg=read_json(root/SPEC); specs=cfg['fronts']; directions=cfg['directions']
    if any(f not in registry or directions[f] not in ('min','max') for s in specs for f in s['fields']): raise ValueError('Unknown objective')
    if len({s['id'] for s in specs})!=len(specs): raise ValueError('Duplicate front')
    members=[]; edges=[]; summaries=[]
    for model in MODELS:
        rr=[r for r in rows if r['model_id']==model]
        for s in specs:
            mm,ee=classify(rr,s,directions); members+=mm; edges+=ee
            summaries.append(dict(front=s['id'],model_id=model,n_selected=len(mm),n_missing=sum(m['status']=='missing' for m in mm),n_nondominated=sum(m['status']=='nondominated' for m in mm),n_provisional=sum(m['status']=='provisional_nondominated' for m in mm),n_dominated=sum(m['status']=='dominated' for m in mm),n_edges=len(ee),members=[m['method_id']+'/'+m['method_point_id'] for m in mm if m['status']=='nondominated']))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'pareto_membership.csv',members,list(members[0]))
    write_csv(out/'dominance_pairs.csv',edges,['front','model_id','dominator_method','dominator_point','dominated_method','dominated_point','strict_fields'])
    ids=sorted({(r['method_id'],r['method_point_id']) for r in rows})
    write_csv(out/'point_key.csv',[dict(point_number=i+1,method_id=m,method_point_id=p) for i,(m,p) in enumerate(ids)],['point_number','method_id','method_point_id'])
    comparisons=[]
    for model in MODELS:
        ss={s['front']:s for s in summaries if s['model_id']==model}
        base=set(ss['core']['members'])
        for s in specs:
            if s['id']=='core' or len(s['fields'])<5: continue
            alt=set(ss[s['id']]['members']); eligible={m['method_id']+'/'+m['method_point_id'] for m in members if m['model_id']==model and m['front']==s['id']}; ref=base&eligible
            comparisons.append(dict(model_id=model,front=s['id'],added=sorted(alt-ref),removed=sorted(ref-alt),excluded_baseline=sorted(base-eligible),jaccard=len(ref&alt)/len(ref|alt) if ref|alt else None,complete=not(ss['core']['n_missing'] or ss[s['id']]['n_missing'])))
    write_json(out/'pareto_fronts.json',dict(policy=cfg['policy'],front_definitions=specs,directions=directions,fronts=summaries,sensitivity=comparisons))
    (out/'membership.svg').write_text(matrix_svg(rows,members,specs),encoding='utf-8')
    # Reuse the Stage-8.2 plotting geometry, highlighting membership without
    # connecting nondominated points into an unsupported continuous curve.
    import xml.etree.ElementTree as ET
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    ns='{http://www.w3.org/2000/svg}'
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    for spec in specs:
        if len(spec['fields'])!=2 or spec['near_zero_tvd']: continue
        x,y=spec['fields']
        rel=next((r for r in trade_cfg['relationships'] if (r['x'],r['y'])==(x,y)),None)
        if rel is None: raise ValueError('Missing plot definition '+spec['id'])
        svg=ET.fromstring(render(rows,{**rel,'trajectories':{}}))
        lookup={(m['model_id'],m['method_id']+'/'+m['method_point_id']):m['status'] for m in members if m['front']==spec['id']}
        for el in svg:
            title=el.find(ns+'title')
            if title is not None and el.tag in (ns+'circle',ns+'rect'):
                xx=float(el.get('cx') or el.get('x')); model=MODELS[int(xx>600)]
                ident=title.text.split(':',1)[0]; status=lookup[(model,ident)]
                title.text+=' | '+status
                if status=='nondominated': el.set('stroke','#111827');el.set('stroke-width','2.5')
                else: el.set('opacity','0.35')
            if el.tag==ns+'text' and el.text:
                if 'No Pareto membership.' in el.text: el.text='Black outline: nondominated; faded: dominated. Square: RRC fixed payload.'
                if 'dashed lines:' in el.text: el.text=el.text.split('; dashed lines:')[0]
        (figures/(spec['id']+'.svg')).write_bytes(ET.tostring(svg,encoding='utf-8')+b'\n')
    write_json(out/'manifest.json',dict(schema_version='stage8.pareto.manifest.v1',base_checkpoint='0c60c91',dataset_manifest_sha256=digest(root/DATA/'dataset_v2.0_manifest.json'),tradeoff_manifest_sha256=digest(trade/'manifest.json'),config_sha256=digest(root/SPEC),script_sha256=digest(root/'scripts/analyze_stage8_pareto.py'),output_sha256={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'},front_count=len(summaries),membership_rows=len(members),dominance_pairs=len(edges),inference_repeated=False))
    return summaries

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--verify',action='store_true'); a=p.parse_args(); root=a.root.resolve();out=root/OUT
    if a.verify:
        with TemporaryDirectory() as d:
            temp=Path(d);generate(root,temp)
            if {str(p.relative_to(temp)):digest(p) for p in temp.rglob('*') if p.is_file()}!={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}: raise ValueError('Pareto artifact mismatch')
    else: generate(root,out)
    print('Stage 8.3 Pareto '+('verified' if a.verify else 'built'))
if __name__=='__main__': main()
