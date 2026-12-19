#!/usr/bin/env python3
"""Deterministic descriptive Stage-8.2 analysis; no inference or Pareto selection."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import html
import itertools
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('results/stage8')
OUT = DATA / 'tradeoffs'
SPEC = Path('configs/stage8/tradeoffs.json')
KEY = ('model_id', 'method_id', 'method_point_id')
MODELS = ('meta-llama/Llama-3.2-3B', 'Qwen/Qwen3-4B-Base')
COLORS = dict(zip(('adg','arithmetic_coding','bins','dairstega','discop','huffman','rrc'),
                  ('#0072b2','#d55e00','#cc79a7','#009e73','#56b4e9','#e69f00','#555555')))
LABELS = {'adg':'ADG','arithmetic_coding':'AC','bins':'Bins','dairstega':'DAIR','discop':'Discop','huffman':'Huffman','rrc':'RRC'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def number(s):
    if s == '' or s is None:
        return None
    n = float(s)
    if math.isnan(n) or n == -math.inf:
        raise ValueError(f'Invalid number: {s}')
    return n


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    for _, group in itertools.groupby(enumerate(order), key=lambda p: values[p[1]]):
        g = list(group)
        rank = (g[0][0]+g[-1][0])/2+1
        for _, i in g:
            result[i] = rank
    return result


def coefficients(pairs):
    """Average ranks and Kendall tau-b; None for undefined (incl. constant axes)."""
    n = len(pairs)
    if n < 3:
        return {'n': n, 'spearman': None, 'kendall_tau_b': None, 'status': 'fewer_than_3'}
    xs, ys = map(list, zip(*pairs))
    a, b = ranks(xs), ranks(ys)
    ma, mb = mean(a), mean(b)
    da, db = [x-ma for x in a], [y-mb for y in b]
    denom = math.sqrt(sum(x*x for x in da)*sum(y*y for y in db))
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(n), 2):
        sx = (xs[i]>xs[j])-(xs[i]<xs[j]); sy = (ys[i]>ys[j])-(ys[i]<ys[j])
        if sx*sy == 1: c += 1
        elif sx*sy == -1: d += 1
        elif sx == 0 and sy: tx += 1
        elif sy == 0 and sx: ty += 1
    td = math.sqrt((c+d+tx)*(c+d+ty))
    return {'n': n, 'spearman': sum(x*y for x,y in zip(da,db))/denom if denom else None,
            'kendall_tau_b': (c-d)/td if td else None, 'status':'ok' if denom and td else 'constant_axis'}


def load(root):
    manifest = read_json(root/DATA/'dataset_v2.0_manifest.json')
    for name, expected in manifest['output_sha256'].items():
        if digest(root/DATA/name) != expected: raise ValueError(f'Dataset hash mismatch: {name}')
    for name, expected in manifest['input_sha256'].items():
        if digest(root/name) != expected: raise ValueError(f'Frozen input hash mismatch: {name}')
    if digest(root/'configs/stage8/multicriteria_analysis.json') != manifest['contract_sha256']:
        raise ValueError('Contract hash mismatch')
    with (root/DATA/'operating_points_v2.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    config = read_json(root/SPEC)
    registry = read_json(root/DATA/'metric_registry_v2.json')
    keys = [tuple(r[k] for k in KEY) for r in rows]
    if len(keys)!=30 or len(set(keys))!=30 or set(r['model_id'] for r in rows)!=set(MODELS):
        raise ValueError('Expected 30 unique points on two models')
    identities = [set((r['method_id'],r['method_point_id']) for r in rows if r['model_id']==m) for m in MODELS]
    if len(identities[0])!=15 or identities[0]!=identities[1]: raise ValueError('Point coverage mismatch')
    for rel in config['relationships']:
        for field in (rel['x'],rel['y'],config['aggregation_sensitivity'].get(rel['x'],rel['x']),config['aggregation_sensitivity'].get(rel['y'],rel['y'])):
            if field not in registry and field not in config['derived_fields']: raise ValueError(field)
    for row in rows:
        for field, numerator in [('hard_failure_rate','n_hard_failure'),('soft_failure_rate','n_soft_roundtrip_failure')]:
            row[field] = str(int(row[numerator])/int(row['n_total']))
    return rows, config, registry


def analyze(rows, cfg):
    result = []
    for rel in cfg['relationships']:
        for model in MODELS:
            rr = [r for r in rows if r['model_id']==model]
            scopes = [('all',rr),('streaming_only',[r for r in rr if r['method_id']!='rrc'])]
            scopes += [('method:'+m,[r for r in rr if r['method_id']==m]) for m in COLORS if sum(r['method_id']==m for r in rr)>=3]
            for scope, selected in scopes:
                values = [(number(r[rel['x']]),number(r[rel['y']])) for r in selected]
                pairs = [(x,y) for x,y in values if x is not None and y is not None]
                inf = sum(not math.isfinite(x) or not math.isfinite(y) for x,y in pairs)
                if inf and rel['y'] != 'kl_ref_to_stego_full_mean_bits': raise ValueError('Unexpected infinity')
                variants = [('raw_extended_order' if rel['y']=='kl_ref_to_stego_full_mean_bits' else 'raw',pairs)]
                if rel['y']=='tvd_mean_median' or rel['x']=='tvd_mean_median':
                    variants.append(('tvd_near_zero_tied',[(0. if rel['x']=='tvd_mean_median' and x<=1e-9 else x,0. if rel['y']=='tvd_mean_median' and y<=1e-9 else y) for x,y in pairs]))
                for variant,p in variants:
                    result.append({'relationship':rel['id'],'model_id':model,'scope':scope,'variant':variant,'x':rel['x'],'y':rel['y'],
                                   'n_expected':len(selected),'n_missing':len(selected)-len(p),'n_infinite':inf,**coefficients(p)})
                # Compare mean and median aggregation without replacing the primary estimand.
                mx=cfg['aggregation_sensitivity'].get(rel['x'],rel['x'])
                my=cfg['aggregation_sensitivity'].get(rel['y'],rel['y'])
                if (mx,my)!=(rel['x'],rel['y']) and scope in ('all','streaming_only'):
                    alt=[(number(r[mx]),number(r[my])) for r in selected]
                    p=[(x,y) for x,y in alt if x is not None and y is not None]
                    result.append({'relationship':rel['id'],'model_id':model,'scope':scope,'variant':'alternate_aggregation','x':mx,'y':my,
                                   'n_expected':len(selected),'n_missing':len(selected)-len(p),'n_infinite':sum(not math.isfinite(x) or not math.isfinite(y) for x,y in p),**coefficients(p)})
    return result


def esc(s): return html.escape(str(s),quote=True)


def text(x,y,s,size=13,anchor='start',color='#18212f',weight='normal'):
    return f'<text x="{x:.2f}" y="{y:.2f}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{esc(s)}</text>'


def line(x,y,x2,y2,color='#d6dbe2',width=1,dash=''):
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>'


def transform(v, scale):
    if scale=='log10':
        if v<=0: raise ValueError('Nonpositive log value; explicit policy required')
        return math.log10(v)
    return v


def bounds(vals, scale, fixed=None):
    if fixed is not None: return tuple(fixed)
    v = [transform(x,scale) for x in vals if math.isfinite(x)]
    lo, hi = min(v),max(v)
    pad = (hi-lo)*.08 or max(abs(lo)*.08,.1)
    if scale=='log10': return math.floor(lo),math.ceil(hi) if hi!=lo else math.ceil(hi)+1
    return lo-pad,hi+pad


def ticks(lo,hi,scale):
    if scale=='log10':
        step=max(1,math.ceil((hi-lo)/6)); return [(v,f'1e{v}') for v in range(math.ceil(lo),math.floor(hi)+1,step)]
    return [(lo+(hi-lo)*i/5,f'{lo+(hi-lo)*i/5:.3g}') for i in range(6)]


def render(rows, rel):
    # Shared axes across the two panels for descriptive comparison, not pooled statistics.
    identities = sorted({(r['method_id'],r['method_point_id']) for r in rows})
    ids = {k:i+1 for i,k in enumerate(identities)}
    data = [(r,number(r[rel['x']]),number(r[rel['y']])) for r in rows]
    complete = [(r,x,y) for r,x,y in data if x is not None and y is not None]
    sx,sy=rel.get('xscale','linear'),rel.get('yscale','linear')
    xl,xh=bounds([x for r,x,y in complete],sx,rel.get('xlim'))
    yl,yh=bounds([y for r,x,y in complete],sy,rel.get('ylim'))
    has_inf=any(y==math.inf for r,x,y in complete)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="780" viewBox="0 0 1200 780" role="img">', '<rect width="1200" height="780" fill="white"/>',text(600,32,rel['title'],23,'middle',weight='bold'),text(600,54,'Frozen Stage 6–7 | point estimates; each panel = 15 operating points',13,'middle')]
    for idx,model in enumerate(MODELS):
        left=90+idx*590; right=left+470; top=118+(40 if has_inf else 0); bottom=505
        xp=lambda v:left+(transform(v,sx)-xl)/(xh-xl)*(right-left)
        yp=lambda v:top-38 if v==math.inf else bottom-(transform(v,sy)-yl)/(yh-yl)*(bottom-top)
        parts.append(text((left+right)/2,85,model.split('/')[-1],18,'middle',weight='bold'))
        for v,label in ticks(xl,xh,sx):
            xx=left+(v-xl)/(xh-xl)*(right-left); parts.extend([line(xx,top,xx,bottom),text(xx,bottom+21,label,11,'middle')])
        for v,label in ticks(yl,yh,sy):
            yy=bottom-(v-yl)/(yh-yl)*(bottom-top);parts.extend([line(left,yy,right,yy),text(left-8,yy+4,label,11,'end')])
        parts.extend([line(left,top,left,bottom,'#18212f'),line(left,bottom,right,bottom,'#18212f'),text((left+right)/2,bottom+46,rel['xlabel'],13,'middle')])
        parts.append(f'<g transform="translate({left-63} {(top+bottom)/2}) rotate(-90)">'+text(0,0,rel['ylabel'],13,'middle')+'</g>')
        if has_inf:
            parts.extend([line(left,top-38,right,top-38,'#555555',1,'4 4'),text(left-8,top-34,'+∞',13,'end'),text((left+right)/2,top+24,'+∞ is outside the finite axis',11,'middle')])
        if 'ci' in rel:
            parts.append(line(left,yp(.5),right,yp(.5),'#64748b',1.5,'5 4'))
        panel=[(r,x,y) for r,x,y in complete if r['model_id']==model]
        # Connect only configured within-method sequences, never across methods; DAIR changes multiple parameters.
        for method,order in rel.get('trajectories',{}).items():
            bypoint={r['method_point_id']:(x,y) for r,x,y in panel if r['method_id']==method}
            for a,b in zip(order,order[1:]):
                if a in bypoint and b in bypoint:
                    x,y=bypoint[a]; x2,y2=bypoint[b]; parts.append(line(xp(x),yp(y),xp(x2),yp(y2),COLORS[method],1.3,'4 3'))
        occupied=[]
        for r,x,y in panel:
            xx,yy=xp(x),yp(y); c=COLORS[r['method_id']]; ident=(r['method_id'],r['method_point_id']); num=ids[ident]
            if 'ci' in rel:
                lo,hi=(number(r[k]) for k in rel['ci']);
                if lo is None or hi is None or not 0<=lo<=y<=hi<=1: raise ValueError('Invalid AUC CI')
                parts.extend([line(xx,yp(lo),xx,yp(hi),c,1.3),line(xx-4,yp(lo),xx+4,yp(lo),c),line(xx-4,yp(hi),xx+4,yp(hi),c)])
            title=esc(f'{ident[0]}/{ident[1]}: x={x}, y={y}')
            if r['method_id']=='rrc':
                parts.append(f'<rect x="{xx-5:.2f}" y="{yy-5:.2f}" width="10" height="10" fill="{c}" stroke="white"><title>{title}</title></rect>')
            else: parts.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="5" fill="{c}" stroke="white"><title>{title}</title></circle>')
            candidates=[(xx+dx,yy+dy) for dx,dy in [(10,-7),(-10,-7),(10,17),(-10,17),(0,-22),(0,30),(25,-15),(-25,-15),(25,23),(-25,23),(0,-37),(0,42)]]
            lx,ly=next(((a,b) for a,b in candidates if left+8<=a<=right-8 and top-58<=b<=bottom+10 and all(abs(a-u)>18 or abs(b-v)>15 for u,v in occupied)),candidates[0]); occupied.append((lx,ly))
            parts.extend([line(xx,yy,lx,ly-4,c,.7),text(lx,ly,num,11,'middle',c,'bold')])
        missing=15-len(panel)
        parts.append(text((left+right)/2,573,f'{len(panel)}/15 shown; missing={missing}; dashed lines: within-method configurations',11,'middle'))
    for i,(m,p) in enumerate(identities):
        x=24+(i%3)*397;y=604+(i//3)*25
        parts.append(text(x,y,f'{i+1:02d}  {LABELS[m]} / {p}',12,color=COLORS[m],weight='bold'))
    parts.append(text(600,746,'Square: RRC fixed payload / variable length. Other points: fixed carrier length. No Pareto membership.',12,'middle'))
    parts.append(text(600,765,rel.get('note','Correlations are descriptive, not causal.'),11,'middle'))
    parts.append('</svg>')
    return ('\n'.join(parts)+'\n').encode('utf-8')


def generate(root,out):
    rows,cfg,registry=load(root)
    results=analyze(rows,cfg)
    out.mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    with (out/'relationships.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n'); w.writeheader();w.writerows(results)
    # All actual plotted values and CIs, not transformed or rounded.
    points=[]
    for rel in cfg['relationships']:
        for r in rows:
            points.append({'relationship':rel['id'],**{k:r[k] for k in KEY},'x':r[rel['x']],'y':r[rel['y']],
                           'ci_lower':r[rel['ci'][0]] if 'ci' in rel else '', 'ci_upper':r[rel['ci'][1]] if 'ci' in rel else ''})
        plot_rel={**rel,'trajectories':cfg['trajectories']}
        (out/'figures'/f"{rel['id']}.svg").write_bytes(render(rows,plot_rel))
    with (out/'relationship_points.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]),lineterminator='\n');w.writeheader();w.writerows(points)
    write_json(out/'relationships.json',{'schema_version':'stage8.tradeoffs.v1','relationships':cfg['relationships'],'correlations':results,'policy':cfg['policy']})
    outputs={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    write_json(out/'manifest.json',{'schema_version':'stage8.tradeoffs.manifest.v1','base_checkpoint':'fbed8e4','dataset_manifest_sha256':digest(root/DATA/'dataset_v2.0_manifest.json'),'config_sha256':digest(root/SPEC),'script_sha256':digest(root/'scripts/analyze_stage8_tradeoffs.py'),'output_sha256':outputs,'point_count':len(rows),'relationship_count':len(cfg['relationships']),'correlation_rows':len(results),'pareto_computed':False,'inference_repeated':False})
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--verify',action='store_true'); a=p.parse_args(); root=a.root.resolve(); out=root/OUT
    if a.verify:
        with TemporaryDirectory() as d:
            temp=Path(d); generate(root,temp)
            actual={str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()}
            expected={str(f.relative_to(temp)):digest(f) for f in temp.rglob('*') if f.is_file()}
            if actual!=expected: raise ValueError('Trade-off artifact mismatch')
    else: generate(root,out)
    print('Stage 8.2 trade-offs '+('verified' if a.verify else 'built'))


if __name__=='__main__': main()
