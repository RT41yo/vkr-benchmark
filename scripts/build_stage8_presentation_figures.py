#!/usr/bin/env python3
"""Build Russian-labelled presentation views of frozen Stage 8 measurements."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('results/stage8/presentation')
POINTS = Path('results/stage8/tradeoffs/relationship_points.csv')
MEMBERSHIP = Path('results/stage8/pareto/pareto_membership.csv')
DOCS = Path('docs/stages/stage8')
MODELS = ('meta-llama/Llama-3.2-3B', 'Qwen/Qwen3-4B-Base')
FIGURES = ('distortion_detectability.svg', 'pareto_capacity_tvd.svg')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in ('model_id', 'method_id', 'method_point_id'))


def draw(rows, membership, pareto):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="490" viewBox="0 0 1200 490" role="img">',
             '<title>' + ('Ёмкость и искажение: Парето-фронт' if pareto else 'Искажение и обнаружимость') + '</title>',
             '<rect width="1200" height="490" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#1f2937">']

    def text(x, y, value, *, size=19, anchor='middle', color='#1f2937', extra=''):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" {extra}>{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color='#d7dce3', width=1, dash=''):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{d}/>')

    for i, model in enumerate(MODELS):
        panel = [r for r in rows if r['model_id'] == model]
        if len(panel) != 15 or len({key(r) for r in panel}) != 15:
            raise ValueError(f'Expected 15 distinct points for {model}')
        left = 87 + i*595
        right = left+470
        top, bottom = 55, 390
        xmin, xmax = (0, 6.35) if pareto else (-17, 0.25)
        ymin, ymax = (-17, 0.25) if pareto else (0.25, 1.03)
        def xx(v):
            v = v if pareto else math.log10(v)
            return left+(v-xmin)/(xmax-xmin)*(right-left)
        def yy(v):
            v = math.log10(v) if pareto else v
            return bottom-(v-ymin)/(ymax-ymin)*(bottom-top)
        text((left+right)/2, 28, model.split('/')[-1], size=23, extra='font-weight="bold"')
        x_ticks = [(n,str(n)) for n in range(7)] if pareto else [(10.**n, s) for n,s in [(-16,'10⁻¹⁶'),(-12,'10⁻¹²'),(-8,'10⁻⁸'),(-4,'10⁻⁴'),(0,'1')]]
        y_ticks = [(10.**n,s) for n,s in [(-16,'10⁻¹⁶'),(-12,'10⁻¹²'),(-8,'10⁻⁸'),(-4,'10⁻⁴'),(0,'1')]] if pareto else [(v,str(v).replace('.',',')) for v in (.3,.5,.7,.9,1.)]
        for v,s in x_ticks:
            p=xx(v); line(p,top,p,bottom); text(p,bottom+23,s,size=17)
        for v,s in y_ticks:
            p=yy(v); line(left,p,right,p, '#7b8795' if not pareto and v==.5 else '#d7dce3', 1.8 if not pareto and v==.5 else 1, '6 5' if not pareto and v==.5 else '')
            text(left-10,p+6,s,size=17,anchor='end')
        line(left,top,left,bottom,'#475569',1.5); line(left,bottom,right,bottom,'#475569',1.5)
        text((left+right)/2,440,'Ёмкость BPT, бит/токен' if pareto else 'TVD (логарифмическая шкала)',size=20)
        text(left-62,(top+bottom)/2,'TVD' if pareto else 'ROC-AUC',size=20,extra=f'transform="rotate(-90 {left-62} {(top+bottom)/2})"')
        # Draw muted points first so highlighted points remain visible.
        def priority(r):
            return int(membership[key(r)] == 'nondominated') if pareto else int(r['method_id']=='discop')
        for r in sorted(panel,key=lambda r:(priority(r),key(r))):
            a,b=float(r['x']),float(r['y']); x,y=xx(a),yy(b)
            if not (left <= x <= right and top <= y <= bottom):
                raise ValueError(f'Point outside fixed plotting range: {r}')
            selected=bool(priority(r)); is_rrc=r['method_id']=='rrc'
            color=('#0072b2' if selected else '#a7b2c0') if pareto else ('#b45309' if selected else '#2465a6')
            stroke='#111827' if pareto and selected else color
            attrs=' '.join(f'data-{name}={quoteattr(r[field])}' for name,field in [('model','model_id'),('method','method_id'),('point','method_point_id'),('x','x'),('y','y'),('ci-lower','ci_lower'),('ci-upper','ci_upper')])
            status=membership[key(r)] if pareto else 'not-applicable'
            parts.append(f'<g {attrs} data-status="{status}"><title>{escape(r["method_id"]+" / "+r["method_point_id"]+": "+r["x"]+"; "+r["y"])}</title>')
            if not pareto:
                lo,hi=float(r['ci_lower']),float(r['ci_upper'])
                if not 0 <= lo <= b <= hi <= 1:
                    raise ValueError('Invalid confidence interval')
                line(x,yy(lo),x,yy(hi),color,2); line(x-4,yy(lo),x+4,yy(lo),color,2); line(x-4,yy(hi),x+4,yy(hi),color,2)
            w=3 if pareto and selected else 1
            if is_rrc:
                parts.append(f'<rect x="{x-6:.2f}" y="{y-6:.2f}" width="12" height="12" fill="{color}" stroke="{stroke}" stroke-width="{w}"/>')
            else:
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{7 if selected else 5.5}" fill="{color}" stroke="{stroke}" stroke-width="{w}"/>')
            parts.append('</g>')
            if pareto and selected:
                name={'bins':'Bins/b6','rrc':'RRC','huffman':'Huffman/e8'}[r['method_id']]
                if r['method_id']=='bins': text(x-10,y+27,name,size=18,anchor='end')
                elif is_rrc: text(x+12,y-12,name,size=18,anchor='start')
                else: text(x+10,y+34,name,size=18,anchor='start')
            if not pareto and selected:
                text(x+12,y+25,'Discop',size=18,anchor='start',color=color)
        if pareto:
            n=sum(membership[key(r)]=='nondominated' for r in panel)
            text(right, 382, f'{n} из 15',size=19,anchor='end',color='#0072b2')
    text(600,474,'Чёрная обводка — фронт; остальные точки доминируемы. Квадрат — RRC.' if pareto else 'Вертикальные отрезки — 95 % доверительные интервалы. Пунктир — уровень 0,5.',size=19)
    parts.append('</g></svg>\n')
    return '\n'.join(parts)


def generate(root, out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    all_rows=read_csv(root/POINTS)
    members=[r for r in read_csv(root/MEMBERSHIP) if r['front']=='capacity_tvd']
    membership={key(r):r['status'] for r in members}
    if len(members)!=30 or len(membership)!=30 or set(membership.values())!={'nondominated','dominated'}:
        raise ValueError('Incomplete Pareto input')
    for relation, name, pareto in [('tvd_roberta_auc',FIGURES[0],False),('capacity_tvd',FIGURES[1],True)]:
        rows=[r for r in all_rows if r['relationship']==relation]
        if len(rows)!=30 or set(map(key,rows))!=set(membership):
            raise ValueError('Relationship input identity mismatch')
        (out/'figures'/name).write_text(draw(rows,membership,pareto),encoding='utf-8')
    inputs=[POINTS,MEMBERSHIP,Path('results/stage8/rq_synthesis/manifest.json'),Path('results/stage8/rq_synthesis/rq_evidence_matrix.csv'),Path('scripts/build_stage8_presentation_figures.py'), DOCS/'stage8_final_report.md',DOCS/'stage_8.typ']
    manifest={'schema_version':'stage8.presentation.v1','purpose':'Russian-labelled presentation views, no new metrics or selection','input_sha256':{str(p):digest(root/p) for p in inputs},'output_sha256':{f'figures/{n}':digest(out/'figures'/n) for n in FIGURES},'points_per_figure':30,'ci_policy':'Original 95% article-cluster bootstrap intervals, unchanged','membership_policy':'Original capacity_tvd membership, unchanged'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')


def snapshot(path):
    return {str(p.relative_to(path)):p.read_bytes() for p in path.rglob('*') if p.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        with TemporaryDirectory() as tmp:
            dest=Path(tmp); generate(ROOT,dest)
            if snapshot(dest)!=snapshot(ROOT/OUT):
                raise SystemExit('Stage 8.6 presentation figures verification failed')
        print('Stage 8.6 presentation figures verified')
    else:
        generate(ROOT,ROOT/OUT)
        print('Stage 8.6 presentation figures built')


if __name__=='__main__':
    main()
