"""Deterministic presentation views from frozen aggregate tables (stdlib only)."""
import csv
import json
import math
from xml.sax.saxutils import escape
from analyze_stage8_tradeoffs import ranks

BASE='results/stage8/'
INPUTS=[BASE+'operating_points_v2.csv',BASE+'pareto/pareto_membership.csv',BASE+'tradeoffs/relationships.csv',BASE+'cross_model/metric_stability.csv','results/stage7/analysis/tokenization_analysis.json','results/stage7/analysis/ac_precision_analysis.json','results/stage7/figures/rrc_interval_width_diagnostic.svg']
NAMES=('defense_rank_stability','defense_correlations','defense_pareto_ppl','defense_pareto_exact','defense_parallel','defense_tokenization','defense_ac_precision')
COLORS=dict(adg='#009e73',arithmetic_coding='#9467bd',bins='#777777',dairstega='#d55e00',discop='#cc79a7',huffman='#0072b2',rrc='#b8860b')
LABELS=dict(adg='ADG',arithmetic_coding='AC',bins='Bins',dairstega='DAIRstega',discop='Discop',huffman='Huffman',rrc='RRC')
MODELS=('meta-llama/Llama-3.2-3B','Qwen/Qwen3-4B-Base')

def generate_extra(root,out):
    def read(p):
        with (root/p).open() as f: return list(csv.DictReader(f))
    rows,mem,rel,stable=map(read,INPUTS[:4])
    token=json.loads((root/INPUTS[4]).read_text())['overall']['token_decode_cross_tab']
    ac=json.loads((root/INPUTS[5]).read_text())['summary']
    def start():
        return ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="440" viewBox="0 0 1200 440"><rect width="1200" height="440" fill="white"/><g font-family="DejaVu Sans, sans-serif" font-size="18" fill="#253447">']
    def text(x,y,s,anchor='middle',size=18):
        p.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}">{escape(str(s))}</text>')
    def line(x,y,a,b,c='#d1d5db',w=1):
        p.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{c}" stroke-width="{w}"/>')
    def rect(x,y,w,h,c):
        p.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>')
    def poly(coords,c,w=2,dash=False):
        points=' '.join(f'{x:.2f},{y:.2f}' for x,y in coords)
        p.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="{w}"'+(' stroke-dasharray="8 5"' if dash else '')+'/>')
    def save(name):
        (out/(name+'.svg')).write_text('\n'.join(p+['</g></svg>\n']),encoding='utf-8')
    def panel(model,i):
        text(325+590*i,28,model.split('/')[-1],size=23)
        return [r for r in rows if r['model_id']==model]
    def legend():
        for i,(m,c) in enumerate(COLORS.items()):
            x=55+i*165; line(x,414,x+24,414,c,4); text(x+30,420,LABELS[m],'start',16)
    def key(r): return tuple(r[k] for k in ('model_id','method_id','method_point_id'))
    fields=['bits_per_token_median','tvd_mean_median','ppl_raw_lm_median','exact_roundtrip_rate','encode_ms_per_token_median']
    p=start()
    for i,model in enumerate(MODELS):
        rr=panel(model,i); xs=[85+590*i+j*115 for j in range(5)]
        yy=lambda v: 365-(v-1)*21
        for v in (1,5,10,15):
            line(xs[0],yy(v),xs[-1],yy(v)); text(xs[0]-12,yy(v)+5,v,'end')
        for x,label in zip(xs,['BPT','TVD','PPL','Точное восст.','Время встра.']):
            line(x,yy(1),x,yy(15)); text(x,390,label,size=15)
        rranks=[ranks([float(r[f])*(1 if j in (0,3) else -1) for r in rr]) for j,f in enumerate(fields)]
        highlighted=lambda r: i==1 and (r['method_point_id'] in ('e4','a32-b05-k100'))
        for k in sorted(range(len(rr)),key=lambda k:highlighted(rr[k])):
            r=rr[k]; poly([(x,yy(rranks[j][k])) for j,x in enumerate(xs)],COLORS[r['method_id']],4 if highlighted(r) else 1.5,highlighted(r) and r['method_id']=='dairstega')
        text(325+590*i,55,f'{15-i}/15 недоминируемых',size=17)
    legend(); save('defense_parallel')
    for name,front,field,log in [('defense_pareto_ppl','capacity_ppl',fields[2],True),('defense_pareto_exact','capacity_exact',fields[3],False)]:
        p=start(); status={key(r):r['status'] for r in mem if r['front']==front}
        vals=[float(r[field]) for r in rows]; lo,hi=(math.log10(min(vals)),math.log10(max(vals))) if log else (0,1)
        for i,model in enumerate(MODELS):
            rr=panel(model,i); left=90+590*i; xx=lambda v:left+v/6.3*465; yy=lambda v:350-((math.log10(v) if log else v)-lo)/(hi-lo)*290
            for j in range(6):
                v=lo+(hi-lo)*j/5; y=350-j*58; line(left,y,left+465,y); text(left-10,y+5,f'{10**v:.1f}' if log else f'{v:.1f}','end',15)
            for j in range(7): line(xx(j),60,xx(j),350); text(xx(j),375,j,size=15)
            coords=lambda r:(xx(float(r[fields[0]])),yy(float(r[field])))
            selected=[r for r in rr if status[key(r)]=='nondominated']; poly(sorted(map(coords,selected)),'#0072b2',2,True)
            for r in rr:
                x,y=coords(r); sel=r in selected; p.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{COLORS[r["method_id"]]}" stroke="{"#111827" if sel else "white"}" stroke-width="{2.5 if sel else 1}"/>')
            text(left+230,400,'BPT, бит/токен'); text(left+465,55,f'{len(selected)}/15','end'); text(left,48,'PPL (лог.)' if log else 'Доля точного восстановления','start',15)
        legend(); save(name)
    p=start(); wanted=[fields[0],fields[1],fields[2],fields[3],fields[4],'decode_ms_per_token_median','kl_stego_to_ref_mean_bits_median','roberta_e4_roc_auc']; labels=['BPT','TVD','PPL','Точное восстановление','Время встраивания','Время извлечения','Обратная KL','ROC-AUC']
    for i,(f,label) in enumerate(zip(wanted,labels)):
        r=next(r for r in stable if r['metric']==f and r['scope']=='all' and r['variant']=='primary'); v=float(r['spearman']); y=25+i*49; text(300,y+20,label,'end'); rect(320,y,780*v,28,'#2465a6'); text(330+780*v,y+20,f'{v:.3f}','start')
    save('defense_rank_stability')
    p=start(); relations=['capacity_tvd','capacity_reverse_kl','capacity_ppl','capacity_roberta_auc','capacity_exact_roundtrip_rate','capacity_encode_ms_per_token']; labels=['TVD','Обратная KL','PPL','ROC-AUC','Точное восстановление','Время встраивания']
    for i,model in enumerate(MODELS): text(570+i*270,35,model.split('/')[-1],size=20)
    for j,(rname,label) in enumerate(zip(relations,labels)):
        y=60+j*58; text(390,y+30,'BPT — '+label,'end')
        for i,model in enumerate(MODELS):
            r=next(r for r in rel if r['relationship']==rname and r['model_id']==model and r['scope']=='all' and r['variant']=='raw'); v=float(r['spearman']); x=450+i*270; rect(x,y,240,48,'#dbeafe' if v>=0 else '#ffedd5'); text(x+120,y+30,f'{v:+.3f}',size=22)
    save('defense_correlations')
    p=start()
    for i,(k,label) in enumerate([('exact_tokens','Токены совпали'),('mismatched_tokens','Токены не совпали')]):
        r=token[k]; y=80+i*170; text(100,y-15,f'{label}: {r["n"]}','start',23); x=100
        for field,c in [('exact','#009e73'),('soft_failure','#e69f00'),('hard_failure','#d55e00')]:
            w=1000*r[field]/r['n']; rect(x,y,w,45,c); x+=w
        text(600,y+80,f'Точно: {r["exact"]}     Ошибки извлечения: {r["soft_failure"]}     Отказы: {r["hard_failure"]}',size=22)
    save('defense_tokenization')
    p=start()
    for i,model in enumerate(MODELS):
        panel(model,i); left=100+i*590; xx=lambda v:left+(v-16)/32*420; yy=lambda v:350-v/.025*290
        for v in (0,.005,.01,.015,.02,.025): line(left,yy(v),left+420,yy(v)); text(left-10,yy(v)+5,f'{v:.3f}','end',15)
        rr=sorted([r for r in ac if r['model_id']==model],key=lambda r:r['precision']); coords=[(xx(r['precision']),yy(r['metrics']['tvd_mean']['median'])) for r in rr]; poly(coords,'#2465a6',3)
        for r,(x,y) in zip(rr,coords): text(x,375,r['precision']); text(x,y-12,f'{r["metrics"]["tvd_mean"]["median"]:.5f}'); p.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#2465a6"/>')
        text(left+210,405,'Точность, бит'); text(left,48,'Медиана TVD','start',16)
    save('defense_ac_precision')
