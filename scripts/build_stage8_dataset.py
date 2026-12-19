#!/usr/bin/env python3
"""Build the portable Stage-8 dataset without modifying frozen inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from analyze_stage6_main import load_stage6_runs, SWEEP_SOURCES, _stats
from audit_stage8_inputs import audit, require

CONTRACT = 'configs/stage8/multicriteria_analysis.json'
JOIN = 'results/stage7/analysis/stage6_stage7_operating_points.csv'
TOKEN = 'results/stage7/analysis/tokenization_runs.csv'
SUMMARY = 'results/stage6/stage6_operating_point_summary.json'
MANIFEST = 'results/stage6/dataset_v1.0_manifest.json'
REPORT = 'results/stage7/final_evaluation_report.json'
OUTPUT = 'results/stage8'
KEY = ('model_id', 'method_id', 'method_point_id')
THROUGHPUT = ('payload_bits_per_second_encode', 'payload_bits_per_second_decode')
DIAGNOSTICS = ('results/stage7/analysis/ac_precision_analysis.json',
               'results/stage7/analysis/ac_precision_runs.csv',
               'results/stage7/analysis/rrc_precision_margin_analysis.json',
               'results/stage7/analysis/rrc_precision_margin_runs.csv',
               'results/stage7/analysis/rrc_numerical_llama-3.2-3b.json',
               'results/stage7/analysis/rrc_numerical_qwen3-4b-base.json',
               'results/stage7/rrc_nontermination_replay.json',
               'results/stage7/analysis/rrc_unmatched_length.json',
               'results/stage7/analysis/tokenization_analysis.json', TOKEN,
               'results/stage7/quality_controls_report.json')


def read_json(root, path):
    return json.loads((root / path).read_text(encoding='utf-8'))


def read_csv(root, path):
    with (root / path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in KEY)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def throughput(bpt, sender, receiver, encode_ms, decode_ms):
    """Reconstruct integer payload and total times from per-run measurements."""
    require(sender > 0 and receiver > 0 and all(math.isfinite(x) and x > 0
            for x in (encode_ms, decode_ms)), 'invalid timing/token denominator')
    require(math.isfinite(bpt) and bpt >= 0, 'invalid BPT')
    payload = round(bpt * sender)
    require(math.isclose(bpt, payload / sender, rel_tol=0, abs_tol=1e-12), 'noninteger payload')
    return payload, payload * 1000 / (encode_ms * sender), payload * 1000 / (decode_ms * receiver)


def build(root):
    audit(root)
    cfg = read_json(root, CONTRACT)
    manifest = read_json(root, MANIFEST)
    models = {k:v['model_id'] for k,v in manifest['inputs']['models'].items()}
    points = {(x['method_id'],x['method_point_id']):x for x in manifest['operating_points']}
    summaries = {(models[x['model']], x['method_id'], x['method_point_id']):x
                 for x in read_json(root, SUMMARY)}
    detector = {key(x):x for x in read_json(root, REPORT)['results']
                if x['scope']=='operating_point' and x['detector']=='roberta_e4'}
    token_rows = read_csv(root, TOKEN)
    tokens = {x['run_id']:x for x in token_rows}
    runs = load_stage6_runs(root)
    require(len(tokens)==len(token_rows)==len(runs)==1800 and set(tokens)=={x['run_id'] for x in runs}, 'token join coverage')
    grouped = defaultdict(list)
    run_rows = []
    sources = {(s.model_label,s.family):s.relative_path for s in SWEEP_SOURCES}
    for r in runs:
        t = tokens[r['run_id']]
        k = (models[r['model']],r['method_id'],r['method_point_id'])
        require(key(t)==k and all(t[c]==r[c] for c in ('prompt_id','replicate_id','status')), 'run identity mismatch')
        sender,receiver = int(t['sender_tokens']),int(t['receiver_tokens'])
        row = dict(zip(KEY,k)) | {c:r[c] for c in ('run_id','prompt_id','replicate_id','status','secret_id')}
        row |= {c:t[c] for c in ('article_id','decode_outcome','token_roundtrip_exact','sender_tokens','receiver_tokens')}
        row |= {'source_log':sources[r['model'],r['family']], 'source_line':r['_line_number']}
        for c in summaries[k]['metrics']:
            row[c] = r.get(c) if r['status']=='ok' else None
        row['kl_ref_to_stego_mean_bits'] = r.get('kl_ref_to_stego_mean_bits') if r['status']=='ok' else None
        row['roundtrip_exact'] = r['roundtrip_exact'] if r['status']=='ok' else None
        row.update(dict.fromkeys(('payload_bits',*THROUGHPUT)))
        if r['status']=='ok':
            require(sender==r['carrier_tokens'], 'sender count mismatch')
            require(t['secret_roundtrip_exact']==str(r['roundtrip_exact']) and float(t['ber'])==r['ber'], 'reliability mismatch')
            payload,enc,dec = throughput(r['bits_per_token'],sender,receiver,r['encode_ms_per_token'],r['decode_ms_per_token'])
            row.update(zip(('payload_bits',*THROUGHPUT),(payload,enc,dec)))
        grouped[k].append(row)
        run_rows.append(row)
    registry = dict(cfg['metric_registry'])
    def register(name, source, unit, definition, denominator, direction='none', aggregation='identity'):
        registry[name] = dict(source=source, unit=unit, definition=definition, denominator=denominator,
                              direction=direction, aggregation=aggregation, role='derived_or_provenance',
                              cross_lm='within LM primary; paired identity comparison descriptive only',
                              missing='empty means unavailable; never zero-fill')
    outputs=[]
    for original in read_csv(root, JOIN):
        k=key(original); s=summaries[k]; d=detector[k]; p=points[k[1:]]; rr=grouped[k]
        row=dict(original)
        row.update(method_params_json=json.dumps(p['params'],sort_keys=True,separators=(',',':')),
                   termination_json=json.dumps(p['termination'],sort_keys=True,separators=(',',':')),
                   model_revision=manifest['inputs']['models'][original['model']]['revision'],
                   detector_pair_count=d['pair_count'], detector_record_count=d['record_count'],
                   detector_article_group_count=d['article_group_count'])
        for name in ('method_params_json','termination_json','model_revision'):
            register(name,MANIFEST,'identifier',name,'not applicable')
        for name in ('pair_count','record_count','article_group_count'):
            register('detector_'+name,REPORT,'count',name,'frozen pointwise test')
        for m, stats in s['metrics'].items():
            for field in ('n','min','max','stdev'):
                name=f'{m}_{field}'
                row[name]=stats[field]
                unit=next((v['unit'] for c,v in cfg['metric_registry'].items() if c.startswith(m+'_') and ('mean' in c or 'median' in c)), 'count')
                register(name,SUMMARY,'count' if field=='n' else unit,f'{field} of {m}', 'finite available status=ok runs',aggregation=field)
        fwd=s['kl_ref_to_stego_finite']; inf=s['kl_ref_to_stego_infinite_runs']; n=fwd['n']+inf
        for field in ('n','min','max','stdev'):
            name=f'kl_ref_to_stego_finite_{field}'
            row[name]=fwd[field]; register(name,SUMMARY,'count' if field=='n' else 'bits/token',f'{field} of finite forward KL','finite status=ok runs',aggregation=field)
        row['kl_ref_to_stego_full_mean_bits']='inf' if inf else fwd['mean']
        row['kl_ref_to_stego_full_n']=n
        row['kl_ref_to_stego_full_status']='positive_infinity' if inf else ('finite' if n else 'unavailable')
        register('kl_ref_to_stego_full_mean_bits',SUMMARY,'bits/token','extended-real mean including positive infinity','available status=ok forward KL runs','min','mean')
        register('kl_ref_to_stego_full_n',SUMMARY,'count','finite plus positive-infinite forward KL runs','status=ok runs')
        register('kl_ref_to_stego_full_status',SUMMARY,'identifier','finite, positive_infinity or unavailable','not applicable')
        row['auc_distance_to_chance']=abs(float(original['roberta_e4_roc_auc'])-.5)
        register('auc_distance_to_chance',JOIN,'dimensionless','abs(raw RoBERTa ROC-AUC - 0.5); sensitivity only','pointwise frozen test','min')
        for m in THROUGHPUT:
            stats=_stats([x[m] for x in rr if x[m] is not None])
            require(stats['n']==s['n_ok'], 'throughput coverage')
            for field,value in stats.items():
                name=f'{m}_{field}'; row[name]=value
                register(name,[x.relative_path for x in SWEEP_SOURCES]+[TOKEN],'count' if field=='n' else 'bit/s',
                         f'{field} of per-run embedded payload / measured {m.rsplit("_",1)[-1]} seconds; sender/receiver counts respectively',
                         'status=ok, including soft failures; not delivered payload','max' if field in ('mean','median') else 'none',field)
        outputs.append(row)
    require(len(outputs)==30 and len(grouped)==30 and len(run_rows)==1800,'dataset coverage')
    require(set(registry)==set(outputs[0]),'output registry coverage')
    return sorted(outputs,key=key),sorted(run_rows,key=lambda r:r['run_id']),registry,cfg


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def generate(root, out):
    rows,runs,registry,cfg=build(root)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'operating_points_v2.csv',rows)
    write_csv(out/'canonical_runs_v2.csv',runs)
    write_json(out/'metric_registry_v2.json',registry)
    write_json(out/'dataset_v2.0_manifest.json',{
        'schema_version':'stage8.dataset.v2.0','status':'built_pending_stage8_closeout',
        'base_checkpoint':'29951ba','stage6_stage7_checkpoint':cfg['checkpoint'],
        'key':list(KEY),'operating_points':len(rows),'canonical_runs':len(runs),
        'input_sha256':cfg['input_sha256'],
        'builder_sha256':digest(root/'scripts/build_stage8_dataset.py'),
        'contract_sha256':digest(root/CONTRACT),
        'derivation_code_sha256':{p:digest(root/p) for p in (
            'scripts/analyze_stage6_main.py','scripts/audit_stage8_inputs.py',
            'src/vkr_benchmark/metrics/capacity_entropy.py',
            'src/vkr_benchmark/metrics/quality_reliability_performance.py',
            'src/vkr_benchmark/runner/experiment.py','src/vkr_benchmark/runner/streaming.py',
            'scripts/stage7_tokenization_study.py')},
        'diagnostic_tables':{p:cfg['input_sha256'][p] for p in DIAGNOSTICS},
        'output_sha256':{p:digest(out/p) for p in ('operating_points_v2.csv','canonical_runs_v2.csv','metric_registry_v2.json')},
        'policies':{'missing':'empty CSV cell','positive_infinity':'inf CSV literal','run_layer':'no detector scores; canonical Stage 6 logs joined to Stage 7 tokenization by run_id','throughput':'reconstructed from individual BPT, sender/receiver token counts and measured ms/token; not direct raw result fields','diagnostics':'read-only references to existing frozen artifacts; not additional operating points'}})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); p.add_argument('--verify',action='store_true'); a=p.parse_args()
    root=a.root.resolve(); out=root/OUTPUT
    if a.verify:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            other=Path(temp); generate(root,other)
            for f in other.iterdir():
                require((out/f.name).read_bytes()==f.read_bytes(),f'dataset mismatch: {f.name}')
    else:
        generate(root,out)
    print('Stage 8 dataset verified: 30 operating points, 1800 canonical runs' if a.verify else 'Stage 8 dataset built: 30 operating points, 1800 canonical runs')


if __name__=='__main__':
    main()
