#!/usr/bin/env python3
"""Build/verify the evidence ledger for the Stage 8.5 narrative, without inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('results/stage8/rq_synthesis')
CROSS = 'results/stage8/cross_model/'
S7 = 'results/stage7/'
A7 = S7 + 'analysis/'
POINTS = 'results/stage8/operating_points_v2.csv'
DOCS = Path('docs/stages/stage8')
DOC_NAMES = ('stage8_research_questions.md', 'stage8_scientific_findings.md', 'stage8_limitations.md')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root, out):
    rows = []
    inputs = set()

    def read(path):
        inputs.add(path)
        with (root/path).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream)) if path.endswith('.csv') else json.load(stream)

    def record(eid, rq, claim, path, selector, data, limitation):
        if data is None or data == [] or data == {}:
            raise ValueError(f'No evidence for {eid}')
        rows.append(dict(evidence_id=eid, rq=rq, claim=claim, source=path,
                         selector=selector, values_json=json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False), limitation=limitation))

    def subset(records, fields):
        return [{k:r[k] for k in fields} for r in records]

    path = CROSS+'metric_stability.csv'
    data = read(path)
    fields = ('metric','variant','n','spearman','kendall_tau_b','concordant','discordant','both_tied','n_both_infinite')
    record('E01','RQ1','Устойчивость порядка по отдельным метрикам',path,'scope=all; variant=primary',subset([r for r in data if r['scope']=='all' and r['variant']=='primary'],fields),'Ранги 15 фиксированных точек; ties, не равенство величин.')
    record('E02','RQ1','Проверка на общих повторах',path,'scope=all; variant=common_repeats',subset([r for r in data if r['scope']=='all' and r['variant']=='common_repeats'],fields),'720 matched keys; не paired randomization; AUC не пересчитывается.')
    path=CROSS+'front_stability.csv'; data=read(path)
    record('E03','RQ1/RQ3','Совпадение составов фронтов',path,'all rows',data,'Point estimates; Jaccard зависит от размера фронта.')
    path=CROSS+'dominance_stability.csv'; data=read(path)
    record('E04','RQ1','Совпадение направленных пар доминирования',path,'all rows',data,'Два пустых множества: Jaccard неопределён; для core union=1.')
    path=CROSS+'tradeoff_stability.csv'; data=read(path)
    record('E05','RQ1/RQ2/RQ3','Устойчивость основных зависимостей',path,'scope=all; variant in raw,raw_extended_order',[r for r in data if r['scope']=='all' and r['variant'] in ('raw','raw_extended_order')],'Описательные корреляции, не причинность.')
    points=read(POINTS)
    pf=('model_id','method_id','method_point_id','n_total','n_ok','n_exact_roundtrip','bits_per_token_median','reference_entropy_mean_bits_median','entropy_utilization_median','tvd_mean_median','kl_ref_to_stego_full_mean_bits','kl_stego_to_ref_mean_bits_median','ppl_raw_lm_median','exact_roundtrip_rate','encode_ms_per_token_median','decode_ms_per_token_median','payload_bits_per_second_encode_median','payload_bits_per_second_decode_median','roberta_e4_roc_auc','roberta_e4_ci95_lower','roberta_e4_ci95_upper','tfidf_logreg_roc_auc','carrier_tokens_median','stego_roberta_truncation_rate')
    record('E06','RQ2/RQ3','Все pointwise измерения (30 строк)',POINTS,'all rows; selected fields',subset(points,pf),'AUC и reliability имеют иные знаменатели, чем numeric metrics.')
    path=S7+'final_evaluation_report.json'; data=read(path)
    df=('model_id','detector','pair_count','article_group_count','roc_auc','ci95_lower','ci95_upper')
    record('E07','RQ2','Pooled frozen detector results',path,'results[scope=pooled]',subset([r for r in data['results'] if r['scope']=='pooled'],df),'Смесь 15 точек, не показатель каждого метода.')
    path=S7+'quality_controls_report.json'; data=read(path)
    record('E08','RQ2/RQ4','Контроли длины и shuffled labels',path,'results[scope=pooled]',subset([r for r in data['results'] if r['scope']=='pooled'],df),'Не причинное разложение AUC; отрицательный контроль может отклоняться от 0.5.')
    path='results/stage8/tradeoffs/relationships.csv'; data=read(path)
    record('E09','RQ2/RQ3','Sensitivity корреляций TVD/AUC, BPT/PPL',path,'relationship in tvd_roberta_auc,capacity_ppl; scope in all,streaming_only',[r for r in data if r['relationship'] in ('tvd_roberta_auc','capacity_ppl') and r['scope'] in ('all','streaming_only')],'Малое число точек; чувствительность не статистический тест.')
    record('E10','RQ3','Внутриметодные зависимости BPT/TVD',path,'relationship=capacity_tvd; variant=raw; method scopes',[r for r in data if r['relationship']=='capacity_tvd' and r['variant']=='raw' and r['scope'] not in ('all','streaming_only')],'По три точки; DAIR меняет несколько параметров.')
    path='results/stage8/pareto/dominance_pairs.csv'; data=read(path)
    record('E11','RQ3','Свидетельства доминирования core и sensitivity',path,'front in core,detectability_aware,core_mean,core_encode_throughput',[r for r in data if r['front'] in ('core','detectability_aware','core_mean','core_throughput')],'Доминирование относится только к указанным конфигурациям и критериям.')
    path=A7+'tokenization_analysis.json'; data=read(path)
    record('E12','RQ4','Связь token round-trip и exact recovery',path,'overall',data['overall'],'Ассоциация, не доказательство причины для каждого запуска.')
    path=A7+'ac_precision_analysis.json'; data=read(path)
    ac=[dict(model_id=r['model_id'],precision=r['precision'],n=r['n'],exact_count=r['exact_count'],infinite_runs=r['kl_ref_to_stego_infinite_run_count'],tvd=r['metrics']['tvd_mean'],reverse_kl=r['metrics']['kl_stego_to_ref_mean_bits']) for r in data['summary']]
    record('E13','RQ4','AC precision: 96 validation runs',path,'summary; selected metrics',ac,'k2048 fixed; validation-only, не дополнительные operating points.')
    record('E14','RQ4','Парные изменения TVD относительно precision=32',path,'paired_vs_p32; metrics.tvd_mean',[dict(model_id=r['model_id'],precision=r['precision'],n=r['n'],**r['metrics']['tvd_mean']) for r in data['paired_vs_p32']],'CI парной средней разности; не CI разности медиан.')
    path=A7+'rrc_precision_margin_analysis.json'; data=read(path)
    record('E15','RQ4','RRC margin: исходы 160 попыток',path,'overall; groups; failed_runs',dict(overall={k:v for k,v in data['overall'].items() if k!='metrics'},groups=subset(data['groups'],('model_id','precision_margin','run_count','completed_count','exact_count','encoder_precision_failure_count','nontermination_count','soft_failure_count','hard_failure_count')),failed_runs=data['failed_runs']),'Пять cutoff одного случая, не независимые случаи.')
    record('E16','RQ4','Сравнение траекторий с margin40',path,'comparisons_to_margin40',subset(data['comparisons_to_margin40'],('model_id','precision_margin','both_completed','sender_exact_count','receiver_exact_count','status_agreement')),'Стабильность на данной validation выборке, не универсальная достаточность margin.')
    for eid, model in [('E17','llama-3.2-3b'),('E18','qwen3-4b-base')]:
        path=A7+f'rrc_numerical_{model}.json'; data=read(path); r=data['replay']
        record(eid,'RQ4','Границы Decimal/FP64 и целевой replay',path,'synthetic.tiny_tail; replay except steps',dict(synthetic=data['synthetic']['tiny_tail'],replay={k:v for k,v in r.items() if k!='steps'}),'Только нормированные границы и целевой validation replay, не FP64 end-to-end benchmark.')
    path=A7+'rrc_unmatched_length.json'; data=read(path)
    record('E19','RQ2/RQ4','RRC unmatched-length diagnostic',path,'entire report',data,'После основного теста; не заменяет matched result.')
    path=CROSS+'implementation_context.csv'; data=read(path)
    record('E20','RQ1/RQ4','Межмодельные различия text channel и RRC',path,'all rows',data,'LM, tokenizer, detector и длина не изолированы причинно.')
    path=CROSS+'point_deltas.csv'; data=read(path)
    record('E21','RQ1','Конкретные изменения рангов',path,'scope=all; variant=primary; Bins/b1 exact and AC/k50000 BPT',[r for r in data if r['scope']=='all' and r['variant']=='primary' and (r['point'],r['metric']) in (('bins/b1','exact_roundtrip_rate'),('arithmetic_coding/p32-k50000','bits_per_token_median'))],'Средние ранги при ties; разность рангов Qwen minus Llama.')
    # The manuscript is intentionally authored, not generated from rounded values.
    # Bind its exact bytes and its evidence IDs to this ledger for review.
    assert len(points)==30 and len({(r['model_id'],r['method_id'],r['method_point_id']) for r in points})==30
    assert len({r['evidence_id'] for r in rows})==len(rows)
    for name in DOC_NAMES:
        inputs.add(str(DOCS/name))
    inputs.update(('scripts/build_stage8_rq_evidence.py','specification/benchmark_specification_v1.0.md','results/stage8/dataset_v2.0_manifest.json','results/stage8/tradeoffs/manifest.json','results/stage8/pareto/manifest.json','results/stage8/cross_model/manifest.json'))
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'rq_evidence_matrix.csv'
    with dest.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    manifest=dict(schema_version='stage8.rq_synthesis.v1',base_checkpoint='9fd64c8',evidence_groups=len(rows),inference_repeated=False,input_sha256={p:digest(root/p) for p in sorted(inputs)},output_sha256={dest.name:digest(dest)})
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--verify',action='store_true'); args=parser.parse_args()
    if args.verify:
        with TemporaryDirectory() as temp:
            path=Path(temp); generate(ROOT,path)
            if {p.name:p.read_bytes() for p in path.iterdir()}!={p.name:p.read_bytes() for p in (ROOT/OUT).iterdir() if p.is_file()}:
                raise SystemExit('Stage 8.5 evidence mismatch')
        print('Stage 8.5 RQ evidence verified')
    else:
        generate(ROOT,ROOT/OUT)
        print('Stage 8.5 RQ evidence built')

if __name__=='__main__':
    main()
