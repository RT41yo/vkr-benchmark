#!/usr/bin/env python3
"""Read-only Stage 8 input audit. No generation, training or output writes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from analyze_stage6_main import load_stage6_runs, aggregate_operating_points


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root: Path):
    def read_json(path):
        return json.loads((root / path).read_text(encoding='utf-8'))

    def read_csv(path):
        with (root / path).open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    cfg = read_json('configs/stage8/multicriteria_analysis.json')
    for path, digest in cfg['input_sha256'].items():
        require(hashlib.sha256((root / path).read_bytes()).hexdigest() == digest,
                f'Frozen input SHA-256 mismatch: {path}')
    manifest = read_json('results/stage6/dataset_v1.0_manifest.json')
    report = read_json('results/stage7/final_evaluation_report.json')
    lock = read_json('results/stage7/final_evaluation_lock.json')
    evidence = read_json('results/stage7/analysis/final_evaluation_audit.json')
    require(manifest['status'] == 'frozen' and lock['status'] == 'sealed' and
            report['status'] == 'complete' and evidence['status'] == 'verified', 'freeze status')
    require(all((x['roberta_e4']['seed'], x['roberta_e4']['epoch']) == (713, 4)
                for x in lock['selected']) and len(lock['selected']) == 2, 'detector selection')
    require(report['bootstrap'] == dict(confidence=.95, method='percentile', resamples=2000,
            seed=731, shared_draws=True, unit='article_id'), 'bootstrap contract')
    require(report['ablation_e8_used_for_test'] is False and
            report['threshold_selection'] == 'pooled_validation_only', 'test selection policy')
    paths = cfg['input_sha256']
    s6path = 'results/stage6/stage6_operating_point_summary.csv'
    joinpath = 'results/stage7/analysis/stage6_stage7_operating_points.csv'
    require(evidence['stage6_summary_sha256'] == paths[s6path] and
            evidence['derived_sha256']['stage6_stage7_operating_points.csv'] == paths[joinpath] and
            evidence['report_sha256'] == paths['results/stage7/final_evaluation_report.json'] and
            evidence['lock_sha256'] == paths['results/stage7/final_evaluation_lock.json'] and
            evidence['predictions_sha256'] == report['predictions_sha256'], 'prior audit lineage')
    frozen = read_json('results/stage6/stage6_operating_point_summary.json')
    runs = load_stage6_runs(root)
    require(aggregate_operating_points(runs) == frozen, 'Stage 6 log reaggregation mismatch')
    models = {k: v['model_id'] for k, v in manifest['inputs']['models'].items()}
    points = {(x['method_id'], x['method_point_id']) for x in manifest['operating_points']}
    expected = {(m, *p) for m in models.values() for p in points}
    require(len(points) == 15 and len(expected) == 30, 'frozen point count')
    def key(row):
        return (row['model_id'], row['method_id'], row['method_point_id'])
    source = read_csv(s6path)
    joined = read_csv(joinpath)
    require(len(source) == len(joined) == 30 and {key(x) for x in joined} == expected,
            'join identity coverage')
    require(set(joined[0]) == set(cfg['metric_registry']), 'registry column coverage')
    by_source = {(models[x['model']], x['method_id'], x['method_point_id']): x for x in source}
    point_rows = [x for x in report['results'] if x['scope'] == 'operating_point']
    by_detector = {(key(x), x['detector']): x for x in point_rows}
    require(len(point_rows) == len(by_detector) == 60 and set(by_detector) ==
            {(k, d) for k in expected for d in ('roberta_e4', 'tfidf_logreg')}, 'detector coverage')
    counts = dict.fromkeys(('n_total','n_ok','n_hard_failure','n_soft_roundtrip_failure','n_exact_roundtrip'), 0)
    for row in joined:
        k = key(row)
        require(all(row[c] == v for c,v in by_source[k].items()), f'Stage 6 join mismatch: {k}')
        n, ok, hard, soft, exact = (int(row[c]) for c in counts)
        require(n == (72 if row['model'] == 'Llama-3.2-3B' else 48) and n == ok+hard and
                ok == soft+exact and math.isclose(float(row['exact_roundtrip_rate']), exact/n), f'counts: {k}')
        for c in counts:
            counts[c] += int(row[c])
        for detector in ('roberta_e4','tfidf_logreg'):
            d = by_detector[k, detector]
            require(d['pair_count'] == n and d['record_count'] == 2*n and d['article_group_count'] == 24,
                    f'detector denominator: {k}')
            for field in ('roc_auc','ci95_lower','ci95_upper','balanced_accuracy','precision','recall','f1','average_precision','pr_auc_trapezoid'):
                require(float(row[f'{detector}_{field}']) == d[field], f'detector join: {k}/{field}')
            require(0 <= d['ci95_lower'] <= d['ci95_upper'] <= 1 and 0 <= d['roc_auc'] <= 1, 'AUC bounds')
            for label, metrics in d['length_diagnostics'].items():
                for field, value in metrics.items():
                    require(float(row[f'{label}_{field}']) == value, f'length join: {k}')
    require(tuple(counts.values()) == (1800,1703,97,221,1482), 'global reliability counts')
    pred = root / 'results/stage7/predictions/raw/final_test_predictions.jsonl'
    if pred.is_file():
        from audit_stage7_final_evaluation import run
        run(root, False)
    return {'status':'verified','scope':'portable_frozen_inputs','hashed_files':len(paths),
            'operating_points':len(joined),'detector_point_rows':len(point_rows),
            'stage6_reaggregated':True,'counts':counts,
            'raw_prediction_audit':'verified' if pred.is_file() else 'not_available_in_snapshot',
            'inference_repeated':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--require-predictions', action='store_true')
    args = parser.parse_args()
    result = audit(args.root)
    require(not args.require_predictions or result['raw_prediction_audit'] == 'verified', 'raw predictions required')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
