#!/usr/bin/env python3
"""Read-only Stage-6 token transport audit; no LM or detector inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA = '4cc8e69c0c69513e23aabdf74e633de762e21ace7e59cc943bd531024dff4e1f'
INDEX_SHA = '15db6aab960cfd730b318df25607134c9d0da1e73802e7ad7420fcdf1370a8bc'
RECONCILIATION_SHA = '70bece09c296d504842116ba05ad94a47d2b209a7c316591f0b2f0c50fdc5291'
SUMMARY_COLUMNS = ['run_id', 'status', 'model_id', 'model_revision', 'prompt_id', 'method_id',
                   'method_params_hash', 'secret_id', 'carrier_tokens', 'roundtrip_exact',
                   'token_sequence_roundtrip_exact', 'ber']
OUTCOMES = ('exact', 'soft_failure', 'hard_failure')
# Observed in the exact SHA-256-pinned Stage-6 summary in snapshot 40e1540.
FROZEN_SUMMARY_TOTAL_ROWS = 2708
FROZEN_SUMMARY_EXTRA_IDS_SHA = '28f6160f8bf691d654af732c46c0cdd9db11f67b388e3bb1c4b904abc70aabce'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    require(sha(data) == expected, f'frozen checksum mismatch: {path}')
    return data


def unique_by(rows, key):
    out = {}
    for row in rows:
        value = row[key]
        require(value not in out, f'duplicate {key}: {value}')
        out[value] = row
    return out


def frozen_membership(manifest):
    ids = [rid for sweep in manifest['sweeps'] for rid in sweep['canonical_run_ids']]
    scope = manifest['dataset_scope']
    require(len(ids) == len(set(ids)) == scope['canonical_run_count'], 'invalid frozen membership')
    require(sha(('\n'.join(sorted(ids))+'\n').encode()) == scope['canonical_run_id_set_sha256'],
            'frozen run-id set hash mismatch')
    return sorted(ids)


def select_canonical_summaries(rows, ids, contract):
    """Validate the pinned global index, then select exactly the frozen runs."""
    all_rows = unique_by(rows, 'run_id')
    target = set(ids)
    require(len(target) == len(ids), 'duplicate canonical summary target')
    missing = target - set(all_rows)
    extra = set(all_rows) - target
    require(not missing, f'summary missing {len(missing)} canonical run_ids: {sorted(missing)[:5]}')
    extra_sha = sha(('\n'.join(sorted(extra))+'\n').encode())
    require(len(all_rows) == FROZEN_SUMMARY_TOTAL_ROWS,
            f'unexpected frozen summary total rows: {len(all_rows)}')
    require(extra_sha == FROZEN_SUMMARY_EXTRA_IDS_SHA,
            'noncanonical summary run-id set hash mismatch')
    selected = {rid: all_rows[rid] for rid in ids}
    require(len(selected) == contract['summary_index_row_count'], 'canonical summary row count mismatch')
    counts = dict(Counter(row['status'] for row in selected.values()))
    require(counts == contract['summary_index_status_counts'], 'canonical summary status counts mismatch')
    evidence = {'total_rows': len(all_rows), 'canonical_rows': len(selected),
                'missing_canonical_count': len(missing), 'noncanonical_rows': len(extra),
                'noncanonical_run_id_set_sha256': extra_sha, 'canonical_status_counts': counts}
    return selected, evidence


def canonical_hash(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode())[:16]


def compare_ids(sender, receiver):
    require(isinstance(sender, list) and bool(sender) and
            all(type(x) is int and x >= 0 for x in sender), 'missing/invalid sender IDs')
    require(isinstance(receiver, list) and all(type(x) is int and x >= 0 for x in receiver),
            'missing/invalid receiver IDs')
    first = next((i for i, (a, b) in enumerate(zip(sender, receiver)) if a != b), None)
    if first is None and len(sender) != len(receiver):
        first = min(len(sender), len(receiver))
    return first, len(receiver) - len(sender)


def verify_transport(artifact):
    sender, receiver = artifact['sender_token_ids'], artifact['receiver_token_ids']
    first, delta = compare_ids(sender, receiver)
    require(artifact['token_sequence_roundtrip_exact'] is (first is None), 'stored token exact flag disagrees')
    require(artifact['first_token_mismatch'] == first, 'stored first mismatch disagrees')
    require(artifact['token_count_delta'] == delta, 'stored token count delta disagrees')
    return first, delta


def analyze_run(config, result, artifact, summary, index, text_bytes, point_id):
    rid = index['stego_run_id']
    require(canonical_hash(config) == result['run_id'] == summary['run_id'] == rid, 'run_id mismatch')
    status = result['status']
    require(status in ('ok', 'error') and status == summary['status'] == index['stego_status'], 'status mismatch')
    require(config['model']['id'] == summary['model_id'] == index['model_id'] and
            config['model']['revision'] == summary['model_revision'], 'model mismatch')
    require(config['prompt_id'] == summary['prompt_id'] == index['prompt_id'], 'prompt mismatch')
    require(config['method']['id'] == summary['method_id'] == index['method_id'] and
            canonical_hash(config['method']['params']) == summary['method_params_hash'] and
            point_id == index['method_point_id'], 'method/point mismatch')
    require(config['secret_id'] == summary['secret_id'] and
            index['replicate_id'] == f"r{int(config['secret_id'].removeprefix('stage6-main-')):02d}", 'secret/replicate mismatch')
    text_bytes.decode('utf-8')
    require(sha(text_bytes) == index['stego_text_sha256'], 'carrier text hash mismatch')
    first, delta = verify_transport(artifact)
    sender_n, receiver_n = len(artifact['sender_token_ids']), len(artifact['receiver_token_ids'])
    require(sender_n == index['carrier_tokens'], 'sender length disagrees with index')
    if status == 'ok':
        require(index['stego_text_source'] == 'stegotext.txt', 'wrong successful source')
        require(sender_n == result['carrier_tokens'] == summary['carrier_tokens'], 'sender length mismatch')
        require(result['token_sequence_roundtrip_exact'] is (first is None) and
                summary['token_sequence_roundtrip_exact'] is (first is None), 'result/summary token exact mismatch')
        require(result['first_token_roundtrip_mismatch'] == first, 'result first mismatch disagrees')
        exact = result['roundtrip_exact']
        require(type(exact) is bool and summary['roundtrip_exact'] is exact, 'secret exact mismatch')
        ber = result['ber']
        require(type(ber) in (float, int) and math.isfinite(ber) and ber >= 0 and
                ber == summary['ber'], 'BER mismatch')
        outcome = 'exact' if exact else 'soft_failure'
        phase = error_type = None
        first_bit = result['first_mismatch_bit']
    else:
        require(index['stego_text_source'] == 'failure_diagnostics.json:transport_text', 'wrong failure source')
        require(artifact['failure_phase'] == 'decode', 'hard failure not at decode; investigate explicitly')
        require(artifact['sender_token_count'] == sender_n and artifact['receiver_token_count'] == receiver_n,
                'failure token count mismatch')
        require(summary['roundtrip_exact'] is None and summary['ber'] is None and
                summary['token_sequence_roundtrip_exact'] is None, 'hard failure summary unexpectedly has metrics')
        outcome, exact, ber, first_bit = 'hard_failure', None, None, None
        phase, error_type = artifact['failure_phase'], result['error']['type']
    return {'run_id': rid, 'model_id': index['model_id'], 'method_id': index['method_id'],
            'method_point_id': point_id, 'prompt_id': index['prompt_id'], 'article_id': index['article_id'],
            'replicate_id': index['replicate_id'], 'status': status, 'decode_outcome': outcome,
            'secret_roundtrip_exact': exact, 'ber': ber, 'first_mismatch_bit': first_bit,
            'token_roundtrip_exact': first is None, 'sender_tokens': sender_n, 'receiver_tokens': receiver_n,
            'receiver_minus_sender_tokens': delta, 'first_mismatch_index_0based': first,
            'first_mismatch_position_1based': None if first is None else first+1,
            'first_mismatch_relative_to_sender': None if first is None else first/sender_n,
            'failure_phase': phase, 'error_type': error_type}


def stats(values):
    return None if not values else {'n': len(values), 'min': min(values), 'median': statistics.median(values),
                                    'max': max(values)}


def aggregate(rows):
    n = len(rows)
    require(n > 0, 'empty group')
    by_token = {}
    for label, flag in [('exact_tokens', True), ('mismatched_tokens', False)]:
        group = [r for r in rows if r['token_roundtrip_exact'] is flag]
        counts = {k: sum(r['decode_outcome'] == k for r in group) for k in OUTCOMES}
        by_token[label] = {'n': len(group), **counts,
                           'secret_exact_rate_all': counts['exact']/len(group) if group else None}
    mismatches = [r for r in rows if not r['token_roundtrip_exact']]
    return {'n': n, 'token_exact_count': n-len(mismatches), 'token_mismatch_count': len(mismatches),
            'token_exact_rate': (n-len(mismatches))/n,
            'decode_outcomes': {k: sum(r['decode_outcome'] == k for r in rows) for k in OUTCOMES},
            'token_decode_cross_tab': by_token,
            'mismatch_position_1based': stats([r['first_mismatch_position_1based'] for r in mismatches]),
            'mismatch_relative_to_sender': stats([r['first_mismatch_relative_to_sender'] for r in mismatches]),
            'token_count_delta': {k: sum(pred(r['receiver_minus_sender_tokens']) for r in rows)
                                  for k,pred in [('shorter', lambda x:x<0),('equal',lambda x:x==0),('longer',lambda x:x>0)]},
            'mismatch_position_by_outcome_1based': {k: stats([r['first_mismatch_position_1based']
                for r in mismatches if r['decode_outcome']==k]) for k in OUTCOMES},
            'hard_error_types': dict(sorted(Counter(r['error_type'] for r in rows
                                                       if r['decode_outcome']=='hard_failure').items()))}


def group_stats(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [{**dict(zip(keys, key)), **aggregate(group)} for key,group in sorted(groups.items())]


def run_audit(root):
    manifest_path = root/'results/stage6/dataset_v1.0_manifest.json'
    manifest = json.loads(checked_bytes(manifest_path, MANIFEST_SHA))
    ids = frozen_membership(manifest)
    contract = manifest['canonical_artifact_contract']
    summary_path = root/contract['summary_index_path']
    summary_sha = contract['summary_index_sha256']
    checked_bytes(summary_path, summary_sha)
    reconciliation = json.loads(checked_bytes(root/'results/stage7/stage6_hash_reconciliation.json', RECONCILIATION_SHA))
    require(reconciliation['updated_index_sha256'] == INDEX_SHA, 'unexpected reconciled index hash')
    index_data = checked_bytes(root/'data/stage7/dataset/stage6_test_index.jsonl', INDEX_SHA)
    indexes = unique_by([json.loads(line) for line in index_data.decode('utf-8').split('\n') if line.strip()], 'stego_run_id')
    require(set(indexes) == set(ids), 'index membership mismatch')
    import pyarrow.parquet as pq
    summaries, summary_membership = select_canonical_summaries(
        pq.read_table(summary_path, columns=SUMMARY_COLUMNS).to_pylist(), ids, contract)
    points = {(p['method_id'],canonical_hash(p['params'])):p['method_point_id'] for p in manifest['operating_points']}
    inventory, rows = {}, []
    for rid in ids:
        directory = root/'results/runs'/rid
        def load(name):
            path = directory/name
            data = path.read_bytes()
            inventory[f'{rid}/{name}'] = sha(data)
            return data
        try:
            config, result = json.loads(load('config.json')), json.loads(load('result.json'))
            if result['status'] == 'ok':
                artifact = json.loads(load('token_ids.json'))
                text = load('stegotext.txt')
            elif result['status'] == 'error':
                artifact = json.loads(load('failure_diagnostics.json'))
                text = artifact['transport_text'].encode('utf-8')
            else:
                raise ValueError('unexpected result status')
            point = points[(config['method']['id'],canonical_hash(config['method']['params']))]
            rows.append(analyze_run(config,result,artifact,summaries[rid],indexes[rid],text,point))
        except Exception as exc:
            raise ValueError(f'{rid}: {exc}') from exc
    total = aggregate(rows)
    expected = manifest['reliability_inventory']
    require(total['decode_outcomes'] == {'exact':expected['exact_secret_roundtrip'],
            'soft_failure':expected['successful_decode_nonexact_secret'], 'hard_failure':expected['hard_decode_failures']},
            'frozen reliability inventory mismatch')
    require(Counter(r['status'] for r in rows) == manifest['dataset_scope']['canonical_status_counts'], 'status totals mismatch')
    checks = manifest['integrity_evidence']['checks']
    require(total['token_decode_cross_tab']['mismatched_tokens']['hard_failure'] == checks['hard_failures_with_token_sequence_roundtrip_exact_false'] and
            total['token_decode_cross_tab']['exact_tokens']['hard_failure'] == checks['hard_failures_with_token_sequence_roundtrip_exact_true'], 'hard failure transport counts mismatch')
    checked_bytes(summary_path, summary_sha)
    checked_bytes(manifest_path, MANIFEST_SHA)
    point_groups = group_stats(rows, ['model_id','method_id','method_point_id'])
    require(len(point_groups)==30, 'expected 30 model/point groups')
    report = {'schema_version':'stage7.tokenization_study.v1','status':'verified',
              'scope':'frozen Stage-6 reliability only; saved token IDs; no detector scores or inference',
              'manifest_sha256':MANIFEST_SHA,'summary_sha256':summary_sha,'stage6_index_sha256':INDEX_SHA,
              'summary_membership':summary_membership,
              'run_id_set_sha256':manifest['dataset_scope']['canonical_run_id_set_sha256'],
              'source_file_count':len(inventory),'source_inventory_sha256':sha(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()),
              'inference_repeated':False,'retokenization_repeated':False,
              'overall':total,'by_model':group_stats(rows,['model_id']),
              'by_method':group_stats(rows,['method_id']), 'by_model_method':group_stats(rows,['model_id','method_id']),
              'by_operating_point':point_groups}
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    data=stream.getvalue().encode('utf-8')
    report['derived_sha256']={'tokenization_runs.csv':sha(data)}
    return report,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report',action='store_true')
    args=parser.parse_args()
    try:
        report,csv_bytes=run_audit(ROOT)
        report_bytes=(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        outputs={ROOT/'results/stage7/analysis/tokenization_runs.csv':csv_bytes,
                 ROOT/'results/stage7/analysis/tokenization_analysis.json':report_bytes}
        if args.write_report:
            for path,data in outputs.items():
                require(not path.exists() or path.read_bytes()==data,f'existing report differs: {path}')
            for path,data in outputs.items():
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
        print(json.dumps({k:report[k] for k in ('status','manifest_sha256','summary_sha256','stage6_index_sha256','summary_membership','run_id_set_sha256','source_file_count','source_inventory_sha256','overall','derived_sha256','inference_repeated','retokenization_repeated')} | {'report_sha256':sha(report_bytes),'report_written':args.write_report},indent=2))
        return 0
    except Exception as exc:
        print(f'Tokenization study: ERROR ({type(exc).__name__}: {exc})',file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
