"""Compare the frozen Stage 9 control set without modifying either run tree."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

CASES = [
    ('869cc2c136042b9e', 'Llama', 'bins', 'exact'),
    ('327f58e0ac2bb26e', 'Llama', 'huffman', 'exact'),
    ('23c184239176c761', 'Llama', 'arithmetic_coding', 'exact'),
    ('0c72bd9eea6b6d05', 'Llama', 'adg', 'exact'),
    ('9da9c6edc6106b3b', 'Llama', 'discop', 'exact'),
    ('07824df336aebe74', 'Llama', 'dairstega', 'exact'),
    ('ad9dfefce41dead6', 'Llama', 'rrc', 'exact'),
    ('174b2e8af78cc0f8', 'Qwen', 'arithmetic_coding', 'exact'),
    ('2f03242cb8d0150d', 'Qwen', 'rrc', 'exact'),
    ('70478d780e951f44', 'Qwen', 'bins', 'soft_failure'),
    ('b21f4bcef3f3e340', 'Llama', 'huffman', 'hard_failure'),
]
TIMING = set('encode_total_ms decode_total_ms encode_ms_per_token decode_ms_per_token payload_bits_per_second_encode payload_bits_per_second_decode lm_forward_total_ms distribution_processing_total_ms stego_algorithm_total_ms metric_instrumentation_total_ms'.split())
NUMERIC = set('reference_entropy_mean_bits reference_entropy_sum_bits entropy_utilization entropy_utilization_percent nll_raw_lm_nats_per_token ppl_raw_lm reference_entropy_bits kl_ref_to_stego_bits kl_stego_to_ref_bits tvd raw_lm_nll_selected_nats'.split())
NUMERIC |= {f'{prefix}_{stat}{suffix}' for prefix, suffix in [('kl','_bits'), ('kl_ref_to_stego','_bits'), ('kl_stego_to_ref','_bits'), ('tvd','')] for stat in ['mean','median','p95','max']}
RESULT_REQUIRED = set('run_id status method_params_hash payload_bits carrier_tokens secret_bits_read bits_per_token q_mode roundtrip_exact ber bit_errors expected_length_bits recovered_length_bits length_delta_bits recovered_extra_bits first_mismatch_bit token_sequence_roundtrip_exact first_token_roundtrip_mismatch decoder_complete error'.split()) | TIMING | (NUMERIC - set('reference_entropy_bits kl_ref_to_stego_bits kl_stego_to_ref_bits tvd raw_lm_nll_selected_nats'.split())) | {f'{p}_{s}_steps' for p in ['kl','kl_ref_to_stego','kl_stego_to_ref'] for s in ['finite','infinite']}
TOKEN_REQUIRED = set('prompt_token_ids sender_token_ids receiver_token_ids token_sequence_roundtrip_exact first_token_mismatch token_count_delta'.split())
TRACE_REQUIRED = set('step token_id bits_consumed_step bits_consumed_total reference_entropy_bits q_mode q_source kl_ref_to_stego_bits kl_stego_to_ref_bits tvd raw_lm_nll_selected_nats'.split())
FAIL_REQUIRED = set('failure_phase sender_token_ids sender_token_count payload_bits secret_bits_read transport_text receiver_token_ids receiver_token_count token_sequence_roundtrip_exact first_token_mismatch token_count_delta'.split())

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def number(x):
    if type(x) in (float, int) or x in ('inf', '-inf'):
        return float(x)
    raise ValueError(f'not a metric: {x!r}')

def outcome(r):
    if r['status'] == 'error':
        return 'hard_failure'
    if r['status'] != 'ok' or type(r['roundtrip_exact']) is not bool:
        raise ValueError('invalid status or roundtrip flag')
    return 'exact' if r['roundtrip_exact'] else 'soft_failure'

def compare_case(original, replay, case):
    rid, model, method, expected = case
    errors, numeric, timing, unavailable = [], [], [], []
    row = dict(run_id=rid, model=model, method=method, expected_outcome=expected)
    def require(obj, keys, label):
        if not isinstance(obj, dict):
            raise ValueError(f'{label}: expected object')
        missing = keys - obj.keys()
        if missing:
            unavailable.append(f'{label}: missing {sorted(missing)}')
    def compare(a, b, path, key='', metrics=False):
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                errors.append(f'{path}: keys differ')
            for k in sorted(a.keys() & b.keys()):
                compare(a[k], b[k], f'{path}.{k}', k, metrics)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                errors.append(f'{path}: lengths {len(a)} != {len(b)}')
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f'{path}[{i}]', metrics=metrics)
        elif metrics and key in TIMING:
            if a is None or b is None:
                timing.append(dict(field=path, reference=a, replay=b, relative_delta=None, flagged=False))
            else:
                x, y = number(a), number(b)
                delta = (y-x)/x if x and math.isfinite(x) and math.isfinite(y) else None
                timing.append(dict(field=path, reference=a, replay=b, relative_delta=delta, flagged=delta is not None and abs(delta)>0.2))
        elif metrics and key in NUMERIC and a is not None and b is not None:
            x, y = number(a), number(b)
            if math.isnan(x) or math.isnan(y):
                errors.append(f'{path}: NaN')
            elif x == y:
                return
            elif math.isfinite(x) and math.isfinite(y):
                delta = abs(y-x)
                limit = max(1e-8, 1e-6*abs(x))
                numeric.append(dict(field=path, reference=a, replay=b, abs_delta=delta, tolerance=limit, within=delta<=limit))
                if delta > limit:
                    errors.append(f'{path}: delta {delta:.8g} exceeds {limit:.8g}')
            else:
                errors.append(f'{path}: infinity mismatch')
        elif type(a) is not type(b) or a != b:
            # Avoid dumping token sequences or transport text into the report.
            if len(errors) < 1000:
                errors.append(f'{path}: exact mismatch')
    try:
        a, b = original/rid, replay/rid
        ca, cb = load(a/'config.json'), load(b/'config.json')
        compare(ca, cb, 'config')
        for c in (ca, cb):
            if c['method']['id'] != method or c['prompt_id'] != 's6p0001':
                errors.append('Unexpected method or prompt in config')
            from hashlib import sha256
            canonical = json.dumps(c, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            if sha256(canonical).hexdigest()[:16] != rid:
                errors.append('Canonical config hash does not match run_id')
        ra, rb = load(a/'result.json'), load(b/'result.json')
        row.update(original_outcome=outcome(ra), replay_outcome=outcome(rb), original_ber=ra.get('ber'), replay_ber=rb.get('ber'))
        if row['original_outcome'] != expected or row['replay_outcome'] != expected:
            errors.append('Outcome differs from frozen protocol')
        if expected == 'soft_failure' and (ra.get('ber') != 0.0032552083333333335 or rb.get('ber') != 0.0032552083333333335):
            errors.append('Soft failure BER differs from frozen protocol')
        for r in (ra, rb):
            require(r, RESULT_REQUIRED if expected != 'hard_failure' else {'run_id','status','error'}, 'result')
            if r['run_id'] != rid:
                errors.append('result.run_id mismatch')
        compare(ra, rb, 'result', metrics=True)
        if expected == 'hard_failure':
            for r in (ra, rb):
                if r['error']['type'] != 'MethodError':
                    errors.append('Unexpected hard failure type')
            da, db = load(a/'failure_diagnostics.json'), load(b/'failure_diagnostics.json')
            for d in (da, db): require(d, FAIL_REQUIRED, 'failure_diagnostics')
            compare(da, db, 'failure_diagnostics')
        elif ra['status'] == rb['status'] == 'ok':
            ta, tb = load(a/'token_ids.json'), load(b/'token_ids.json')
            for t in (ta, tb): require(t, TOKEN_REQUIRED, 'token_ids')
            compare(ta, tb, 'token_ids')
            if (a/'stegotext.txt').read_bytes() != (b/'stegotext.txt').read_bytes():
                errors.append('stegotext.txt: byte mismatch')
            traces = []
            for directory, result in [(a, ra), (b, rb)]:
                with gzip.open(directory/'trace.jsonl.gz', 'rt', encoding='utf-8') as f:
                    trace = [json.loads(line) for line in f if line.strip()]
                if not trace or len(trace) != result['carrier_tokens']:
                    errors.append('trace length differs from carrier_tokens')
                for i, step in enumerate(trace): require(step, TRACE_REQUIRED, f'trace[{i}]')
                traces.append(trace)
            compare(*traces, 'trace', metrics=True)
            if method in ('discop', 'rrc'):
                kl, tvd = (1e-10, 1e-12) if method == 'discop' else (1e-12, 1e-9)
                for label, trace in zip(('original','replay'), traces):
                    for field, limit in [('kl_ref_to_stego_bits', kl), ('kl_stego_to_ref_bits', kl), ('tvd', tvd)]:
                        if not trace or any(s.get(field) is None for s in trace):
                            unavailable.append(f'{label}: {field} maximum unavailable')
                            continue
                        vals = [number(s[field]) for s in trace]
                        maximum = max(vals)
                        row[f'{label}_{field}_max'] = str(maximum) if not math.isfinite(maximum) else maximum
                        if any(not math.isfinite(v) or v > limit for v in vals):
                            errors.append(f'{label}: {field} exceeds protocol threshold {limit}')
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        unavailable.append(f'{type(exc).__name__}: {exc}')
    row['classification'] = 'incomplete' if unavailable else 'not_confirmed' if errors else 'numerical' if numeric else 'exact'
    row.update(errors=errors, unavailable=unavailable, numerical_differences=numeric, timing=timing)
    return row

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-runs', type=Path, required=True)
    p.add_argument('--replay-runs', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    if args.original_runs.resolve() == args.replay_runs.resolve():
        p.error('run trees must differ')
    expected = {c[0] for c in CASES}
    actual = {d.name for d in args.replay_runs.iterdir() if d.is_dir()}
    if actual != expected:
        p.error(f'replay set mismatch: missing={expected-actual}, extra={actual-expected}')
    out = args.output_dir.resolve()
    if any(out == r.resolve() or r.resolve() in out.parents for r in (args.original_runs,args.replay_runs)):
        p.error('output must be outside run trees')
    out.mkdir(parents=True, exist_ok=True)
    paths = [out/'replay_summary.json', out/'replay_comparison.csv']
    if any(x.exists() for x in paths): p.error('comparison outputs already exist; select another output directory')
    rows = [compare_case(args.original_runs, args.replay_runs, c) for c in CASES]
    counts = dict(Counter(r['classification'] for r in rows))
    with paths[0].open('x', encoding='utf-8') as f:
        json.dump({'schema_version':'stage9.replay_comparison.v1','counts':counts,'runs':rows}, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    fields = ['run_id','model','method','expected_outcome','original_outcome','replay_outcome','original_ber','replay_ber','classification','errors','unavailable','numerical_differences','timing_flags']
    with paths[1].open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            flat = {k:r.get(k) for k in fields}
            flat.update(errors=len(r['errors']), unavailable=len(r['unavailable']), numerical_differences=len(r['numerical_differences']), timing_flags=sum(t['flagged'] for t in r['timing']))
            writer.writerow(flat)
            print(r['run_id'], r['model'], r['method'], r['classification'], 'BER:', r.get('replay_ber'), 'issues:', len(r['errors'])+len(r['unavailable']))
            for issue in (r['errors']+r['unavailable'])[:5]: print('  ', issue)
    print('Classification:', counts)
    print('Reports:', out)
    return 0 if counts.get('exact',0)+counts.get('numerical',0)==len(CASES) else 1

if __name__ == '__main__':
    raise SystemExit(main())
