import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from build_stage8_rq_evidence import OUT, generate, digest


def test_stage8_rq_evidence_frozen_rebuild(tmp_path):
    rows = generate(ROOT, tmp_path)
    assert len(rows) == 21
    assert {r['evidence_id'] for r in rows} == {f'E{i:02}' for i in range(1, 22)}
    manifest = json.loads((tmp_path/'manifest.json').read_text())
    for r in rows:
        assert manifest['input_sha256'][r['source']] == digest(ROOT/r['source'])
        assert r['selector'] and r['limitation']
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()} == {p.name:p.read_bytes() for p in (ROOT/OUT).iterdir()}


def test_stage8_rq_evidence_quantitative_anchors(tmp_path):
    data = {r['evidence_id']:json.loads(r['values_json']) for r in generate(ROOT,tmp_path)}
    m = {r['metric']:r for r in data['E01']}
    assert float(m['tvd_mean_median']['spearman']) == pytest.approx(.9928571428571429)
    assert m['kl_ref_to_stego_full_mean_bits']['n_both_infinite'] == '12'
    assert not any('auc' in r['metric'] for r in data['E02'])
    f = {r['front']:r for r in data['E03']}; e = {r['front']:r for r in data['E04']}
    assert float(f['capacity_exact']['jaccard']) == .375
    assert e['core']['n_union'] == '1' and e['core']['n_common'] == '0'
    assert sum(r['sign_relation']=='same' for r in data['E05']) == 17
    assert len(data['E05']) == 23 and len(data['E06']) == 30
    d = next(r for r in data['E06'] if r['method_id']=='discop' and 'Llama' in r['model_id'])
    assert float(d['roberta_e4_ci95_upper']) < .5
    assert sum(float(r['kl_ref_to_stego_full_mean_bits'])==float('inf') for r in data['E06']) == 24
    x = data['E12']['token_decode_cross_tab']
    assert x['exact_tokens']['exact'] == 1481 and x['mismatched_tokens']['hard_failure'] == 97
    assert x['mismatched_tokens']['exact'] == 1
    assert sum(r['n'] for r in data['E13']) == 96
    assert data['E15']['overall']['run_count'] == 160
    assert data['E15']['overall']['encoder_precision_failure_count'] == 3
    assert data['E15']['overall']['nontermination_count'] == 5
    assert data['E18']['replay']['generated_carrier_tokens'] == 2048
    assert not data['E18']['replay']['terminated']
    assert all(r['decimal_zero_width_count']==0 for k in ('E17','E18') for r in data[k]['replay']['boundary_probes'])
    assert len(data['E21']) == 2
