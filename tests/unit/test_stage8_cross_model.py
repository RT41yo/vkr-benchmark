import csv
import json
from pathlib import Path
import sys
import math
import xml.etree.ElementTree as ET
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_stage8_cross_model import rank_comparison, delta, aggregate, dominance_comparison, jaccard, generate, OUT


def test_rank_ties_and_infinity():
    a={'a':1.,'b':2.,'c':math.inf,'d':math.inf}
    b={'a':2.,'b':1.,'c':math.inf,'d':math.inf}
    stats,r=rank_comparison(a,b,'min')
    assert r['c']==(3.5,3.5) and stats['discordant']==1 and stats['both_tied']==1
    assert stats['concordant']==4 and stats['one_tied']==0
    assert rank_comparison(a,a,'max')[1]['a']==(4.,4.)
    assert rank_comparison(dict.fromkeys(a,1),a,'none')[0]['spearman'] is None
    assert delta(math.inf,math.inf)==(None,'both_infinite')
    assert delta(1,math.inf)==(None,'qwen_infinite')
    assert delta(math.inf,1)==(None,'llama_infinite')
    assert delta(3,1)==(-2,'finite')


def test_dominance_overlap_direction_and_empty():
    assert jaccard(set(),set()) is None
    a={('a','b'),('a','c')}; b={('b','a'),('a','c')}
    d=dominance_comparison(a,b)
    assert d['jaccard']==pytest.approx(1/3) and d['n_reversed']==1 and d['n_common']==1
    assert dominance_comparison(set(),a)['jaccard']==0


def test_aggregation_denominators():
    rows=[dict(status='ok',decode_outcome='exact',token_roundtrip_exact='True',kl='inf',v='2'),dict(status='ok',decode_outcome='soft_failure',token_roundtrip_exact='False',kl='0.5',v='4'),dict(status='error',decode_outcome='hard_failure',token_roundtrip_exact='False',kl='',v='')]
    assert aggregate(rows,'v','median')==3
    assert aggregate(rows,'kl','full_mean')==math.inf
    assert aggregate(rows,'kl','infinite_rate')==.5
    assert aggregate(rows,'decode_outcome','exact_rate')==pytest.approx(1/3)
    assert aggregate(rows,'token_roundtrip_exact','token_rate')==pytest.approx(1/3)


def test_frozen_cross_model_and_reproducibility(tmp_path):
    metrics,fronts,edges=generate(ROOT,tmp_path)
    m={r['metric']:r for r in metrics}; f={r['front']:r for r in fronts}; e={r['front']:r for r in edges}
    assert len(m)==23 and len(f)==len(e)==25
    assert m['tvd_mean_median']['spearman']==pytest.approx(.9928571428571429)
    assert m['kl_ref_to_stego_full_mean_bits']['n_both_infinite']==12
    assert m['carrier_tokens_median']['spearman']==-1
    assert f['capacity_exact']['jaccard']==.375 and f['core']['jaccard']==pytest.approx(14/15)
    assert e['core']['n_common']==0 and e['core']['jaccard']==0
    j=json.loads((tmp_path/'cross_model_stability.json').read_text())
    assert j['common_repeat_pairs']==720 and len(j['tradeoff_stability'])==200
    assert not any(r['variant']=='common_repeats' and 'auc' in r['metric'] for r in j['metric_stability'])
    assert all(r['spearman'] is None for r in j['metric_stability'] if r['metric']=='carrier_tokens_median' and r['scope']=='streaming_only')
    all_rows=[r for r in j['implementation_context'] if r['point']=='ALL']
    assert sum(r['n_total'] for r in all_rows)==1800 and sum(r['n_exact'] for r in all_rows)==1482 and sum(r['n_token_mismatch'] for r in all_rows)==319
    with (tmp_path/'point_deltas.csv').open() as stream: ds=list(csv.DictReader(stream))
    assert all(r['qwen_minus_llama']=='' for r in ds if r['delta_status']=='both_infinite')
    assert all(r['llama_raw_auc_ci95_lower']!='' for r in ds if r['metric']=='roberta_e4_roc_auc')
    files=lambda p:{str(q.relative_to(p)):q.read_bytes() for q in p.rglob('*') if q.is_file()}
    assert files(tmp_path)==files(ROOT/OUT)
    for p in (tmp_path/'figures').glob('*.svg'): ET.parse(p)
