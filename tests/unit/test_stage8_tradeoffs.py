"""Stage 8.2 descriptive analysis and deterministic artifacts."""
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_stage8_tradeoffs import coefficients, ranks, load, analyze, generate, OUT


def test_rank_statistics_ties_and_infinity():
    assert ranks([2,1,2,float('inf'),float('inf')]) == [2.5,1,2.5,4.5,4.5]
    result=coefficients([(1,2),(2,2),(3,float('inf'))])
    assert result['spearman']==pytest.approx(3**.5/2)
    assert result['kendall_tau_b']==pytest.approx((2/3)**.5)
    assert coefficients([(1,3),(2,2),(3,1)])['kendall_tau_b']==-1
    assert coefficients([(1,2),(2,2),(3,2)])['status']=='constant_axis'
    assert coefficients([(1,2)])['status']=='fewer_than_3'


def test_frozen_coverage_and_sensitivity():
    rows,cfg,_=load(ROOT)
    result=analyze(rows,cfg)
    for r in cfg['relationships']:
        primary=[x for x in result if x['relationship']==r['id'] and x['scope']=='all' and x['variant'] in ('raw','raw_extended_order')]
        assert len(primary)==2
        assert all(x['n']==15 and x['n_missing']==0 for x in primary)
    f=[x for x in result if x['relationship']=='capacity_forward_kl' and x['scope']=='all']
    assert all(x['n_infinite']==12 for x in f)
    assert all(x['n_expected']==14 for x in result if x['scope']=='streaming_only')
    assert all(x['n_expected']==3 for x in result if x['scope'].startswith('method:'))
    assert any(x['variant']=='tvd_near_zero_tied' for x in result)
    assert any(x['variant']=='alternate_aggregation' for x in result)


def test_reproducibility_and_plot_coverage(tmp_path):
    generate(ROOT,tmp_path)
    files={str(p.relative_to(tmp_path)):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    saved={str(p.relative_to(ROOT/OUT)):p.read_bytes() for p in (ROOT/OUT).rglob('*') if p.is_file()}
    assert files==saved
    manifest=json.loads(files['manifest.json'])
    assert manifest['pareto_computed'] is False
    assert manifest['inference_repeated'] is False
    points=list(csv.DictReader(files['relationship_points.csv'].decode().splitlines()))
    assert len(points)==manifest['relationship_count']*30
    for name,raw in files.items():
        if name.endswith('.svg'):
            tree=ET.fromstring(raw)
            assert len(tree.findall('.//{http://www.w3.org/2000/svg}title'))==30
