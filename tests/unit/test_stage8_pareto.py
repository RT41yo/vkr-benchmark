import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_stage8_pareto import dominates, vector, classify, generate, OUT


def test_dominance_equal_tradeoff_and_infinity():
    assert dominates((1,2),(1,3))
    assert not dominates((1,2),(1,2))
    assert not dominates((1,3),(2,2))
    assert dominates((1,2),(1,float('inf')))
    assert dominates((1,float('inf')),(2,float('inf')))
    with pytest.raises(ValueError): dominates((float('nan'),),(2,))


def test_direction_tolerance_and_missing():
    spec=dict(id='test',fields=['bits','tvd_mean_median'],scope='all',near_zero_tvd=True)
    directions={'bits':'max','tvd_mean_median':'min'}
    rows=[dict(model_id='m',method_id='a',method_point_id=str(i),bits=b,tvd_mean_median=t) for i,(b,t) in enumerate([(2,1e-10),(1,0),(3,'')])]
    assert vector(rows[0],spec,directions)==(-2,0)
    members,edges=classify(rows,spec,directions)
    assert [m['status'] for m in members]==['provisional_nondominated','dominated','missing']
    assert edges[0]['strict_fields']=='bits'
    spec['near_zero_tvd']=False
    assert not classify(rows,spec,directions)[1]


def test_frozen_fronts_and_reproducibility(tmp_path):
    summaries=generate(ROOT,tmp_path)
    assert len(summaries)==50
    assert all(s['n_missing']==0 for s in summaries)
    assert [s['n_nondominated'] for s in summaries if s['front']=='core']==[15,14]
    assert [s['n_nondominated'] for s in summaries if s['front']=='detectability_aware']==[15,14]
    assert all(s['n_selected']==(14 if 'streaming' in s['front'] else 15) for s in summaries)
    files=lambda root:{str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert files(tmp_path)==files(ROOT/OUT)
    for p in (tmp_path/'figures').glob('*.svg'):
        titles=ET.parse(p).findall('.//{http://www.w3.org/2000/svg}title')
        assert len(titles)==30
        assert sum(t.text.endswith(' | nondominated') for t in titles)==sum(s['n_nondominated'] for s in summaries if s['front']==p.stem)
    pairs=list(csv.DictReader((tmp_path/'dominance_pairs.csv').open()))
    core=[p for p in pairs if p['front']=='core']
    assert len(core)==1 and core[0]['dominator_point']=='e4' and core[0]['dominated_point']=='a32-b05-k100'
