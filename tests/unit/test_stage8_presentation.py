from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from build_stage8_presentation_figures import (  # noqa: E402
    DATASET, DOCS, FIGURES, MEMBERSHIP, OUT, POINTS, SUPPLEMENT, generate, key, read_csv, snapshot,
)


def test_stage8_presentation_rebuild(tmp_path):
    generate(ROOT, tmp_path)
    assert snapshot(tmp_path) == snapshot(ROOT/OUT)


def test_stage8_presentation_figures_preserve_measurements():
    rows=read_csv(ROOT/POINTS)
    membership={key(r):r['status'] for r in read_csv(ROOT/MEMBERSHIP) if r['front']=='capacity_tvd'}
    for name, relation in zip(FIGURES, ('tvd_roberta_auc', 'capacity_tvd')):
        wanted={key(r):r for r in rows if r['relationship']==relation}
        svg=ET.parse(ROOT/OUT/'figures'/name).getroot()
        groups=[g for g in svg.iter('{http://www.w3.org/2000/svg}g') if 'data-model' in g.attrib]
        got={(g.attrib['data-model'],g.attrib['data-method'],g.attrib['data-point']):g for g in groups}
        assert len(groups)==len(got)==len(wanted)==30
        assert got.keys()==wanted.keys()
        for k,r in wanted.items():
            a=got[k].attrib
            assert a['data-x']==r['x'] and a['data-y']==r['y']
            assert a['data-ci-lower']==r['ci_lower'] and a['data-ci-upper']==r['ci_upper']
            assert a['data-status']==(membership[k] if relation=='capacity_tvd' else 'not-applicable')
        if relation=='capacity_tvd':
            assert sum(g.attrib['data-status']=='nondominated' for g in groups)==5


def test_stage8_report_and_slides_references_and_scope():
    folder=ROOT/DOCS
    report=(folder/'stage8_final_report.md').read_text(encoding='utf-8')
    slides=(folder/'stage_8.typ').read_text(encoding='utf-8')
    assert slides.count('#slide-title[')==19
    assert slides.count('#pagebreak()')==19
    refs=re.findall(r'#fig\("([^\"]+\.svg)"',slides)
    report_refs=re.findall(r'!\[[^\]]*\]\(([^)]+\.svg)\)',report)
    assert len(refs)==len(report_refs)==3
    assert set(refs)==set(report_refs)
    assert all((folder/p).resolve().is_file() for p in refs)
    for n in range(1,5):
        assert f'RQ{n}.' in report and f'RQ{n}.' in slides
    assert 'StegoMethod' in report and 'StegoMethod' in slides
    assert 'восьмого алгоритма' in report and 'восьмой метод ещё не подключался' in slides
    assert '0,3972' in report and '0,3972' in slides
    assert '0,4960' in report and '0,4960' in slides
    assert '1481' in report and '1481' in slides
    assert 'экспериментальную поддержку' in report and 'экспериментальную поддержку' in slides


def test_stage8_supplemental_reliability_membership():
    source = {key(r): r for r in read_csv(ROOT/DATASET)}
    rows = read_csv(ROOT/OUT/SUPPLEMENT)
    assert len(rows) == len({(r['variant'], key(r)) for r in rows}) == 60
    assert {r['variant'] for r in rows} == {'raw', 'near_zero'}
    for variant in ('raw', 'near_zero'):
        group = [r for r in rows if r['variant'] == variant]
        assert {key(r) for r in group} == source.keys()
        for r in group:
            orig = source[key(r)]
            assert r['tvd_raw'] == orig['tvd_mean_median']
            assert r['exact_roundtrip_rate'] == orig['exact_roundtrip_rate']
            t, e = float(r['tvd_comparison']), float(r['exact_roundtrip_rate'])
            raw = float(r['tvd_raw'])
            assert t == (0.0 if variant == 'near_zero' and raw <= 1e-9 else raw)
            dominators = []
            for other in group:
                if other['model_id'] != r['model_id']:
                    continue
                a,b = float(other['tvd_comparison']), float(other['exact_roundtrip_rate'])
                if a <= t and b >= e and (a < t or b > e):
                    dominators.append(other['method_id']+'/'+other['method_point_id'])
            assert int(r['n_dominators']) == len(dominators)
            assert r['dominators'] == ';'.join(sorted(dominators))
            assert r['status'] == ('dominated' if dominators else 'nondominated')
    members = {(r['variant'],r['model_id'].split('/')[0],r['method_id']) for r in rows if r['status']=='nondominated'}
    assert ('raw','Qwen','rrc') in members and ('near_zero','Qwen','rrc') not in members
    assert not any(r['method_id']=='bins' and r['status']=='nondominated' for r in rows)
    svg = ET.parse(ROOT/OUT/'figures'/FIGURES[2]).getroot()
    groups = [g for g in svg.iter('{http://www.w3.org/2000/svg}g') if 'data-model' in g.attrib]
    actual = {(g.attrib['data-model'],g.attrib['data-method'],g.attrib['data-point']): g.attrib for g in groups}
    assert len(groups) == len(actual) == 30
    for r in rows:
        if r['variant'] == 'near_zero':
            a = actual[key(r)]
            assert (a['data-x'],a['data-comparison-x'],a['data-y'],a['data-status']) == (r['tvd_raw'],r['tvd_comparison'],r['exact_roundtrip_rate'],r['status'])


def test_stage8_front_guides_connect_only_nondominated_markers():
    ns = '{http://www.w3.org/2000/svg}'
    for name in FIGURES:
        svg = ET.parse(ROOT/OUT/'figures'/name).getroot()
        lines = [p for p in svg.iter(ns+'polyline') if 'data-front-guide' in p.attrib]
        if name == FIGURES[0]:
            assert not lines
            continue
        groups = [g for g in svg.iter(ns+'g') if g.attrib.get('data-status') == 'nondominated']
        models = {g.attrib['data-model'] for g in groups}
        assert len(lines) == len(models) == 2
        assert {p.attrib['data-front-guide'] for p in lines} == models
        for line in lines:
            expected = []
            for g in groups:
                if g.attrib['data-model'] != line.attrib['data-front-guide']:
                    continue
                circle,rect = g.find(ns+'circle'),g.find(ns+'rect')
                if circle is not None:
                    expected.append((float(circle.attrib['cx']),float(circle.attrib['cy'])))
                else:
                    assert rect is not None
                    expected.append((round(float(rect.attrib['x'])+float(rect.attrib['width'])/2,2),round(float(rect.attrib['y'])+float(rect.attrib['height'])/2,2)))
            actual = [tuple(map(float,p.split(','))) for p in line.attrib['points'].split()]
            assert actual == sorted(set(expected))
            assert line.attrib['stroke-dasharray'] and line.attrib['fill']=='none'
