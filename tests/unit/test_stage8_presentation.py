from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from build_stage8_presentation_figures import (  # noqa: E402
    DOCS, FIGURES, MEMBERSHIP, OUT, POINTS, generate, key, read_csv, snapshot,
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
    assert slides.count('#slide-title[')==18
    assert slides.count('#pagebreak()')==18
    refs=re.findall(r'#fig\("([^\"]+\.svg)"',slides)
    report_refs=re.findall(r'!\[[^\]]*\]\(([^)]+\.svg)\)',report)
    assert len(refs)==len(report_refs)==2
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
