"""Frozen dataset integration and reconstruction tests; no inference."""
import csv
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_stage8_dataset import build, generate, throughput, key, JOIN, THROUGHPUT


@pytest.fixture(scope='module')
def dataset():
    return build(ROOT)


def test_throughput_uses_receiver_denominator():
    payload, encode, decode = throughput(2.0, 256, 200, 20.0, 10.0)
    assert payload == 512
    assert encode == 100.0
    assert decode == 256.0
    with pytest.raises(ValueError):
        throughput(2.0, 256, 0, 20.0, 10.0)
    with pytest.raises(ValueError):
        throughput(0.123, 256, 200, 20.0, 10.0)


def test_primary_preserves_every_frozen_join_field(dataset):
    rows, runs, registry, cfg = dataset
    with (ROOT / JOIN).open(newline='', encoding='utf-8') as f:
        original = {key(r): r for r in csv.DictReader(f)}
    assert len(rows) == len(original) == 30
    assert len(runs) == 1800
    assert len({r['run_id'] for r in runs}) == 1800
    assert set(registry) == set(rows[0])
    for r in rows:
        assert {k:r[k] for k in original[key(r)]} == original[key(r)]
        assert all(r[k] not in ('', None) for k in cfg['primary_axes'])
        assert r['auc_distance_to_chance'] == abs(float(r['roberta_e4_roc_auc'])-.5)
    assert not any('auc' in c for c in runs[0])


def test_failure_accounting_and_metric_denominators(dataset):
    rows, runs, _, _ = dataset
    assert sum(r['status']=='ok' for r in runs) == 1703
    assert sum(r['roundtrip_exact'] is True for r in runs) == 1482
    assert sum(r['status']=='error' for r in runs) == 97
    assert sum(r['roundtrip_exact'] is False for r in runs) == 221
    for r in rows:
        n = int(r['n_ok'])
        assert r['detector_pair_count'] == int(r['n_total'])
        assert r['detector_record_count'] == 2*int(r['n_total'])
        for metric in THROUGHPUT:
            assert r[metric+'_n'] == n
        assert r['kl_ref_to_stego_full_n'] == n
        if int(r['kl_ref_to_stego_infinite_runs']):
            assert r['kl_ref_to_stego_full_mean_bits'] == 'inf'
            assert r['kl_ref_to_stego_full_status'] == 'positive_infinity'
        else:
            assert r['kl_ref_to_stego_full_status'] == 'finite'
            assert math.isfinite(float(r['kl_ref_to_stego_full_mean_bits']))
    for r in runs:
        if r['status']=='error':
            assert all(r[m] is None for m in THROUGHPUT)
            assert r['bits_per_token'] is None
        else:
            assert all(math.isfinite(r[m]) for m in THROUGHPUT)


def test_dataset_rebuild_byte_identical(tmp_path):
    out = tmp_path / 'rebuild'
    generate(ROOT, out)
    for f in out.iterdir():
        assert f.read_bytes() == (ROOT/'results/stage8'/f.name).read_bytes(), f.name
    m=json.loads((out/'dataset_v2.0_manifest.json').read_text())
    assert m['status']=='built_pending_stage8_closeout'
    assert len(m['diagnostic_tables'])==11
