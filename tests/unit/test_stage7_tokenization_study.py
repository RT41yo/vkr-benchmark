from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('stage7_tokenization_study', ROOT/'scripts/stage7_tokenization_study.py')
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


@pytest.mark.parametrize('sender,receiver,expected', [
    ([1,2],[1,2],(None,0)),
    ([1,2],[1,3],(1,0)),
    ([1,2],[1],(1,-1)),
    ([1,2],[1,2,3],(2,1)),
    ([1,2],[],(0,-2)),
])
def test_first_mismatch(sender,receiver,expected):
    assert study.compare_ids(sender,receiver)==expected


def fixture(status='ok', mismatch=True, exact=False):
    config={'model':{'id':'lm','revision':'rev'},'prompt_id':'p','method':{'id':'bins','params':{'block_size':1}},'secret_id':'stage6-main-0001'}
    rid=study.canonical_hash(config)
    text=b'one\r\ntwo\rthree'
    artifact={'sender_token_ids':[1,2,3], 'receiver_token_ids':[1,4,3] if mismatch else [1,2,3],
              'token_sequence_roundtrip_exact':not mismatch,'first_token_mismatch':1 if mismatch else None,'token_count_delta':0}
    result={'run_id':rid,'status':status,'carrier_tokens':3,'token_sequence_roundtrip_exact':not mismatch,
            'first_token_roundtrip_mismatch':1 if mismatch else None,'roundtrip_exact':exact,'ber':0.0 if exact else 0.25,
            'first_mismatch_bit':None if exact else 3}
    summary={'run_id':rid,'status':status,'model_id':'lm','model_revision':'rev','prompt_id':'p','method_id':'bins',
             'method_params_hash':study.canonical_hash(config['method']['params']),'secret_id':config['secret_id'],
             'carrier_tokens':3,'roundtrip_exact':exact,'token_sequence_roundtrip_exact':not mismatch,'ber':result['ber']}
    index={'stego_run_id':rid,'stego_status':status,'model_id':'lm','prompt_id':'p','method_id':'bins','method_point_id':'b1',
           'replicate_id':'r01','article_id':'a','carrier_tokens':3,'stego_text_sha256':study.sha(text),
           'stego_text_source':'stegotext.txt' if status=='ok' else 'failure_diagnostics.json:transport_text'}
    if status=='error':
        result={'run_id':rid,'status':'error','error':{'type':'DecodeError'}}
        artifact.update(failure_phase='decode',sender_token_count=3,receiver_token_count=3,transport_text=text.decode())
        summary.update(carrier_tokens=None,roundtrip_exact=None,token_sequence_roundtrip_exact=None,ber=None)
    return config,result,artifact,summary,index,text,'b1'


def test_cross_tab_preserves_hard_and_exact_with_token_mismatch():
    rows=[study.analyze_run(*fixture('ok',False,True)),study.analyze_run(*fixture('ok',True,True)),
          study.analyze_run(*fixture('ok',True,False)),study.analyze_run(*fixture('error',True))]
    a=study.aggregate(rows)
    assert a['decode_outcomes']=={'exact':2,'soft_failure':1,'hard_failure':1}
    assert a['token_decode_cross_tab']['mismatched_tokens']=={'n':3,'exact':1,'soft_failure':1,'hard_failure':1,'secret_exact_rate_all':1/3}
    assert a['mismatch_position_1based']=={'n':3,'min':2,'median':2,'max':2}
    assert rows[-1]['ber'] is None and rows[-1]['secret_roundtrip_exact'] is None


def test_reject_corrupted_token_metadata():
    args=fixture()
    args[2]['first_token_mismatch']=2
    with pytest.raises(ValueError,match='stored first mismatch'):
        study.analyze_run(*args)


def test_reject_missing_receiver():
    args=fixture('error')
    args[2]['receiver_token_ids']=None
    with pytest.raises(ValueError,match='invalid receiver'):
        study.analyze_run(*args)


def test_reject_normalized_text():
    args=fixture()
    with pytest.raises(ValueError,match='carrier text hash'):
        study.analyze_run(*args[:5],args[5].replace(b'\r\n',b'\n'),args[6])


def test_reject_summary_mismatch():
    args=fixture()
    args[3]['roundtrip_exact']=True
    with pytest.raises(ValueError,match='secret exact mismatch'):
        study.analyze_run(*args)


def test_frozen_membership_and_checksums():
    import json
    manifest=json.loads(study.checked_bytes(ROOT/'results/stage6/dataset_v1.0_manifest.json',study.MANIFEST_SHA))
    assert len(study.frozen_membership(manifest))==1800
    study.checked_bytes(ROOT/'results/stage7/stage6_hash_reconciliation.json',study.RECONCILIATION_SHA)
    manifest['sweeps'][0]['canonical_run_ids'][0]='bad'
    with pytest.raises(ValueError,match='set hash'):
        study.frozen_membership(manifest)


@pytest.fixture
def global_summary(monkeypatch):
    rows = [{'run_id': 'a', 'status': 'ok'}, {'run_id': 'b', 'status': 'error'},
            {'run_id': 'old', 'status': 'ok'}]
    contract = {'summary_index_row_count': 2, 'summary_index_status_counts': {'ok': 1, 'error': 1}}
    monkeypatch.setattr(study, 'FROZEN_SUMMARY_TOTAL_ROWS', 3)
    monkeypatch.setattr(study, 'FROZEN_SUMMARY_EXTRA_IDS_SHA', study.sha(b'old\n'))
    return rows, ['a', 'b'], contract


def test_global_summary_selects_only_canonical(global_summary):
    rows, ids, contract = global_summary
    selected, evidence = study.select_canonical_summaries(rows, ids, contract)
    assert list(selected) == ids
    assert evidence == {'total_rows': 3, 'canonical_rows': 2, 'missing_canonical_count': 0,
                        'noncanonical_rows': 1, 'noncanonical_run_id_set_sha256': study.sha(b'old\n'),
                        'canonical_status_counts': {'ok': 1, 'error': 1}}


@pytest.mark.parametrize('variant,message', [
    ('missing', 'summary missing 1 canonical'),
    ('duplicate', 'duplicate run_id'),
    ('changed_extra', 'noncanonical summary run-id set hash mismatch'),
    ('wrong_count', 'unexpected frozen summary total rows'),
    ('wrong_status', 'canonical summary status counts mismatch'),
])
def test_global_summary_rejects_discrepancies(global_summary, variant, message):
    rows, ids, contract = global_summary
    if variant == 'missing': rows[0]['run_id'] = 'new'
    elif variant == 'duplicate': rows.append(rows[0].copy())
    elif variant == 'changed_extra': rows[2]['run_id'] = 'new'
    elif variant == 'wrong_count': rows.append({'run_id': 'new', 'status': 'ok'})
    elif variant == 'wrong_status': rows[0]['status'] = 'error'
    with pytest.raises(ValueError, match=message):
        study.select_canonical_summaries(rows, ids, contract)
