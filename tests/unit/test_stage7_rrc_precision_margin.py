from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_stage7_ac_precision import inputs
from test_stage7_stego_plan import TinyLM
import stage7_ac_precision as ac
import stage7_rrc_precision_margin as rrc
from vkr_benchmark.errors import (ConfigurationError, ContractError, MethodError,
    RoundtripFailureDiagnostics, attach_roundtrip_failure_diagnostics)
from vkr_benchmark.methods.rrc import RRCPrecisionError
from vkr_benchmark.steganalysis.plan import build_trainval_stego_plan


@pytest.fixture
def planned(inputs, tmp_path, monkeypatch):
    ac_plan,_,_=ac.build_plan()
    monkeypatch.setattr(ac,'PLAN',tmp_path/'ac_plan.json')
    ac.write_once(ac.PLAN,ac.json_bytes(ac_plan))
    monkeypatch.setattr(rrc,'PLAN',tmp_path/'rrc_plan.json')
    monkeypatch.setattr(rrc,'CACHE',tmp_path/'isolated')
    return rrc.build_plan()


def test_plan_preserves_ac_groups_and_frozen_rrc_identity(planned, inputs):
    plan,prepared,_=planned
    assert len(prepared)==len(plan['rows'])==160
    assert plan['groups']==ac.read_json(ac.PLAN)['groups']
    assert plan['ac_plan_sha256']==ac.sha(ac.PLAN.read_bytes())
    split,_=inputs
    baseline=build_trainval_stego_plan(split_manifest=split,frozen_manifest=ac.read_json(ac.FROZEN),project_root=ac.ROOT)
    existing={(r['model_id'],r['prompt_id']):r for r in baseline if r['method_id']=='rrc'}
    for row in plan['rows']:
        old=existing[row['model_id'],row['prompt_id']]
        expected=json.loads(json.dumps(old['canonical_run_config']))
        expected['method']['params']['precision_margin']=row['precision_margin']
        assert row['config']==expected
        if row['precision_margin']==40:
            assert row['run_id']==old['stego_run_id']
    for model in rrc.MODELS:
        rows=[r for r in plan['rows'] if r['model_id']==model]
        assert len(rows)==80
        assert [r['precision_margin'] for r in rows[:5]]==list(rrc.MARGINS)
        assert [r['precision_digits'] for r in rows[:5]]==[309,319,329,349,369]


def test_ac_plan_mutation_rejected(planned):
    ac.PLAN.write_bytes(ac.PLAN.read_bytes()+b'\n')
    with pytest.raises(ConfigurationError,match='AC plan differs'):
        rrc.build_plan()


def test_failure_classification():
    assert rrc.failure_kind(ContractError(rrc.CUTOFF_MESSAGE))=='nontermination'
    assert rrc.failure_kind(RRCPrecisionError('precision exhausted'))=='encoder_precision_failure'
    assert rrc.failure_kind(ContractError('different')) is None
    assert rrc.failure_kind(MethodError('unknown')) is None
    error=RRCPrecisionError('decoder precision exhausted')
    attach_roundtrip_failure_diagnostics(error,RoundtripFailureDiagnostics(
        failure_phase='decode',sender_token_ids=(1,2),payload_bits=1024,secret_bits_read=1024))
    assert rrc.failure_kind(error)=='hard_failure'
    unknown=ContractError(rrc.CUTOFF_MESSAGE)
    attach_roundtrip_failure_diagnostics(unknown,RoundtripFailureDiagnostics(
        failure_phase='decode',sender_token_ids=(1,),payload_bits=1024,secret_bits_read=1024))
    assert rrc.failure_kind(unknown) is None


def test_cutoff_and_precision_failure_persist_resume_without_overwriting(planned, monkeypatch):
    import vkr_benchmark.runner as runner
    from vkr_benchmark.lm import HFCausalLMAdapter
    plan,prepared,prompts=planned
    ac.write_once(rrc.PLAN,ac.json_bytes(plan))
    monkeypatch.setattr(HFCausalLMAdapter,'from_local_config',lambda *_:object())
    calls=[]
    def fail(**kwargs):
        calls.append(kwargs['config'])
        if len(calls)==1:
            raise ContractError(rrc.CUTOFF_MESSAGE)
        raise RRCPrecisionError('precision exhausted')
    monkeypatch.setattr(runner,'run_experiment',fail)
    args=SimpleNamespace(model_id=rrc.MODELS[0],limit=2,resume=False)
    rrc.execute(plan,prepared,prompts,args)
    root=rrc.CACHE/'execution'
    assert [rrc.existing_status(root,r) for r in plan['rows'][:2]]==['nontermination','encoder_precision_failure']
    with pytest.raises(ConfigurationError,match='use --resume'):
        rrc.execute(plan,prepared,prompts,args)
    args.resume=True
    rrc.execute(plan,prepared,prompts,args)
    assert len(calls)==2
    assert not (root/'summary.parquet').exists()
    path=root/'runs'/plan['rows'][0]['run_id']/'result.json'
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ConfigurationError,match='hash mismatch'):
        rrc.existing_status(root,plan['rows'][0])


def test_unknown_error_not_recorded(planned, monkeypatch):
    import vkr_benchmark.runner as runner
    from vkr_benchmark.lm import HFCausalLMAdapter
    plan,prepared,prompts=planned
    ac.write_once(rrc.PLAN,ac.json_bytes(plan))
    monkeypatch.setattr(HFCausalLMAdapter,'from_local_config',lambda *_:object())
    def fail(**kwargs):
        raise ContractError('unexpected failure')
    monkeypatch.setattr(runner,'run_experiment',fail)
    with pytest.raises(ContractError,match='unexpected failure'):
        rrc.execute(plan,prepared,prompts,SimpleNamespace(model_id=rrc.MODELS[0],limit=1,resume=False))
    assert not rrc.CACHE.exists()


@pytest.mark.parametrize('margin',[0,40,60])
def test_real_toy_rrc_pipeline_and_sender_replay(planned,margin):
    from vkr_benchmark.runner import run_experiment
    plan,prepared,prompts=planned
    row=next(r for r in plan['rows'] if r['precision_margin']==margin)
    cfg,_=prepared[row['run_id']]
    lm=TinyLM()
    # Low precision may fail by design, but the classifier must recognize that.
    try:
        output=run_experiment(config=cfg,prompt_registry=prompts,lm_adapter=lm)
    except (ContractError,MethodError) as exc:
        assert margin==0 and rrc.failure_kind(exc) in rrc.STATUSES
        return
    enc=output.roundtrip.encode
    assert enc.payload_bits==1024 and 0<len(enc.carrier_token_ids)<=2048
    diag=RoundtripFailureDiagnostics(failure_phase='decode',sender_token_ids=enc.carrier_token_ids,
                                    payload_bits=enc.payload_bits,secret_bits_read=enc.secret_bits_read)
    metrics=rrc.replay_sender_metrics(cfg,lm,prompts,diag)
    assert metrics['sender_replay_exact'] and metrics['carrier_tokens']==enc.carrier_tokens
    assert metrics['tvd_mean']==output.distribution_distortion_metrics.tvd_mean
    for direction in ('ref_to_stego','stego_to_ref'):
        name=f'kl_{direction}_mean_bits'
        assert metrics[name]==getattr(output.distribution_distortion_metrics,name)


def test_success_and_hard_failure_persistence(planned, monkeypatch):
    import vkr_benchmark.runner as runner
    from vkr_benchmark.lm import HFCausalLMAdapter
    plan,prepared,prompts=planned
    # Use two actual runs at high precision, then inject a receiver-only failure.
    selected=[r for r in plan['rows'] if r['model_id']==rrc.MODELS[0]
              and r['precision_margin'] in (40,60)][:2]
    plan=dict(plan,rows=selected)
    ac.write_once(rrc.PLAN,ac.json_bytes(plan))
    monkeypatch.setattr(HFCausalLMAdapter,'from_local_config',lambda *_:TinyLM())
    original=runner.run_experiment
    def execute_or_fail(**kwargs):
        output=original(**kwargs)
        if kwargs['config'].method.params['precision_margin']==40:
            return output
        enc=output.roundtrip.encode
        exc=RRCPrecisionError('simulated decoder failure')
        attach_roundtrip_failure_diagnostics(exc,RoundtripFailureDiagnostics(
            failure_phase='decode',sender_token_ids=enc.carrier_token_ids,
            payload_bits=enc.payload_bits,secret_bits_read=enc.secret_bits_read))
        raise exc
    monkeypatch.setattr(runner,'run_experiment',execute_or_fail)
    args=SimpleNamespace(model_id=rrc.MODELS[0],limit=2,resume=False)
    rrc.execute(plan,prepared,prompts,args)
    root=rrc.CACHE/'execution'
    assert [rrc.existing_status(root,r) for r in selected]==['ok','hard_failure']
    args.resume=True
    rrc.execute(plan,prepared,prompts,args)
    replay=root/'runs'/selected[1]['run_id']/'sender_replay_metrics.json'
    replay.write_bytes(replay.read_bytes()+b'\n')
    with pytest.raises(ConfigurationError,match='incomplete or unexpected'):
        rrc.existing_status(root,selected[1])
