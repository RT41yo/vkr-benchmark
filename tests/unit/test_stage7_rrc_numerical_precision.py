from decimal import Decimal, localcontext
from types import SimpleNamespace
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import pytest

from test_stage7_stego_plan import TinyLM, _toy_config
from vkr_benchmark.config import TerminationConfig
from vkr_benchmark.distributions import ReferenceDistribution, ReferenceDistributionBuilder
from vkr_benchmark.inputs import create_secret_source
from vkr_benchmark.runner.experiment import create_method_runtime
from vkr_benchmark.runner.streaming import encode_fixed_payload_bits, method_environment_from_builder
from vkr_benchmark.steganalysis.rrc_numerical import (
    log_width, probability_stats, eos_probability, repetition, replay,
)
from vkr_benchmark.errors import ConfigurationError
import stage7_rrc_numerical_precision as script


def test_synthetic_fp64_support_loss():
    out=script.synthetic()
    assert out['well_separated']['fp64_zero_width_count']==0
    tiny=out['tiny_tail']
    assert tiny['fp64_zero_width_count']==1 and tiny['decimal_zero_width_count']==0
    assert tiny['fp64_kl_ref_to_stego_bits']=='inf'
    assert 0<tiny['fp64_lost_reference_mass']<1.1e-20
    json.dumps(out,allow_nan=False)


def test_full_precision_subtraction():
    with localcontext() as ctx:
        ctx.prec=349
        left=Decimal(2)**1023
        right=left+Decimal('0.25')
    assert log_width(SimpleNamespace(_left=left,_right=right,_precision=349))==-2


def test_probabilities_normalized_and_raw_eos():
    ref=ReferenceDistribution(np.array([0.5,0.25,0.25],dtype=np.float32))
    s=probability_stats(ref,1)
    assert s['reference_entropy_bits']==1.5 and s['selected_surprisal_bits']==2
    assert eos_probability(np.zeros(4),0)==.25
    assert eos_probability(np.zeros(4),None) is None


def test_repetition_and_short_window():
    assert repetition([1,2,3]*40)['best_lag']==3
    assert repetition([1,2])['best_lag'] is None


def test_replay_matches_unchanged_toy_sender():
    cfg=_toy_config('rrc',{'precision_margin':40,'verify_termination':True},key='rrc-toy-key',
        termination=TerminationConfig(mode='fixed_payload_bits',target_payload_bits=1024,max_carrier_tokens=2048))
    lm=TinyLM()
    builder=ReferenceDistributionBuilder(token_space=lm.token_space,policy=cfg.generation.to_policy())
    out=replay(config=cfg,lm=lm,prompt='prompt',builder=builder,eos_id=0)
    runtime=create_method_runtime(cfg)
    original=encode_fixed_payload_bits(lm_adapter=lm,reference_builder=builder,method=runtime.method,
        method_config=cfg.method.params,environment=method_environment_from_builder(builder),prompt_text='prompt',
        target_payload_bits=1024,max_carrier_tokens=2048,secret_source=create_secret_source(cfg.secret_id),
        method_random_source=runtime.encoder_random_source,key=cfg.method.key)
    digest=hashlib.sha256(b''.join(int(t).to_bytes(8,'big') for t in original.carrier_token_ids)).hexdigest()
    assert out['terminated'] and out['token_ids_sha256']==digest
    assert len(out['steps'])==len(original.carrier_token_ids)
    assert abs(out['final_residual_bits'])<1e-8
    assert out['boundary_probes'][-1]['step']==len(original.carrier_token_ids)
    assert sum(w['n'] for w in out['windows'])==len(original.carrier_token_ids)
    assert 'rrc-toy-key' not in json.dumps(out,allow_nan=False)


def test_match_checks_hash_and_prior_width():
    expected=dict(terminated=False,generated_carrier_tokens=2048,token_ids_sha256='a',prior_final_log2_width=576.316143)
    out=dict(terminated=False,generated_carrier_tokens=2048,token_ids_sha256='a',final_actual_log2_width=576.3161431)
    assert script.matches(out,expected)
    assert not script.matches(dict(out,token_ids_sha256='b'),expected)
    assert not script.matches(dict(out,final_actual_log2_width=576.4),expected)
