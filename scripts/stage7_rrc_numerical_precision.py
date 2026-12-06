#!/usr/bin/env python3
"""Stage 7 offline boundary probe and two targeted, unchanged RRC replays."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import stage7_rrc_precision_margin as margin
import stage7_rrc_precision_margin_analysis as analysis
from vkr_benchmark.distributions import ReferenceDistributionBuilder, StepContext
from vkr_benchmark.lm import HFCausalLMAdapter, TokenSpace
from vkr_benchmark.runner.streaming import method_environment_from_builder
from vkr_benchmark.distributions import GenerationPolicy
from vkr_benchmark.steganalysis.rrc_numerical import boundary_probe, replay
import numpy as np

OUT=ROOT/'results/stage7/analysis'
REPORT_SHA='25d03c7a5932181a4e4659ad5e1a61e3147b526738e8edd9a78d6c09629fb20f'
PRIOR_SHA='4fb261012803453701172a999a9e4d876a1ed16a5cb842acc84f0d9fe03e49a1'
CASES={'meta-llama/Llama-3.2-3B':'b3910f11e36785fa','Qwen/Qwen3-4B-Base':'0b0e22af25613edb'}


def sources():
    plan,prepared,prompts=margin.build_plan()
    analysis.require(margin.PLAN.read_bytes()==margin.ac.json_bytes(plan),'plan reconstruction differs')
    analysis.verify_plan(margin.PLAN.read_bytes(),margin.ac.PLAN.read_bytes())
    raw=(OUT/'rrc_precision_margin_analysis.json').read_bytes()
    analysis.require(analysis.sha(raw)==REPORT_SHA,'margin analysis report changed')
    report=json.loads(raw)
    inv=report['source_inventory']
    runs=margin.CACHE/'execution/runs'
    previous_path=ROOT/'results/stage7/rrc_nontermination_replay.json'
    analysis.require(analysis.sha(previous_path.read_bytes())==PRIOR_SHA,'prior replay report changed')
    previous=json.loads(previous_path.read_bytes())
    analysis.require(previous['run_id']==CASES[margin.MODELS[1]] and previous['status']=='reproduced', 'old replay mismatch')
    expected={}
    for model,rid in CASES.items():
        row=next(r for r in plan['rows'] if r['run_id']==rid)
        analysis.require(row['model_id']==model and row['prompt_id']=='s7p0082' and row['precision_margin']==40,'wrong diagnostic case')
        names=list(analysis.FILES)+(['token_ids.json'] if model==margin.MODELS[0] else [])
        blobs={n:(runs/rid/n).read_bytes() for n in names}
        analysis.require(all(analysis.sha(v)==inv[f'{rid}/{n}'] for n,v in blobs.items()),'source hash mismatch')
        record,tokens=analysis.inspect_run(row,blobs)
        if model==margin.MODELS[0]:
            analysis.require(record['status']=='ok','expected completed control')
            digest=hashlib.sha256(b''.join(int(t).to_bytes(8,'big') for t in tokens[0])).hexdigest()
            expected[model]=dict(run_id=rid,terminated=True,generated_carrier_tokens=record['carrier_tokens'],token_ids_sha256=digest)
        else:
            analysis.require(record['status']=='nontermination','expected recorded cutoff')
            old=previous['replays'][0]
            analysis.require(all(r['token_ids_sha256']==old['token_ids_sha256'] for r in previous['replays']), 'old replay digest differs')
            expected[model]=dict(run_id=rid,**{k:old[k] for k in ('terminated','generated_carrier_tokens','token_ids_sha256','termination_candidates','verification_rejections')},
                prior_final_log2_width=old['snapshots'][-1]['interval_log2_width'])
        group=next(g for g in plan['groups'] if g['prompt_id']==row['prompt_id'])
        prompt=prompts.get(row['prompt_id']).text
        analysis.require(analysis.sha(prompt.encode())==group['context_sha256'],'prompt hash mismatch')
    return prepared,prompts,expected,analysis.sha(previous_path.read_bytes())


def synthetic():
    from vkr_benchmark.distributions import ReferenceDistribution
    builder=ReferenceDistributionBuilder(token_space=TokenSpace(3,3,frozenset()),policy=GenerationPolicy())
    env=method_environment_from_builder(builder)
    return {name:boundary_probe(StepContext(0,ReferenceDistribution(np.array(p,dtype=np.float32))),env)
            for name,p in [('well_separated',[.5,.25,.25]),('tiny_tail',[.5,.5,1e-20])]}


def matches(out,expected):
    keys=('terminated','generated_carrier_tokens','token_ids_sha256','termination_candidates','verification_rejections')
    return all(out[k]==expected[k] for k in keys if k in expected) and (
        'prior_final_log2_width' not in expected or abs(out['final_actual_log2_width']-expected['prior_final_log2_width'])<=1e-5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    run=sub.add_parser('replay')
    run.add_argument('--model-id',required=True,choices=margin.MODELS)
    args=parser.parse_args()
    prepared,prompts,expected,prior_sha=sources()
    base=dict(plan_sha256=analysis.PLAN_SHA,margin_report_sha256=REPORT_SHA,prior_replay_sha256=prior_sha,
              test_access='none',role='targeted_validation_diagnostic')
    if args.command=='prepare':
        print(json.dumps(dict(status='verified',**base,cases=expected,synthetic=synthetic()),indent=2,allow_nan=False))
        return 0
    model=args.model_id
    slug='llama-3.2-3b' if model==margin.MODELS[0] else 'qwen3-4b-base'
    path=OUT/f'rrc_numerical_{slug}.json'
    analysis.require(not path.exists(),f'refuse to overwrite {path}')
    cfg,model_cfg=prepared[CASES[model]]
    lm=HFCausalLMAdapter.from_local_config(model_cfg)
    builder=ReferenceDistributionBuilder(token_space=lm.token_space,policy=cfg.generation.to_policy())
    eos=getattr(lm._tokenizer,'eos_token_id',None)
    out=replay(config=cfg,lm=lm,prompt=prompts.get(cfg.prompt_id).text,builder=builder,eos_id=eos)
    match=matches(out,expected[model])
    report=dict(schema_version='stage7.rrc_numerical.v1',status='matched' if match else 'mismatch',**base,
                model_id=model,model_revision=model_cfg.revision,prompt_id=cfg.prompt_id,expected=expected[model],
                tokenizer_eos_id=eos,synthetic=synthetic(),replay=out)
    raw=analysis.json_bytes(report)
    margin.ac.write_once(path,raw)
    print(json.dumps(dict(status=report['status'],model_id=model,run_id=CASES[model],
                          generated_carrier_tokens=out['generated_carrier_tokens'],terminated=out['terminated'],
                          final_actual_log2_width=out['final_actual_log2_width'],final_predicted_log2_width=out['final_predicted_log2_width'],
                          final_residual_bits=out['final_residual_bits'],max_abs_local_residual_bits=out['max_abs_local_residual_bits'],
                          windows=out['windows'],boundary_probes=out['boundary_probes'],report_sha256=analysis.sha(raw)),indent=2,allow_nan=False))
    return 0 if match else 2

if __name__=='__main__':
    sys.exit(main())
