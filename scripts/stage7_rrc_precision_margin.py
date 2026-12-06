#!/usr/bin/env python3
"""Stage-7 validation-only RRC Decimal precision-margin experiment."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import stage7_ac_precision as ac
from vkr_benchmark.config import ExperimentConfig, GenerationRunConfig, LocalModelConfig, MethodRunConfig, TerminationConfig
from vkr_benchmark.errors import ConfigurationError, ContractError, MethodError, get_roundtrip_failure_diagnostics
from vkr_benchmark.methods.rrc import RRCPrecisionError, required_precision
from vkr_benchmark.steganalysis.protocol import method_random_material, secret_id_for_prompt
from vkr_benchmark.storage import persist_experiment_execution, persist_failed_run, successful_run_is_complete
from vkr_benchmark.storage.run_store import compute_run_id, materialize_run_config

CACHE = ROOT / 'data/stage7/cache/rrc_precision_margin'
PLAN = ROOT / 'results/stage7/analysis/rrc_precision_margin_plan.json'
MARGINS = (0, 10, 20, 40, 60)
MODELS = ac.MODELS
PAYLOAD = 1024
CAP = 2048
CUTOFF_MESSAGE = 'fixed-payload encoder did not terminate before max_carrier_tokens'
STATUSES = ('ok', 'hard_failure', 'nontermination', 'encoder_precision_failure')


def build_plan():
    # Reconstruct and compare the already committed AC plan rather than selecting anew.
    ac_plan, _, prompts = ac.build_plan()
    if ac.PLAN.read_bytes() != ac.json_bytes(ac_plan):
        raise ConfigurationError('AC plan differs from deterministic reconstruction')
    frozen = ac.read_json(ac.FROZEN)
    points = [p for p in frozen['operating_points'] if p['method_id'] == 'rrc']
    term = dict(mode='fixed_payload_bits', target_payload_bits=PAYLOAD, max_carrier_tokens=CAP)
    if (len(points) != 1 or points[0]['method_point_id'] != 'payload1024-margin40'
            or points[0]['params'] != {'precision_margin': 40, 'verify_termination': True}
            or points[0]['termination'] != term
            or points[0]['implementation_revision'] != 'stage5-rrc-decimal-boundaries-v2'):
        raise ConfigurationError('frozen RRC point changed')
    point = points[0]
    infos = {i['model_id']: i for i in frozen['inputs']['models'].values()}
    rows, prepared = [], {}
    for model_id in MODELS:
        info = infos[model_id]
        model_path = ROOT / info['config_path']
        model = LocalModelConfig.from_json(model_path, project_root=ROOT)
        for group in ac_plan['groups']:
            seed, key = method_random_material(article_id=group['article_id'], method_id='rrc', replicate_id='r01')
            for margin in MARGINS:
                cfg = ExperimentConfig(
                    benchmark_version='1.0', run_kind='normalized', model_config_path=model_path,
                    prompt_id=group['prompt_id'], secret_id=secret_id_for_prompt(group['prompt_id'], 'r01'),
                    method=MethodRunConfig(method_id='rrc', params={'precision_margin': margin, 'verify_termination': True},
                                           implementation_revision=point['implementation_revision'], random_seed=seed, key=key),
                    generation=GenerationRunConfig(), termination=TerminationConfig(**term))
                raw = materialize_run_config(cfg, model)
                run_id = compute_run_id(raw)
                rows.append(dict(run_id=run_id, model_id=model_id, article_id=group['article_id'],
                                 prompt_id=group['prompt_id'], precision_margin=margin,
                                 precision_digits=required_precision(PAYLOAD, margin), config=raw))
                prepared[run_id] = (cfg, model)
    if len(rows) != 160 or len(prepared) != 160:
        raise ConfigurationError('expected 160 unique RRC margin runs')
    plan = dict(schema_version='stage7.rrc_precision_margin_plan.v1', role='validation_only_diagnostic',
                ac_plan_sha256=ac.sha(ac.json_bytes(ac_plan)), selection_seed=741,
                split_sha256=ac_plan['split_sha256'], frozen_manifest_sha256=ac_plan['frozen_manifest_sha256'],
                prompts_sha256=ac_plan['prompts_sha256'], groups=ac_plan['groups'], rows=rows)
    return plan, prepared, prompts


def failure_kind(exc):
    """Only expected algorithm outcomes may continue; infrastructure errors are fatal."""
    diag = get_roundtrip_failure_diagnostics(exc)
    if diag is not None:
        if (isinstance(exc, MethodError) and diag.failure_phase in ('decode', 'text_transport')
                and diag.payload_bits == PAYLOAD and 0 < len(diag.sender_token_ids) <= CAP):
            return 'hard_failure'
        return None
    if type(exc) is ContractError and str(exc) == CUTOFF_MESSAGE:
        return 'nontermination'
    if isinstance(exc, RRCPrecisionError):
        return 'encoder_precision_failure'
    return None


def replay_sender_metrics(cfg, lm, prompts, diag):
    from vkr_benchmark.distributions import ReferenceDistributionBuilder
    from vkr_benchmark.inputs import create_secret_source
    from vkr_benchmark.metrics import (compute_capacity_entropy_metrics, compute_distribution_distortion_metrics,
                                        compute_raw_lm_quality_metrics)
    from vkr_benchmark.runner import create_method_runtime
    from vkr_benchmark.runner.streaming import encode_fixed_payload_bits, method_environment_from_builder
    builder = ReferenceDistributionBuilder(token_space=lm.token_space, policy=cfg.generation.to_policy())
    runtime = create_method_runtime(cfg)
    encoded = encode_fixed_payload_bits(lm_adapter=lm, reference_builder=builder, method=runtime.method,
        method_config=cfg.method.params, environment=method_environment_from_builder(builder),
        prompt_text=prompts.get(cfg.prompt_id).text, target_payload_bits=PAYLOAD, max_carrier_tokens=CAP,
        secret_source=create_secret_source(cfg.secret_id), method_random_source=runtime.encoder_random_source, key=cfg.method.key)
    if (encoded.carrier_token_ids != diag.sender_token_ids or encoded.payload_bits != diag.payload_bits
            or encoded.secret_bits_read != diag.secret_bits_read):
        raise ConfigurationError('hard failure sender replay differs from captured sender')
    cap = compute_capacity_entropy_metrics(payload_bits=encoded.payload_bits, reference_entropies_bits=encoded.step_reference_entropy_bits)
    dist = compute_distribution_distortion_metrics(encoded.step_distribution_distortion)
    quality = compute_raw_lm_quality_metrics(encoded.step_raw_lm_nll_nats)
    result = dict(role='hard_failure_sender_replay', sender_replay_exact=True, payload_bits=cap.payload_bits,
                  carrier_tokens=cap.carrier_tokens, bits_per_token=cap.bits_per_token, entropy_utilization=cap.entropy_utilization,
                  ppl_raw_lm=quality.ppl_raw_lm, tvd_mean=dist.tvd_mean,
                  termination_retries=encoded.finalization.metadata['termination_retries'])
    for direction in ('ref_to_stego', 'stego_to_ref'):
        for suffix in ('mean_bits','median_bits','p95_bits','max_bits','infinite_steps','finite_steps'):
            name = f'kl_{direction}_{suffix}'
            result[name] = getattr(dist, name)
    return {k: ('inf' if isinstance(v, float) and v == math.inf else v) for k,v in result.items()}


def existing_status(root: Path, row: dict):
    directory = root / 'runs' / row['run_id']
    if not directory.exists():
        return None
    if ac.read_json(directory/'config.json') != row['config']:
        raise ConfigurationError('existing config mismatch')
    result = ac.read_json(directory/'result.json')
    outcome = ac.read_json(directory/'margin_outcome.json')
    status = outcome['status']
    if (result['run_id'] != row['run_id'] or outcome['run_id'] != row['run_id']
            or outcome['precision_margin'] != row['precision_margin'] or outcome['precision_digits'] != row['precision_digits']
            or outcome['result_sha256'] != ac.sha((directory/'result.json').read_bytes())):
        raise ConfigurationError('existing outcome identity/hash mismatch')
    if status == 'ok' and result['status'] == 'ok' and successful_run_is_complete(root,row['run_id']):
        if (result['payload_bits'] == PAYLOAD and 0 < result['carrier_tokens'] <= CAP
                and outcome['generated_carrier_tokens'] == result['carrier_tokens']
                and isinstance(outcome['termination_retries'], int) and outcome['termination_retries'] >= 0):
            return status
    if result['status'] == 'error':
        error = result['error']
        if status == 'nontermination' and error == {'type':'ContractError','message':CUTOFF_MESSAGE} and outcome['generated_carrier_tokens'] == CAP:
            return status
        if status == 'encoder_precision_failure' and error['type'] == 'RRCPrecisionError' and outcome['generated_carrier_tokens'] is None:
            return status
        if status == 'hard_failure':
            diag_path = directory/'failure_diagnostics.json'
            replay_path = directory/'sender_replay_metrics.json'
            diag, replay = ac.read_json(diag_path), ac.read_json(replay_path)
            if (diag['failure_phase'] in ('decode','text_transport') and diag['payload_bits'] == PAYLOAD
                    and replay['run_id'] == row['run_id'] and replay['sender_replay_exact'] is True
                    and replay['payload_bits'] == PAYLOAD and replay['carrier_tokens'] == diag['sender_token_count']
                    and outcome['generated_carrier_tokens'] == diag['sender_token_count']
                    and outcome['termination_retries'] == replay['termination_retries']
                    and outcome['diagnostics_sha256'] == ac.sha(diag_path.read_bytes())
                    and outcome['sender_replay_sha256'] == ac.sha(replay_path.read_bytes())):
                return status
    raise ConfigurationError('incomplete or unexpected persisted run: '+row['run_id'])


def execute(plan, prepared, prompts, args):
    from vkr_benchmark.lm import HFCausalLMAdapter
    from vkr_benchmark.runner import run_experiment
    if PLAN.read_bytes() != ac.json_bytes(plan):
        raise ConfigurationError('saved RRC plan differs from deterministic reconstruction')
    rows = [r for r in plan['rows'] if r['model_id'] == args.model_id]
    if args.limit is not None:
        rows = rows[:args.limit]
    root = CACHE/'execution'
    pending = []
    counts = {k:0 for s in STATUSES for k in (s,'skipped_'+s)}
    for row in rows:
        status = existing_status(root,row)
        if status is None:
            pending.append(row)
        elif not args.resume:
            raise ConfigurationError('existing run: use --resume; never overwrite')
        else:
            counts['skipped_'+status] += 1
    if pending:
        lm = HFCausalLMAdapter.from_local_config(prepared[pending[0]['run_id']][1])
        for row in pending:
            cfg, model = prepared[row['run_id']]
            extra = {}
            try:
                output = run_experiment(config=cfg,prompt_registry=prompts,lm_adapter=lm)
            except (MethodError, ContractError) as exc:
                status = failure_kind(exc)
                if status is None:
                    raise
                artifacts = persist_failed_run(config=cfg,model_config=model,error=exc,results_root=root,update_summary=False)
                n, retries = (CAP if status=='nontermination' else None), None
                if status == 'hard_failure':
                    diag = get_roundtrip_failure_diagnostics(exc)
                    replay = replay_sender_metrics(cfg,lm,prompts,diag)
                    replay_path = artifacts.run_directory/'sender_replay_metrics.json'
                    ac.write_once(replay_path,ac.json_bytes(dict(replay,run_id=row['run_id'])))
                    n, retries = replay['carrier_tokens'], replay['termination_retries']
                    extra = dict(diagnostics_sha256=ac.sha((artifacts.run_directory/'failure_diagnostics.json').read_bytes()),
                                 sender_replay_sha256=ac.sha(replay_path.read_bytes()))
            else:
                artifacts = persist_experiment_execution(output,model_config=model,results_root=root,update_summary=False)
                status = 'ok'
                n = output.roundtrip.encode.carrier_tokens
                retries = output.roundtrip.encode.finalization.metadata['termination_retries']
            outcome = dict(run_id=row['run_id'], status=status, precision_margin=row['precision_margin'],
                           precision_digits=row['precision_digits'], generated_carrier_tokens=n, termination_retries=retries,
                           result_sha256=ac.sha(artifacts.result_path.read_bytes()), **extra)
            ac.write_once(artifacts.run_directory/'margin_outcome.json',ac.json_bytes(outcome))
            if existing_status(root,row) != status:
                raise ConfigurationError('persisted run verification failed')
            counts[status] += 1
            print(f"{status} {row['run_id']} {row['prompt_id']} margin={row['precision_margin']} tokens={n}",flush=True)
    print(json.dumps(dict(status='complete',model_id=args.model_id,selected=len(rows),**counts),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    prepare.add_argument('--write-plan',action='store_true')
    run=sub.add_parser('run')
    run.add_argument('--model-id',choices=MODELS,required=True)
    mode=run.add_mutually_exclusive_group(required=True)
    mode.add_argument('--limit',type=int,choices=range(1,81),metavar='N')
    mode.add_argument('--all',action='store_true')
    run.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    plan,prepared,prompts=build_plan()
    if args.command=='prepare':
        payload=ac.json_bytes(plan)
        if PLAN.exists() and PLAN.read_bytes()!=payload:
            raise ConfigurationError('existing RRC plan differs')
        if args.write_plan:
            ac.write_once(PLAN,payload)
        print(json.dumps(dict(status='plan_verified',plan_sha256=ac.sha(payload),plan_written=args.write_plan,
                              ac_plan_sha256=plan['ac_plan_sha256'],article_groups=16,run_count=160,per_model=80,
                              precision_margin=list(MARGINS),precision_digits=[required_precision(PAYLOAD,m) for m in MARGINS],
                              partition='validation',test_access='none'),indent=2))
    else:
        execute(plan,prepared,prompts,args)


if __name__=='__main__':
    main()
