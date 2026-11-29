"""Read-only numerical shadow of the unchanged RRC encoder."""
from __future__ import annotations

import hashlib
import math
from decimal import Decimal, localcontext
from statistics import mean

import numpy as np

from vkr_benchmark.diagnostics import analyze_rrc_boundary_precision
from vkr_benchmark.distributions import StepContext, ReferenceDistribution
from vkr_benchmark.errors import ConfigurationError, ContractError
from vkr_benchmark.inputs import create_secret_source
from vkr_benchmark.methods.rrc import _StepDistribution
from vkr_benchmark.runner.experiment import create_method_runtime
from vkr_benchmark.runner.streaming import method_environment_from_builder

CHECKPOINTS = frozenset({1, 64, 128, 256, 512, 1024, 1536, 2048})


def safe_metric(x):
    if x is None:
        return None
    if math.isinf(x) and x > 0:
        return 'inf'
    if not math.isfinite(x):
        raise ContractError('invalid diagnostic metric')
    return float(x)


def boundary_probe(context, environment, precision=349):
    """Compare normalized partitions on the same stored FP32 support.

    FP64 is the Stage-5 sequential cumsum diagnostic, not an encoder.
    Decimal normalized widths are differences of normalized cumulative bounds,
    before mapping onto the current absolute secret interval.
    """
    ref = context.reference
    fp = analyze_rrc_boundary_precision(ref, max_examples=0)
    dist = _StepDistribution.from_context(context, environment, precision=precision)
    p = ref.probabilities[dist.token_ids].astype(np.float64)
    p /= float(np.sum(p, dtype=np.float64))
    with localcontext() as ctx:
        ctx.prec = precision
        normalized = [v / dist.total_weight for v in dist.cumulative_weights]
        widths = [b-a for a,b in zip(normalized, normalized[1:])]
        if any(w <= 0 for w in widths):
            raise ContractError('Decimal normalized support collapsed')
        # Keep Decimal for the difference, even if a width is extremely small.
        decimal_error = max(abs(w-Decimal.from_float(float(v))) for w,v in zip(widths,p))
    result = dict(support_size=fp.support_size, fp64_zero_width_count=fp.zero_width_count,
                  fp64_lost_reference_mass=fp.lost_reference_mass,
                  fp64_first_lost_rank=fp.first_lost_rank,
                  decimal_zero_width_count=0, decimal_precision_digits=precision,
                  decimal_max_abs_width_error_vs_normalized_fp64_p=float(decimal_error))
    for label, metrics in [('fp64',fp.current_distortion),('ideal',fp.ideal_distortion)]:
        for field in ('kl_ref_to_stego_bits','kl_stego_to_ref_bits','tvd'):
            result[f'{label}_{field}'] = safe_metric(getattr(metrics,field))
    return result


def log_width(encoder):
    with localcontext() as ctx:
        # Subtract with full encoder precision, not the global Decimal default.
        ctx.prec = encoder._precision
        width = encoder._right - encoder._left
        if width <= 0:
            raise ContractError('nonpositive actual interval width')
        return float(width.ln() / Decimal(2).ln())


def probability_stats(reference, token_id):
    p = reference.probabilities[reference.token_order].astype(np.float64)
    total = float(np.sum(p, dtype=np.float64))
    p /= total
    selected = float(reference.probabilities[token_id])/total
    if selected <= 0:
        raise ContractError('selected token outside positive support')
    return dict(reference_entropy_bits=float(-np.sum(p*np.log2(p), dtype=np.float64)),
                max_probability=float(p.max()), selected_probability=selected,
                selected_surprisal_bits=-math.log2(selected))


def eos_probability(raw, eos_id):
    """Unmasked raw-logit softmax in FP64; tokenizer EOS only, not generation policy."""
    if eos_id is None:
        return None
    if hasattr(raw, 'detach'):
        raw = raw.detach().float().cpu().numpy()
    a = np.asarray(raw,dtype=np.float64)
    if not 0 <= eos_id < len(a) or not np.all(np.isfinite(a)):
        raise ContractError('invalid raw EOS diagnostic input')
    weights = np.exp(a-a.max())
    return float(weights[eos_id]/weights.sum(dtype=np.float64))


def repetition(ids):
    """Lag agreement within a window, excluding lags with fewer than 16 pairs."""
    a = np.asarray(ids,dtype=np.int64)
    scores = [(lag,float(np.mean(a[lag:]==a[:-lag])))
              for lag in range(1,min(64,len(a)-16)+1)]
    best = max(scores,key=lambda x:x[1]) if scores else (None,None)
    return dict(unique_token_count=len(set(ids)),best_lag=best[0],best_lag_agreement=best[1],
                lag_pair_count=len(ids)-best[0] if best[0] is not None else 0)


def summarize_windows(steps, ids):
    windows=[]
    for start,end in ((0,64),(64,128),(128,256),(256,512),(512,1024),(1024,1536),(1536,2048)):
        block=steps[start:end]
        if not block:
            continue
        eos=[r['raw_eos_probability'] for r in block if r['raw_eos_probability'] is not None]
        windows.append(dict(first_step=start+1,last_step=start+len(block),n=len(block),
            entropy_mean_bits=mean(r['reference_entropy_bits'] for r in block),
            max_probability_mean=mean(r['max_probability'] for r in block),
            selected_surprisal_sum_bits=math.fsum(r['selected_surprisal_bits'] for r in block),
            raw_eos_probability_mean=mean(eos) if eos else None,
            actual_width_reduction_bits=block[0]['previous_log2_width']-block[-1]['actual_log2_width'],
            **repetition(ids[start:end])))
    return windows


def replay(*, config, lm, prompt, builder, eos_id=None):
    if (config.method.method_id != 'rrc' or dict(config.method.params) !=
        {'precision_margin':40,'verify_termination':True} or
        config.termination.mode != 'fixed_payload_bits' or
        config.termination.target_payload_bits != 1024 or config.termination.max_carrier_tokens != 2048 or
        builder.token_space != lm.token_space or builder.policy != config.generation.to_policy()):
        raise ConfigurationError('not the pinned margin40 replay configuration')
    runtime=create_method_runtime(config)
    environment=method_environment_from_builder(builder)
    encoder=runtime.method.create_encoder(config=config.method.params,environment=environment,
        secret_source=create_secret_source(config.secret_id),random_source=runtime.encoder_random_source,
        key=config.method.key,target_payload_bits=1024)
    state=lm.prefill(lm.encode_prompt(prompt))
    initial=log_width(encoder)
    prev=initial
    steps,ids,probes=[],[],[]
    candidates=rejections=0
    for i in range(2048):
        raw,state=lm.next_logits(state)
        ref=builder.build(raw)
        context=StepContext(step_index=i,reference=ref)
        decision=encoder.step(context)
        token=int(decision.token_id)
        if not environment.is_allowed(token):
            raise ContractError('forbidden RRC token')
        ids.append(token)
        s=probability_stats(ref,token)
        actual=log_width(encoder)
        s.update(step=i+1,previous_log2_width=prev,actual_log2_width=actual,
                 local_width_residual_bits=actual-prev+s['selected_surprisal_bits'],
                 raw_eos_probability=eos_probability(raw,eos_id))
        steps.append(s)
        prev=actual
        trace=decision.method_trace
        if trace.get('termination_test') is True:
            candidates+=1
            rejections+=int(trace.get('termination_verified') is False)
        if i+1 in CHECKPOINTS or encoder.done:
            probes.append(dict(step=i+1,**boundary_probe(context,environment)))
        if encoder.done or i+1==2048:
            break
        _,state=lm.next_logits(state,token)
    predicted=initial-math.fsum(r['selected_surprisal_bits'] for r in steps)
    digest=hashlib.sha256(b''.join(t.to_bytes(8,'big') for t in ids)).hexdigest()
    return dict(terminated=bool(encoder.done),generated_carrier_tokens=len(ids),
        token_ids_sha256=digest,termination_candidates=candidates,verification_rejections=rejections,
        initial_log2_width=initial,final_actual_log2_width=prev,final_predicted_log2_width=predicted,
        final_residual_bits=prev-predicted,max_abs_local_residual_bits=max(abs(r['local_width_residual_bits']) for r in steps),
        windows=summarize_windows(steps,ids),boundary_probes=probes,steps=steps)
