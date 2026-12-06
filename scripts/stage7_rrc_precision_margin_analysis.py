#!/usr/bin/env python3
"""Read-only audit and analysis of the observed Stage 7 RRC margin cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA = "537a5b1d46ed23a2b18d1fcec0d91f2dae622e0fa7dc9ca225821dbe6825ca47"
AC_SHA = "3bba2773c2e418bb1a718d06b48bd6b39ca0a7eb3af0a13839b3351a5e8f7b0e"
MODELS = ("meta-llama/Llama-3.2-3B", "Qwen/Qwen3-4B-Base")
MARGINS = (0, 10, 20, 40, 60)
METRICS = ("carrier_tokens", "bits_per_token", "entropy_utilization_percent",
           "ppl_raw_lm", "reference_entropy_mean_bits", "ber",
           "kl_ref_to_stego_mean_bits", "kl_stego_to_ref_mean_bits", "tvd_mean",
           "encode_ms_per_token", "decode_ms_per_token")
CUTOFF = "fixed-payload encoder did not terminate before max_carrier_tokens"
FILES = ("config.json", "result.json", "margin_outcome.json")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def require(cond, message):
    if not cond:
        raise ValueError(message)

def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode()

def canonical_id(config):
    return sha(json.dumps(config, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode())[:16]

def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

def verify_plan(raw, ac_raw):
    require(sha(raw) == PLAN_SHA and sha(ac_raw) == AC_SHA, "plan SHA-256 mismatch")
    plan, ac = json.loads(raw), json.loads(ac_raw)
    require(plan["schema_version"] == "stage7.rrc_precision_margin_plan.v1"
            and plan["role"] == "validation_only_diagnostic"
            and plan["ac_plan_sha256"] == AC_SHA and plan["groups"] == ac["groups"],
            "unexpected plan or groups")
    groups = plan["groups"]
    require(len(groups) == 16 and len({g["article_id"] for g in groups}) == 16
            and all(g["partition"] == "validation" for g in groups), "invalid validation groups")
    expected = {(m,g["article_id"],p) for m in MODELS for g in groups for p in MARGINS}
    rows = plan["rows"]
    require(len(rows) == len({r["run_id"] for r in rows}) == 160
            and {(r["model_id"],r["article_id"],r["precision_margin"]) for r in rows} == expected,
            "incomplete plan")
    prompts = {g["article_id"]:g["prompt_id"] for g in groups}
    normalized = {}
    for row in rows:
        c = row["config"]
        m = row["precision_margin"]
        require(canonical_id(c) == row["run_id"]
                and c["model"]["id"] == row["model_id"]
                and c["prompt_id"] == row["prompt_id"] == prompts[row["article_id"]]
                and row["precision_digits"] == 309+m
                and c["method"]["id"] == "rrc"
                and c["method"]["params"] == {"precision_margin":m,"verify_termination":True}
                and c["method"]["implementation_revision"] == "stage5-rrc-decimal-boundaries-v2"
                and c["termination"] == {"mode":"fixed_payload_bits","target_payload_bits":1024,
                                         "max_carrier_tokens":2048}, "invalid planned config")
        nc = json.loads(json.dumps(c))
        del nc["method"]["params"]["precision_margin"]
        k = (row["model_id"],row["article_id"])
        require(normalized.setdefault(k,nc) == nc, "unpaired configuration")
    return plan

def inspect_run(row, blobs):
    rid = row["run_id"]
    c,r,o = (json.loads(blobs[n]) for n in FILES)
    require(c == row["config"] and o["run_id"] == r["run_id"] == rid
            and o["precision_margin"] == row["precision_margin"]
            and o["precision_digits"] == row["precision_digits"]
            and o["result_sha256"] == sha(blobs["result.json"]), f"{rid}: identity/hash mismatch")
    status = o["status"]
    out = {k:row[k] for k in ("run_id","model_id","article_id","prompt_id",
                             "precision_margin","precision_digits")}
    out.update(status=status,generated_carrier_tokens=o["generated_carrier_tokens"],
               termination_retries=o["termination_retries"])
    out.update({k:None for k in METRICS})
    out.update(roundtrip_exact=None,token_sequence_roundtrip_exact=None,
               first_token_mismatch=None,bit_errors=None,error_type=None,error_message=None,
               kl_ref_to_stego_infinite_steps=None,kl_stego_to_ref_infinite_steps=None)
    if status != "ok":
        require(set(blobs) == set(FILES) and r["status"] == "error"
                and o["termination_retries"] is None, f"{rid}: unexpected failure artifacts")
        error = r["error"]
        require((status == "nontermination" and error == {"type":"ContractError","message":CUTOFF}
                 and o["generated_carrier_tokens"] == 2048)
                or (status == "encoder_precision_failure" and error["type"] == "RRCPrecisionError"
                    and o["generated_carrier_tokens"] is None), f"{rid}: unsupported failure")
        out.update(error_type=error["type"],error_message=error["message"])
        return out,None
    require(set(blobs) == set(FILES)|{"token_ids.json"} and r["status"] == "ok",
            f"{rid}: incomplete success")
    t = json.loads(blobs["token_ids.json"])
    a,b = t["sender_token_ids"],t["receiver_token_ids"]
    exact = a == b
    mismatch = None if exact else common_prefix(a,b)
    require(len(a) == r["carrier_tokens"] == o["generated_carrier_tokens"]
            and 0 < len(a) <= 2048 and t["token_count_delta"] == len(b)-len(a)
            and exact == t["token_sequence_roundtrip_exact"] == r["token_sequence_roundtrip_exact"]
            and mismatch == t["first_token_mismatch"] == r["first_token_roundtrip_mismatch"],
            f"{rid}: token transport inconsistency")
    require(r["payload_bits"] == r["expected_length_bits"] == 1024
            and math.isclose(r["bits_per_token"],1024/len(a),abs_tol=1e-12)
            and r["roundtrip_exact"] == (r["decoder_complete"] and r["bit_errors"] == 0
                                        and r["recovered_length_bits"] == 1024)
            and isinstance(o["termination_retries"],int) and o["termination_retries"] >= 0,
            f"{rid}: payload/outcome mismatch")
    require(r["q_mode"] == "analytic_exact", f"{rid}: unexpected Q mode")
    for direction in ("ref_to_stego","stego_to_ref"):
        k = f"kl_{direction}_infinite_steps"
        require(r[k] == 0 and r[f"kl_{direction}_finite_steps"] == len(a),
                f"{rid}: unexpected KL accounting")
        out[k] = r[k]
    require(all(isinstance(r[k],(int,float)) and math.isfinite(r[k]) for k in METRICS),
            f"{rid}: nonfinite or missing metric")
    out.update({k:r[k] for k in METRICS})
    out.update(roundtrip_exact=r["roundtrip_exact"],token_sequence_roundtrip_exact=exact,
               first_token_mismatch=mismatch,bit_errors=r["bit_errors"])
    return out,(a,b)

def summary(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    counts = Counter(r["status"] for r in rows)
    exact = sum(r["roundtrip_exact"] for r in ok)
    return dict(run_count=len(rows),completed_count=len(ok),exact_count=exact,
                soft_failure_count=len(ok)-exact,hard_failure_count=counts["hard_failure"],
                nontermination_count=counts["nontermination"],
                encoder_precision_failure_count=counts["encoder_precision_failure"],
                token_mismatch_count=sum(not r["token_sequence_roundtrip_exact"] for r in ok),
                completion_rate=len(ok)/len(rows),exact_rate_all=exact/len(rows),
                exact_rate_completed=exact/len(ok) if ok else None,
                metrics={k:dict(n=len(ok),median=median(r[k] for r in ok) if ok else None,
                                mean=mean(r[k] for r in ok) if ok else None)
                         for k in METRICS})

def compare(rows, tokens, model, margin):
    index = {(r["article_id"],r["precision_margin"]):r for r in rows if r["model_id"]==model}
    articles = sorted({k[0] for k in index})
    pairs = [(index[a,margin],index[a,40]) for a in articles]
    ok = [(a,b) for a,b in pairs if a["status"] == b["status"] == "ok"]
    prefix = [common_prefix(tokens[a["run_id"]][0],tokens[b["run_id"]][0]) for a,b in ok]
    return dict(model_id=model,precision_margin=margin,baseline_margin=40,
                article_count=len(pairs),both_completed=len(ok),
                status_agreement=sum(a["status"]==b["status"] for a,b in pairs),
                sender_exact_count=sum(tokens[a["run_id"]][0]==tokens[b["run_id"]][0] for a,b in ok),
                receiver_exact_count=sum(tokens[a["run_id"]][1]==tokens[b["run_id"]][1] for a,b in ok),
                secret_exact_flag_agreement=sum(a["roundtrip_exact"]==b["roundtrip_exact"] for a,b in ok),
                common_prefix_median=median(prefix) if prefix else None,
                status_transitions=[dict(article_id=a["article_id"],prompt_id=a["prompt_id"],
                                         variant=a["status"],baseline=b["status"])
                                    for a,b in pairs if a["status"]!=b["status"]],
                paired_deltas={k:dict(n=len(ok),mean=mean(a[k]-b[k] for a,b in ok) if ok else None,
                                     median=median(a[k]-b[k] for a,b in ok) if ok else None,
                                     equal_count=sum(a[k]==b[k] for a,b in ok)) for k in METRICS})

def analyze(plan, runs):
    require(runs.is_dir() and {p.name for p in runs.iterdir() if p.is_dir()}
            == {r["run_id"] for r in plan["rows"]}, "run directory set mismatch")
    rows,tokens,inventory = [],{},{}
    for row in plan["rows"]:
        rid = row["run_id"]
        directory = runs/rid
        names = list(FILES)
        if (directory/"token_ids.json").exists():
            names.append("token_ids.json")
        require(not any((directory/f).exists() for f in
                        ("failure_diagnostics.json","sender_replay_metrics.json")),
                f"{rid}: hard failures require a separate audit")
        blobs = {n:(directory/n).read_bytes() for n in names}
        record,t = inspect_run(row,blobs)
        rows.append(record)
        if t is not None:
            tokens[rid] = t
        inventory.update({f"{rid}/{n}":sha(raw) for n,raw in blobs.items()})
    groups = [dict(model_id=m,precision_margin=p,**summary(
        [r for r in rows if r["model_id"]==m and r["precision_margin"]==p]))
        for m in MODELS for p in MARGINS]
    comparisons = [compare(rows,tokens,m,p) for m in MODELS for p in MARGINS if p!=40]
    csv_out = io.StringIO(newline="")
    writer = csv.DictWriter(csv_out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_bytes = csv_out.getvalue().encode()
    report = dict(schema_version="stage7.rrc_precision_margin_analysis.v1",status="verified",
                  plan_sha256=PLAN_SHA,ac_plan_sha256=AC_SHA,article_groups=16,
                  role="validation_only_diagnostic",test_access="none",inference_repeated=False,
                  source_file_count=len(inventory),source_inventory_sha256=sha(json_bytes(inventory)),
                  source_inventory=inventory,overall=summary(rows),groups=groups,
                  comparisons_to_margin40=comparisons,
                  failed_runs=[r for r in rows if r["status"]!="ok"],
                  derived_sha256={"rrc_precision_margin_runs.csv":sha(csv_bytes)},
                  limitations=["Metrics conditional on successful completion; paired deltas on jointly completed runs.",
                               "No partial token sequences available for encoder failures.",
                               "Analytic Q independent of margin; KL/TVD do not measure actual Decimal rounding.",
                               "Timing is observational, not a randomized timing experiment.",
                               "No inference, direct-token decoding, or step-level metric recomputation."])
    return report,csv_bytes

def write_checked(path,raw):
    if path.exists():
        require(path.read_bytes()==raw,f"refusing to overwrite changed artifact: {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report",action="store_true")
    args = parser.parse_args()
    out = ROOT/"results/stage7/analysis"
    plan = verify_plan((out/"rrc_precision_margin_plan.json").read_bytes(),
                       (out/"ac_precision_plan.json").read_bytes())
    report,csv_bytes = analyze(plan,ROOT/"data/stage7/cache/rrc_precision_margin/execution/runs")
    raw = json_bytes(report)
    if args.write_report:
        artifacts = {out/"rrc_precision_margin_analysis.json":raw,
                     out/"rrc_precision_margin_runs.csv":csv_bytes}
        for path,data in artifacts.items():
            require(not path.exists() or path.read_bytes()==data,
                    f"refusing to overwrite changed artifact: {path}")
        for path,data in artifacts.items():
            write_checked(path,data)
    print(json.dumps(dict(status="verified",plan_sha256=PLAN_SHA,
                         article_groups=16,source_file_count=report["source_file_count"],
                         source_inventory_sha256=report["source_inventory_sha256"],
                         **{k:report["overall"][k] for k in ("run_count","completed_count","exact_count",
                             "soft_failure_count","hard_failure_count","nontermination_count",
                             "encoder_precision_failure_count","token_mismatch_count")},
                         test_access="none",inference_repeated=False,
                         derived_sha256=report["derived_sha256"],report_sha256=sha(raw),
                         report_written=args.write_report),indent=2))

if __name__ == "__main__":
    main()
