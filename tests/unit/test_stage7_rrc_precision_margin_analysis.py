from __future__ import annotations
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import stage7_rrc_precision_margin_analysis as a

def sample(status="ok"):
    c={"secret_id":"example"}
    rid=a.canonical_id(c)
    row=dict(run_id=rid,model_id=a.MODELS[0],article_id="a",prompt_id="p",
             precision_margin=0,precision_digits=309,config=c)
    r=dict(run_id=rid,status="error")
    o=dict(run_id=rid,precision_margin=0,precision_digits=309,status=status,
           generated_carrier_tokens=None,termination_retries=None)
    docs={"config.json":c,"result.json":r,"margin_outcome.json":o}
    if status=="ok":
        r.update({k:0.0 for k in a.METRICS})
        r.update(status="ok",carrier_tokens=2,bits_per_token=512,payload_bits=1024,
                 expected_length_bits=1024,recovered_length_bits=1024,
                 decoder_complete=True,bit_errors=0,roundtrip_exact=True,
                 token_sequence_roundtrip_exact=True,first_token_roundtrip_mismatch=None,
                 q_mode="analytic_exact",kl_ref_to_stego_finite_steps=2,
                 kl_stego_to_ref_finite_steps=2,kl_ref_to_stego_infinite_steps=0,
                 kl_stego_to_ref_infinite_steps=0)
        o.update(generated_carrier_tokens=2,termination_retries=0)
        docs["token_ids.json"]=dict(sender_token_ids=[1,2],receiver_token_ids=[1,2],
                                    token_count_delta=0,token_sequence_roundtrip_exact=True,
                                    first_token_mismatch=None)
    elif status=="nontermination":
        r["error"]=dict(type="ContractError",message=a.CUTOFF)
        o["generated_carrier_tokens"]=2048
    else:
        r["error"]=dict(type="RRCPrecisionError",message="precision exhausted")
    return row,docs

def pack(docs):
    docs["margin_outcome.json"]["result_sha256"]=a.sha(a.json_bytes(docs["result.json"]))
    return {n:a.json_bytes(v) for n,v in docs.items()}

def test_exact():
    row,docs=sample()
    r,t=a.inspect_run(row,pack(docs))
    assert r["roundtrip_exact"] and t==([1,2],[1,2])

def test_cutoff_retained():
    row,docs=sample("nontermination")
    r,t=a.inspect_run(row,pack(docs))
    assert r["generated_carrier_tokens"]==2048 and r["ber"] is None and t is None
    assert a.summary([r])["completion_rate"]==0

def test_precision_failure_retained():
    row,docs=sample("encoder_precision_failure")
    r,t=a.inspect_run(row,pack(docs))
    assert r["carrier_tokens"] is None and r["roundtrip_exact"] is None and t is None
    assert a.summary([r])["encoder_precision_failure_count"]==1

def test_soft_failure_retained():
    row,docs=sample()
    docs["token_ids.json"].update(receiver_token_ids=[1,3],token_sequence_roundtrip_exact=False,
                                  first_token_mismatch=1)
    docs["result.json"].update(roundtrip_exact=False,bit_errors=1,ber=1/1024,
                               token_sequence_roundtrip_exact=False,first_token_roundtrip_mismatch=1)
    r,_=a.inspect_run(row,pack(docs))
    assert a.summary([r])["soft_failure_count"]==1 and r["first_token_mismatch"]==1

def test_hash_and_token_rejection():
    row,docs=sample()
    blobs=pack(docs)
    blobs["result.json"]+=b"\n"
    with pytest.raises(ValueError,match="identity/hash"):
        a.inspect_run(row,blobs)
    docs["token_ids.json"]["receiver_token_ids"]=[1,3]
    with pytest.raises(ValueError,match="token transport"):
        a.inspect_run(row,pack(docs))

def test_plan_hash_rejection():
    with pytest.raises(ValueError,match="SHA-256"):
        a.verify_plan(b"{}",b"{}")

def test_comparison_keeps_failed_pairs():
    rows=[];tokens={}
    for m,status in [(0,"encoder_precision_failure"),(40,"ok")]:
        row,docs=sample(status)
        row.update(precision_margin=m,precision_digits=309+m,run_id=str(m))
        docs["result.json"]["run_id"]=str(m)
        docs["margin_outcome.json"].update(run_id=str(m),precision_margin=m,precision_digits=309+m)
        r,t=a.inspect_run(row,pack(docs))
        rows.append(r)
        if t: tokens[str(m)]=t
    c=a.compare(rows,tokens,a.MODELS[0],0)
    assert c["both_completed"]==0 and c["status_agreement"]==0
    assert c["status_transitions"][0]["variant"]=="encoder_precision_failure"
    assert c["paired_deltas"]["ber"]["mean"] is None

def test_write_checked(tmp_path):
    p=tmp_path/"a.json"
    a.write_checked(p,b"one")
    a.write_checked(p,b"one")
    with pytest.raises(ValueError,match="refusing"):
        a.write_checked(p,b"two")
    assert p.read_bytes()==b"one"
