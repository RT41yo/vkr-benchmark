#!/usr/bin/env python3
"""Verify frozen Stage-7 analysis inputs and render deterministic commit-safe SVG figures.

No model inference, training, tokenizer use, or frozen Stage-6 mutation is performed.
The script consumes already-saved aggregate reports, raw final detector scores, and
local RoBERTa training summaries whose SHA-256 values were frozen by prior audits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import html
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/stage7/figures"
ANALYSIS = ROOT / "results/stage7/analysis"

EXPECTED = {
    "results/stage7/final_evaluation_report.json": "9249515e6a4d2e49a71d0d7a50acbbfc0065a98f57533990f0c86d157e6987b9",
    "results/stage7/predictions/raw/final_test_predictions.jsonl": "fc321b9f0d1dd2d7ad2c15376e19e6f872764beb20c426b58e39a83ed622f521",
    "results/stage7/quality_controls_report.json": "20963abc38b30bac4d4c9fa54f8ca370e517b4ff804f7b95a9db13b6a5a56035",
    "results/stage7/analysis/tokenization_analysis.json": "90328040c06ac195d1f308224ca67e1819a47dc8e6dfb60bbdc2ac68ef76fd02",
    "results/stage7/analysis/rrc_precision_margin_analysis.json": "25d03c7a5932181a4e4659ad5e1a61e3147b526738e8edd9a78d6c09629fb20f",
    "results/stage7/analysis/rrc_numerical_llama-3.2-3b.json": "3dcfaca97ad94a0acda56c3dd090b858067d208e2f3a0f2733a2f263e8252e1d",
    "results/stage7/analysis/rrc_numerical_qwen3-4b-base.json": "b2b802fbea0d87e57ab950126c9b9a3b095032889d4ae8edb10cc87257d00d10",
    "results/stage7/analysis/rrc_unmatched_length.json": "93d8160b046a421b9191a3917856b99fb86dbd8916939bf2aa66f859fca6c000",
    "results/stage7/analysis/ac_precision_analysis.json": "0e0d1122685a944cb3bb053406b6665b068a970d852c6e63a48df8260a983445",
    "results/stage7/roberta_primary_audit.json": "bdcdd4443418e2d6b529d1cdea334ba23c08523c6e5e12614fb2aea6e54d37f5",
    "results/stage7/roberta_epochs8_comparison.json": "f63797ffd2c1180a159230f22f31ab80012e57bff7a771bc446984f325016c89",
    "results/stage7/final_evaluation_lock.json": "ba88ee49f92d7c12b64c7baad7329e10f6af463ab8b0857d2f27e900ed2654ce",
}

MODELS = {
    "meta-llama/Llama-3.2-3B": ("llama-3.2-3b", "Llama-3.2-3B"),
    "Qwen/Qwen3-4B-Base": ("qwen3-4b-base", "Qwen3-4B-Base"),
}
COLORS = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2"]
TEXT = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
BORDER = "#d1d5db"
BG = "#ffffff"
CHANCE = "#9ca3af"


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _write_checked(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite differing figure: {path}")
        return
    path.write_bytes(raw)


def _svg(width: int, height: int, body: str, title: str) -> bytes:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">\n'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BG}"/>\n'
        f'{body}\n</svg>\n'
    ).encode("utf-8")


def _text(x: float, y: float, value: object, size: int = 14, anchor: str = "start",
          weight: str = "400", fill: str = TEXT, rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="DejaVu Sans,Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
            f'fill="{fill}"{transform}>{_esc(value)}</text>')


def _line(x1, y1, x2, y2, stroke=TEXT, width=1.5, dash: str | None = None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>')


def _rect(x, y, w, h, fill="none", stroke="none", sw=1, rx=0, opacity=1.0) -> str:
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}" opacity="{opacity}"/>')


def _circle(x, y, r=3.5, fill=TEXT, stroke="none", sw=1) -> str:
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>')


def _polyline(points: Sequence[tuple[float, float]], stroke=TEXT, width=2.2, dash=None) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{d}/>')


def _scale(value: float, lo: float, hi: float, a: float, b: float) -> float:
    if hi <= lo:
        return (a + b) / 2
    return a + (value - lo) * (b - a) / (hi - lo)


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, count - 1)
    power = 10 ** math.floor(math.log10(raw))
    frac = raw / power
    step = (1 if frac <= 1 else 2 if frac <= 2 else 2.5 if frac <= 2.5 else 5 if frac <= 5 else 10) * power
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5:
        if v >= lo - step * 0.25:
            ticks.append(v)
        v += step
    return ticks


def _panel_axes(x0, y0, w, h, ylo, yhi, ylabel, xlabel="Epoch", xticks=None, yfmt=".2f") -> str:
    parts = [_rect(x0, y0, w, h, fill="#ffffff", stroke=BORDER)]
    for t in _nice_ticks(ylo, yhi, 5):
        y = _scale(t, ylo, yhi, y0 + h, y0)
        parts += [_line(x0, y, x0 + w, y, GRID, 1), _text(x0 - 10, y + 5, format(t, yfmt), 12, "end", fill=MUTED)]
    if xticks:
        for t in xticks:
            x = _scale(t, min(xticks), max(xticks), x0, x0 + w)
            parts += [_line(x, y0 + h, x, y0 + h + 5, BORDER, 1), _text(x, y0 + h + 22, t, 12, "middle", fill=MUTED)]
    if xlabel:
        parts.append(_text(x0 + w/2, y0 + h + 44, xlabel, 13, "middle", fill=MUTED))
    parts.append(_text(x0 - 54, y0 + h/2, ylabel, 13, "middle", fill=MUTED, rotate=-90))
    return "\n".join(parts)


def verify_inputs() -> dict:
    hashes = {}
    for rel, expected in EXPECTED.items():
        path = ROOT / rel
        if not path.is_file():
            raise ValueError(f"missing frozen input: {rel}")
        actual = _sha(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: {actual} != {expected}")
        hashes[rel] = actual

    audit = _json(ROOT / "results/stage7/roberta_primary_audit.json")
    if audit.get("status") != "verified" or audit.get("detector_count") != 6 or audit.get("test_access") != "none":
        raise ValueError("unexpected primary RoBERTa audit")
    expected_primary = {(r["model_id"], int(r["seed"])): r["summary_sha256"] for r in audit["runs"]}
    for (model, seed), expected in expected_primary.items():
        slug = MODELS[model][0]
        rel = f"results/stage7/checkpoints/roberta/{slug}/seed-{seed}/summary.json"
        path = ROOT / rel
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"primary training summary missing or changed: {rel}")
        summary = _json(path)
        if len(summary.get("history", [])) != 4 or summary.get("best_epoch") != 4:
            raise ValueError(f"unexpected primary training history: {rel}")
        hashes[rel] = expected

    comp = _json(ROOT / "results/stage7/roberta_epochs8_comparison.json")
    if comp.get("status") != "validation_only_exploratory" or comp.get("test_access") != "none":
        raise ValueError("unexpected E8 comparison report")
    for model_row in comp["models"]:
        model = model_row["model_id"]
        slug = MODELS[model][0]
        for row in model_row["per_seed"]:
            seed = int(row["seed"])
            rel = f"results/stage7/checkpoints/roberta_epochs8/{slug}/seed-{seed}/summary.json"
            path = ROOT / rel
            expected = row["ablation_summary_sha256"]
            if not path.is_file() or _sha(path) != expected:
                raise ValueError(f"E8 training summary missing or changed: {rel}")
            hashes[rel] = expected

    final = _json(ROOT / "results/stage7/final_evaluation_report.json")
    if final.get("status") != "complete" or final.get("row_count") != 64 or final.get("point_rows") != 60:
        raise ValueError("unexpected final evaluation report shape")
    qc = _json(ROOT / "results/stage7/quality_controls_report.json")
    if qc.get("status") != "complete" or qc.get("row_count") != 64 or qc.get("test_used_for_selection") is not False:
        raise ValueError("unexpected QC report shape")
    tok = _json(ANALYSIS / "tokenization_analysis.json")
    if tok.get("status") != "verified" or tok.get("overall", {}).get("n") != 1800:
        raise ValueError("unexpected tokenization report")
    margin = _json(ANALYSIS / "rrc_precision_margin_analysis.json")
    if margin.get("status") != "verified" or margin.get("overall", {}).get("run_count") != 160:
        raise ValueError("unexpected RRC precision-margin report")
    return hashes


def training_svg(model_id: str) -> bytes:
    slug, label = MODELS[model_id]
    summaries = []
    for seed in (711, 712, 713):
        p = ROOT / f"results/stage7/checkpoints/roberta/{slug}/seed-{seed}/summary.json"
        summaries.append((seed, _json(p)))
    width, height = 1000, 720
    x0, w = 105, 820
    top_y, ph = 90, 235
    bot_y = 405
    losses = [r["mean_batch_loss"] for _, s in summaries for r in s["history"]]
    aucs = [r["validation_roc_auc"] for _, s in summaries for r in s["history"]]
    yloss_lo, yloss_hi = min(losses) - 0.02, max(losses) + 0.02
    yauc_lo = max(0.65, min(aucs) - 0.025)
    yauc_hi = min(1.0, max(aucs) + 0.025)
    body = [_text(40, 42, f"RoBERTa training — {label}", 24, weight="700"),
            _text(40, 68, "Primary 4-epoch runs; seed 713 is the frozen selected checkpoint", 13, fill=MUTED),
            _panel_axes(x0, top_y, w, ph, yloss_lo, yloss_hi, "Mean batch loss", xlabel="", xticks=[1,2,3,4], yfmt=".2f"),
            _panel_axes(x0, bot_y, w, ph, yauc_lo, yauc_hi, "Validation ROC-AUC", xticks=[1,2,3,4], yfmt=".3f")]
    for idx, (seed, summary) in enumerate(summaries):
        color = COLORS[idx]
        lw = 4 if seed == 713 else 2.2
        for y0, key, lo, hi in [(top_y, "mean_batch_loss", yloss_lo, yloss_hi), (bot_y, "validation_roc_auc", yauc_lo, yauc_hi)]:
            pts = []
            for row in summary["history"]:
                x = _scale(row["epoch"], 1, 4, x0, x0+w)
                y = _scale(row[key], lo, hi, y0+ph, y0)
                pts.append((x,y))
            body.append(_polyline(pts, color, lw))
            for x,y in pts:
                body.append(_circle(x,y,4.0 if seed == 713 else 3.2,color))
    lx = 650
    for idx, seed in enumerate((711,712,713)):
        y = 55
        x = lx + idx*105
        body += [_line(x, y, x+28, y, COLORS[idx], 4 if seed==713 else 2.2),
                 _text(x+35,y+5,f"seed {seed}",12,fill=TEXT,weight="700" if seed==713 else "400")]
    return _svg(width,height,"\n".join(body),f"RoBERTa training {label}")


def e4_e8_svg() -> bytes:
    comp = _json(ROOT / "results/stage7/roberta_epochs8_comparison.json")
    width, height = 1000, 520
    x0, y0, w, h = 105, 95, 820, 320
    values = [r[k] for m in comp["models"] for r in m["per_seed"] for k in ("primary_validation_roc_auc","ablation_validation_roc_auc")]
    lo, hi = min(values)-0.01, max(values)+0.01
    body = [_text(40,42,"RoBERTa E4 vs E8 validation ablation",24,weight="700"),
            _text(40,68,"Validation-only; E8 uses a different 8-epoch linear LR schedule and does not replace the primary detector",13,fill=MUTED),
            _rect(x0,y0,w,h,fill="#ffffff",stroke=BORDER)]
    for t in _nice_ticks(lo,hi,6):
        y=_scale(t,lo,hi,y0+h,y0)
        body += [_line(x0,y,x0+w,y,GRID,1),_text(x0-10,y+5,f"{t:.3f}",12,"end",fill=MUTED)]
    groups=[]
    for mi,m in enumerate(comp["models"]):
        model_label=MODELS[m["model_id"]][1]
        for row in m["per_seed"]:
            groups.append((model_label,row))
    spacing=w/(len(groups)+1)
    for i,(model_label,row) in enumerate(groups,1):
        x=x0+spacing*i
        yp=_scale(row["primary_validation_roc_auc"],lo,hi,y0+h,y0)
        ya=_scale(row["ablation_validation_roc_auc"],lo,hi,y0+h,y0)
        body += [_line(x,yp,x,ya,CHANCE,2),_circle(x,yp,5,COLORS[0]),_circle(x,ya,5,COLORS[1]),
                 _text(x,y0+h+20,str(row["seed"]),11,"middle",fill=MUTED)]
        if i in (2,5):
            body.append(_text(x,y0+h+45,model_label,13,"middle",weight="600"))
    body += [_circle(670,55,5,COLORS[0]),_text(684,60,"Primary E4",12),
             _circle(790,55,5,COLORS[1]),_text(804,60,"E8 ablation",12),
             _text(x0+w/2,y0+h+70,"Seed",13,"middle",fill=MUTED),
             _text(x0-62,y0+h/2,"Validation ROC-AUC",13,"middle",fill=MUTED,rotate=-90)]
    return _svg(width,height,"\n".join(body),"RoBERTa E4 vs E8 validation ablation")


def _roc_points(labels: Sequence[int], scores: Sequence[float]) -> list[tuple[float,float]]:
    if len(labels) != len(scores) or set(labels) != {0,1}:
        raise ValueError("ROC requires aligned scores with both classes")
    order=sorted(range(len(scores)), key=lambda i:(-scores[i], i))
    pos=sum(labels); neg=len(labels)-pos
    tp=fp=0
    points=[(0.0,0.0)]
    last=None
    for i in order:
        s=scores[i]
        if last is not None and s != last:
            points.append((fp/neg,tp/pos))
        if labels[i]==1: tp+=1
        else: fp+=1
        last=s
    points.append((fp/neg,tp/pos))
    # remove exact consecutive duplicates
    out=[]
    for p in points:
        if not out or p != out[-1]: out.append(p)
    return out


def _load_predictions() -> list[dict]:
    path=ROOT/"results/stage7/predictions/raw/final_test_predictions.jsonl"
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip(): rows.append(json.loads(line))
    if len(rows) != 7200:
        raise ValueError(f"expected 7200 final test prediction rows, got {len(rows)}")
    return rows


def pooled_roc_svg(model_id: str) -> bytes:
    slug,label=MODELS[model_id]
    rows=_load_predictions()
    final=_json(ROOT/"results/stage7/final_evaluation_report.json")
    auc_lookup={(r["model_id"],r["detector"]):r["roc_auc"] for r in final["results"] if r["scope"]=="pooled"}
    width,height=760,720
    x0,y0,w,h=90,85,570,480
    body=[_text(35,42,f"Pooled test ROC — {label}",24,weight="700"),
          _text(35,67,"External Stage-6 test; same pooled score function across all 15 operating points",13,fill=MUTED),
          _rect(x0,y0,w,h,fill="#ffffff",stroke=BORDER),_line(x0,y0+h,x0+w,y0,CHANCE,1.5,"6 6")]
    for t in [0,.2,.4,.6,.8,1.0]:
        x=x0+t*w; y=y0+h-t*h
        body += [_line(x,y0+h,x,y0+h+5,BORDER,1),_text(x,y0+h+22,f"{t:.1f}",11,"middle",fill=MUTED),
                 _line(x0-5,y,x0,y,BORDER,1),_text(x0-10,y+4,f"{t:.1f}",11,"end",fill=MUTED)]
        if t not in (0,1):
            body += [_line(x,y0,x,y0+h,GRID,1),_line(x0,y,x0+w,y,GRID,1)]
    detectors=[("roberta_e4","RoBERTa E4",COLORS[0]),("tfidf_logreg","TF-IDF + LR",COLORS[1])]
    for det,det_label,color in detectors:
        rr=[r for r in rows if r["model_id"]==model_id and r["detector"]==det]
        labels=[int(r["label"]) for r in rr]; scores=[float(r["score_stego"]) for r in rr]
        pts=[(x0+fpr*w,y0+h-tpr*h) for fpr,tpr in _roc_points(labels,scores)]
        body.append(_polyline(pts,color,2.8))
        auc=auc_lookup[(model_id,det)]
        ly=665 if det=="roberta_e4" else 690
        body += [_line(420,ly-5,450,ly-5,color,3),_text(460,ly,f"{det_label}: AUC {auc:.3f}",12)]
    body += [_text(x0+w/2,y0+h+52,"False positive rate",13,"middle",fill=MUTED),
             _text(34,y0+h/2,"True positive rate",13,"middle",fill=MUTED,rotate=-90)]
    return _svg(width,height,"\n".join(body),f"Pooled test ROC {label}")


def confusion_svg(model_id: str) -> bytes:
    _,label=MODELS[model_id]
    final=_json(ROOT/"results/stage7/final_evaluation_report.json")
    row=next(r for r in final["results"] if r["scope"]=="pooled" and r["model_id"]==model_id and r["detector"]=="roberta_e4")
    c=row["confusion"]
    # rows true cover/stego, cols predicted cover/stego
    matrix=[[c["tn"],c["fp"]],[c["fn"],c["tp"]]]
    total=max(max(v for rr in matrix for v in rr),1)
    width,height=850,560
    x0,y0,cell=270,120,150
    body=[_text(35,42,f"RoBERTa pooled confusion matrix — {label}",21,weight="700"),
          _text(35,68,"Threshold fixed on pooled validation; positive class = stego",13,fill=MUTED),
          _text(x0+cell,y0-25,"Predicted class",14,"middle",weight="600"),
          _text(x0-100,y0+cell,"True class",14,"middle",weight="600",rotate=-90),
          _text(x0+cell/2,y0-5,"cover",13,"middle"),_text(x0+1.5*cell,y0-5,"stego",13,"middle"),
          _text(x0-12,y0+cell/2+5,"cover",13,"end"),_text(x0-12,y0+1.5*cell+5,"stego",13,"end")]
    for i in range(2):
        for j in range(2):
            v=matrix[i][j]; frac=v/total
            fill="#dbeafe" if (i==j) else "#fee2e2"
            opacity=.35+.55*frac
            x=x0+j*cell; y=y0+i*cell
            body += [_rect(x,y,cell,cell,fill=fill,stroke="#ffffff",sw=3,opacity=opacity),
                     _text(x+cell/2,y+cell/2-5,v,30,"middle",weight="700"),
                     _text(x+cell/2,y+cell/2+25,f"{v/sum(matrix[i])*100:.1f}% of true {['cover','stego'][i]}",11,"middle",fill=MUTED)]
    body += [_text(35,475,f"ROC-AUC {row['roc_auc']:.3f} · balanced accuracy {row['balanced_accuracy']:.3f}",13,fill=MUTED)]
    return _svg(width,height,"\n".join(body),f"RoBERTa confusion matrix {label}")


def quality_controls_svg() -> bytes:
    final=_json(ROOT/"results/stage7/final_evaluation_report.json")
    qc=_json(ROOT/"results/stage7/quality_controls_report.json")
    data=[]
    for model in MODELS:
        vals=[]
        for det,label in [("roberta_e4","RoBERTa E4"),("tfidf_logreg","TF-IDF + LR")]:
            r=next(x for x in final["results"] if x["scope"]=="pooled" and x["model_id"]==model and x["detector"]==det)
            vals.append((label,r["roc_auc"],r["ci95_lower"],r["ci95_upper"]))
        for det,label in [("length_only","Length-only"),("shuffled_label_tfidf","Shuffled-label")]:
            r=next(x for x in qc["results"] if x["scope"]=="pooled" and x["model_id"]==model and x["detector"]==det)
            vals.append((label,r["roc_auc"],r["ci95_lower"],r["ci95_upper"]))
        data.append((model,vals))
    width,height=1000,620
    x0,y0,w,h=100,90,830,400
    body=[_text(35,42,"Stage 7 pooled detector and quality-control ROC-AUC",24,weight="700"),
          _text(35,68,"95% article-cluster bootstrap CI; shuffled-label is a negative control",13,fill=MUTED),
          _rect(x0,y0,w,h,fill="#ffffff",stroke=BORDER)]
    for t in [0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
        y=_scale(t,.4,1.0,y0+h,y0)
        body += [_line(x0,y,x0+w,y,GRID if t!=.5 else CHANCE,1.3,"5 5" if t==.5 else None),_text(x0-10,y+5,f"{t:.1f}",12,"end",fill=MUTED)]
    group_centers=[x0+w*.28,x0+w*.72]
    barw=58; gap=12
    labels=["RoBERTa E4","TF-IDF + LR","Length-only","Shuffled-label"]
    for gi,(model,vals) in enumerate(data):
        center=group_centers[gi]
        start=center-(4*barw+3*gap)/2
        for j,(lab,val,lo,hi) in enumerate(vals):
            x=start+j*(barw+gap)
            y=_scale(val,.4,1.0,y0+h,y0); base=y0+h
            body += [_rect(x,y,barw,base-y,fill=COLORS[j],rx=3,opacity=.82),
                     _line(x+barw/2,_scale(lo,.4,1.0,y0+h,y0),x+barw/2,_scale(hi,.4,1.0,y0+h,y0),TEXT,1.5),
                     _line(x+barw/2-6,_scale(lo,.4,1.0,y0+h,y0),x+barw/2+6,_scale(lo,.4,1.0,y0+h,y0),TEXT,1.5),
                     _line(x+barw/2-6,_scale(hi,.4,1.0,y0+h,y0),x+barw/2+6,_scale(hi,.4,1.0,y0+h,y0),TEXT,1.5),
                     _text(x+barw/2,y-8,f"{val:.3f}",11,"middle",weight="600")]
        body.append(_text(center,y0+h+28,MODELS[model][1],14,"middle",weight="600"))
    lx=140
    for j,lab in enumerate(labels):
        x=lx+j*205
        body += [_rect(x,548,16,16,fill=COLORS[j],rx=2),_text(x+24,561,lab,12)]
    body.append(_text(35,512,"Chance reference: ROC-AUC = 0.5",12,fill=MUTED))
    return _svg(width,height,"\n".join(body),"Stage 7 pooled detector and quality control ROC-AUC")


def tokenization_svg() -> bytes:
    tok=_json(ANALYSIS/"tokenization_analysis.json")["overall"]["token_decode_cross_tab"]
    matrix=[[tok["exact_tokens"]["exact"],tok["exact_tokens"]["soft_failure"],tok["exact_tokens"]["hard_failure"]],
            [tok["mismatched_tokens"]["exact"],tok["mismatched_tokens"]["soft_failure"],tok["mismatched_tokens"]["hard_failure"]]]
    width,height=820,500
    x0,y0,cw,ch=235,130,165,120
    cols=["Exact secret","Soft failure","Hard failure"]
    rows=["Token IDs exact","Token mismatch"]
    maxv=max(v for r in matrix for v in r)
    body=[_text(35,42,"Tokenization vs decode outcome — all 1800 Stage-6 runs",23,weight="700"),
          _text(35,68,"Observed association only; no direct-token causal replay in this study",13,fill=MUTED)]
    for j,c in enumerate(cols): body.append(_text(x0+j*cw+cw/2,y0-15,c,12,"middle",weight="600"))
    for i,r in enumerate(rows): body.append(_text(x0-15,y0+i*ch+ch/2+5,r,13,"end",weight="600"))
    for i in range(2):
        for j in range(3):
            v=matrix[i][j]
            frac=math.sqrt(v/maxv) if maxv else 0
            fill="#dcfce7" if (i==0 and j==0) else "#fee2e2" if i==1 and j>0 else "#f3f4f6"
            body += [_rect(x0+j*cw,y0+i*ch,cw,ch,fill=fill,stroke="#ffffff",sw=3,opacity=.35+.6*frac),
                     _text(x0+j*cw+cw/2,y0+i*ch+ch/2+8,v,28,"middle",weight="700")]
    body += [_text(35,420,"Exact token channel: 1481/1481 secret-exact. Mismatched token channel: 1 exact, 221 soft, 97 hard.",13,fill=MUTED)]
    return _svg(width,height,"\n".join(body),"Tokenization versus decode outcome")


def rrc_margin_svg() -> bytes:
    d=_json(ANALYSIS/"rrc_precision_margin_analysis.json")
    groups={(g["model_id"],g["precision_margin"]):g for g in d["groups"]}
    width,height=1000,650
    body=[_text(35,42,"RRC precision margin outcomes",24,weight="700"),
          _text(35,68,"16 validation article groups per LM and margin; failures are not dropped",13,fill=MUTED)]
    panel_w=420; panel_h=390; y0=110
    categories=[("exact_count","Exact",COLORS[2]),("soft_failure_count","Soft",COLORS[4]),("nontermination_count","Nontermination",COLORS[1]),("encoder_precision_failure_count","Precision failure",COLORS[3])]
    for pi,model in enumerate(MODELS):
        x0=80+pi*480
        body += [_text(x0+panel_w/2,96,MODELS[model][1],15,"middle",weight="600"),_rect(x0,y0,panel_w,panel_h,fill="#ffffff",stroke=BORDER)]
        for t in [0,4,8,12,16]:
            y=_scale(t,0,16,y0+panel_h,y0)
            body += [_line(x0,y,x0+panel_w,y,GRID,1),_text(x0-8,y+5,t,11,"end",fill=MUTED)]
        margins=[0,10,20,40,60]; bw=52; space=(panel_w-5*bw)/6
        for mi,m in enumerate(margins):
            x=x0+space+(bw+space)*mi
            base=y0+panel_h
            g=groups[(model,m)]
            total=0
            for key,lab,color in categories:
                v=int(g[key]); total+=v
                hh=v/16*panel_h
                base-=hh
                body.append(_rect(x,base,bw,hh,fill=color,opacity=.85))
            # planned total is 16; stack accounts all outcomes (hard=0)
            body += [_text(x+bw/2,y0+panel_h+22,m,11,"middle",fill=MUTED)]
        body.append(_text(x0+panel_w/2,y0+panel_h+47,"precision_margin",12,"middle",fill=MUTED))
    lx=130
    for i,(_,lab,color) in enumerate(categories):
        x=lx+i*205
        body += [_rect(x,590,16,16,fill=color,rx=2),_text(x+24,603,lab,12)]
    return _svg(width,height,"\n".join(body),"RRC precision margin outcomes")


def rrc_width_svg() -> bytes:
    docs=[]
    for model in MODELS:
        slug=MODELS[model][0]
        docs.append((model,_json(ANALYSIS/f"rrc_numerical_{slug}.json")))
    width,height=1000,620
    x0,y0,w,h=100,95,820,420
    all_steps=[s["step"] for _,d in docs for s in d["replay"]["steps"]]
    all_y=[s["actual_log2_width"] for _,d in docs for s in d["replay"]["steps"]]
    ymin=min(all_y)-30; ymax=max(all_y)+20
    body=[_text(35,42,"RRC interval narrowing on the targeted validation prompt",24,weight="700"),
          _text(35,68,"Actual Decimal log2(width); width alone is not the RRC termination rule",13,fill=MUTED),
          _rect(x0,y0,w,h,fill="#ffffff",stroke=BORDER)]
    for t in _nice_ticks(ymin,ymax,6):
        y=_scale(t,ymin,ymax,y0+h,y0)
        body += [_line(x0,y,x0+w,y,GRID,1),_text(x0-10,y+5,f"{t:.0f}",11,"end",fill=MUTED)]
    for t in [1,256,512,1024,1536,2048]:
        x=_scale(t,1,2048,x0,x0+w)
        body += [_line(x,y0+h,x,y0+h+5,BORDER,1),_text(x,y0+h+22,t,11,"middle",fill=MUTED)]
    for idx,(model,d) in enumerate(docs):
        color=COLORS[idx]
        pts=[(_scale(s["step"],1,2048,x0,x0+w),_scale(s["actual_log2_width"],ymin,ymax,y0+h,y0)) for s in d["replay"]["steps"]]
        body.append(_polyline(pts,color,2.6))
        body.append(_circle(*pts[-1],5,color))
        body.append(_text(675,555+idx*24,f"{MODELS[model][1]}: {len(pts)} tokens, final {d['replay']['final_actual_log2_width']:.3f} bits",12,fill=color))
    body += [_text(x0+w/2,y0+h+52,"Generated carrier token step",13,"middle",fill=MUTED),
             _text(38,y0+h/2,"log2 current interval width",13,"middle",fill=MUTED,rotate=-90)]
    return _svg(width,height,"\n".join(body),"RRC interval narrowing diagnostic")


def render() -> dict:
    hashes=verify_inputs()
    figures={}
    for model in MODELS:
        slug=MODELS[model][0]
        figures[f"roberta_training_{slug}.svg"]=training_svg(model)
        figures[f"roc_curve_{slug}.svg"]=pooled_roc_svg(model)
        figures[f"confusion_matrix_roberta_{slug}.svg"]=confusion_svg(model)
    figures["roberta_e4_vs_e8_validation.svg"]=e4_e8_svg()
    figures["quality_controls_pooled.svg"]=quality_controls_svg()
    figures["tokenization_decode_cross_tab.svg"]=tokenization_svg()
    figures["rrc_precision_margin_outcomes.svg"]=rrc_margin_svg()
    figures["rrc_interval_width_diagnostic.svg"]=rrc_width_svg()

    for name,raw in figures.items():
        _write_checked(FIG/name,raw)

    manifest={
        "schema_version":"stage7.visualization_manifest.v1",
        "status":"verified",
        "scope":"derived figures only; no inference/training/test selection",
        "input_sha256":hashes,
        "figure_sha256":{name:sha256(raw).hexdigest() for name,raw in sorted(figures.items())},
        "figure_count":len(figures),
        "notes":[
            "Training curves use frozen local summary.json histories verified against the primary audit and E8 comparison.",
            "ROC curves use the frozen final_test_predictions.jsonl scores; no score inversion or threshold tuning is performed.",
            "Confusion matrices use thresholds selected on pooled validation in the frozen final evaluation report.",
            "RRC interval width is a targeted validation diagnostic and is not the termination predicate itself.",
        ],
    }
    raw=(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode("utf-8")
    _write_checked(ANALYSIS/"stage7_visualization_manifest.json",raw)
    return manifest


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="write verified figures and visualization manifest")
    a=p.parse_args()
    try:
        hashes=verify_inputs()
        if not a.write:
            print(json.dumps({"status":"verified","input_file_count":len(hashes),"figure_count":11,"write":False},indent=2,sort_keys=True))
            return 0
        m=render()
        print(json.dumps({"status":m["status"],"figure_count":m["figure_count"],"manifest_sha256":_sha(ANALYSIS/"stage7_visualization_manifest.json"),"write":True},indent=2,sort_keys=True))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f"Stage-7 visualizations: ERROR ({type(exc).__name__}: {exc})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
