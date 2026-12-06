#!/usr/bin/env python3
"""Run the two remaining Stage-7 detector quality controls.

Controls are post-hoc diagnostics only and never alter the frozen primary
RoBERTa/TF-IDF scores:
  1. length-only Logistic Regression;
  2. char TF-IDF + Logistic Regression trained with shuffled *train* labels.

Training is restricted to Stage-7 train; one threshold per LM is selected on
pooled validation balanced accuracy. The frozen Stage-6 external test is used
only for final diagnostic scoring with the already fixed procedures.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vkr_benchmark.errors import ConfigurationError  # noqa: E402
from vkr_benchmark.steganalysis.detectors import (  # noqa: E402
    FROZEN_DATASET_SHA256,
    LLAMA_ID,
    QWEN_ID,
    choose_validation_threshold,
    load_detector_training_data,
)
from vkr_benchmark.steganalysis.final_evaluation import (  # noqa: E402
    MODEL_SLUGS,
    bootstrap_article_weights,
    evaluate_scored_rows,
    file_sha,
    load_frozen_test,
    read_json,
    validate_protocol,
)

EXPECTED_FINAL_REPORT_SHA256 = "9249515e6a4d2e49a71d0d7a50acbbfc0065a98f57533990f0c86d157e6987b9"
EXPECTED_FINAL_PREDICTIONS_SHA256 = "fc321b9f0d1dd2d7ad2c15376e19e6f872764beb20c426b58e39a83ed622f521"
MODEL_ORDER = (LLAMA_ID, QWEN_ID)
TOKENIZER_ASSETS = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) for row in rows)


def validate_quality_config(cfg: dict[str, Any]) -> None:
    expected_length = {
        "features": ["character_count", "word_count", "roberta_token_count_with_special_tokens"],
        "standardize": True,
        "logistic_regression_C": 1.0,
        "logistic_regression_max_iter": 2000,
        "solver": "lbfgs",
    }
    expected_shuffled = {
        "shuffle_scope": "train_labels_only",
        "shuffle_seeds": {LLAMA_ID: 751, QWEN_ID: 752},
        "analyzer": "char",
        "ngram_range": [3, 5],
        "min_df": 2,
        "max_features": 100000,
        "sublinear_tf": True,
        "logistic_regression_C": 1.0,
        "logistic_regression_max_iter": 2000,
        "class_weight": None,
    }
    expected_bootstrap = {
        "unit": "article_id", "resamples": 2000, "seed": 731,
        "confidence": 0.95, "method": "percentile", "shared_draws": True,
    }
    if cfg.get("schema_version") != "stage7.quality_controls.v1":
        raise ConfigurationError("unsupported Stage-7 quality-control schema")
    if cfg.get("dataset_sha256") != FROZEN_DATASET_SHA256:
        raise ConfigurationError("quality controls changed frozen detector dataset")
    if cfg.get("final_evaluation_report_sha256") != EXPECTED_FINAL_REPORT_SHA256:
        raise ConfigurationError("quality controls changed frozen final report pin")
    if cfg.get("final_test_predictions_sha256") != EXPECTED_FINAL_PREDICTIONS_SHA256:
        raise ConfigurationError("quality controls changed frozen prediction pin")
    if cfg.get("length_only") != expected_length:
        raise ConfigurationError("length-only configuration changed")
    if cfg.get("shuffled_label") != expected_shuffled:
        raise ConfigurationError("shuffled-label configuration changed")
    if cfg.get("bootstrap") != expected_bootstrap:
        raise ConfigurationError("quality-control bootstrap changed")
    if cfg.get("test_used_for_selection") is not False:
        raise ConfigurationError("test must not be used for quality-control selection")


def length_feature_rows(rows: list[dict[str, Any]], token_lengths: list[int]) -> list[list[float]]:
    if len(rows) != len(token_lengths) or any(type(n) is not int or n <= 0 for n in token_lengths):
        raise ConfigurationError("invalid RoBERTa token lengths")
    return [[float(len(row["text"])), float(len(row["text"].split())), float(n)]
            for row, n in zip(rows, token_lengths)]


def shuffled_train_labels(labels: list[int], *, seed: int) -> tuple[list[int], float]:
    try:
        import numpy as np
    except ImportError as exc:
        raise ConfigurationError("numpy is required for shuffled-label quality control") from exc
    if not labels or set(labels) != {0, 1}:
        raise ConfigurationError("shuffled-label control requires both classes")
    y = np.asarray(labels, dtype=int)
    shuffled = np.random.default_rng(seed).permutation(y)
    if Counter(shuffled.tolist()) != Counter(labels):
        raise ConfigurationError("label shuffle changed class counts")
    changed = float(np.mean(shuffled != y))
    if changed == 0.0:
        raise ConfigurationError("label shuffle unexpectedly left all labels unchanged")
    return shuffled.tolist(), changed


def _verify_final_outputs(report: Path, predictions: Path, cfg: dict[str, Any]) -> None:
    if file_sha(report) != cfg["final_evaluation_report_sha256"]:
        raise ConfigurationError("frozen final evaluation report SHA-256 mismatch")
    if file_sha(predictions) != cfg["final_test_predictions_sha256"]:
        raise ConfigurationError("frozen final test predictions SHA-256 mismatch")
    payload = read_json(report)
    if (payload.get("schema_version") != "stage7.final_evaluation.v1" or
            payload.get("status") != "complete" or
            payload.get("dataset_sha256") != FROZEN_DATASET_SHA256):
        raise ConfigurationError("frozen final evaluation report content changed")


def _verify_tokenizer_assets(model_root: Path, lock: dict[str, Any]) -> dict[str, str]:
    selected = {row["model_id"]: row for row in lock["selected"]}
    common_hashes: dict[str, str] | None = None
    for model_id in MODEL_ORDER:
        row = selected[model_id]
        model_dir = model_root / row["slug"] / "roberta" / f"seed-{row['roberta_e4']['seed']}"
        locked = row["roberta_e4"]["checkpoint_asset_sha256"]
        actual = {}
        for name in TOKENIZER_ASSETS:
            path = model_dir / name
            if not path.is_file() or file_sha(path) != locked.get(name):
                raise ConfigurationError(f"frozen RoBERTa tokenizer asset changed: {model_id}/{name}")
            actual[name] = locked[name]
        if common_hashes is None:
            common_hashes = actual
        elif actual != common_hashes:
            raise ConfigurationError("selected LM checkpoints use different RoBERTa tokenizers")
    assert common_hashes is not None
    return common_hashes


def _load_tokenizer(model_root: Path, lock: dict[str, Any]):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ConfigurationError("transformers is required for length-only RoBERTa token counts") from exc
    first = next(row for row in lock["selected"] if row["model_id"] == LLAMA_ID)
    model_dir = model_root / first["slug"] / "roberta" / f"seed-{first['roberta_e4']['seed']}"
    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)


def _token_lengths(tokenizer, rows: list[dict[str, Any]], *, batch_size: int = 256) -> list[int]:
    result: list[int] = []
    for start in range(0, len(rows), batch_size):
        texts = [row["text"] for row in rows[start:start + batch_size]]
        encoded = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)
        result.extend(len(ids) for ids in encoded["input_ids"])
    if len(result) != len(rows):
        raise ConfigurationError("RoBERTa tokenizer returned wrong length count")
    return result


def _fit_length_only(train: list[dict], validation: list[dict], tokenizer, cfg: dict[str, Any]):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ConfigurationError("scikit-learn is required for Stage-7 quality controls") from exc
    train_lengths = _token_lengths(tokenizer, train)
    val_lengths = _token_lengths(tokenizer, validation)
    x_train = length_feature_rows(train, train_lengths)
    x_val = length_feature_rows(validation, val_lengths)
    y_train = [row["label"] for row in train]
    y_val = [row["label"] for row in validation]
    spec = cfg["length_only"]
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=spec["logistic_regression_C"],
            max_iter=spec["logistic_regression_max_iter"], solver=spec["solver"])),
    ])
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_val)[:, 1].tolist()
    threshold, bal = choose_validation_threshold(y_val, scores)
    return model, {
        "validation_roc_auc": float(roc_auc_score(y_val, scores)),
        "validation_threshold": threshold,
        "validation_balanced_accuracy": bal,
        "train_record_count": len(train), "validation_record_count": len(validation),
        "feature_names": spec["features"],
    }


def _fit_shuffled(train: list[dict], validation: list[dict], cfg: dict[str, Any], *, seed: int):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        raise ConfigurationError("scikit-learn is required for Stage-7 quality controls") from exc
    spec = cfg["shuffled_label"]
    train_y = [row["label"] for row in train]
    shuffled_y, changed = shuffled_train_labels(train_y, seed=seed)
    vectorizer = TfidfVectorizer(analyzer=spec["analyzer"], ngram_range=tuple(spec["ngram_range"]),
        min_df=spec["min_df"], max_features=spec["max_features"], sublinear_tf=spec["sublinear_tf"])
    x_train = vectorizer.fit_transform([row["text"] for row in train])
    clf = LogisticRegression(C=spec["logistic_regression_C"],
        max_iter=spec["logistic_regression_max_iter"], class_weight=spec["class_weight"])
    clf.fit(x_train, shuffled_y)
    y_val = [row["label"] for row in validation]
    scores = clf.predict_proba(vectorizer.transform([row["text"] for row in validation]))[:, 1].tolist()
    threshold, bal = choose_validation_threshold(y_val, scores)
    return (vectorizer, clf), {
        "shuffle_seed": seed, "train_label_changed_fraction": changed,
        "validation_roc_auc": float(roc_auc_score(y_val, scores)),
        "validation_threshold": threshold,
        "validation_balanced_accuracy": bal,
        "train_record_count": len(train), "validation_record_count": len(validation),
        "tfidf_feature_count": len(vectorizer.vocabulary_),
    }


def _score_length(model, rows: list[dict], tokenizer) -> list[float]:
    x = length_feature_rows(rows, _token_lengths(tokenizer, rows))
    return model.predict_proba(x)[:, 1].tolist()


def _score_shuffled(model, rows: list[dict]) -> list[float]:
    vectorizer, clf = model
    return clf.predict_proba(vectorizer.transform([row["text"] for row in rows]))[:, 1].tolist()


def _evaluate_test(rows_by_model: dict[str, list[dict]], *, fitted: dict[str, dict[str, Any]],
                   validation: dict[str, dict[str, dict[str, Any]]], tokenizer,
                   protocol: dict[str, Any], cfg: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    all_articles = sorted({row["article_id"] for rows in rows_by_model.values() for row in rows})
    if len(all_articles) != 24:
        raise ConfigurationError("quality-control test cluster count changed")
    weights = bootstrap_article_weights(all_articles, iterations=cfg["bootstrap"]["resamples"],
                                        seed=cfg["bootstrap"]["seed"])
    results: list[dict] = []
    predictions: list[dict] = []
    for model_id in MODEL_ORDER:
        rows = rows_by_model[model_id]
        detectors = {
            "length_only": _score_length(fitted[model_id]["length_only"], rows, tokenizer),
            "shuffled_label_tfidf": _score_shuffled(fitted[model_id]["shuffled_label"], rows),
        }
        for name, scores in detectors.items():
            threshold = validation[model_id][name]["validation_threshold"]
            for row, score in zip(rows, scores):
                predictions.append({
                    "record_id": row["record_id"], "pair_id": row["pair_id"],
                    "article_id": row["article_id"], "model_id": model_id,
                    "method_id": row["method_id"], "method_point_id": row["method_point_id"],
                    "partition": "test", "detector": name, "label": row["label"],
                    "score_stego": float(score),
                })
            subsets = [(None, None, rows, scores)]
            for method, point in protocol["operating_points"]:
                idx = [i for i, row in enumerate(rows)
                       if (row["method_id"], row["method_point_id"]) == (method, point)]
                subsets.append((method, point, [rows[i] for i in idx], [scores[i] for i in idx]))
            for method, point, selected_rows, selected_scores in subsets:
                results.append({
                    "model_id": model_id, "detector": name,
                    "scope": "pooled" if method is None else "operating_point",
                    "method_id": method, "method_point_id": point,
                    **evaluate_scored_rows(selected_rows, selected_scores, threshold=threshold,
                                           article_ids=all_articles, draw_counts=weights),
                })
    if len(results) != 64 or len(predictions) != 7200:
        raise ConfigurationError("quality controls must produce 64 result rows and 7200 test predictions")
    return results, predictions


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/stage7/quality_controls.json")
    p.add_argument("--dataset", type=Path, default=ROOT / "data/stage7/dataset/detector_records.jsonl")
    p.add_argument("--manifest", type=Path, default=ROOT / "results/stage7/dataset_manifest.json")
    p.add_argument("--final-protocol", type=Path, default=ROOT / "configs/stage7/final_evaluation.json")
    p.add_argument("--lock", type=Path, default=ROOT / "results/stage7/final_evaluation_lock.json")
    p.add_argument("--final-report", type=Path, default=ROOT / "results/stage7/final_evaluation_report.json")
    p.add_argument("--final-predictions", type=Path,
                   default=ROOT / "results/stage7/predictions/raw/final_test_predictions.jsonl")
    p.add_argument("--models-root", type=Path, default=ROOT / "models/detectors/stage7")
    p.add_argument("--report", type=Path, default=ROOT / "results/stage7/quality_controls_report.json")
    p.add_argument("--predictions", type=Path,
                   default=ROOT / "results/stage7/predictions/raw/quality_control_predictions.jsonl")
    p.add_argument("--write-report", action="store_true", help="fit controls and score frozen test")
    args = p.parse_args()
    try:
        cfg_bytes = args.config.read_bytes()
        cfg = json.loads(cfg_bytes)
        validate_quality_config(cfg)
        _verify_final_outputs(args.final_report, args.final_predictions, cfg)
        protocol = read_json(args.final_protocol)
        validate_protocol(protocol)
        lock = read_json(args.lock)
        if (lock.get("schema_version") != "stage7.final_evaluation_lock.v1" or
                lock.get("status") != "sealed" or lock.get("dataset_sha256") != FROZEN_DATASET_SHA256):
            raise ConfigurationError("frozen final-evaluation lock changed")
        tokenizer_hashes = _verify_tokenizer_assets(args.models_root, lock)
        training = {model_id: load_detector_training_data(dataset=args.dataset, manifest=args.manifest,
                    model_id=model_id, expected_sha256=FROZEN_DATASET_SHA256)
                    for model_id in MODEL_ORDER}
        preflight = {
            "status": "verified", "dataset_sha256": FROZEN_DATASET_SHA256,
            "config_sha256": sha256(cfg_bytes).hexdigest(),
            "final_evaluation_report_sha256": file_sha(args.final_report),
            "final_test_predictions_sha256": file_sha(args.final_predictions),
            "tokenizer_asset_sha256": tokenizer_hashes,
            "counts": {model_id: data.counts for model_id, data in training.items()},
            "test_used_for_selection": False,
        }
        if not args.write_report:
            print(json.dumps(preflight, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.report.exists() or args.predictions.exists():
            raise ConfigurationError("quality-control outputs exist; refusing overwrite")
        tokenizer = _load_tokenizer(args.models_root, lock)
        fitted: dict[str, dict[str, Any]] = {}
        validation: dict[str, dict[str, dict[str, Any]]] = {}
        for model_id in MODEL_ORDER:
            data = training[model_id]
            train, val = list(data.train), list(data.validation)
            length_model, length_summary = _fit_length_only(train, val, tokenizer, cfg)
            shuffle_seed = cfg["shuffled_label"]["shuffle_seeds"][model_id]
            shuffled_model, shuffled_summary = _fit_shuffled(train, val, cfg, seed=shuffle_seed)
            fitted[model_id] = {"length_only": length_model, "shuffled_label": shuffled_model}
            validation[model_id] = {
                "length_only": length_summary,
                "shuffled_label_tfidf": shuffled_summary,
            }
        test_rows = load_frozen_test(dataset=args.dataset, manifest=args.manifest,
                                     expected_sha256=FROZEN_DATASET_SHA256, protocol=protocol)
        results, predictions = _evaluate_test(test_rows, fitted=fitted, validation=validation,
                                              tokenizer=tokenizer, protocol=protocol, cfg=cfg)
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        args.predictions.write_bytes(_jsonl_bytes(predictions))
        report = {
            "schema_version": "stage7.quality_controls_report.v1", "status": "complete",
            "scope": "diagnostic_only; primary Stage-7 detector results unchanged",
            "dataset_sha256": FROZEN_DATASET_SHA256,
            "config_sha256": sha256(cfg_bytes).hexdigest(),
            "final_evaluation_report_sha256": file_sha(args.final_report),
            "final_test_predictions_sha256": file_sha(args.final_predictions),
            "quality_control_predictions_sha256": file_sha(args.predictions),
            "test_used_for_selection": False,
            "validation": validation,
            "bootstrap": cfg["bootstrap"],
            "row_count": len(results), "point_rows": 60, "pooled_rows": 4,
            "results": results,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(canonical_bytes(report))
        print(json.dumps({
            **preflight, "status": "complete", "report_written": True,
            "report_sha256": file_sha(args.report),
            "quality_control_predictions_sha256": file_sha(args.predictions),
            "row_count": len(results), "point_rows": 60, "pooled_rows": 4,
            "validation": validation,
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ConfigurationError) as exc:
        print(f"Stage-7 quality controls: ERROR ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
