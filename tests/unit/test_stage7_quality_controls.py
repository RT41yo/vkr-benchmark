from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from vkr_benchmark.errors import ConfigurationError
from vkr_benchmark.steganalysis.detectors import LLAMA_ID, QWEN_ID

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/stage7_quality_controls.py"
SPEC = importlib.util.spec_from_file_location("stage7_quality_controls", SCRIPT)
assert SPEC and SPEC.loader
qc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qc)


def _cfg():
    return json.loads((ROOT / "configs/stage7/quality_controls.json").read_text(encoding="utf-8"))


def test_quality_control_config_is_frozen():
    qc.validate_quality_config(_cfg())


def test_quality_control_config_rejects_dataset_change():
    cfg = _cfg()
    cfg["dataset_sha256"] = "0" * 64
    with pytest.raises(ConfigurationError, match="dataset"):
        qc.validate_quality_config(cfg)


def test_quality_control_config_rejects_feature_change():
    cfg = _cfg()
    cfg["length_only"]["features"] = ["character_count"]
    with pytest.raises(ConfigurationError, match="length-only"):
        qc.validate_quality_config(cfg)


def test_quality_control_config_rejects_shuffle_scope_change():
    cfg = _cfg()
    cfg["shuffled_label"]["shuffle_scope"] = "all_partitions"
    with pytest.raises(ConfigurationError, match="shuffled-label"):
        qc.validate_quality_config(cfg)


def test_length_features_are_content_lengths_only():
    rows = [{"text": "alpha beta"}, {"text": "x  y z"}]
    got = qc.length_feature_rows(rows, [5, 7])
    assert got == [[10.0, 2.0, 5.0], [6.0, 3.0, 7.0]]


def test_length_features_reject_wrong_token_length_count():
    with pytest.raises(ConfigurationError, match="token lengths"):
        qc.length_feature_rows([{"text": "abc"}], [])


def test_shuffle_is_deterministic_and_preserves_class_counts():
    labels = [0, 1] * 40
    a, changed_a = qc.shuffled_train_labels(labels, seed=751)
    b, changed_b = qc.shuffled_train_labels(labels, seed=751)
    assert a == b
    assert changed_a == changed_b
    assert sorted(a) == sorted(labels)
    assert changed_a > 0.0


def test_shuffle_seeds_are_separate_by_lm():
    seeds = _cfg()["shuffled_label"]["shuffle_seeds"]
    assert seeds == {LLAMA_ID: 751, QWEN_ID: 752}
    assert len(set(seeds.values())) == 2


def test_predictions_jsonl_is_canonical_and_newline_terminated():
    blob = qc._jsonl_bytes([{"b": 2, "a": 1}, {"x": "тест"}])
    assert blob.endswith(b"\n")
    lines = blob.decode("utf-8").splitlines()
    assert lines[0] == '{"a":1,"b":2}'
    assert json.loads(lines[1]) == {"x": "тест"}
