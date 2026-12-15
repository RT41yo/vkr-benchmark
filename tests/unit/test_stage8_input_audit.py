"""Stage 8 portable input gate; no model inference."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_stage8_inputs import audit


def test_frozen_inputs():
    result = audit(ROOT)
    assert result['status'] == 'verified'
    assert result['operating_points'] == 30
    assert result['detector_point_rows'] == 60
    assert result['stage6_reaggregated'] is True
    assert result['counts']['n_exact_roundtrip'] == 1482
    assert result['inference_repeated'] is False


def test_tampered_frozen_file_rejected(tmp_path):
    config = ROOT / 'configs/stage8/multicriteria_analysis.json'
    cfg = json.loads(config.read_text())
    path, digest = next(iter(cfg['input_sha256'].items()))
    cfg['input_sha256'] = {path: digest}
    target = tmp_path / 'configs/stage8/multicriteria_analysis.json'
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(cfg))
    source = tmp_path / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='Frozen input SHA-256 mismatch'):
        audit(tmp_path)


def test_contract_primary_axes_and_raw_auc():
    cfg = json.loads((ROOT / 'configs/stage8/multicriteria_analysis.json').read_text())
    assert cfg['primary_axes'] == {'bits_per_token_median':'max','tvd_mean_median':'min',
        'ppl_raw_lm_median':'min','exact_roundtrip_rate':'max','encode_ms_per_token_median':'min'}
    assert cfg['metric_registry']['roberta_e4_roc_auc']['direction'] == 'target_0.5'
    assert cfg['metric_registry']['kl_ref_to_stego_finite_mean_bits']['direction'] == 'none'
    assert cfg['detectability_sensitivity']['formula'] == 'abs(roberta_e4_roc_auc - 0.5)'
