from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/stage7_visualizations.py"
SPEC = importlib.util.spec_from_file_location("stage7_visualizations", SCRIPT)
assert SPEC and SPEC.loader
viz = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viz)


def test_roc_points_for_perfect_ranking():
    points = viz._roc_points([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.8])
    assert points == [
        (0.0, 0.0),
        (0.0, 0.5),
        (0.0, 1.0),
        (0.5, 1.0),
        (1.0, 1.0),
    ]


def test_roc_points_group_equal_scores_before_next_threshold():
    points = viz._roc_points([1, 0, 1, 0], [0.8, 0.8, 0.2, 0.2])
    assert points == [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]


def test_roc_points_reject_misaligned_or_single_class_input():
    with pytest.raises(ValueError, match="ROC requires"):
        viz._roc_points([0, 1], [0.2])
    with pytest.raises(ValueError, match="ROC requires"):
        viz._roc_points([1, 1], [0.2, 0.8])


def test_nice_ticks_are_monotone_and_cover_requested_range_reasonably():
    ticks = viz._nice_ticks(0.42, 0.88, 5)
    assert ticks == pytest.approx([0.4, 0.6, 0.8])
    assert ticks == sorted(ticks)
    assert viz._nice_ticks(2.0, 2.0, 5) == [2.0]


def test_scale_handles_normal_and_degenerate_domains():
    assert viz._scale(0.5, 0.0, 1.0, 10.0, 20.0) == pytest.approx(15.0)
    assert viz._scale(123.0, 4.0, 4.0, 10.0, 20.0) == pytest.approx(15.0)


def test_svg_escapes_title_and_body_text():
    body = viz._text(10, 20, 'A < B & "quoted"')
    raw = viz._svg(100, 80, body, 'Title <& "x"').decode("utf-8")
    assert 'aria-label="Title &lt;&amp; &quot;x&quot;"' in raw
    assert 'A &lt; B &amp; &quot;quoted&quot;' in raw
    assert raw.endswith("</svg>\n")


def test_write_checked_is_idempotent_and_refuses_different_bytes(tmp_path: Path):
    path = tmp_path / "figure.svg"
    viz._write_checked(path, b"same")
    viz._write_checked(path, b"same")
    assert path.read_bytes() == b"same"
    with pytest.raises(ValueError, match="refusing to overwrite"):
        viz._write_checked(path, b"different")


def test_polyline_is_deterministic_and_has_no_fill():
    a = viz._polyline([(1.0, 2.0), (3.25, 4.5)], stroke="#123456", width=2.0)
    b = viz._polyline([(1.0, 2.0), (3.25, 4.5)], stroke="#123456", width=2.0)
    assert a == b
    assert 'points="1.00,2.00 3.25,4.50"' in a
    assert 'fill="none"' in a
    assert 'stroke="#123456"' in a
