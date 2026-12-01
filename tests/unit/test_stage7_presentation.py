from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESENTATION = ROOT / "docs/stages/stage7/stage_7.typ"


def _text() -> str:
    return PRESENTATION.read_text(encoding="utf-8")


def test_stage7_presentation_has_title_and_ten_numbered_slides() -> None:
    text = _text()
    assert "Этап 7 ВКР" in text
    assert "Эмпирический стегоанализ и особенности реализации" in text
    assert text.count("#slide-title[") == 10


def test_stage7_presentation_figure_references_exist() -> None:
    text = _text()
    refs = re.findall(r'#(?:image|fig)\("([^"]+\.svg)"', text)
    assert len(refs) >= 12
    for ref in refs:
        path = (PRESENTATION.parent / ref).resolve()
        assert path.is_file(), ref


def test_stage7_presentation_preserves_stage8_boundary() -> None:
    text = _text()
    assert "Pareto selection" in text
    assert "weighted ranking" in text
    assert "выбор «лучшего» метода" in text
    assert "Stage 8" in text
