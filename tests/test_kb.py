"""Check document identity and grounding without redistributing manual excerpts."""
from pathlib import Path
import pytest
import kb


@pytest.mark.parametrize("engine", ["ЯМЗ-236М2", "ЯМЗ-536", "ЗМЗ-5234.10", "ЗМЗ-40904.10", "ЗМЗ-40905.10"])
def test_source_belongs_to_selected_engine(engine):
    result = kb.answer(engine, "Какой момент затяжки крышек коренных подшипников?")
    assert result["status"] in {"answered", "conflict"} and result["sources"]
    for src in result["sources"]:
        assert src["doc"] in kb._MODELS[engine] and src["page"] >= 1
        pages = kb._load(src["doc"]).pages
        assert src["quote"] in " ".join(pages[src["page"]-1].split())


def test_unrelated_engine_is_rejected():
    result = kb.answer("ЗМЗ-5234.10", "Как отрегулировать клапаны двигателя ЯМЗ-236М2?")
    assert result["status"] == "insufficient" and not result["sources"]
