import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evidence_search as search
import kb


def test_ranked_candidates_are_verbatim_scoped_and_partial(monkeypatch):
    model = "ЗМЗ-40904.10"
    doc, = kb._MODELS[model]
    pages = [
        "Гильзу очищают перед установкой уплотнителя. " * 60,
        "Осмотрите уплотнитель гильзы на наличие трещин.",
        "Уплотнитель гильзы смазывают маслом.",
        "Изношенный уплотнитель гильзы снимают.",
        "ЗМЗ-40905.10\nЛабиринтный уплотнитель гильзы проверяют отдельно.",
    ] + ["Регулируют привод перед установкой."] * 12
    opened = []

    def load(filename):
        opened.append(filename)
        return SimpleNamespace(pages=pages)

    monkeypatch.setattr(kb, "_load", load)
    hits = search.suggestions(model, "Лабиринтный уплотнитель гильзы")
    assert opened == [doc]
    assert len({hit["page"] for hit in hits}) == len(hits) == 3
    for hit in hits:
        assert set(hit) == {"doc", "manual", "page", "quote"}
        assert hit["doc"] == doc and hit["manual"] == kb._TITLES[doc]
        assert 1 <= hit["page"] <= 4
        assert hit["quote"] in pages[hit["page"] - 1]
    assert search.suggestions(model, "Как заменить уплотнитель гильзы в аквариуме?") == []


@pytest.mark.parametrize(("model", "question"), [
    ("неизвестно", "Уплотнитель гильзы"),
    ("ЯМЗ-536", "Можно ли перегнать машину с утечкой масла?"),
    ("ЯМЗ-536", "Хватит ли давления масла, чтобы добраться до сервиса?"),
    ("ЗМЗ-40904.10", "Уплотнитель гильзы ZMZ-40905.10"),
    ("ЯМЗ-536", "Давление масла\n\nКонтекст дела\nЯМЗ-236М2"),
    ("ЯМЗ-536", "   "),
])
def test_reject_before_opening_any_pdf(monkeypatch, model, question):
    monkeypatch.setattr(kb, "_load", lambda _: pytest.fail("unexpected PDF access"))
    assert search.suggestions(model, question) == []


def test_retrieval_benchmark():
    cases = json.loads((Path(__file__).resolve().parents[1] / "007_хакатон_ИИ" / "qa_questions.json")
                       .read_text(encoding="utf-8"))["questions"]
    docs = {doc for case in cases for doc in kb._MODELS[case["model"]]}
    if any(not (kb._MANUALS / doc).is_file() for doc in docs):
        pytest.skip("benchmark requires the supplied PDFs")
    positives = hits = refusals = negatives = 0
    missed = []
    for case in cases:
        candidates = search.suggestions(case["model"], case["question"])
        assert len(candidates) <= 3
        for c in candidates:
            assert c["doc"] in kb._MODELS[case["model"]]
            pages = kb._load(c["doc"]).pages
            assert 1 <= c["page"] <= len(pages)
            assert c["quote"] in " ".join(pages[c["page"] - 1].split())
        if "refusal" in case:
            negatives += 1
            refusals += not candidates
        else:
            positives += 1
            if any(c["page"] in case["pages"].get(c["doc"], ()) for c in candidates):
                hits += 1
            else:
                missed.append(case["id"])
    print(f"Recall@3 {hits}/{positives}. Correct abstentions {refusals}/{negatives}. "
          f"Missed {', '.join(missed)}")
    assert hits > 0
    assert refusals == negatives
