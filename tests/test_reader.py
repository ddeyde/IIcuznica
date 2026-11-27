import reader


def test_opt_in_and_local_provenance(monkeypatch):
    passage = {"doc": "sample.pdf", "manual": "test", "page": 3,
               "quote": "Дословный фрагмент для проверки источника."}
    monkeypatch.delenv("RAG_LLM_READER", raising=False)
    monkeypatch.setenv("F5_LLM_BASE_URL", "http://example.invalid/v1")
    monkeypatch.setenv("F5_LLM_MODEL", "fixture")
    calls = []
    def completion(*args):
        calls.append(args)
        return {"index": 0, "quote": passage["quote"], "page": 99}
    monkeypatch.setattr(reader, "_complete_json", completion)
    assert reader.select_quote("test", "q", [passage]) is None and not calls
    monkeypatch.setenv("RAG_LLM_READER", "1")
    assert reader.select_quote("test", "q", [passage])["sources"] == [passage]
    monkeypatch.setattr(reader, "_complete_json", lambda *_: {"index": 0, "quote": "выдуманный норматив и значение"})
    assert reader.select_quote("test", "q", [passage]) is None
