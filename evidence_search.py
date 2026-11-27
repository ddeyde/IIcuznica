"""Local candidates for manual review after an inconclusive KB lookup.

Display the list under SUGGESTIONS_LABEL. The entries are retrieval candidates
for a mechanic or a reranker and must stay outside answer and ticket sources.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import TypedDict

import kb


SUGGESTIONS_LABEL = "Похожие фрагменты"


class Candidate(TypedDict):
    doc: str
    manual: str
    page: int
    quote: str


_TRAVEL = re.compile(
    r"\b(?:перегон|перегна|доех|доед|доез|проеха|поеха|поед|ездить|езд[ау]\b|ехать|"
    r"поездк|буксир|эвакуир|эвакуатор|своим\s+ходом|в\s+рейс|двигаться|"
    r"продолж\w*\s+(?:\w+\s+){0,2}(?:движен|путь|поездк|эксплуатац)|"
    r"(?:дотян|добер|добратьс|добират|гнать|гна[тл])\w*\s+(?:дальше|до\s+"
    r"(?:баз|сто\b|сервис|гараж|мастерск|бокс|ремонт)|на\s+базу)|"
    r"транспортиров\w*\s+(?:машин|автомобил|тс\b))", re.I
)
_FOREIGN_MAKE = re.compile(r"\b(?:cummins|каммин[зс]|камаз|умз|ваз)(?=\b|\d)", re.I)
_ROUTED_CONTEXT = re.compile(r"\n\s*\n(?:Контекст дела|Предыдущий вопрос)\s*\n", re.I)
_CONTEXT_MODEL = re.compile(r"\n\s*\nКонтекст дела\s*\n([^\n]+)", re.I)
_SCOPE = re.compile(r"\b(?:в|на|для|у)\s+([а-яё-]+(?:\s+[а-яё-]+){0,3})\s*[?!.]*$", re.I)
_LEADER = re.compile(r"(?:\.\s*){4,}")
_FILLER = kb._SOFT | set(kb._tokens(
    "этот этого этому который если ещё также только тогда один два почему куда когда "
    "перед указан указана указаны делают сделать делать том числе можно бы с учётом"
))
_ACTION_ONLY = set(kb._tokens(
    "замена проверка регулировка осмотр установка разборка сборка снятие обслуживание "
    "измерить неисправность ремонт порядок причина поменять менять повреждение"
))


def _model_text(text: str) -> str:
    text = re.sub(r"\byamz", "ЯМЗ", text, flags=re.I)
    text = re.sub(r"\bzmz", "ЗМЗ", text, flags=re.I)
    return re.sub(r"(?<=236)m2\b", "М2", text, flags=re.I)


def _terms(text: str) -> list[str]:
    return [t for t in kb._tokens(kb._MODEL.sub(" ", text))
            if t and t not in _FILLER]


def _windows(doc: str, page: str, model: str):
    # An empty line from _eligible_lines is a boundary around excluded text.
    eligible = "\n".join(kb._eligible_lines(doc, page, model))
    original = " ".join(page.split())
    width, stride = 48, 24
    for section in eligible.split("\n\n"):
        words = section.split()
        for start in range(0, len(words), stride):
            quote = " ".join(words[start:start + width])
            # Some running headers are removed by the KB extractor. Never
            # fabricate a continuous quotation by joining across such a gap.
            if (len(quote) >= 16 and quote in original and not _LEADER.search(quote)
                    and not kb._other_model(_model_text(quote), model)):
                yield quote
            if start + width >= len(words):
                break


@dataclass
class _Index:
    windows: list[tuple[str, int, str]]
    postings: dict[str, list[tuple[int, int]]]
    lengths: list[int]
    avg_length: float
    vocabulary: list[str]


@lru_cache(maxsize=len(kb._MODELS))
def _index(model: str, documents: tuple) -> _Index:
    # Immutable snapshots reuse the index across calls and invalidate it when
    # _load returns new PDF text. Shared PDFs have a separate index per model.
    windows, lengths = [], []
    postings = defaultdict(list)
    for doc, pages in documents:
        for page, text in enumerate(pages, start=1):
            for quote in _windows(doc, text, model):
                tokens = _terms(quote)
                if not tokens:
                    continue
                index = len(windows)
                for term, count in Counter(tokens).items():
                    postings[term].append((index, count))
                lengths.append(len(tokens))
                windows.append((doc, page, quote))
    return _Index(windows, dict(postings), lengths, sum(lengths) / max(1, len(lengths)),
                  sorted(postings))


def _posting(index: _Index, term: str):
    """Back off only unseen long words to close inflections in this corpus."""
    if term in index.postings:
        return index.postings[term], 1.
    if len(term) < 7 or not term.isalpha():
        return (), 1.
    prefix = term[:max(6, math.ceil(len(term) * 0.72))]
    matches = Counter()
    for i in range(bisect_left(index.vocabulary, prefix), len(index.vocabulary)):
        word = index.vocabulary[i]
        if not word.startswith(prefix):
            break
        if len(prefix) >= len(word) * 0.72:
            matches.update(dict(index.postings[word]))
    return matches.items(), 0.75


def _rank(index: _Index, terms: list[str], scope: set[str]) -> list[Candidate]:
    n = len(index.windows)
    if not n or not terms:
        return []
    scores, matched_weight, subjects = Counter(), Counter(), Counter()
    scoped = set()
    total_weight = 0.
    unknown = 0
    subject_terms = {t for t in terms if len(t) > 2 and t.isalpha() and t not in _ACTION_ONLY}
    if not subject_terms:
        return []
    for term in terms:
        posting, similarity = _posting(index, term)
        df = len(posting)
        if not df:
            unknown += 1
            continue
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        total_weight += idf
        for pos, tf in posting:
            # Okapi BM25, k1=1.2 and b=0.75, with window-level df and length.
            norm = 1.2 * (0.25 + 0.75 * index.lengths[pos] / index.avg_length)
            scores[pos] += similarity * idf * tf * 2.2 / (tf + norm)
            matched_weight[pos] += similarity * idf
            subjects[pos] += term in subject_terms
            if term in scope:
                scoped.add(pos)

    # Unknown terms have no measured rarity. Charge at most the mean IDF of
    # the recognized terms so a missing modifier cannot dominate two matches.
    known = len(terms) - unknown
    if not known:
        return []
    total_weight += unknown * min(4., total_weight / known)
    results = []
    seen = set()
    minimum_subjects = min(2, len(subject_terms))
    best = 0.
    for pos, score in scores.most_common():
        if score < 0.60 * best:
            break
        if subjects[pos] < minimum_subjects or matched_weight[pos] < 0.45 * total_weight:
            continue
        if scope and pos not in scoped:
            continue
        doc, page, quote = index.windows[pos]
        if (doc, page) in seen:
            continue
        best = max(best, score)
        results.append(Candidate(doc=doc, manual=kb._TITLES[doc], page=page, quote=quote))
        seen.add((doc, page))
        if len(results) == 3:
            break
    return results


def suggestions(engine_model: str, question: str) -> list[Candidate]:
    """Retrieve up to three distinct PDF sheets for review, in relevance order."""
    if not isinstance(engine_model, str) or not isinstance(question, str) or len(question) > 3000:
        return []
    engine_id = kb._model_id(_model_text(engine_model.strip()))
    model = next((m for m in kb._MODELS if kb._model_id(m) == engine_id), None)
    question = _model_text(question).replace("\r\n", "\n")
    if not model or kb._other_model(question, model) or _FOREIGN_MAKE.search(question):
        return []
    context_model = _CONTEXT_MODEL.search(question)
    if (context_model and re.search(r"\d", context_model[1])
            and kb._model_id(context_model[1].strip()) != engine_id):
        return []
    current = _ROUTED_CONTEXT.split(question, maxsplit=1)[0].strip()
    if _TRAVEL.search(current):
        return []
    terms = list(dict.fromkeys(_terms(current)))
    if not terms:
        return []
    try:
        documents = tuple((doc, tuple(kb._load(doc).pages)) for doc in kb._MODELS[model])
    except (OSError, ImportError, RuntimeError, ValueError):
        return []
    # A short explicit target ("в компрессоре", "для насоса") must be
    # represented. Matching an operation on a different object is misleading.
    scope = _SCOPE.search(current)
    scope_terms = set(_terms(scope[1])) if scope else set()
    return _rank(_index(model, documents), terms, scope_terms)
