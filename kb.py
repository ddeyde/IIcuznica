"""Local extractive Q&A over the six manuals supplied with NeuroDVS v6.

answer(engine_type, question) returns text, sources, status and engine_type.
Each source identifies the actual PDF sheet (one-based), a normalized verbatim
excerpt, a local PDF URI with #page=N, and the manual title for Mock ТОиР.
Run python -m kb to prepare the local cache ahead of the first question.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


_ROOT = Path(__file__).resolve().parent
_MANUALS = _ROOT / "007_хакатон_ИИ"
_CACHE = _ROOT / ".runtime" / "kb"
_CACHE_VERSION = 3

_236_RE = "ЯМЗ_236_руководство по эксплуатации.pdf"
_236_RK = "ЯМЗ_236_руководство по РЕМОНТУ.pdf"
_536_RE = "yamz-536_re_2016.pdf"
_536_RK = "yamz-536_rk_2013.pdf"
_409 = "zmz-40904-40905_rk_2025.pdf"
_523 = "zmz-5234_rk_2025.pdf"
_TITLES = {
    _236_RE: "236-3902150-Б РЭ",
    _236_RK: "236.01.01 РК",
    _536_RE: "536.3902150 РЭ",
    _536_RK: "536.01.02 РК",
    _523: "Двигатели ЗМЗ-5234.10 со сцеплением. Руководство по ремонту",
    _409: "Двигатели ЗМЗ-40904.10 и ЗМЗ-40905.10. Руководство по эксплуатации, техническому обслуживанию и ремонту",
}
_MODELS = {
    "ЯМЗ-236М2": (_236_RE, _236_RK),
    "ЯМЗ-536": (_536_RE, _536_RK),
    "ЗМЗ-5234.10": (_523,),
    "ЗМЗ-40904.10": (_409,),
    "ЗМЗ-40905.10": (_409,),
}
_GLYPHS = str.maketrans({"\xad": "", "\x02": "", "\uf02d": "−",
                         "\uf0d7": "·", "\uf0b0": "°", "\uf0b1": "±"})
_BUILD_LOCK = threading.RLock()


def _positioned_text(page, pymupdf):
    # In the 236 operating manual some character runs are painted out of order,
    # including the digits of torque values. Restore visual reading order.
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    chars = []
    superscript = []
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            if line["dir"][0] < 0.99:
                continue
            for span in line["spans"]:
                for ch in span["chars"]:
                    if ch["c"].strip():
                        x, y = ch["origin"]
                        item = (y, x, ch["bbox"][2], span["size"], ch["c"])
                        (superscript if span["flags"] & 1 else chars).append(item)
    rows = []
    for ch in sorted(chars):
        if not rows or ch[0] - rows[-1][0][0] > 1.8:
            rows.append([])
        rows[-1].append(ch)
    for y, x, end, size, char in superscript:
        nearby = [row for row in rows if -1 < row[0][0] - y < size * 1.2]
        if nearby:
            row = min(nearby, key=lambda r: abs(r[0][0] - y - size * 0.45))
            row.append((row[0][0], x, end, size, char.translate(
                str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"))))
        else:
            rows.append([(y, x, end, size, char)])
    rows.sort(key=lambda row: row[0][0])
    def read_line(row):
        words = []
        right = -1
        for _, x, end, size, char in sorted(row, key=lambda c: c[1]):
            if x - right > size * 0.17:
                words.append(" ")
            words.append(char)
            right = end
        return "".join(words).strip()

    lines = []
    # Table 4 draws one vertical divider per cause/remedy pair. Read down
    # the left cell, then down the right cell, even where both wrap lines.
    dividers = []
    if 51 <= page.number + 1 <= 57:
        dividers = sorted((r.y0, r.y1, r.x0) for drawing in page.get_drawings()
                          if 200 < (r := drawing["rect"]).x0 < 205
                          and r.width < 2 and r.height > 5)
    pos = 0
    for top, bottom, x in dividers:
        while pos < len(rows) and rows[pos][0][0] < top:
            lines.append(read_line(rows[pos]))
            pos += 1
        start = pos
        while pos < len(rows) and rows[pos][0][0] < bottom:
            pos += 1
        cells = []
        for left in (True, False):
            cell = "\n".join(read_line([c for c in row if (c[1] < x) == left])
                             for row in rows[start:pos])
            cell = re.sub(r"(?<=[а-яё])-\s*\n\s*(?=[а-яё])", "", cell)
            cells.append(" ".join(cell.split()))
        lines.append(" ".join(cells))
    lines.extend(read_line(row) for row in rows[pos:])
    return "\n".join(lines)


def _normalize_page(text):
    text = text.translate(_GLYPHS)
    text = re.sub(r"(?<=[а-яёА-ЯЁ])-\s*\n\s*(?=[а-яё])", "", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _extract(path):
    import pymupdf

    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            if path.name == _236_RE:
                text = _positioned_text(page, pymupdf)
            elif path.name == _536_RE:
                # The stored order preserves each table cell on these sheets.
                text = page.get_text()
            else:
                # Landscape tables in the 236 RK are rotated inside the page.
                rotated = path.name == _236_RK and any(
                    line["dir"][1] < -0.9
                    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT
                                               & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
                    for line in block.get("lines", ())
                )
                text = page.get_text(sort=not rotated)
            pages.append(_normalize_page(text))
    return pages


def _cached_pages(path, signature):
    cache = _CACHE / (path.stem + ".json")
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if (saved["signature"] == list(signature) and isinstance(saved["pages"], list)
                and saved["pages"] and all(isinstance(p, str) for p in saved["pages"])):
            return saved["pages"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    pages = _extract(path)
    _CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=_CACHE, suffix=".tmp", delete=False,
                                     mode="w", encoding="utf-8") as temp:
        name = temp.name
        try:
            json.dump({"signature": signature, "pages": pages}, temp, ensure_ascii=False)
            temp.close()
            os.replace(name, cache)
        finally:
            temp.close()
            Path(name).unlink(missing_ok=True)
    return pages


def _signature(path):
    stat = path.stat()
    return (_CACHE_VERSION, stat.st_size, stat.st_mtime_ns)


def build_index():
    """Warm all six documents. Return actual PDF sheet counts keyed by filename."""
    return {doc: len(_load(doc).pages) for doc in _TITLES}


_WORD = re.compile(r"[а-яёa-z]+|\d+(?:[.,]\d+)?", re.I)
_MODEL = re.compile(r"(?<!\w)(?:(?:я|з)мз\s*[-‑–—]?\s*\d+[а-яa-z\d]*(?:\.\d+)?(?:[-‑–—]\d+)?|"
                    r"(?:4090[45]|5234)\.10|23[68][мкМКа-яА-Я]*2)(?!\w)", re.I)
_STOP = set("""
а без бы в во вот вы где да для до должен должна должны должно его есть и из или им
какая какие каким какими какой каком как какова каковы какое ли мне мой моя мы на над
надо наш не него него нужна нужен нужно ны о об от по под подскажите пожалуйста после
при про с со сколько скажи скажите так такой там то тут у что чем это этой этом этом я
между двигатель двигателе двигателя двигателю двигателей руководство руководстве руководства
норма норме норматив нормативы нормальное нормальный нормальная значение значения
данного рекомендуемый требуется следует величина величину машине машины данным
быть будет нужен нужны иду хочу узнать найти назовите укажите подскажи скажете
каков каково каких какого какую какой-то пожалуйста меня интересует подскажешь
обычно вообще документации мануале моторе мотора мотор двигателях согласно
""".split())
_END = re.compile(r"(иями|ями|ами|ого|его|ому|ему|ыми|ими|ая|яя|ой|ый|ий|ей|"
                  r"ую|юю|ия|ие|ии|ию|ую|ые|ое|ые|их|ых|ов|ев|ам|ям|ах|ях|"
                  r"ом|ем|ою|ю|а|я|ы|и|е|у|о|ь)$")
_LEXICON = (
    ("затяг", ("затяж", "затян", "затяг", "тянуть", "протяж")),
    ("крышк", ("крышк", "крышек")),
    ("головк", ("головк", "головок")),
    ("клапан", ("клапан",)),
    ("провер", ("провер",)),
    ("регулир", ("регулир", "отрегулир",)),
    ("свеч", ("свеч",)),
    ("масло", ("масел", "маслян", "масля",)),
    ("стук", ("стуч", "стук")),
    ("уровень", ("уровн", "уровень")),
    ("топлив", ("топливн",)),
    ("креплен", ("креплен",)),
    ("низк", ("понижен", "низк")),
    ("цилиндр", ("цилиндр",)),
    ("впрыск", ("впрыск",)),
    ("снять", ("снять", "сним", "сняти")),
    ("замен", ("замен",)),
    ("нагрет", ("горяч", "прогрет", "нагрет")),
    ("холодн", ("холодн", "непрогрет")),
    ("выпуск", ("выпуск",)),
    ("впуск", ("впуск",)),
    ("коренн", ("коренн",)),
    ("подшипник", ("подшипник",)),
    ("крепеж", ("крепеж",)),
    ("допустим", ("допустим", "допуска",)),
    ("температур", ("температур",)),
    ("ремень", ("ремень", "ремн")),
)


@lru_cache(maxsize=16384)
def _stem(token):
    for root, prefixes in _LEXICON:
        if token.startswith(prefixes):
            return root
    if token in ("масло", "масла", "масле", "маслом"):
        return "масло"
    return _END.sub("", token) if len(token) > 3 else token


def _tokens(s):
    s = s.lower().replace("ё", "е")
    for pattern, replacement in _ABBREVIATIONS:
        s = pattern.sub(replacement, s)
    return [_stem(t) for t in _WORD.findall(s)
            if t not in _STOP]


_ABBREVIATIONS = [(re.compile(pattern), replacement) for pattern, replacement in (
    (r"\bгбц\b", "головка цилиндров"),
    (r"\b(голов\w+) блока цилиндр", r"\1 цилиндр"),
    (r"\bдавлени(\w*) (?:в )?систем\w* смазки", r"давлени\1 масла"),
    (r"\bож\b", "охлаждающая жидкость"),
    (r"\bколенвал\w*", "коленчатого вала"),
    (r"\bраспредвал\w*", "распределительного вала"),
    (r"\bхолостых\b|\bхх\b", "холостом ходу"),
    (r"\bмаслонасос\w*", "масляного насоса"),
)]


def _flat(s):
    return " ".join(s.split())


_ACTION = re.compile(r"провер|измер|осмотр|осмотрет|регулир|ослабить|натян|затян|"
                     r"установить|извлечь|снять|заменить|завернуть|очистить|"
                     r"промыть|замер|подключить|устранить|долить|подтянуть", re.I)
_DIRECTIVE = re.compile(r"проверить|проверяют|проверяется|проверяйте|измерить|щупом|манометром|"
                        r"регулировать|осмотреть|установить|отрегулировать|снять|ослабить|"
                        r"заменить|промыть|подтянуть|долить|устранить|подключить", re.I)
_UNIT = re.compile(r"(?:\b(?:мм|кпа|мпа|кгс|квт|н[·*⋅ ]?м|мин|об/мин)\b|[°º])", re.I)
_TORQUE_UNIT = re.compile(r"Н\s*[·*⋅]?\s*м\s*\(кгс\s*[·*⋅]?\s*м\)", re.I)
_ROW_START = re.compile(r"^(?:Болт|Гайк|Пробк|Штуцер|Храповик|Винт|Стяжной болт|"
                        r"Разъем|Форсунк|Свеч[аи]|Шпильк|Датчик|Ось |Клапан)", re.I)
_OPERATIONS = (
    (r"как\s+(?:снять|сним)|снятие", r"снимите|снять|снимают|снимайте"),
    (r"как\s+замен|порядок замены", r"заменить|замените|снять|отвернуть"),
    (r"как\s+(?:отрегулир|регулир)", r"регулируют|отрегулировать|регулировочн"),
    (r"как\s+установить|порядок установки", r"установить|устанавливают|установите"),
    (r"как часто|периодичност|через сколько", r"\d\s*(?:моточас|час|км|тыс)|при каждом|ежедневно"),
    (r"почему|чем (?:опас|гроз)|к чему", r"приводит|может вызвать|может привести|"
                                          r"вызывает|так как|вследствие|из-за|опасност|причин"),
    (r"нельзя|запрещ", r"запрещ|не допус|не следует"),
)
_CHECK_METHOD = re.compile(r"по метк|с помощью|посредством|щуп|манометр|динамометр|"
                           r"на стенде|прибор|устройств|по утечк|показани|измер|"
                           r"для чего|прикладыва|при нажатии|усилием|прогиб|"
                           r"визуально|осмотр|прокру|поверну|отверну|отсоедини", re.I)
_PART = re.compile(r"^(?:крышк|головк|маховик|цилиндр|коленчат|картер|шкив|шестер|"
                   r"звездоч|коромыс|подшипник|распылител|форсунк|штуцер|стартер|"
                   r"кронштейн|опор|коренн|шатун|фланец|топливопровод|датчик|"
                   r"пробк|насос|сцеплен|ступиц|диск|скоб|свеч|муфт|блок)")


def _part(text):
    return next((t for t in _tokens(text) if _PART.match(t)), None)


def _staged_torque(lines):
    # A stage with an angle is part of the same operation as the initial
    # torque. Return the complete numbered sequence with its own joint heading.
    for i, line in enumerate(lines):
        if line.startswith("КРЕПЕЖ ") and line.isupper():
            end = next((k for k in range(i + 1, min(i + 26, len(lines)))
                        if lines[k].startswith(("ВНИМАНИЕ", "Рисунок")) and
                        any("прием –" in s for s in lines[i:k])), None)
            if end:
                yield " ".join(lines[i:end])


def _model_id(s):
    return re.sub(r"[\s\-–—‑]", "", s.upper())


def _other_model(text, model):
    for match in _MODEL.finditer(text):
        name = _model_id(match.group())
        if name[0].isdigit():
            name = ("ЗМЗ" if name.startswith(("409", "523")) else "ЯМЗ") + name
        if name != _model_id(model):
            return True
    return False


def _body(doc, text):
    text = re.sub(r"([ЯЗ]МЗ-)\n(?=\d)", r"\1", text)
    lines = text.splitlines()
    if doc == _536_RK:
        lines = [l for l in lines if not re.search(
            r"Руководство по ремонту|двигателей ЯМЗ-536|ЯМЗ-5363, ЯМЗ-53602|"
            r"Действительно: Все|2013-\d\d-\d\d", l)]
    if lines and lines[0].isdigit():
        lines = lines[1:]
    if lines and lines[-1].isdigit():
        lines = lines[:-1]
    return lines


@dataclass
class _Document:
    pages: list[str]
    counts: list[Counter]
    frequency: Counter


@lru_cache(maxsize=8)
def _document(path, signature):
    pages = _cached_pages(path, signature)
    counts = [Counter(_tokens(" ".join(_body(path.name, page)))) for page in pages]
    return _Document(pages, counts, Counter(term for count in counts for term in count))


def _load(doc):
    path = _MANUALS / doc
    with _BUILD_LOCK:
        return _document(path, _signature(path))


def _source(doc, page, quote, **extra):
    if doc == _536_RE and _load(doc).pages[page - 1].split("\n", 1)[0] == str(page - 1):
        extra["printed_page"] = page - 1
    return {"doc": doc, "page": page, "quote": quote, "manual": _TITLES[doc],
            "url": (_MANUALS / doc).as_uri() + f"#page={page}", **extra}


def _refuse(engine, reason):
    return {"engine_type": engine, "status": "insufficient", "sources": [],
            "text": "Недостаточно данных. " + reason + " Рекомендуется дефектовка."}


# SHA-256 over the UTF-8 text of one complete, whitespace-normalized row.
# The label of the next row delimits the evidence in the original PDF.
_PLUG_GAPS = {
    _409: (25, "АУ14ДВРМ", "0fea9d8ebf67ce9652c704fe9080612a71f62356fa0275893a8e24f496193bfd", "Электрооборудование"),
    _523: (9, "А11Р", "2cd5fe215faa00eae9c8be0ff83278f263040b5e42379e8c08d5ae2061d8316c", "Сцепление"),
}
_PLUG_WORDS = set("свеча свечи свечей свечу свече свечах свечам свечной свечного".split())
_GAP_WORDS = set("зазор зазора зазоре промежуток промежутка расстояние расстояния".split())
_ELECTRODE_WORDS = set("межэлектродный межэлектродного межэлектродное электродов".split())
_MM_WORDS = {"мм", "миллиметр", "миллиметра", "миллиметрах", "миллиметров"}
_GAP_MODIFIERS = set("""
какой какое какая какую каких каким каков какова каковы сколько должен должна должно быть нужен нужно
на для у в по к подскажите подскажи скажите назовите укажите пожалуйста
двигатель двигателя двигателе двигателю мотор моторе мотора мотору модель модели зажигания
согласно эксплуатации
номинальный допустимый рекомендуемый нормальный рабочий искровой норма норматив
величина величину значение значений диапазон выставить выставлять установить составляет
""".split())
_GAP_REFERENCE = re.compile(
    r"(?:(?:приведенн|указанн|данн|штатн)(?:ый|ая|ое|ые|ой|ого|ому|ую|ым|ом|ых|ыми|ою)"
    r"|(?:приведен|указан)(?:а|о|ы)?|эт(?:от|а|о|и|ой|ого|ому|у|им|ом|их|ими|ою)"
    r"|инструкци(?:я|ю|и|ей|ях|ям|ями|й)|руководств(?:о|а|е|у|ом))"
)


def _plug_gap(engine, doc, question):
    q = _MODEL.sub(" ", question.lower().replace("ё", "е"))
    q = re.sub(r"\bмежду\s+электродами\b", "межэлектродный", q)
    words = set(re.findall(r"\w+|[^\w\s,.?!()«»]", q))
    parts = {part.lower() for _, part, _, _ in _PLUG_GAPS.values()}
    if not words & (_PLUG_WORDS | parts | _ELECTRODE_WORDS):
        return None
    if not (words & _GAP_WORDS or (words & _ELECTRODE_WORDS and words & _MM_WORDS)):
        return None
    if re.match(r"\s*(?:почему\b|чем (?:опас|гроз))", q):
        return None
    if not words & (_PLUG_WORDS | parts):
        return _refuse(engine, "Уточните, о зазоре электродов какой детали идёт речь.")

    sheet, part, row_hash, next_label = _PLUG_GAPS[doc]
    # Keep every residual word, including negation, operating conditions,
    # numbers and part codes. The generic search drops some of these.
    allowed = _PLUG_WORDS | _GAP_WORDS | _ELECTRODE_WORDS | _MM_WORDS | _GAP_MODIFIERS
    method = re.match(r"\s*(?:как|чем)\s+(?:проверить|измерить|отрегулировать)\b", q)
    if method:
        words -= set(method[0].split())
    if any(not _GAP_REFERENCE.fullmatch(w) for w in words - allowed - {part.lower()}):
        return _refuse(engine, "Тип свечи или условия вопроса не подтверждены строкой характеристики.")
    if words & {"расстояние", "расстояния"} and not words & _ELECTRODE_WORDS:
        return _refuse(engine, "Уточните, между какими деталями измеряется расстояние.")
    if method:
        return None  # Use the existing procedure search for the verified scope.

    import pymupdf

    with pymupdf.open(_MANUALS / doc) as pdf:
        page = _normalize_page(pdf[sheet - 1].get_text(sort=True)) if sheet <= len(pdf) else ""
    row = re.search(rf"^Свечи зажигания\b.*?(?=\n{next_label}\b)", page, re.M | re.S)
    quote = _flat(row[0]) if row else ""
    if hashlib.sha256(quote.encode("utf-8")).hexdigest() != row_hash:
        return _refuse(engine, "На указанном листе не подтверждена строка характеристики свечи.")
    return {"engine_type": engine, "status": "answered", "text": f"{quote} [1]",
            "sources": [_source(doc, sheet, quote)]}


# Each excerpt is located on the current sheet at runtime. A changed edition
# without all the anchors cannot silently inherit this adjudication.
def _conflict(engine, docs):
    unavailable = "Недостаточно данных для сверки противоречащих указаний."
    try:
        path = _MANUALS / "case_guidance.json"
        rule = json.loads(path.read_text(encoding="utf-8"))["conflict"]
        rows, summary, unverified = rule["rows"], rule["summary"], rule["unverified"]
        if len(rows) != 5 or not all(isinstance(s, str) and s for s in (summary, unverified)):
            return _refuse(engine, unavailable)
        refs = []
        for doc, page, start, end, label in rows:
            pages = docs[doc].pages
            if not 1 <= page <= len(pages) or not all((start, end, label)):
                return _refuse(engine, unverified)
            body = _flat(pages[page - 1])
            i = body.find(start)
            j = body.find(end, i)
            if i < 0 or j < 0:
                return _refuse(engine, unverified)
            refs.append(_source(doc, page, body[i:j + len(end)], context=label))
    except (OSError, ValueError, KeyError, TypeError):
        return _refuse(engine, unavailable)
    lines = [summary] + [f"{r['context']} [{i}]. {r['quote']}" for i, r in enumerate(refs, 1)]
    return {"engine_type": engine, "status": "conflict", "text": "\n\n".join(lines), "sources": refs}


def _torque_rows(lines):
    # Only use the torque table after its printed unit heading. Other numbers
    # on the same sheet may belong to an entirely different fastener.
    start = next((i for i, line in enumerate(lines) if _TORQUE_UNIT.search(line)), None)
    if start is None or not re.search(r"момент\w* затяжки|резьбов\w* соединени", " ".join(lines[:start + 1]), re.I):
        return
    unit = _TORQUE_UNIT.search(lines[start]).group()
    row = []
    for line in lines[start + 1:] + ["Болт"]:
        if _ROW_START.match(line) or re.match(r"^\d+[.)] |^\d+\)$|^\d+\)\s|^Примечани", line):
            if row:
                quote = " ".join(row)
                if re.search(r"\d", quote) and len(quote) < 570:
                    yield quote, unit
            row = []
        if _ROW_START.match(line) or row:
            row.append(line)


def _passages(lines):
    # Read continuous sentences and standalone table rows. Do not join
    # arbitrary neighbouring rows just to satisfy more query terms.
    buffer = []
    for line in lines:
        begins = re.match(r"^(?:[А-ЯЁ]|\d+(?:\.\d+)+\s|\d+[.)]\s|[-−–]\s)", line)
        if buffer and (begins or sum(map(len, buffer)) > 620):
            yield " ".join(buffer)
            buffer = []
        buffer.append(line)
    if buffer:
        yield " ".join(buffer)


def _procedures(lines):
    # Keep the heading with the instruction it qualifies. A bare heading or
    # a contents entry is not evidence for a procedure.
    i = 0
    while i < len(lines):
        if not lines[i].isupper():
            i += 1
            continue
        start = i
        while i < len(lines) and lines[i].isupper():
            if "ЗАПРЕЩАЕТСЯ" in lines[i] or lines[i].startswith("ВНИМАНИЕ"):
                start = i + 1
            i += 1
        if i == len(lines):
            return
        if start >= i:
            continue
        parts = []
        for paragraph in _passages(lines[i:i + 18]):
            if len(" ".join(parts + [paragraph])) > 540:
                break
            parts.append(paragraph)
            if _DIRECTIVE.search(paragraph) or (
                "контролировать" in paragraph.lower() and len(paragraph) > 50
            ):
                yield " ".join(lines[start:i] + parts)
                break


def _eligible_lines(doc, page, model):
    lines = _body(doc, page)
    if (not lines or sum(l.count("....") for l in lines) > 3
            or (doc == _536_RE and len(lines) > 10 and sum(l.isdigit() for l in lines) > 8)):
        return []
    # The specification headers list multiple variants side by side. Wrapping
    # can put each model or value on its own line.
    if (any("параметр" in l.lower() or "модель" in l.lower() for l in lines[:5])
            and _other_model(" ".join(lines[:18]), model)):
        return []
    # Discard sections explicitly assigned to another modification, including
    # the following lines until a new section. Shared model comparison tables
    # are intentionally withheld when the columns cannot be attributed.
    scoped = []
    excluded = False
    for line in lines:
        if len(line) > 10 and line.isupper():
            excluded = False
        if _MODEL.search(line):
            excluded = _other_model(line, model)
        if not excluded:
            scoped.append(line)
        elif scoped and scoped[-1] != "":
            scoped.append("")
    return scoped


# These modifiers help ranking but do not identify a mechanical component.
# Unknown and uncommon content words stay mandatory; a single high-scoring
# word cannot override a different fastener, fluid, condition or number.
_SOFT = set(_tokens("значение предел пределы допуск диапазон рекомендация допустимый "
                    "регламент установленный выбирать выставить установить выставлять "
                    "положено предписано предусмотрен предусмотрено документация "
                    "правильно правильный штатный номинал технический подсказать указанный "
                    "ориентироваться ориентир ориентиры величина составлять составляет "
                    "нужный посмотреть брать брать выставляется выставляют выполняется "
                    "именно крепление крепеж деталь деталью применять нужен необходимый "
                    "показывать показать рабочий рекомендуемое рекомендованный "
                    "нормальной считается считать делать"))
_PROTECTED = re.compile(
    r"^(?:\d|болт|гайк|шпил|винт|свеч|крышк|коренн|шатун|головк|клапан|"
    r"порш|цилиндр|насос|кр[аи]н|фильтр|подшип|вал$|валик|коленчат|"
    r"распределит|форсунк|топлив|масло|водян|охлажд|температур|давлен|"
    r"газ|возду|компресс|турбин|наддув|махови|коромыс|электрод|датчик|"
    r"зазор|зажиган|катуш|искр|ремн|ремень|цеп|натяж|пружин|плунжер|"
    r"впуск|выпуск|гильз|блок|пробк|слив|ступиц|нижн|верхн|передн|задн|"
    r"перв|втор|миним|максим|номинальн|холост|нагрет|холодн|осев|радиальн)"
)


class _Match:
    def __init__(self, docs, terms):
        count = sum(len(d.pages) for d in docs.values())
        self.weights = {}
        self.required = set()
        for t in terms:
            frequency = sum(d.frequency[t] for d in docs.values())
            soft = t in _SOFT
            self.weights[t] = 0.25 if soft else math.log1p((count + 1) / (1 + frequency))
            if not soft and (frequency < 0.12 * count or _PROTECTED.match(t)):
                self.required.add(t)
        self.total = sum(self.weights.values())
        self.subject = terms - _SOFT

    def coverage(self, words):
        if not self.required.issubset(words) or not self.subject.intersection(words):
            return 0
        return sum(v for t, v in self.weights.items() if t in words) / self.total


def _rank_pages(docs, match):
    ranks = []
    for doc, d in docs.items():
        for i, freq in enumerate(d.counts):
            coverage = match.coverage(freq)
            if coverage < 0.72:
                continue
            score = sum(w * freq[t] / (1 + freq[t]) for t, w in match.weights.items())
            ranks.append((coverage * score, doc, i))
    return sorted(ranks, reverse=True)[:40]


def _retrieve(engine, docs, question):
    q = _MODEL.sub(" ", question.lower().replace("ё", "е"))
    terms = set(_tokens(q))
    if q.strip(" ?.\n") in {"дизельная топливоподача", "f08", "f08 дизельная топливоподача"}:
        q = "обслуживание топливной аппаратуры" if engine.startswith("ЯМЗ") else q
        terms = set(_tokens(q))
    torque = ("затяг" in terms or "ньютон" in q or
              ("усили" in q and bool(terms & {"болт", "гайк", "шпильк"})) or
              ("момент" in terms and bool(terms & {"болт", "гайк", "крышк", "креплен"})))
    if "после затяжки" in q and "момент" not in terms:
        torque = False
    target = _part(q) if torque else None
    if torque:
        terms -= set(_tokens("момент затяжки усилие усилием силой Нм кгс ньютон метров Н м"))
        if not terms - _SOFT - set(_tokens("болты гайки крышки винты шпильки")):
            return None
    checking = bool(re.search(r"проверк|проверить|проверя|измерить", q))
    operations = [pattern for request, pattern in _OPERATIONS if re.search(request, q)]
    action = checking or bool(operations and _ACTION.search(q))
    if checking:
        terms -= {"провер", "измерить"}
    dimension = None
    if not action and not re.search(r"причин|почему|низк|упал|понижен|нет давлен|неисправ", q):
        for key, unit in (("зазор", r"мм"), ("давлен", r"(?:[км]па|кгс/см)"),
                          ("температур", r"[º°]\s*[сc]?"), ("объем", r"(?:л\b|см[³3])")):
            if key in q:
                if dimension is not None:
                    return None
                dimension = rf"(?:\d\s*{unit}|{unit}\s*[,–—-]?\s*\d)"
    if not terms or len(terms) > 18:
        return None
    if engine == "ЯМЗ-236М2" and torque and "коренн" in terms:
        if not terms - _SOFT <= {
        "крышк", "коренн", "подшипник", "болт", "креплен", "коленчат", "вал", "вертикальн",
        "горизонтальн", "стяжн", "порядок", "сборк",
        }:
            return None
        return _conflict(engine, docs)
    # Ambiguous deictic questions and permissions to operate require vehicle
    # context that this document-only contract does not have.
    if re.search(r"можно ли|своим ходом|перегна|доехать|ездить|ехать|в рейс", q):
        return None
    match = _Match(docs, terms)
    if not match.subject:
        return None
    best = None
    for page_score, doc, index in _rank_pages(docs, match):
        page_text = docs[doc].pages[index]
        lines = _eligible_lines(doc, page_text, engine)
        # These two comparison sheets put the fleet engine in the first
        # column. Read only the first firing sequence immediately below the
        # row label, after checking the order of the printed column headers.
        if (doc, index + 1) in {(_236_RK, 11), (_536_RE, 45)}:
            flat = _flat(page_text)
            headers = list(_MODEL.finditer(flat))
            order = re.search(r"Порядок работы цилиндров\s+\d(?:\s*[-–]\s*\d){3,7}", flat)
            if headers and _model_id(headers[0].group()) == _model_id(engine) and order:
                lines = [*lines, "", order.group()]
        for section in "\n".join(lines).split("\n\n"):
            group = section.splitlines()
            candidates = list(_torque_rows(group)) if torque else []
            passages = list(_passages(group))
            if torque:
                passages.extend(_staged_torque(group))
            if action:
                passages.extend(_procedures(group))
            if doc == _236_RE and 51 <= index + 1 <= 57:
                # A spanning symptom heading precedes the cause / remedy rows.
                passages.extend(f"{a} {b}" for a, b in zip(group, group[1:])
                                if len(a) < 70 and not _DIRECTIVE.search(a) and _DIRECTIVE.search(b))
            for quote in passages:
                if torque and not (re.search(r"затян|затяг|момент", quote, re.I)
                                   and re.search(r"\d\s*Н\s*[·*⋅]?\s*м\b", quote, re.I)):
                    continue
                candidates.append((quote, ""))
            for quote, unit in candidates:
                if not 14 <= len(quote) <= 690 or _other_model(quote, engine):
                    continue
                words = set(_tokens(quote))
                coverage = match.coverage(words)
                if coverage < 0.79:
                    continue
                # For partial matches demand positive evidence of the requested
                # relation, beyond the mere co-occurrence of technical nouns.
                partial = not terms.issubset(words)
                if partial and not (unit or dimension or action or torque or operations):
                    continue
                if partial and not match.subject <= words and len(match.subject & words) < 2:
                    continue
                if any(not re.search(pattern, quote, re.I) for pattern in operations):
                    continue
                if dimension and not any(
                    match.coverage(set(_tokens(clause))) >= 0.79 and re.search(dimension, clause, re.I)
                    for clause in re.split(r"(?<=[а-яА-Я0-9])\.\s+(?=[А-ЯЁ])|;\s+", quote)
                ):
                    continue
                if "порядок" in terms and "работ" in terms and "цилиндр" in terms and not re.search(
                    r"порядок работы цилиндров\s+\d(?:\s*[-–]\s*\d){3,7}", quote, re.I
                ):
                    continue
                if torque and target and _part(quote) != target:
                    continue
                if torque and not unit and not quote.startswith("КРЕПЕЖ "):
                    # Prose may mention another joint after its first torque.
                    # Bind the requested object to the text before the value.
                    prefix = re.split(r"\d[\d\s.,…–±-]*\s*Н\s*[·*⋅]?\s*м\b", quote, maxsplit=1)[0]
                    if match.coverage(set(_tokens(prefix))) < 0.79:
                        continue
                if quote.endswith(":") or quote.isupper() or len(words - terms) < 2:
                    continue
                heading = re.match(r"^[А-ЯЁ0-9 /«»()-]{6,}", quote)
                heading_match = bool(heading and match.coverage(set(_tokens(heading.group()))) >= 0.79)
                if checking:
                    actions = list(re.finditer(r"\b(?:проверить|проверяют|проверяется|проверьте|"
                                               r"измерить|контролировать)\b", quote, re.I))
                    if not actions and not (heading_match and _CHECK_METHOD.search(quote)):
                        continue
                    if re.search(r"как\s+(?:провер|измер)", q) and not _CHECK_METHOD.search(quote):
                        continue
                    if not heading_match and not any(
                        match.subject.intersection(_tokens(quote[m.end():].split(".")[0])[:3])
                        or match.subject.intersection(_tokens(quote[:m.start()].split(".")[-1])[-2:])
                        for m in actions
                    ):
                        continue
                if action and not (_DIRECTIVE.search(quote) or "контролировать" in quote):
                    continue
                if not (unit or re.search(r"\d", quote) or _ACTION.search(quote) or len(words) >= 6):
                    continue
                if re.search(r"\.{5,}|^рис\.|^рисунок|^таблица\s|^см\.|^\w+: [а-я]", quote, re.I):
                    continue
                # Prefer a direct table row or a concise, complete technical
                # statement to a caption or an incidental mention on a dense page.
                score = (3 * coverage + 5 * bool(unit) + 1.8 * bool(dimension and _UNIT.search(quote))
                         + 3 * (action and heading_match)
                         + 0.6 * (doc in {_236_RE, _536_RE} and not torque)
                         + 1.0 * bool(re.search(r"\b(?:долж\w*|пределах|устанавливается)\b", quote)
                                      and dimension)
                         + 2.0 * bool(dimension and re.match(r"Оптимальн|Рабочая температура", quote, re.I))
                         + 0.4 * bool(_DIRECTIVE.search(quote))
                         + 0.12 * page_score - 0.008 * len(words))
                rank = not partial, score
                if best is None or rank > best[0]:
                    best = rank, _source(doc, index + 1, quote, **({"unit_quote": unit} if unit else {}))
    if best is None:
        return None
    source = best[1]
    unit = " Единицы в таблице — " + source["unit_quote"] + "." if "unit_quote" in source else ""
    return {"engine_type": engine, "status": "answered",
            "text": f"{source['quote']}{unit} [1]", "sources": [source]}


def answer(engine_type: str, question: str) -> dict:
    """Answer from manuals allowed for the fleet engine; no remote services."""
    supplied = engine_type.strip() if isinstance(engine_type, str) else ""
    engine = next((m for m in _MODELS if _model_id(m) == _model_id(supplied)), None)
    if engine is None:
        return _refuse(supplied, "Уточните точную модель двигателя по карточке ТС.")
    if not isinstance(question, str) or not question.strip() or len(question) > 3000:
        return _refuse(engine, "Укажите узел, операцию и условия проверки.")
    # Validate the complete routed query before separating the current turn.
    # In particular an incompatible model in previous_question is not a hint.
    question = question.replace("\r\n", "\n")
    model_text = re.sub(r"\byamz", "ЯМЗ", question, flags=re.I)
    model_text = re.sub(r"\bzmz", "ЗМЗ", model_text, flags=re.I)
    model_text = re.sub(r"(?<=236)[mM]2", "М2", model_text)
    fields = re.split(r"\n\n(?:Контекст дела|Предыдущий вопрос)\n", model_text)
    context = re.search(r"\n\nКонтекст дела\n([^\n]+)", model_text)
    unknown_context = (context and re.search(r"\d", context[1])
                       and _model_id(context[1]) != _model_id(engine))
    if (unknown_context or _other_model(model_text, engine) or re.search(
        r"\b(?:cummins|камминз|камаз[- ]?\d|умз[- ]?\d|ваз[- ]?\d)", model_text, re.I
    )):
        return _refuse(engine, "Модель в вопросе отличается от модели в карточке ТС.")
    question = fields[0]
    try:
        doc = _MODELS[engine][0]
        if doc in _PLUG_GAPS:
            result = _plug_gap(engine, doc, question)
            if result is not None:
                return result
        docs = {doc: _load(doc) for doc in _MODELS[engine]}
    except (OSError, ImportError, RuntimeError, ValueError):
        return _refuse(engine, "Не удалось прочитать комплект руководств для выбранного двигателя.")
    return _retrieve(engine, docs, question) or _refuse(
        engine, "В руководствах выбранного двигателя не найден фрагмент, подтверждающий ответ. "
        "Уточните узел, операцию и условия проверки.")


if __name__ == "__main__":
    for filename, sheets in build_index().items():
        print(f"{filename} — {sheets}")
