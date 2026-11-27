"""Локальная мини-оценка. Запуск из корня проекта: python -B eval/run.py."""

import json
from pathlib import Path
import re
import sys
import unicodedata


EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(ROOT))
import kb
from evidence_search import suggestions


def normalize(text):
    # Эквивалентные типографские записи одной величины в прозе и таблицах.
    text = text.translate(str.maketrans({
        "º": "°", "\uf0b0": "°", "\uf0b1": "±", "\uf02d": "-", "\xad": "",
    }))
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = re.sub(r"(?<=[а-я])-\s*\n\s*(?=[а-я])", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"\d+\.\d+", lambda m: m[0].rstrip("0").rstrip("."), text)
    text = re.sub(r"(?<=\d)\s*(?:-|\.\.+|до)\s*(?=\d)", "-", text)
    return re.sub(r"\s*(?:±|\+\s*/\s*-)\s*", "±", text)


def evaluate(questions, answer):
    facts = pages = both = refused = errors = 0
    negatives = sum("refusal" in case for case in questions)
    positives = len(questions) - negatives

    for case in questions:
        try:
            result = answer(case["model"], case["question"])
            status, body, sources = result["status"], result["text"], result["sources"]
            if not isinstance(body, str) or not body.strip() or not isinstance(sources, list):
                raise ValueError("Неполный ответ")
            if status not in {"answered", "insufficient", "conflict"}:
                raise ValueError("Неизвестный статус")

            if "refusal" in case:
                ok = status == "insufficient" and not sources
                refused += ok
                print(f"{case['id']}: отказ={int(ok)}")
                continue

            text = normalize(body)
            fact = status == "answered" and all(re.search(p, text) for p in case["patterns"])
            page = any(s["page"] in case["pages"].get(s["doc"], []) for s in sources)
            facts += fact
            pages += page
            both += fact and page
            print(f"{case['id']}: факт={int(fact)} страница={int(page)}")
        except Exception as exc:
            # Сбой одного запроса остаётся в знаменателе. Текст ответа приватен.
            errors += 1
            print(f"{case['id']}: ошибка ({type(exc).__name__})")

    print(f"\nФакт в тексте ответа: {facts}/{positives}")
    print(f"Источник и страница: {pages}/{positives}")
    print(f"Факт и страница в одном ответе: {both}/{positives}")
    print(f"Ожидаемый отказ: {refused}/{negatives}")
    print(f"Ошибки выполнения: {errors}/{len(questions)}")
    print("Грубая проверка по шаблонам для разработки. Экспертная оценка не проводилась.")
    return errors


def main():
    questions = json.loads((ROOT / "007_хакатон_ИИ" / "qa_questions.json").read_text(encoding="utf-8"))["questions"]
    # При отсутствующих исходниках технический отказ бессмысленно оценивать как верный.
    manuals = ROOT / "007_хакатон_ИИ"
    for filename in sorted({name for case in questions for name in case.get("pages", {})}):
        if not (manuals / filename).is_file():
            print(f"Для оценки нужен исходный файл {filename}.", file=sys.stderr)
            return 2
    errors = evaluate(questions, kb.answer)
    positives = [case for case in questions if "pages" in case]
    hits = 0
    for case in positives:
        candidates = suggestions(case["model"], case["question"])
        hits += any(c["page"] in case["pages"].get(c["doc"], []) for c in candidates)
    print(f"Эталонная страница в первых трёх кандидатах для ручной проверки: {hits}/{len(positives)}")
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
