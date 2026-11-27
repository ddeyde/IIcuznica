"""Select an F5 chat tool without executing it.

Set F5_LLM_BASE_URL (including the API version path) and F5_LLM_MODEL to
enable chat completions. F5_LLM_API_KEY is optional. F5_LLM_TIMEOUT is the
socket timeout in seconds (default 5). Modes are local, llm and fallback.
"""

import http.client
import json
import math
import os
import re
from contextlib import closing
from urllib.parse import urlsplit


_CONTEXT_FIELDS = ("engine_model", "anomaly_title", "status", "previous_question")
_CASE_SEPARATOR = "\n\nКонтекст дела\n"
_PREVIOUS_SEPARATOR = "\n\nПредыдущий вопрос\n"
_EXAMPLES = {
    "lookup": (
        "Почему это опасно", "Чем грозит эта неисправность", "Можно ли ехать дальше",
        "Что проверить по результатам диагностики", "Какие проверки провести",
        "Как проверить давление масла", "Как устранить стук двигателя",
        "Какие возможны причины", "Где в руководстве описан ремонт",
        "Какой момент затяжки крышек коренных подшипников", "Какой допустимый зазор",
        "Найди норматив в документации", "Как оформить заявку на дефектовку",
        "Нужна ли заявка по результатам диагностики", "Что делать дальше",
        "Как правильно провести диагностику двигателя", "Как проверить двигатель",
        "Можно ли подготовить заявку на диагностику", "Что значит результат диагностики",
        "Как это исправить", "Какие проверки нужны по документации",
    ),
    "diagnose": (
        "Получи результат диагностики", "Покажи результаты проверки двигателя",
        "Проведи диагностику", "Запусти проверку двигателя", "Проверь двигатель",
        "Повтори диагностику", "Выполни повторный замер",
        "Что показала последняя диагностика", "Каков вердикт ML",
        "Покажи статус диагностической сессии", "Покажи заключение по записи",
        "Есть ли отклонения по данным ML", "Диагностируй мотор",
        "Какая неисправность обнаружена", "Есть ли неисправность двигателя",
        "Какой диагноз", "Запроси данные последней проверки",
    ),
    "prepare_ticket": (
        "Создай заявку", "Создать заявку на дефектовку", "Оформи заявку",
        "Сформируй заявку на диагностику", "Подготовь черновик заявки",
        "Составьте заявку в ТОиР", "Оформить черновик",
        "Сделай заявку", "Подготовить заявку", "Подготовь проект заявки",
    ),
}


def _normalize(text):
    return text.casefold().replace("ё", "е")


def _features(text):
    """Whole words and character trigrams tolerate inflection without a dictionary."""
    features = set()
    for word in re.findall(r"[^\W_]+", _normalize(text)):
        features.add(word)
        padded = f"^{word}$"
        features.update(padded[i:i + 3] for i in range(len(word)))
    return features


_PROTOTYPES = [
    (tool, _features(example))
    for tool, examples in _EXAMPLES.items()
    for example in examples
]

# A draft requires an affirmative command in the current turn. Words in the
# case history, a quoted command or an LLM decision cannot grant that intent.
_DRAFT_COMMAND = re.compile(
    r"^\s*(?:(?:да|тогда|пожалуйста|давай|прошу|(?:я )?хочу)\b[\s,]+)*"
    r"(?:созда(?:й(?:те)?|ть)|создадим|подготов(?:ь(?:те)?|ить|им)|"
    r"оформ(?:и(?:те)?|ить|им)|сформир(?:уй(?:те)?|овать|уем)|"
    r"состав(?:ь(?:те)?|ить|им)|заве(?:ди(?:те)?|сти)|сдела(?:й(?:те)?|ть))"
    r"(?:,\s*пожалуйста,)?\s+"
    r"(?:(?:мне|нам|пожалуйста|новую|ремонтную)\s+)*"
    r"(?:заявку\b|проект\s+заявки\b|черновик(?:\s+заявки\b|(?=[\s.!]*$)))"
    r"(?!\s+(?:можно|нужно|стоит|нельзя|зачем|как|почему)\b)"
)
_REPEAT = re.compile(r"\s*(?:повтори(?:те)?|еще раз|покажи еще раз)[.!\s]*")
_REFERENCE = re.compile(
    r"\b(?:эт(?:о|а|от|ого|ому|ом|ой|у|им|и|их)|так(?:ой|ом|ую|их)|"
    r"он[аои]?|н(?:его|ее|ей|ем|их)|его|ее|их|там)\b"
)
_CASE_REFERENCE = re.compile(
    r"\b(?:(?:данн|обнаруженн|выявленн|текущ)\w* "
    r"(?:аномали|неисправност|дефект|отклонени|диагноз)\w*|"
    r"по результатам (?:проверки|диагностики)|по (?:диагнозу|неисправности))\b"
)
# If an elliptical question contains an explicit technical subject, leave it
# intact. Only these generic terms can stand in for the missing subject.
_FILLER_WORDS = set("""
    а и в на при по из для ли как какой какая какое какие каких каковы чем что где
    почему так это нужно нужны можно сначала дальше первую очередь пожалуйста мне
    подскажи покажи найди рекомендует рекомендуется говорит
""".split())
_GENERIC_TOPICS = set("""
    делать проверить проверять проверки проверку процедура порядок устранить исправить
    опасно грозит причины риски последствия ехать продолжать работу эксплуатации
    норматив нормативы нормы допуск момент затяжки зазор единицах найти посмотреть
    руководство руководства руководстве руководству документации отклонении
""".split())


def _needs_subject(message):
    words = set(re.findall(r"[^\W_]+", message)) - _FILLER_WORDS
    return bool(words) and words <= _GENERIC_TOPICS


def _draft_command(message):
    if "?" in message or "？" in message or re.search(r"\b(?:ли|или)\b", message):
        return None
    return _DRAFT_COMMAND.match(message)


def _classify(message):
    command = _draft_command(_normalize(message))
    # For an explicit draft request its description may be a long diagnosis.
    words = _features(command.group() if command else message)
    best_tool, best_score = "lookup", 0.25
    for tool, example in _PROTOTYPES:
        if tool == "prepare_ticket" and not command:
            continue
        score = len(words & example) / math.sqrt(max(len(words), 1) * len(example))
        if score > best_score:
            best_tool, best_score = tool, score
    return best_tool


def _local_tool(message, case):
    if _REPEAT.fullmatch(_normalize(message)):
        previous_tool = _classify(case.get("previous_question", ""))
        return "diagnose" if previous_tool == "diagnose" else "lookup"
    return _classify(message)


def _lookup_query(message, case):
    normalized = _normalize(message.strip())
    case_specific = _CASE_REFERENCE.search(normalized)
    # In "Каков зазор клапанов и как его измерить?" the first clause
    # already names the subject referred to in the second.
    first_clause = re.split(r"\s+[—–]\s+|\s+и\s+(?=как|чем|где)", normalized, maxsplit=1)[0]
    if not (case_specific or _REFERENCE.search(first_clause)
            or _needs_subject(normalized) or _REPEAT.fullmatch(normalized)):
        return message

    facts = []
    for key in ("engine_model", "anomaly_title", "status"):
        value = case.get(key)
        if value and _normalize(value) not in normalized and value not in facts:
            facts.append(value)
    query = message + _CASE_SEPARATOR + "\n".join(facts) if facts else message
    previous = case.get("previous_question")
    if (previous and not case_specific and _normalize(previous) not in _normalize(query)
            and _classify(previous) == "lookup"):
        query += _PREVIOUS_SEPARATOR + previous
    return query


_INSTRUCTION = (
    'Выбери один инструмент и верни JSON вида {"tool":"lookup"}. '
    'diagnose — запрос результата ML или запуск диагностики. '
    'lookup — поиск в руководстве, в том числе вопросы о рисках, проверках, '
    'нормативах и порядке оформления заявки. prepare_ticket — только явная '
    'команда пользователя подготовить черновик заявки. Учитывай контекст дела '
    'для уточнений. Выбирай по текущему сообщению. Не переписывай вопрос.'
)


def _complete_json(base_url, model, instruction, request):
    endpoint = urlsplit(base_url)
    if not model or endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        raise ValueError("Expected an HTTP(S) API base URL and a model")
    timeout = float(os.environ.get("F5_LLM_TIMEOUT", "5"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive finite timeout")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("F5_LLM_API_KEY")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        ],
    }
    connection = (http.client.HTTPSConnection if endpoint.scheme == "https"
                  else http.client.HTTPConnection)
    path = endpoint.path.rstrip("/") + "/chat/completions"
    if endpoint.query:
        path += "?" + endpoint.query
    with closing(connection(endpoint.hostname, port=endpoint.port, timeout=timeout)) as client:
        client.request("POST", path, json.dumps(body, ensure_ascii=False).encode(), headers)
        with client.getresponse() as response:
            if response.status != 200:
                raise ValueError("Unsuccessful completion")
            payload = json.loads(response.read(65536))
    content = payload["choices"][0]["message"]["content"]
    return json.loads(content)


def _provider_tool(base_url, model, message, case):
    tool = _complete_json(base_url, model, _INSTRUCTION, {"message": message, "context": case})["tool"]
    if tool not in _EXAMPLES:
        raise ValueError("Unknown tool")
    if tool == "prepare_ticket" and not _draft_command(_normalize(message)):
        raise ValueError("Missing draft request")
    return tool


def route(message: str, context: dict) -> dict:
    """Return {tool, query, mode}. Only a lookup may append case text to query."""
    case = {
        key: context[key].strip() for key in _CONTEXT_FIELDS
        if isinstance(context.get(key), str) and context[key].strip()
    }
    if "previous_question" in case:
        # Some callers store the actual search query. Retain the topic across
        # follow-ups without feeding accumulated case text back into each turn.
        current, _, topic = case["previous_question"].partition(_PREVIOUS_SEPARATOR)
        case["previous_question"] = topic or current.partition(_CASE_SEPARATOR)[0]
    base_url = os.environ.get("F5_LLM_BASE_URL", "").strip()
    model = os.environ.get("F5_LLM_MODEL", "").strip()
    if base_url or model:
        try:
            tool = _provider_tool(base_url, model, message, case)
            mode = "llm"
        except (OSError, http.client.HTTPException, ValueError, TypeError,
                KeyError, IndexError, OverflowError, RecursionError):
            mode = "fallback"
            tool = _local_tool(message, case)
    else:
        tool, mode = _local_tool(message, case), "local"
    query = _lookup_query(message, case) if tool == "lookup" else message
    return {"tool": tool, "query": query, "mode": mode}
