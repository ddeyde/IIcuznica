"""HTTP-клиент официальных Mock ML и Mock ТОиР, контракт ТЗ v6.

Gateway читает MOCK_ML_URL и MOCK_TOIR_URL из окружения при создании.
Оба API открыты. health и diagnose допускают повтор при временном сбое.
Каждый вызов create_ticket делает максимум один POST. История должна один раз
зарезервировать подтверждённую версию заявки перед вызовом и сохранить ответ.
При GatewayError.outcome_unknown исход отправки требует сверки.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit


_FAULT = re.compile(r"F(?:0[1-9]|1[0-4])")
_TRANSIENT = (408, 429, 500, 502, 503, 504)
_TICKET_FIELDS = (
    "vehicle_id", "session_id", "anomaly_type", "conclusion", "urgency",
    "operations", "spare_parts", "references",
)


class GatewayError(Exception):
    """Ошибка сети, HTTP или ответа. body сохраняет в том числе legacy_fields."""

    def __init__(self, service, path, detail, *, status_code=None, body=None,
                 outcome_unknown=False):
        self.service = service
        self.path = path
        self.detail = detail
        self.status_code = status_code
        self.body = body
        self.outcome_unknown = outcome_unknown
        status = f" HTTP {status_code}" if status_code is not None else ""
        super().__init__(f"{service} {path}{status}: {detail}")


def _string(field, value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}: требуется непустая строка")
    return value


def _fault_code(value):
    if not isinstance(value, str) or not _FAULT.fullmatch(value):
        raise ValueError("anomaly_type: требуется код F01…F14 из /diagnose")


def _ticket_payload(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("Заявка должна быть объектом")
    missing = [key for key in _TICKET_FIELDS if key not in payload]
    if missing:
        raise ValueError("В заявке отсутствуют поля: " + ", ".join(missing))
    wire = {key: payload[key] for key in _TICKET_FIELDS}
    for key in ("vehicle_id", "session_id", "conclusion"):
        _string(key, wire[key])
    _fault_code(wire["anomaly_type"])
    if wire["urgency"] not in ("low", "medium", "high"):
        raise ValueError("urgency: допустимы low, medium, high")
    for key in ("operations", "spare_parts"):
        items = wire[key]
        if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
            raise ValueError(f"{key}: требуется список строк")
        wire[key] = list(items)
    if not wire["operations"]:
        raise ValueError("operations: укажите хотя бы одну работу")
    references = wire["references"]
    if not isinstance(references, list) or not references:
        raise ValueError("references: укажите хотя бы одну ссылку на руководство")
    wire["references"] = []
    for ref in references:
        if not isinstance(ref, Mapping):
            raise ValueError("references: требуется объект с manual и pdf_page")
        manual = _string("manual", ref.get("manual"))
        page = ref.get("pdf_page")
        if type(page) is not int or page < 1:
            raise ValueError("pdf_page: требуется целый номер страницы PDF от 1")
        wire["references"].append({"manual": manual, "pdf_page": page})
    return wire


def build_ticket_payload(diagnosis, *, conclusion, urgency, operations,
                         spare_parts, references) -> dict:
    """Собирает черновик по ответу ML и ссылкам с нумерацией страниц PDF от 1."""
    if not isinstance(diagnosis, Mapping) or diagnosis.get("status") != "anomaly":
        raise ValueError("Для заявки требуется результат /diagnose со статусом anomaly")
    return _ticket_payload({
        "vehicle_id": diagnosis.get("vehicle_id"),
        "session_id": diagnosis.get("session_id"),
        "anomaly_type": diagnosis.get("anomaly_type"),
        "conclusion": conclusion, "urgency": urgency, "operations": operations,
        "spare_parts": spare_parts, "references": references,
    })


def _check_diagnosis(result, vehicle_id, session_id):
    for key, expected in (("vehicle_id", vehicle_id), ("session_id", session_id)):
        if result.get(key) != expected:
            raise ValueError(f"{key}: ответ ML не соответствует запросу")
    if result.get("status") not in ("anomaly", "normal", "check_failed"):
        raise ValueError("status: неизвестный статус диагностики")
    if result.get("signal_quality") not in ("good", "warning", "bad"):
        raise ValueError("signal_quality: неизвестное качество записи")
    for key in ("description", "model_version"):
        if not isinstance(result.get(key), str):
            raise ValueError(f"{key}: ожидалась строка")
    for key in ("anomaly_type", "anomaly_title", "anomaly_score", "confidence"):
        if key not in result:
            raise ValueError(f"В ответе /diagnose отсутствует {key}")
    if result["anomaly_type"] is not None:
        _fault_code(result["anomaly_type"])
    if result["anomaly_title"] is not None and not isinstance(result["anomaly_title"], str):
        raise ValueError("anomaly_title: ожидалась строка или null")
    for key in ("anomaly_score", "confidence"):
        score = result[key]
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError(f"{key}: ожидалось число от 0 до 1 или null")


def _base_url(value):
    url = urlsplit(value)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("Укажите базовый HTTP(S) URL без учётных данных, запроса и фрагмента")
    return url


def _retry_delay(header, attempt):
    """Уважаем Retry-After. Долгое ожидание оставляем вызывающей стороне."""
    delay = min(0.15 * 2 ** min(attempt, 4), 2.0)
    if header:
        try:
            if header.isascii() and header.isdecimal():
                delay = int(header)
            else:
                deadline = parsedate_to_datetime(header)
                delay = max(0, (deadline - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            pass
    return delay


def _creation_uncertain(status):
    # A client error is a rejection. A timeout can originate at a proxy.
    return status is None or status == 408 or not 400 <= status < 500


class Gateway:
    def __init__(self, ml_url=None, toir_url=None, *, timeout=5.0, retries=2):
        """timeout в секундах на сетевую операцию, retries только для чтения."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout должен быть конечным положительным числом")
        if type(retries) is not int or retries < 0:
            raise ValueError("retries должен быть неотрицательным целым числом")
        self._urls = {
            "ml": _base_url(os.getenv("MOCK_ML_URL", "http://127.0.0.1:8001")
                            if ml_url is None else ml_url),
            "toir": _base_url(os.getenv("MOCK_TOIR_URL", "http://127.0.0.1:8002")
                              if toir_url is None else toir_url),
        }
        self.timeout = timeout
        self.retries = retries

    def health(self, service: str) -> dict:
        """GET /health на сервисе ml или toir."""
        if service not in ("ml", "toir"):
            raise ValueError("service: допустимы ml и toir")
        return self._request(service, "/health", None)

    def diagnose(self, vehicle_id: str, session_id: str) -> dict:
        """POST /diagnose читает результат по паре идентификаторов."""
        request = {"vehicle_id": _string("vehicle_id", vehicle_id),
                   "session_id": _string("session_id", session_id)}
        result = self._request("ml", "/diagnose", request)
        try:
            _check_diagnosis(result, vehicle_id, session_id)
        except ValueError as exc:
            raise GatewayError("ml", "/diagnose", str(exc), status_code=200, body=result) from exc
        return result

    def create_ticket(self, payload: Mapping) -> dict:
        """POST /tickets для уже подтверждённого черновика. Возвращает ответ ТОиР."""
        result = self._request("toir", "/tickets", _ticket_payload(payload))
        if (result.get("status") != "created" or not isinstance(result.get("ticket_id"), str)
                or not result["ticket_id"].strip()):
            raise GatewayError("toir", "/tickets", "ТОиР не вернул ticket_id и статус created",
                               status_code=201, body=result, outcome_unknown=True)
        return result

    def _request(self, service, path, payload):
        url = self._urls[service]
        connection_type = (http.client.HTTPSConnection if url.scheme == "https"
                           else http.client.HTTPConnection)
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        ticket = path == "/tickets"
        retries = 0 if ticket else self.retries
        target = url.path.rstrip("/") + path
        for attempt in range(retries + 1):
            connection = connection_type(url.hostname, url.port, timeout=self.timeout)
            connected = False
            status = None
            delay = _retry_delay(None, attempt)
            try:
                connection.connect()
                connected = True
                connection.request("POST" if data is not None else "GET", target, data, headers)
                response = connection.getresponse()
                status = response.status
                raw = response.read()
            except (OSError, http.client.HTTPException) as exc:
                if attempt == retries or (status is not None and 400 <= status < 500
                                          and status not in _TRANSIENT):
                    raise GatewayError(service, path, str(exc), status_code=status,
                                       outcome_unknown=ticket and connected
                                       and _creation_uncertain(status)) from exc
            else:
                if status not in _TRANSIENT or attempt == retries:
                    return self._decode(service, path, status, raw, ticket)
                delay = _retry_delay(response.getheader("Retry-After"), attempt)
                if delay > 2:
                    return self._decode(service, path, status, raw, ticket)
            finally:
                connection.close()
            time.sleep(delay)

    @staticmethod
    def _decode(service, path, status, raw, ticket):
        expected = 201 if ticket else 200
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            body = None
        if status != expected:
            detail = body.get("detail", body) if isinstance(body, dict) else body
            if detail is None:
                detail = raw[:512].decode("utf-8", errors="replace") or f"HTTP {status}"
            raise GatewayError(service, path, detail, status_code=status, body=body,
                               outcome_unknown=ticket and _creation_uncertain(status))
        if not isinstance(body, dict):
            raise GatewayError(service, path, "Ожидался JSON-объект в кодировке UTF-8",
                               status_code=status, outcome_unknown=ticket)
        return body
