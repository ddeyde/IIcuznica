"""Case workflow shared by the web UI and the acceptance checks."""
from time import perf_counter
import re

import cases
import kb
import routing
from gateway import GatewayError, build_ticket_payload
from reader import select_quote


def latest(events, kind):
    return next((e["data"] for e in reversed(events) if e["kind"] == kind), {})


def repeat_recording(result):
    return result.get("signal_quality") == "bad" or (
        result.get("signal_quality") == "warning" and
        (result.get("confidence") or 0) < .50)


_RISK_FOLLOWUP = re.compile(r"(?:почему (?:это )?опасно|чем (?:это )?(?:грозит|опасно)|каков риск)[ ?.!,]*", re.I)
_RISK_TERMS = {
    ("ЯМЗ-236М2", "F01"): "герметичность посадки клапана",
    ("ЗМЗ-40904.10", "F02"): "задир подшипников коленчатого вала",
}


class Mechanic:
    def __init__(self, vehicle, session_id, history, gateway):
        self.vehicle = vehicle
        self.case = (vehicle["vehicle_id"], session_id)
        self.engine = vehicle["engine_model"]
        self.history = history
        self.gateway = gateway

    def log(self, kind, **data):
        return self.history.log(self.case, kind, **data)

    def diagnose(self):
        start = perf_counter()
        try:
            result = self.gateway.diagnose(*self.case)
        except GatewayError as exc:
            self.log("error", tool="diagnose", text=str(exc))
            raise
        self.log("diagnosis", result=result, elapsed_ms=round((perf_counter()-start)*1000))
        sources = []
        status = result["status"]
        if status == "check_failed":
            text = "Сбой проверки. Запись непригодна. Повторите акустическую запись двигателя."
        elif status == "normal":
            text = "Норма. По этой записи значимых акустических отклонений не обнаружено. Продолжайте штатную эксплуатацию."
        else:
            confidence = result.get("confidence")
            confidence_label = f"{confidence:.0%}" if confidence is not None else "не указана"
            text = (f"**Подозрение на отклонение · {result['anomaly_title']}**\n\n"
                    f"{result['description']}. Уверенность модели {confidence_label}.")
            if repeat_recording(result):
                text += " В записи есть помехи. Сначала повторите замер, чтобы уточнить результат."
            else:
                card = cases.guidance(self.engine, result["anomaly_type"])
                if card:
                    text += "\n\n" + card["text"]
                    sources = card["sources"]
                else:
                    evidence = self.lookup(result["anomaly_title"], display=False)
                    text += "\n\n" + evidence["text"]
                    sources = evidence["sources"]
                    text += "\n\nСтепень риска требует сверки с условиями в руководстве и результатом осмотра."
                if result.get("signal_quality") == "warning":
                    text += "\n\nПомехи снизили уверенность модели. Зафиксируйте результат контрольной проверки."
        self.log("assistant", text=text, sources=sources)
        return result

    def lookup(self, query, display=True):
        start = perf_counter()
        answer = kb.answer(self.engine, query)
        candidates = []
        if display and answer.get("status") == "insufficient":
            from evidence_search import suggestions
            candidates = suggestions(self.engine, query)
            selected = select_quote(self.engine, query, candidates)
            if selected:
                answer = selected
                candidates = []
        self.log("search", query=query, sources=answer["sources"],
                 status=answer.get("status"), candidates=candidates,
                 elapsed_ms=round((perf_counter()-start)*1000))
        if not answer["sources"] or answer.get("status") == "conflict":
            issue = {"engine": self.engine, "question": query, "sources": answer["sources"]}
            issue_id = self.log("support", **issue)
            answer = {**answer, "text": answer["text"] + f"\n\nВопрос зарегистрирован для разбора в журнале поддержки · № {issue_id}."}
        if display:
            self.log("assistant", text=answer["text"], sources=answer["sources"], candidates=candidates)
        return answer

    def chat(self, message):
        events = self.history.events(self.case)
        result = latest(events, "diagnosis").get("result", {})
        context = {**result, "engine_model": self.engine,
                   "previous_question": latest(events, "search").get("query", "")}
        decision = routing.route(message, context)
        if decision["tool"] == "lookup" and _RISK_FOLLOWUP.fullmatch(message.strip()):
            # Expand a first follow-up about the diagnosis using the manual's vocabulary.
            # After another user question the antecedent may be a different component.
            last_topic = next((e["kind"] for e in reversed(events)
                               if e["kind"] in {"user", "diagnosis"}), None)
            if last_topic == "diagnosis":
                decision["query"] = _RISK_TERMS.get((self.engine, result.get("anomaly_type")), decision["query"])
        self.log("user", text=message)
        self.log("route", **decision)
        tools = {"lookup": lambda: self.lookup(decision["query"]),
                 "diagnose": self.diagnose, "prepare_ticket": self.request_draft}
        return tools[decision["tool"]]()

    def request_draft(self):
        events = self.history.events(self.case)
        result = latest(events, "diagnosis").get("result", {})
        if not result:
            message = "Сначала получите результат диагностики для выбранной проверки."
        elif result["status"] != "anomaly" or repeat_recording(result):
            message = "В этой проверке нет основания для ремонтной заявки."
        elif self.history.submission(self.case):
            message = "Для этой проверки отправка уже зарегистрирована. Статус доступен в карточке заявки."
        else:
            card = cases.guidance(self.engine, result["anomaly_type"])
            search = latest(events, "search")
            sources = (card or {}).get("sources") or (
                search.get("sources", []) if search.get("status") == "answered" else [])
            if sources:
                self.log("draft", sources=sources, operations=(card or {}).get("operations", []),
                         spare_parts=(card or {}).get("spare_parts", []),
                         urgency=(card or {}).get("urgency", "medium"),
                         conclusion=f"Подозрение на отклонение: {result['anomaly_title']}. {result['description']}")
                message = "Черновик готов. Сверьте работу и её основание, затем подтвердите отправку в ТОиР."
            else:
                message = "Уточните процедуру в чате. Для заявки нужна страница руководства по этому двигателю."
        self.log("assistant", text=message, sources=[])

    def submit(self, conclusion, urgency, operations, parts, selected_sources):
        events = self.history.events(self.case)
        draft = latest(events, "draft")
        result = latest(events, "diagnosis").get("result", {})
        if not draft or repeat_recording(result) or not selected_sources:
            raise ValueError("Требуются проверенный результат, черновик и источник.")
        if not all(s in draft["sources"] for s in selected_sources):
            raise ValueError("Выберите страницу из текущего черновика.")
        refs = [{"manual": s.get("manual") or s["doc"], "pdf_page": s["page"]} for s in selected_sources]
        payload = build_ticket_payload(result, conclusion=conclusion.strip(), urgency=urgency,
                                       operations=operations, spare_parts=parts, references=refs)
        if not self.history.reserve(self.case, payload):
            return self.history.submission(self.case)
        try:
            receipt = self.gateway.create_ticket(payload)
        except GatewayError as exc:
            if exc.outcome_unknown:
                self.history.finish(self.case, "unknown", {"error": str(exc)})
            else:
                self.history.release_rejected(self.case)
            self.log("error", tool="create_ticket", text=str(exc), uncertain=exc.outcome_unknown)
            raise
        self.history.finish(self.case, "created", receipt)
        self.log("ticket", ticket_id=receipt["ticket_id"], payload=payload)
        return self.history.submission(self.case)
