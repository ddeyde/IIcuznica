import json
import hmac
import os
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv

from gateway import Gateway, GatewayError
from history import History
from mechanic import Mechanic, latest, repeat_recording
from setup_data import MATERIALS, ROOT, load_fleet

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Цифровой механик", page_icon="🔧", layout="centered")


@st.cache_data
def fleet():
    return load_fleet()


@st.cache_data(max_entries=24)
def page_image(doc, page):
    if Path(doc).name != doc or not doc.lower().endswith(".pdf"):
        raise ValueError("Некорректное имя руководства")
    with pymupdf.open(MATERIALS / doc) as pdf:
        return pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25)).tobytes("png")


def label_source(source):
    return f"{source.get('manual') or source['doc']} · лист PDF {source['page']}"


def show_sources(sources, key):
    for i, src in enumerate(sources):
        with st.expander(label_source(src)):
            st.text(src.get("quote", ""))
            if st.checkbox("Показать страницу", key=f"page-{key}-{i}"):
                st.image(page_image(src["doc"], src["page"]), width="stretch")


def lines(value):
    return [s.strip() for s in value.splitlines() if s.strip()]


def run_action(action):
    try:
        action()
    except (GatewayError, ValueError, OSError) as exc:
        st.error(str(exc))
    else:
        st.rerun()


def show_ticket(agent, events):
    record = agent.history.submission(agent.case)
    if record:
        if record["state"] == "created":
            st.success(f"Заявка зарегистрирована · {record['receipt']['ticket_id']}")
        else:
            st.warning("Отправка зарегистрирована локально. Исход уточняется в ТОиР. Повторная отправка заблокирована.")
        st.download_button("Скачать JSON заявки", json.dumps(record["payload"], indent=2, ensure_ascii=False),
                           file_name=f"{agent.case[1]}.json", mime="application/json")
        return
    result = latest(events, "diagnosis").get("result", {})
    if result.get("status") != "anomaly" or repeat_recording(result):
        return
    draft = latest(events, "draft")
    if not draft:
        if st.button("Создать заявку на дефектовку"):
            run_action(agent.request_draft)
        return
    st.subheader("Черновик заявки")
    with st.form(f"ticket-{agent.case[1]}"):
        conclusion = st.text_area("Заключение", draft["conclusion"])
        operations = st.text_area("Работы · по одной в строке", "\n".join(draft["operations"]))
        references = st.multiselect("Основания работ", draft["sources"], default=draft["sources"],
                                    format_func=label_source)
        parts = st.text_area("Запчасти по руководству, если установлены", "\n".join(draft["spare_parts"]))
        priorities = {"low":"Плановый", "medium":"Средний", "high":"Высокий"}
        urgency = st.selectbox("Приоритет", list(priorities), index=list(priorities).index(draft["urgency"]),
                               format_func=priorities.get)
        send = st.form_submit_button("Подтвердить и отправить в ТОиР", type="primary")
    if send:
        run_action(lambda: agent.submit(conclusion, urgency, lines(operations), lines(parts), references))


def main():
    st.title("Цифровой механик")
    password = os.getenv("DEMO_PASSWORD")
    if password and not st.session_state.get("authenticated"):
        with st.form("judge-login"):
            supplied = st.text_input("Пароль стенда", type="password")
            if st.form_submit_button("Войти"):
                if hmac.compare_digest(supplied.encode(), password.encode()):
                    st.session_state.authenticated = True
                    st.rerun()
                st.error("Проверьте пароль стенда.")
        return
    cars = {v["vehicle_id"]: v for v in fleet()}
    col1, col2 = st.columns(2)
    vehicle_id = col1.selectbox("Транспортное средство", list(cars),
        index=list(cars).index("B418HK98") if "B418HK98" in cars else 0,
        format_func=lambda k: f"{k} · {cars[k]['make']} {cars[k]['model'] or ''}")
    vehicle = cars[vehicle_id]
    sessions = {s["session_id"]: s for s in reversed(vehicle["sessions"])}
    session_id = col2.selectbox("Проверка", list(sessions), key=f"session-{vehicle_id}",
        index=list(sessions).index("S-0009") if "S-0009" in sessions else 0,
        format_func=lambda k: f"{k} · {sessions[k]['checked_at'][:10]}")
    st.caption(f"{vehicle['garage_no']}   ·   {vehicle['engine_model']}   ·   {vehicle['fuel']}")
    history = History(ROOT / ".runtime" / "history.sqlite3")
    agent = Mechanic(vehicle, session_id, history, Gateway())
    events = history.events(agent.case)
    handover = latest(events, "observation")
    if handover:
        st.info("Последняя запись механика · " + handover["text"])
    if st.button("Получить результат диагностики", type="primary"):
        run_action(agent.diagnose)
    for event in events:
        item = event["data"]
        if event["kind"] in {"user", "assistant"}:
            with st.chat_message(event["kind"]):
                st.markdown(item["text"])
                show_sources(item.get("sources", []), event["id"])
                if item.get("candidates"):
                    st.caption("Похожие фрагменты для ручной проверки")
                    show_sources(item["candidates"], f"candidate-{event['id']}")
    question = st.chat_input("Спросить о проверке, процедуре или нормативе")
    if question:
        with st.spinner("Проверяем по материалам двигателя…"):
            run_action(lambda: agent.chat(question))
    show_ticket(agent, events)
    with st.expander("Передача смены и история машины"):
        with st.form(f"note-{vehicle_id}-{session_id}", clear_on_submit=True):
            note = st.text_input("Что проверено и что осталось сделать")
            if st.form_submit_button("Сохранить наблюдение") and note.strip():
                run_action(lambda: agent.log("observation", text=note.strip()))
        for ev in events:
            if ev["kind"] == "observation":
                st.write(ev["data"]["text"])
        trend = pd.DataFrame([{"Проверка": s["session_id"], "Оценка отклонения": s["anomaly_score"]}
                              for s in vehicle["sessions"]])
        st.line_chart(trend, x="Проверка", y="Оценка отклонения", height=160)
        for s in vehicle["sessions"]:
            key = (vehicle_id, s["session_id"])
            ticket = history.submission(key)
            number = (ticket or {}).get("receipt") or {}
            st.text(f"{s['session_id']}   {s['status']}   {number.get('ticket_id','')}")
    with st.expander("Журнал решения"):
        for event in events:
            if event["kind"] == "support":
                st.warning(f"Обращение № {event['id']} · {event['data']['engine']} · "
                           f"{event['data']['question']}")
        st.json(events, expanded=False)


if __name__ == "__main__":
    main()
