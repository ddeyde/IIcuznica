"""Exercise the application's normal integration boundaries using the supplied APIs."""
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack

import pytest

from gateway import Gateway, GatewayError
from history import History
from mechanic import Mechanic, latest
from setup_data import load_fleet, mock_directory


@pytest.fixture(scope="module")
def gateway():
    urls = []
    with ExitStack() as stack:
        for service in ("ml", "toir"):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", f"mock_{service}.app:app",
                 "--host", "127.0.0.1", "--port", str(port)],
                cwd=mock_directory(), env={k:v for k,v in os.environ.items() if k != "MOCK_DATA_PATH"},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            stack.callback(proc.wait, 5)
            stack.callback(proc.terminate)
            probe = Gateway(url, url, timeout=1, retries=0)
            for _ in range(120):
                try:
                    probe.health(service)
                    break
                except GatewayError:
                    if proc.poll() is not None:
                        pytest.fail(f"{service} exited with {proc.returncode}")
                    time.sleep(.1)
            else:
                pytest.fail(f"{service} did not start")
            urls.append(url)
        yield Gateway(*urls)


@pytest.fixture
def open_case(tmp_path, gateway, monkeypatch):
    monkeypatch.delenv("F5_LLM_MODEL", raising=False)
    cars = {v["vehicle_id"]: v for v in load_fleet()}
    return lambda car, session: Mechanic(cars[car], session, History(tmp_path/"cases.db"), gateway)


def test_repair_confirm_and_resume(open_case, gateway):
    agent = open_case("B418HK98", "S-0009")
    count = gateway.health("toir")["tickets"]
    assert agent.diagnose()["anomaly_type"] == "F01"
    agent.chat("Создать заявку на дефектовку")
    draft = latest(agent.history.events(agent.case), "draft")
    assert draft["sources"] and draft["operations"]
    assert gateway.health("toir")["tickets"] == count
    args = (draft["conclusion"], draft["urgency"], draft["operations"], draft["spare_parts"], draft["sources"])
    receipt = agent.submit(*args)
    assert receipt["receipt"]["ticket_id"].startswith("TKT-")
    resumed = open_case(*agent.case)
    assert resumed.submit(*args) == receipt
    assert gateway.health("toir")["tickets"] == count+1


@pytest.mark.parametrize("car,session,status", [
    ("P456AT178", "S-0001", "normal"), ("P456AT178", "S-0003", "check_failed"),
    ("P227BB78", "S-0117", "anomaly")])
def test_no_ticket_for_inconclusive_checks(open_case, car, session, status):
    agent = open_case(car, session)
    assert agent.diagnose()["status"] == status
    agent.request_draft()
    assert not latest(agent.history.events(agent.case), "draft")
    assert agent.history.submission(agent.case) is None


def test_continuation_and_engine_scoping(open_case):
    agent = open_case("B418HK98", "S-0009")
    agent.diagnose()
    agent.chat("Почему это опасно?")
    risk = latest(agent.history.events(agent.case), "assistant")
    assert "герметичность" in risk["text"].lower() and risk["sources"]
    agent.chat("Какой момент затяжки болтов крышек коренных подшипников?")
    logs = agent.history.events(agent.case)
    assert latest(logs, "route")["tool"] == "lookup"
    sources = latest(logs, "assistant")["sources"]
    assert sources and all("236" in s["doc"] and s["page"] > 0 for s in sources)
    agent.log("observation", text="Первая смена открыла руководство")
    assert latest(open_case(*agent.case).history.events(agent.case), "observation")
    assert not open_case("P456AT178", "S-0003").history.events(("P456AT178","S-0003"))


def test_web_confirm_opens_real_ticket(tmp_path, gateway, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import history
    from setup_data import ROOT
    import gateway as gateway_module

    # The UI talks over HTTP to the fixture's own official services.
    monkeypatch.setattr(gateway_module, "Gateway", lambda: gateway)
    monkeypatch.setattr(history, "History", lambda _: History(tmp_path/"ui.db"))
    ui = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
    assert not ui.exception
    def click(label):
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.exception
    click("Получить результат диагностики")
    next(box for box in ui.checkbox if box.label == "Показать страницу").check().run()
    assert not ui.exception
    assert ui.image
    click("Создать заявку на дефектовку")
    click("Подтвердить и отправить в ТОиР")
    assert any("TKT-" in item.value for item in ui.success)


def test_unconfirmed_excerpt_is_not_ticket_evidence(open_case):
    agent = open_case("M333YK47", "S-0005")
    agent.log("diagnosis", result={"status": "anomaly", "anomaly_type": "F08", "signal_quality": "good"})
    agent.log("search", status="excerpt", sources=[{"doc":"sample.pdf", "page":1}])
    agent.request_draft()
    assert not latest(agent.history.events(agent.case), "draft")
