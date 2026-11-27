"""Run from the project root: python -B -m unittest discover -s tests -p test_gateway.py"""

import importlib.util
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from gateway import Gateway, GatewayError, build_ticket_payload


DIAGNOSIS = {
    "vehicle_id": "M333YK47", "session_id": "S-0005", "status": "anomaly",
    "anomaly_type": "F08", "anomaly_title": "Дизельная топливоподача",
    "anomaly_score": 0.76, "confidence": 0.73, "signal_quality": "good",
    "description": "Проверка двигателя", "model_version": "mock-v1",
}
DRAFT = {
    "conclusion": "Требуется дефектовка", "urgency": "medium",
    "operations": ["Проверить по руководству"], "spare_parts": [],
    "references": [{"manual": "Тестовое руководство", "pdf_page": 1}],
}
RECEIPT = {"ticket_id": "TKT-0042", "status": "created"}


@contextmanager
def http_service(*responses):
    """Scripted HTTP peer for observing the exact requests and injecting failures."""
    calls = []
    replies = iter(responses)

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            calls.append((self.command, self.path, self.headers, raw))
            reply = next(replies, (599, "Unexpected extra request"))
            if reply is None:
                return  # Peer accepted the request but disconnected without a response.
            status, value, *extra_headers = reply
            data = value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")
            self.send_response(status)
            headers = {"Content-Length": str(len(data)), "Content-Type": "application/json"}
            for overrides in extra_headers:
                headers.update(overrides)
            for name, val in headers.items():
                self.send_header(name, val)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = reply

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls
        finally:
            server.shutdown()
            thread.join()


class GatewayTests(unittest.TestCase):
    def test_routing_environment_utf8_and_open_access(self):
        with http_service((200, {"service": "mock-ml"}), (200, DIAGNOSIS)) as (ml, ml_calls), \
             http_service((200, {"service": "mock-toir"}), (201, RECEIPT)) as (toir, toir_calls):
            with patch.dict(os.environ, {"MOCK_ML_URL": ml + "/ml/", "MOCK_TOIR_URL": toir}):
                gateway = Gateway()
            self.assertEqual(gateway.health("ml"), {"service": "mock-ml"})
            self.assertEqual(gateway.health("toir"), {"service": "mock-toir"})
            result = gateway.diagnose("M333YK47", "S-0005")
            self.assertEqual(result, DIAGNOSIS)
            payload = build_ticket_payload(result, **DRAFT)
            self.assertEqual(gateway.create_ticket(dict(payload, case_id=77)), RECEIPT)
        for calls, prefix, route in ((ml_calls, "/ml", "/diagnose"), (toir_calls, "", "/tickets")):
            self.assertEqual([(m, p) for m, p, _, _ in calls], [
                ("GET", prefix + "/health"), ("POST", prefix + route),
            ])
            self.assertEqual(calls[0][3], b"")
            self.assertEqual(calls[1][2]["Content-Type"], "application/json")
            for _, _, headers, _ in calls:
                self.assertNotIn("Authorization", headers)
                self.assertNotIn("Idempotency-Key", headers)
        self.assertEqual(json.loads(ml_calls[1][3]), {"vehicle_id": "M333YK47", "session_id": "S-0005"})
        self.assertIn(DRAFT["conclusion"].encode("utf-8"), toir_calls[1][3])
        self.assertEqual(json.loads(toir_calls[1][3]), {
            "vehicle_id": "M333YK47", "session_id": "S-0005", "anomaly_type": "F08", **DRAFT,
        })

    def test_ticket_maps_only_wire_fields_and_keeps_pdf_page(self):
        ref = {"manual": "236.01.01 РК", "pdf_page": 56, "printed_page": 53, "excerpt": "…"}
        payload = build_ticket_payload(DIAGNOSIS, **dict(DRAFT, references=[ref]))
        self.assertEqual(payload["references"], [{"manual": "236.01.01 РК", "pdf_page": 56}])
        self.assertEqual(ref["printed_page"], 53)
        for status in ("normal", "check_failed"):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "anomaly"):
                build_ticket_payload(dict(DIAGNOSIS, status=status), **DRAFT)

    def test_all_ticket_fields_and_nested_types_checked_before_http(self):
        valid = build_ticket_payload(DIAGNOSIS, **DRAFT)
        bad_values = {
            "vehicle_id": ("",), "session_id": (None,), "conclusion": ("",),
            "anomaly_type": ("F00", "F15", "F1", None), "urgency": ("urgent",),
            "operations": ([], [22], "работа"), "spare_parts": (None, [77]),
            "references": ([], [1], [{"document": "РК", "page": 1}],
                           [{"manual": "", "pdf_page": 1}]) + tuple(
                [{"manual": "РК", "pdf_page": page}] for page in (0, True, 1.5, "7")
            ),
        }
        with http_service() as (url, calls):
            gateway = Gateway(toir_url=url)
            for field in valid:
                with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                    gateway.create_ticket({k: v for k, v in valid.items() if k != field})
            for field, values in bad_values.items():
                for value in values:
                    with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                        gateway.create_ticket(dict(valid, **{field: value}))
            with self.assertRaisesRegex(ValueError, "session_id"):
                Gateway(ml_url=url).diagnose("M333YK47", "")
            self.assertEqual(calls, [])

    def test_read_only_post_retries_disconnect_and_transient_status(self):
        with http_service(None, (503, {}, {"Retry-After": "0"}), (200, DIAGNOSIS)) as (url, calls):
            with patch("gateway.time.sleep") as sleep:
                self.assertEqual(Gateway(ml_url=url).diagnose("M333YK47", "S-0005"), DIAGNOSIS)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(sleep.call_args.args, (0,))
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(c[1] == "/diagnose" and c[3] == calls[0][3] for c in calls))

    def test_read_retries_are_bounded_and_respect_retry_after(self):
        for replies, count in (
            ([(502, {}), (502, {"detail": "upstream"})], 2),
            ([(429, {"detail": "busy"}, {"Retry-After": "60"})], 1),
        ):
            with self.subTest(replies=replies), http_service(*replies) as (url, calls):
                with patch("gateway.time.sleep"), self.assertRaises(GatewayError) as error:
                    Gateway(ml_url=url, retries=1).health("ml")
                self.assertEqual(len(calls), count)
                self.assertEqual(error.exception.status_code, replies[-1][0])
                self.assertEqual(error.exception.detail, replies[-1][1]["detail"])
                self.assertFalse(error.exception.outcome_unknown)

    def test_rejections_preserve_fastapi_detail_and_legacy_fields(self):
        for status, body in (
            (400, {"detail": "invalid encoding"}),
            (404, {"detail": "session_id not found for this vehicle_id"}),
            (418, {"detail": "Я чайник", "legacy_fields": ["fault_id", "page"]}),
            (422, {"detail": [{"loc": ["body", "references", 0, "pdf_page"], "msg": "required"}]}),
        ):
            with self.subTest(status=status), http_service((status, body)) as (url, calls):
                gateway = Gateway(ml_url=url, toir_url=url)
                with self.assertRaises(GatewayError) as error:
                    if status == 404:
                        gateway.diagnose("M333YK47", "S-9999")
                    else:
                        gateway.create_ticket(build_ticket_payload(DIAGNOSIS, **DRAFT))
                self.assertEqual(len(calls), 1)
                self.assertEqual(error.exception.status_code, status)
                self.assertEqual(error.exception.detail, body["detail"])
                self.assertEqual(error.exception.body, body)
                self.assertFalse(error.exception.outcome_unknown)

    def test_ticket_is_sent_once_on_ambiguous_outcome(self):
        for reply in (None, (503, b"unavailable"), (201, b"{"), (201, []),
                      (201, b"{", {"Content-Length": "100"}),
                      (201, {"status": "created"}), (201, dict(RECEIPT, status="draft")),
                      (200, RECEIPT), (307, {}, {"Location": "/tickets"})):
            with self.subTest(reply=reply), http_service(reply) as (url, calls):
                with self.assertRaises(GatewayError) as error:
                    Gateway(toir_url=url).create_ticket(build_ticket_payload(DIAGNOSIS, **DRAFT))
                self.assertTrue(error.exception.outcome_unknown)
                self.assertEqual(error.exception.status_code, reply[0] if reply else None)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][:2], ("POST", "/tickets"))

    def test_ticket_connection_refused_before_sending(self):
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))  # Bound, but no listener can accept a request.
            url = f"http://127.0.0.1:{reserved.getsockname()[1]}"
            with self.assertRaises(GatewayError) as error:
                Gateway(toir_url=url, timeout=2).create_ticket(build_ticket_payload(DIAGNOSIS, **DRAFT))
            self.assertIsNone(error.exception.status_code)
            self.assertFalse(error.exception.outcome_unknown)

    def test_invalid_ml_response_does_not_reach_caller_as_diagnosis(self):
        for change in ({"vehicle_id": "other"}, {"session_id": "other"}, {"status": "ok"},
                       {"anomaly_type": "F99"}, {"anomaly_title": 5}, {"confidence": True},
                       {"anomaly_score": 1.01}, {"signal_quality": "poor"}, {"model_version": None}):
            with self.subTest(change=change), http_service((200, dict(DIAGNOSIS, **change))) as (url, _):
                with self.assertRaises(GatewayError) as error:
                    Gateway(ml_url=url).diagnose("M333YK47", "S-0005")
                self.assertEqual(error.exception.status_code, 200)
                self.assertFalse(error.exception.outcome_unknown)
        for key in DIAGNOSIS:
            partial = {k: v for k, v in DIAGNOSIS.items() if k != key}
            with self.subTest(missing=key), http_service((200, partial)) as (url, _):
                with self.assertRaises(GatewayError):
                    Gateway(ml_url=url).diagnose("M333YK47", "S-0005")


@contextmanager
def official_service(root, package):
    """Run an unmodified application from the archive on its own ephemeral port."""
    import uvicorn

    spec = importlib.util.spec_from_file_location(package, root / package / "app.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {"MOCK_DATA_PATH": str(root / "data" / "vehicles.json")}):
        spec.loader.exec_module(module)
    config = uvicorn.Config(module.app, lifespan="off", ws="none", log_level="error")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError(f"{package} failed to start")
                time.sleep(0.01)
            yield url
        finally:
            server.should_exit = True
            thread.join(timeout=10)


class OfficialArchiveTests(unittest.TestCase):
    def test_real_services_all_sessions_and_ticket(self):
        archive_path = next(Path(__file__).resolve().parents[1].glob(
            "*/neurodvs_hackathon_mock_2026-11-16.zip"), None)
        if archive_path is None:
            self.skipTest("Official mock archive is not installed")
        if not all(importlib.util.find_spec(p) for p in ("fastapi", "uvicorn")):
            self.skipTest("Install the official mock server dependencies to run this integration test")
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive_path) as archive:
            root = Path(tmp)
            for name in ("mock_ml/app.py", "mock_toir/app.py", "data/vehicles.json"):
                dest = root / name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(archive.read(f"{archive_path.stem}/{name}"))
            ml_spec = json.loads(archive.read(f"{archive_path.stem}/openapi_ml.json"))
            toir_spec = json.loads(archive.read(f"{archive_path.stem}/openapi_toir.json"))
            fields = ml_spec["components"]["schemas"]["DiagnoseResponse"]["required"]
            vehicles = json.loads((root / "data/vehicles.json").read_bytes())["vehicles"]
            with official_service(root, "mock_ml") as ml, official_service(root, "mock_toir") as toir:
                gateway = Gateway(ml, toir)
                health = gateway.health("ml")
                self.assertEqual(health["vehicles"], len(vehicles))
                self.assertEqual(health["sessions"], sum(len(v["sessions"]) for v in vehicles))
                for vehicle in vehicles:
                    for record in vehicle["sessions"]:
                        with self.subTest(session=record["session_id"]):
                            result = gateway.diagnose(vehicle["vehicle_id"], record["session_id"])
                            self.assertEqual(result, {key: record[key] for key in fields})
                result = gateway.diagnose("M333YK47", "S-0005")
                payload = build_ticket_payload(result, **DRAFT)
                self.assertEqual(set(payload), set(toir_spec["components"]["schemas"]["TicketRequest"]["required"]))
                self.assertEqual(gateway.health("toir")["tickets"], 0)
                self.assertEqual(gateway.create_ticket(payload), {"status": "created", "ticket_id": "TKT-0001"})
                with self.assertRaises(GatewayError) as error:
                    gateway.create_ticket(dict(payload, session_id="S-9999"))
                self.assertEqual(error.exception.status_code, 404)
                self.assertEqual(gateway.health("toir")["tickets"], 1)
                # A second explicit submission creates a different ticket even for identical JSON.
                self.assertEqual(gateway.create_ticket(payload), {"status": "created", "ticket_id": "TKT-0002"})
                self.assertEqual(gateway.health("toir")["tickets"], 2)


if __name__ == "__main__":
    unittest.main()
