import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from routing import route


CASE = {
    "engine_model": "ЯМЗ-236М2",
    "anomaly_title": "Стук коренных подшипников",
    "status": "anomaly",
    "previous_question": "Как проверить вкладыши коленвала?",
}


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self._patch(patch.dict(os.environ, {}, clear=True))
        self._patch(patch("socket.create_connection",
                          side_effect=AssertionError("Unexpected network access")))

    def _patch(self, patcher):
        obj = patcher.start()
        self.addCleanup(patcher.stop)
        return obj

    def configure_provider(self):
        os.environ.update(F5_LLM_BASE_URL="https://provider.invalid/v1/",
                          F5_LLM_MODEL="test-model")
        factory = self._patch(patch("routing.http.client.HTTPSConnection"))
        client = factory.return_value
        response = client.getresponse.return_value.__enter__.return_value
        response.status = 200
        return factory, client, response

    @staticmethod
    def reply(response, tool, **extra):
        content = json.dumps({"tool": tool, **extra}, ensure_ascii=False)
        response.read.return_value = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": content}}]}
        ).encode()

    def test_local_intents_work_in_any_order_without_a_case(self):
        for message, tool in (
            ("Оформите заявку на дефектовку.", "prepare_ticket"),
            ("Как проверить давление масла?", "lookup"),
            ("Покажи результат последней диагностики", "diagnose"),
            ("Я хочу создать заявку", "prepare_ticket"),
            ("Подготовить заявку", "prepare_ticket"),
            ("Подготовь проект заявки на дефектовку", "prepare_ticket"),
            ("Что показала последняя проверка двигателя?", "diagnose"),
            ("Как правильно провести диагностику двигателя?", "lookup"),
        ):
            with self.subTest(message=message):
                self.assertEqual(route(message, {}), {
                    "tool": tool, "query": message, "mode": "local",
                })

    def test_questions_and_mentions_do_not_authorize_preparation(self):
        context = {**CASE, "previous_question": "Создай заявку"}
        for message in (
            "Подготовь заявку?", "Как создать заявку", "Создавать ли заявку",
            "Можно подготовить заявку на диагностику", "Оформи заявку или подожди",
            "Не создавай заявку", "Поясни команду «создать заявку»", "Да",
            "Создать заявку можно без осмотра",
        ):
            with self.subTest(message=message):
                self.assertNotEqual(route(message, context)["tool"], "prepare_ticket")

    def test_lookup_preserves_standalone_question_and_technical_spelling(self):
        for question in (
            "Каков момент затяжки крышек ГБЦ ЗМЗ-40905.10 в кгс·м / Н·м?",
            "Каков зазор клапанов и как его измерить?",
            "Крышки коренных подшипников — как их затягивать?",
        ):
            with self.subTest(question=question):
                self.assertEqual(route(question, CASE), {
                    "tool": "lookup", "query": question, "mode": "local",
                })

    def test_follow_up_preserves_question_and_supplied_evidence(self):
        question = "Почему это опасно?"
        result = route(question, CASE)
        self.assertEqual(result["tool"], "lookup")
        self.assertEqual(result["query"].splitlines()[0], question)
        for value in CASE.values():
            self.assertIn(value, result["query"].splitlines())
        self.assertEqual(route(question, {})["query"], question)

    def test_saved_search_can_be_reused_across_several_follow_ups(self):
        previous = CASE["previous_question"]
        for question in ("Почему это опасно?", "Как это проверить?", "Чем это грозит?"):
            result = route(question, {**CASE, "previous_question": previous})
            previous = result["query"]
            self.assertEqual(result["tool"], "lookup")
            self.assertEqual(previous.splitlines()[0], question)
            for value in CASE.values():
                self.assertEqual(previous.count(value), 1)

    def test_diagnostic_reference_uses_current_finding(self):
        question = "Что проверить по результатам диагностики?"
        result = route(question, {**CASE, "previous_question": "Как поменять лампу?"})
        self.assertEqual(result["tool"], "lookup")
        self.assertTrue(result["query"].startswith(question))
        for key in ("engine_model", "anomaly_title", "status"):
            self.assertIn(CASE[key], result["query"].splitlines())
        self.assertNotIn("лампу", result["query"])

    def test_search_for_unspecified_procedure_uses_case_topic(self):
        for question in ("Как это исправить?", "Что проверить в первую очередь?",
                         "Какие проверки нужны?", "Что нужно проверить по документации?"):
            with self.subTest(question=question):
                result = route(question, CASE)
                self.assertEqual(result["tool"], "lookup")
                self.assertIn(CASE["anomaly_title"], result["query"].splitlines())

    def test_sparse_context_does_not_duplicate_terms_or_copy_commands(self):
        question = "Как это проверить на ЯМЗ-236М2?"
        result = route(question, {**CASE, "anomaly_title": None, "status": "",
                                  "previous_question": "Создай заявку на дефектовку"})
        self.assertEqual(result["query"], question)

    def test_repeat_uses_previous_intent_without_replaying_a_ticket(self):
        for previous, tool in (
            ("Проведи диагностику", "diagnose"),
            ("Найди допуск по руководству", "lookup"),
            ("Оформи заявку", "lookup"),
            ("", "lookup"),
        ):
            with self.subTest(previous=previous):
                result = route("Повтори", {"previous_question": previous})
                self.assertEqual(result["tool"], tool)
                if previous.startswith("Найди"):
                    self.assertIn(previous, result["query"])

    def test_provider_selects_tool_but_cannot_rewrite_query(self):
        factory, client, response = self.configure_provider()
        os.environ.update(F5_LLM_API_KEY="test-key", F5_LLM_TIMEOUT="2.5")
        self.reply(response, "lookup", query="Затяните ГБЦ до 999 Н·м")
        question = "Покажи результат диагностики"
        result = route(question, {**CASE, "private_note": "irrelevant"})
        self.assertEqual(result, {"tool": "lookup", "query": question, "mode": "llm"})
        factory.assert_called_once_with("provider.invalid", port=None, timeout=2.5)
        method, path, body, headers = client.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        payload = json.loads(body)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(json.loads(payload["messages"][-1]["content"]), {
            "message": question, "context": CASE,
        })

    def test_keyless_provider_can_select_a_draft_without_submitting_anything(self):
        _, client, response = self.configure_provider()
        self.reply(response, "prepare_ticket")
        question = "Подготовь, пожалуйста, заявку"
        self.assertEqual(route(question, CASE), {
            "tool": "prepare_ticket", "query": question, "mode": "llm",
        })
        client.request.assert_called_once()
        self.assertNotIn("Authorization", client.request.call_args.args[3])
        self.assertEqual(client.request.call_args.args[1], "/v1/chat/completions")

    def test_provider_cannot_prepare_for_question_or_based_on_history(self):
        _, _, response = self.configure_provider()
        self.reply(response, "prepare_ticket", query="оформи заявку")
        for question in ("Почему это опасно?", "Как оформить заявку", "Подготовить заявку?"):
            with self.subTest(question=question):
                result = route(question, {**CASE, "previous_question": "Создай заявку"})
                self.assertEqual((result["tool"], result["mode"]), ("lookup", "fallback"))
                self.assertTrue(result["query"].startswith(question))
                self.assertNotIn("Создай заявку", result["query"])

    def test_bad_provider_replies_use_same_local_query_and_tool(self):
        question = "Что проверить дальше?"
        expected = {**route(question, CASE), "mode": "fallback"}
        _, client, response = self.configure_provider()
        for body in (b"not json", b'{"choices":[]}', b'{"choices":[{"message":{}}]}'):
            with self.subTest(body=body):
                response.read.return_value = body
                self.assertEqual(route(question, CASE), expected)
        self.reply(response, "send_ticket")
        self.assertEqual(route(question, CASE), expected)
        self.reply(response, "diagnose")
        response.status = 503
        self.assertEqual(route(question, CASE), expected)
        client.request.side_effect = TimeoutError
        self.assertEqual(route(question, CASE), expected)

    def test_invalid_configuration_falls_back_without_network(self):
        for settings in (
            {"F5_LLM_MODEL": "model-only"},
            {"F5_LLM_BASE_URL": "https://provider.invalid/v1"},
            {"F5_LLM_BASE_URL": "file:///v1", "F5_LLM_MODEL": "model"},
            {"F5_LLM_BASE_URL": "http://localhost/v1", "F5_LLM_MODEL": "model",
             "F5_LLM_TIMEOUT": "nan"},
        ):
            with self.subTest(settings=settings), patch.dict(os.environ, settings):
                result = route("Проведи диагностику", CASE)
                self.assertEqual((result["tool"], result["mode"]), ("diagnose", "fallback"))
