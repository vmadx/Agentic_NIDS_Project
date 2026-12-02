import asyncio
from io import BytesIO
import json
import unittest
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import patch

import nids_rag


class FakeStore:
    def __init__(self):
        self.filters = None
        self.alert_calls = []
        self.summary_calls = 0
        self.alert_results = [{
            "incident_id": "#INC-ABC123",
            "detection_label": "PortScan",
            "priority": "P1",
        }]

    def search_knowledge(self, _embedding):
        return [{
            "id": "playbook-portscan",
            "source": "MITRE ATT&CK T1046",
            "content": "Validate scope and services.",
            "similarity": 0.88,
        }]

    def search_alerts(self, **filters):
        self.filters = filters
        self.alert_calls.append(filters)
        return self.alert_results

    def get_summary(self):
        self.summary_calls += 1
        return {"alert_groups": 1, "open_incidents": 1}


class FakeGemini:
    model = "test-model"

    def embed(self, _text, _task_type):
        return [0.1] * 768


class RagQuestionTests(unittest.TestCase):
    def test_uses_structured_alert_filters_and_returns_retrieval_sources(self):
        store = FakeStore()
        with (
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            result = nids_rag._retrieve_context(
                "Explain PortScan P1 at 192.0.2.10", store
            )

        self.assertEqual(store.filters, {
            "priority": "P1",
            "label": "PortScan",
            "search": "192.0.2.10",
            "limit": 50,
        })
        self.assertEqual(
            [source["type"] for source in result["sources"]],
            ["summary", "incident", "knowledge"],
        )
        self.assertEqual(result["sources"][1]["id"], "#INC-ABC123")
        self.assertIn("matching_incidents", result["context"])
        self.assertEqual(
            result["context"]["matching_incidents"][0]["incident_id"],
            "#INC-ABC123",
        )

    def test_builds_a_text_search_for_open_ended_incident_questions(self):
        store = FakeStore()
        with (
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            nids_rag._retrieve_context("What happened to the edge database?", store)

        self.assertEqual(store.filters, {
            "priority": None,
            "label": None,
            "search": "edge OR database",
            "limit": 50,
        })

    def test_playbook_question_skips_incident_and_summary_retrieval(self):
        store = FakeStore()
        with (
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            result = nids_rag._retrieve_context("What are playbooks?", store)

        self.assertEqual(store.alert_calls, [])
        self.assertEqual(store.summary_calls, 0)
        self.assertEqual(
            [source["type"] for source in result["sources"]],
            ["knowledge"],
        )

    def test_risk_score_question_uses_knowledge_without_incident_search(self):
        store = FakeStore()
        with (
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            nids_rag._retrieve_context("How is the risk score calculated?", store)

        self.assertEqual(store.alert_calls, [])
        self.assertEqual(store.summary_calls, 0)

    def test_unmatched_incident_search_does_not_fall_back_to_recent_alerts(self):
        store = FakeStore()
        store.alert_results = []
        with (
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            nids_rag._retrieve_context("What happened to the edge database?", store)

        self.assertEqual(len(store.alert_calls), 1)
        self.assertEqual(store.alert_calls[0]["search"], "edge OR database")
        self.assertEqual(store.summary_calls, 1)

    def test_general_question_uses_llm_without_requiring_supabase(self):
        async def fake_agent(question, _model, store):
            self.assertEqual(question, "Hi, can you help me?")
            self.assertIsNone(store)
            yield {"type": "token", "text": "Of course."}

        with patch.object(nids_rag, "_stream_agent_response", fake_agent):
            result = nids_rag.ask_question("Hi, can you help me?", None)

        self.assertEqual(result, {
            "answer": "Of course.",
            "sources": [],
            "search_suggestions_html": None,
        })

    def test_agent_skips_retrieval_unless_it_calls_the_context_tool(self):
        class FakeEvent:
            def __init__(self, text="", partial=False, final=False):
                self.content = SimpleNamespace(parts=[SimpleNamespace(
                    text=text,
                    function_call=None,
                    function_response=None,
                )])
                self.partial = partial
                self.final = final

            def is_final_response(self):
                return self.final

        class FakeSessionService:
            async def create_session(self, **_kwargs):
                return object()

        class FakeRunner:
            agent = None

            def __init__(self, agent, **_kwargs):
                FakeRunner.agent = agent

            async def run_async(self, **_kwargs):
                yield FakeEvent("Hello there.", partial=True)
                yield FakeEvent("Hello there.", final=True)

        with (
            patch.object(
                nids_rag,
                "LlmAgent",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(nids_rag, "InMemorySessionService", FakeSessionService),
            patch.object(nids_rag, "Runner", FakeRunner),
        ):
            async def collect():
                return [
                    event async for event in nids_rag._stream_agent_response(
                        "Hi there", "test-model", None
                    )
                ]

            events = asyncio.run(collect())

        self.assertEqual(
            events,
            [
                {"type": "status", "status": "generating"},
                {"type": "token", "text": "Hello there."},
            ],
        )
        self.assertEqual(len(FakeRunner.agent.tools), 2)

    def test_agent_retrieves_relevant_context_only_after_tool_call(self):
        class FakeEvent:
            def __init__(
                self,
                *,
                text="",
                function_call=None,
                function_response=None,
                partial=False,
                final=False,
            ):
                self.content = SimpleNamespace(parts=[SimpleNamespace(
                    text=text,
                    function_call=function_call,
                    function_response=function_response,
                )])
                self.partial = partial
                self.final = final

            def is_final_response(self):
                return self.final

        class FakeSessionService:
            async def create_session(self, **_kwargs):
                return object()

        class FakeRunner:
            agent = None
            retrieval_result = None

            def __init__(self, agent, **_kwargs):
                FakeRunner.agent = agent

            async def run_async(self, **_kwargs):
                yield FakeEvent(function_call=SimpleNamespace(
                    name=nids_rag.RETRIEVAL_TOOL_NAME,
                ))
                FakeRunner.retrieval_result = FakeRunner.agent.tools[0](
                    query="Explain PortScan P1 at 192.0.2.10"
                )
                yield FakeEvent(function_response=SimpleNamespace(
                    name=nids_rag.RETRIEVAL_TOOL_NAME,
                ))
                yield FakeEvent(text="Review the alert.", partial=True)
                yield FakeEvent(text="Review the alert.", final=True)

        store = FakeStore()
        with (
            patch.object(
                nids_rag,
                "LlmAgent",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(nids_rag, "InMemorySessionService", FakeSessionService),
            patch.object(nids_rag, "Runner", FakeRunner),
            patch.object(nids_rag, "_client_from_environment", return_value=FakeGemini()),
            patch.object(nids_rag, "_ensure_default_knowledge"),
        ):
            async def collect():
                return [
                    event async for event in nids_rag._stream_agent_response(
                        "Explain PortScan P1 at 192.0.2.10",
                        "test-model",
                        store,
                    )
                ]

            events = asyncio.run(collect())

        self.assertEqual(
            [event["type"] for event in events],
            ["status", "sources", "status", "token"],
        )
        self.assertEqual(events[0]["status"], "retrieving")
        self.assertEqual(events[1]["sources"][1]["id"], "#INC-ABC123")
        self.assertEqual(
            FakeRunner.retrieval_result["matching_incidents"][0]["incident_id"],
            "#INC-ABC123",
        )

    def test_stream_question_emits_sources_before_generated_text(self):
        async def fake_stream(_question, _model, _store):
            yield {"type": "sources", "sources": [{"type": "knowledge", "id": "playbook"}]}
            yield {"type": "status", "status": "generating"}
            yield {"type": "token", "text": "Grounded "}
            yield {"type": "token", "text": "answer."}

        with patch.object(nids_rag, "_stream_agent_response", fake_stream):
            async def collect():
                return [
                    event async for event in nids_rag.stream_question(
                        "What are playbooks?", FakeStore()
                    )
                ]

            events = asyncio.run(collect())

        self.assertEqual(
            [event["type"] for event in events],
            ["status", "sources", "status", "token", "token", "done"],
        )
        self.assertEqual(events[0]["status"], "thinking")
        self.assertEqual(events[1]["sources"][0]["id"], "playbook")
        self.assertEqual(events[3]["text"] + events[4]["text"], "Grounded answer.")

    def test_agent_can_search_web_and_emit_grounded_sources(self):
        class FakeEvent:
            def __init__(
                self,
                *,
                text="",
                function_call=None,
                function_response=None,
                partial=False,
                final=False,
            ):
                self.content = SimpleNamespace(parts=[SimpleNamespace(
                    text=text,
                    function_call=function_call,
                    function_response=function_response,
                )])
                self.partial = partial
                self.final = final

            def is_final_response(self):
                return self.final

        class FakeSessionService:
            async def create_session(self, **_kwargs):
                return object()

        class FakeRunner:
            agent = None

            def __init__(self, agent, **_kwargs):
                FakeRunner.agent = agent

            async def run_async(self, **_kwargs):
                yield FakeEvent(function_call=SimpleNamespace(
                    name=nids_rag.WEB_SEARCH_TOOL_NAME,
                ))
                FakeRunner.agent.tools[1](query="current NIDS guidance")
                yield FakeEvent(function_response=SimpleNamespace(
                    name=nids_rag.WEB_SEARCH_TOOL_NAME,
                ))
                yield FakeEvent(text="See the source.", partial=True)
                yield FakeEvent(text="See the source.", final=True)

        with (
            patch.object(
                nids_rag,
                "LlmAgent",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(nids_rag, "InMemorySessionService", FakeSessionService),
            patch.object(nids_rag, "Runner", FakeRunner),
            patch.object(
                nids_rag,
                "_search_public_web",
                return_value={
                    "answer": "Grounded web summary.",
                    "sources": [{
                        "type": "web",
                        "id": "https://example.com/security",
                        "url": "https://example.com/security",
                        "label": "Security guidance",
                    }],
                    "search_suggestions_html": "<p>Search suggestions</p>",
                },
            ),
        ):
            async def collect():
                return [
                    event async for event in nids_rag._stream_agent_response(
                        "What is current NIDS guidance?", "test-model", None
                    )
                ]

            events = asyncio.run(collect())

        self.assertEqual(
            [event["type"] for event in events],
            ["status", "sources", "status", "token"],
        )
        self.assertEqual(events[0]["status"], "searching_web")
        self.assertEqual(events[1]["sources"][0]["type"], "web")
        self.assertEqual(
            events[1]["search_suggestions_html"], "<p>Search suggestions</p>"
        )

    def test_rejects_empty_question(self):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            nids_rag.ask_question(" ", FakeStore())

    def test_rejects_overlong_question_before_provider_calls(self):
        with self.assertRaisesRegex(ValueError, "2,000 characters"):
            nids_rag.ask_question("x" * 2001, FakeStore())


class GeminiClientTests(unittest.TestCase):
    def test_defaults_to_the_live_smoke_tested_model(self):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}, clear=True):
            client = nids_rag._client_from_environment()

        self.assertEqual(client.model, "gemini-3.5-flash-lite")

    def test_embedding_request_keeps_api_key_out_of_url(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({
                    "embedding": {"values": [0.25] * 768}
                }).encode("utf-8")

        client = nids_rag.GeminiClient("test-key", "gemini-test")
        with patch("nids_rag.urlopen", return_value=FakeResponse()) as urlopen:
            embedding = client.embed("port scan", "RETRIEVAL_QUERY")

        request = urlopen.call_args.args[0]
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(len(embedding), 768)
        self.assertEqual(
            json.loads(request.data)["taskType"],
            "RETRIEVAL_QUERY",
        )

    def test_api_errors_include_provider_quota_details(self):
        error = HTTPError(
            "https://example.com",
            429,
            "Too Many Requests",
            {},
            BytesIO(b'{"error":{"message":"Quota exceeded."}}'),
        )
        client = nids_rag.GeminiClient("test-key", "gemini-test")

        with (
            patch("nids_rag.urlopen", side_effect=error),
            self.assertRaisesRegex(RuntimeError, "HTTP 429.*Quota exceeded"),
        ):
            client.embed("port scan", "RETRIEVAL_QUERY")

    def test_google_search_citations_and_suggestions_are_extracted(self):
        class FakeClient:
            model = "gemini-test"

            def __init__(self):
                self.payload = None

            def _post(self, _model, method, payload):
                self.assert_method = method
                self.payload = payload
                answer = "Current defensive guidance."
                return {
                    "candidates": [{
                        "content": {
                            "parts": [{"text": answer}],
                        },
                        "groundingMetadata": {
                            "groundingChunks": [{
                                "web": {
                                    "uri": "https://example.com/guidance",
                                    "title": "Example Guidance",
                                },
                            }],
                            "groundingSupports": [{
                                "segment": {"endIndex": len(answer)},
                                "groundingChunkIndices": [0],
                            }],
                            "searchEntryPoint": {
                                "renderedContent": "<p>Search suggestions</p>",
                            },
                        },
                    }],
                }

        client = FakeClient()
        with patch.object(nids_rag, "_client_from_environment", return_value=client):
            result = nids_rag._search_public_web(
                "Explain incident INC-ABC123 at 192.0.2.10"
            )

        self.assertEqual(client.assert_method, "generateContent")
        self.assertEqual(client.payload["tools"], [{"google_search": {}}])
        request_text = client.payload["contents"][0]["parts"][0]["text"]
        self.assertNotIn("INC-ABC123", request_text)
        self.assertNotIn("192.0.2.10", request_text)
        self.assertIn("[1](https://example.com/guidance)", result["answer"])
        self.assertEqual(result["sources"][0]["type"], "web")
        self.assertEqual(
            result["search_suggestions_html"], "<p>Search suggestions</p>"
        )


if __name__ == "__main__":
    unittest.main()
