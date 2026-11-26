import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from fastapi import BackgroundTasks, UploadFile
from main import (
    Decision,
    ReplanRequest,
    _apply_stored_decision,
    _replan_stored_incident,
)
from nids_supabase import SupabaseFileSizeLimitError
from workflow import nids_workflow


class StoredIncidentStateTests(unittest.TestCase):
    def test_litnet_syn_f_uses_attack_severity_in_risk_score(self):
        alert = nids_workflow.Alert(
            alert_id="risk-test-alert",
            timestamp="2026-01-02T03:04:05Z",
            src_ip="192.0.2.1",
            dst_ip="198.51.100.4",
            detection_label="tcp_syn_f",
            confidence=0.999,
        )

        result = nids_workflow.calculate_risk(alert)

        self.assertAlmostEqual(result["risk_score"], 66.7)
        self.assertEqual(result["priority"], "P2")

    def test_decision_persists_the_selected_actions_and_updates_trace(self):
        incident = {
            "id": "#INC-1",
            "outcome": "pending",
            "plans": [{"action": "block_ip", "target": "192.0.2.1"}],
            "trace": [
                {"step": 10, "status": "waiting"},
                {"step": 11, "status": "pending"},
            ],
        }

        updated = _apply_stored_decision(
            incident,
            Decision(verdict="approve", approved_actions=[], note="Reviewed"),
        )

        self.assertEqual(updated["outcome"], "resolved")
        self.assertEqual(updated["approval"]["approved_actions"], [])
        self.assertEqual(updated["trace"][0]["status"], "success")
        self.assertEqual(updated["trace"][1]["status"], "success")

    def test_replan_updates_persisted_plan_and_workflow_trace(self):
        incident = {
            "id": "#INC-1",
            "outcome": "resolved",
            "plans": [{
                "action": "block_ip",
                "target": "192.0.2.1",
                "effectiveness": 0.9,
            }],
            "trace": [
                {"step": 9, "status": "success"},
                {"step": 10, "status": "success"},
                {"step": 11, "status": "success"},
                {"step": 12, "status": "success"},
            ],
        }

        updated = _replan_stored_incident(incident, "Use a less disruptive option")

        self.assertEqual(updated["outcome"], "pending")
        self.assertEqual(updated["plans"][0]["action"], "monitor_only")
        self.assertEqual(updated["trace"][0]["status"], "success")
        self.assertIn("analyst_prompt", updated["trace"][0]["output"])
        self.assertEqual(updated["trace"][1]["status"], "waiting")
        self.assertEqual(updated["trace"][1]["output"]["queue"], "human_approval")
        self.assertEqual(updated["trace"][2]["status"], "pending")
        self.assertEqual(updated["trace"][2]["output"]["queue"], "execution")
        self.assertEqual(updated["trace"][3]["status"], "pending")

    def test_generic_replan_suggests_new_actions_and_requeues_approval(self):
        incident = {
            "id": "#INC-2",
            "outcome": "resolved",
            "approval": {"verdict": "approve"},
            "alert": {"src_ip": "192.0.2.1", "dst_ip": "198.51.100.4"},
            "plans": [
                {"action": "rate_limit", "target": "198.51.100.4"},
                {"action": "monitor_only", "target": "192.0.2.1"},
            ],
            "trace": [
                {"step": 9, "status": "success"},
                {"step": 10, "status": "success"},
                {"step": 11, "status": "success"},
            ],
        }

        updated = _replan_stored_incident(
            incident, "suggest other recommended actions"
        )

        self.assertEqual(
            {plan["action"] for plan in updated["plans"]},
            {"update_fw_rule", "block_ip"},
        )
        self.assertEqual(updated["approval"], None)
        self.assertEqual(updated["status"], "awaiting approval")
        self.assertEqual(updated["trace"][0]["status"], "success")
        self.assertEqual(updated["trace"][1]["status"], "waiting")
        self.assertEqual(updated["trace"][2]["status"], "pending")
        self.assertTrue(updated["trace"][2]["output"]["requires_approval"])

    def test_supabase_replan_route_persists_revised_queue_state(self):
        class Store:
            def __init__(self):
                self.incident = {
                    "id": "#INC-3",
                    "outcome": "resolved",
                    "alert": {"src_ip": "192.0.2.1", "dst_ip": "198.51.100.4"},
                    "plans": [{"action": "monitor_only", "target": "192.0.2.1"}],
                    "trace": [
                        {"step": 9, "status": "success"},
                        {"step": 10, "status": "success"},
                        {"step": 11, "status": "success"},
                    ],
                }
                self.updated = None
                self.audit = None

            def get_incident(self, _incident_id):
                return self.incident

            def update_incident(self, incident):
                self.updated = incident.copy()

            def add_audit_event(self, action, details, incident_id):
                self.audit = (action, details, incident_id)

        store = Store()
        with patch.object(main, "get_supabase_store", return_value=store), patch.object(
            main, "get_incident", return_value=None
        ):
            updated = main.incident_replan(
                "#INC-3",
                ReplanRequest(prompt="suggest other recommended actions"),
            )

        self.assertEqual(updated["status"], "awaiting approval")
        self.assertEqual(store.updated["trace"][1]["status"], "waiting")
        self.assertEqual(store.updated["trace"][2]["status"], "pending")
        self.assertEqual(store.audit[0], "plan_revised")
        self.assertEqual(store.audit[2], "#INC-3")

    def test_local_replan_clears_approval_and_persists_execution_queue(self):
        alert = nids_workflow.Alert(
            alert_id="replan-test-alert",
            timestamp="2026-01-02T03:04:05Z",
            src_ip="192.0.2.1",
            dst_ip="198.51.100.4",
            detection_label="PortScan",
            confidence=0.91,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                nids_workflow, "DB_PATH", Path(directory) / "incidents.db"
            ):
                created = nids_workflow.run_incident(alert)
                nids_workflow.decide_incident(created["id"], "approve")
                updated = nids_workflow.replan_incident(
                    created["id"], "suggest other recommended actions"
                )
                persisted = nids_workflow.get_incident(created["id"])

        self.assertEqual(updated["outcome"], "pending")
        self.assertIsNone(persisted["approval"])
        self.assertEqual(persisted["trace"][9]["status"], "waiting")
        self.assertEqual(persisted["trace"][10]["status"], "pending")
        self.assertEqual(
            persisted["trace"][10]["output"]["waiting_for"],
            "human_approval",
        )

    def test_413_fallback_queues_local_scan_and_persists_without_raw_file(self):
        class Store:
            def __init__(self):
                self.created_scan = None

            def upload_raw_csv(self, *_args):
                raise SupabaseFileSizeLimitError(
                    "Supabase Storage rejected the raw CSV because it exceeds "
                    "the project's global file-size limit."
                )

            def create_scan(self, job, object_path):
                self.created_scan = (job.copy(), object_path)

        store = Store()
        background_tasks = BackgroundTasks()
        csv_content = b"src_ip,dst_ip\n192.0.2.1,198.51.100.4\n"

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, "UPLOAD_DIR", Path(directory)), patch.object(
                main, "get_supabase_store", return_value=store
            ):
                response = asyncio.run(
                    main.analyze_upload(
                        background_tasks,
                        UploadFile(
                            file=io.BytesIO(csv_content),
                            filename="traffic.csv",
                        ),
                    )
                )
                scan_job, object_path = store.created_scan
                local_csv = background_tasks.tasks[0].args[1]
                self.assertTrue(local_csv.exists())

            self.assertIsNone(object_path)
            self.assertFalse(response["raw_file_stored"])
            self.assertIn("global file-size limit", response["storage_warning"])
            self.assertEqual(scan_job["raw_file_stored"], False)
            self.assertEqual(background_tasks.tasks[0].func, main._run_scan_job)
            with main.SCAN_JOBS_LOCK:
                main.SCAN_JOBS.pop(response["job_id"], None)


class AssistantStreamRouteTests(unittest.TestCase):
    def test_stream_route_formats_agent_events_as_sse(self):
        async def fake_stream(question, _store):
            yield {"type": "status", "status": "generating"}
            yield {"type": "token", "text": f"Answer for {question}"}
            yield {"type": "done"}

        async def read_response():
            response = await main.assistant_stream(
                main.AssistantQuestion(question="test")
            )
            body = "".join([chunk async for chunk in response.body_iterator])
            return response.media_type, body

        with (
            patch.object(main, "get_supabase_store", return_value=None),
            patch.object(main, "stream_question", fake_stream),
        ):
            media_type, body = asyncio.run(read_response())

        payloads = [
            json.loads(frame.removeprefix("data: ").strip())
            for frame in body.strip().split("\n\n")
        ]

        self.assertEqual(media_type, "text/event-stream")
        self.assertEqual(
            [payload["type"] for payload in payloads],
            ["status", "token", "done"],
        )
        self.assertEqual(payloads[1]["text"], "Answer for test")


if __name__ == "__main__":
    unittest.main()
