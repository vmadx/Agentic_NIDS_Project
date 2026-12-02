import json
import os
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import ANY, patch

from nids_supabase import (
    SupabaseFileSizeLimitError,
    SupabaseStorageUploadError,
    SupabaseStore,
    TUS_CHUNK_SIZE,
    get_supabase_store,
)


class SupabaseStoreTests(unittest.TestCase):
    def tearDown(self):
        get_supabase_store.cache_clear()

    def test_requires_url_and_backend_key_together(self):
        with patch.dict(os.environ, {"SUPABASE_URL": "https://example.supabase.co"}, clear=True):
            get_supabase_store.cache_clear()
            with self.assertRaisesRegex(RuntimeError, "Set both SUPABASE_URL"):
                get_supabase_store()

    def test_uses_local_mode_when_supabase_is_not_configured(self):
        with patch.dict(os.environ, {}, clear=True):
            get_supabase_store.cache_clear()
            self.assertIsNone(get_supabase_store())

    def test_builds_persisted_alert_with_incident_state(self):
        store = SupabaseStore(client=None)

        row = store.make_alert_record(
            "scan-123",
            {
                "timestamp": "2026-01-02T03:04:05Z",
                "src_ip": "192.0.2.1",
                "dst_ip": "198.51.100.4",
                "detection_label": "PortScan",
                "confidence": 0.91,
                "flow_count": 8,
            },
            {
                "id": "#INC-123",
                "alert_id": "UP-123",
                "status": "awaiting approval",
                "outcome": "pending",
                "triage": {"priority": "P1", "risk_score": 87.5},
            },
        )

        self.assertEqual(row["scan_job_id"], "scan-123")
        self.assertEqual(row["incident_id"], "#INC-123")
        self.assertEqual(row["priority"], "P1")
        self.assertEqual(row["flow_count"], 8)
        self.assertEqual(row["incident_data"]["outcome"], "pending")

    def test_large_csv_uses_resumable_private_storage_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "traffic.csv"
            csv_path.write_bytes(b"x" * (TUS_CHUNK_SIZE + 1))
            store = SupabaseStore(
                client=None,
                supabase_url="https://project.supabase.co",
                api_key="backend-secret",
            )

            with patch("tusclient.client.TusClient") as tus_client:
                object_path = store.upload_raw_csv(
                    csv_path, "scan-123", "C:\\data\\traffic.csv"
                )

        self.assertEqual(object_path, "scan-123/traffic.csv")
        tus_client.assert_called_once_with(
            "https://project.storage.supabase.co/storage/v1/upload/resumable",
            headers={
                "Authorization": "Bearer backend-secret",
                "apikey": "backend-secret",
                "x-upsert": "false",
            },
        )
        tus_client.return_value.uploader.assert_called_once_with(
            file_stream=ANY,
            chunk_size=TUS_CHUNK_SIZE,
            metadata={
                "bucketName": "nids-raw-csv",
                "objectName": "scan-123/traffic.csv",
                "contentType": "text/csv",
                "cacheControl": "0",
            },
        )
        tus_client.return_value.uploader.return_value.upload.assert_called_once()

    def test_tus_413_is_reported_as_a_file_size_limit(self):
        from tusclient.exceptions import TusCommunicationError

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "traffic.csv"
            csv_path.write_bytes(b"x" * (TUS_CHUNK_SIZE + 1))
            store = SupabaseStore(
                client=None,
                supabase_url="https://project.supabase.co",
                api_key="backend-secret",
            )
            with patch("tusclient.client.TusClient") as tus_client:
                tus_client.return_value.uploader.return_value.upload.side_effect = (
                    TusCommunicationError("Upload rejected", status_code=413)
                )
                with self.assertRaisesRegex(
                    SupabaseFileSizeLimitError, "global file-size limit"
                ):
                    store.upload_raw_csv(csv_path, "scan-123", "traffic.csv")

    def test_windows_socket_error_is_reported_as_storage_upload_error(self):
        from tusclient.exceptions import TusCommunicationError

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "traffic.csv"
            csv_path.write_bytes(b"x" * (TUS_CHUNK_SIZE + 1))
            store = SupabaseStore(
                client=None,
                supabase_url="https://project.supabase.co",
                api_key="backend-secret",
            )
            with patch("tusclient.client.TusClient") as tus_client:
                tus_client.return_value.uploader.return_value.upload.side_effect = (
                    TusCommunicationError(
                        "A non-blocking socket operation could not be completed immediately",
                        status_code=None,
                    )
                )
                with self.assertRaisesRegex(
                    SupabaseStorageUploadError, "could not receive"
                ):
                    store.upload_raw_csv(csv_path, "scan-123", "traffic.csv")

    def test_scan_without_raw_file_has_no_storage_expiry(self):
        inserted = []

        class Query:
            def insert(self, record):
                inserted.append(record)
                return self

            def execute(self):
                return SimpleNamespace(data=[])

        job = {
            "job_id": "scan-123",
            "filename": "traffic.csv",
            "status": "queued",
            "stage": "queued",
            "message": "Waiting",
            "progress": 0,
            "rows_scanned": 0,
            "total_rows": 1,
            "agent_processed": 0,
            "agent_total": 0,
            "metrics": None,
            "error": None,
        }
        store = SupabaseStore(SimpleNamespace(table=lambda _name: Query()))

        store.create_scan(job, None)

        self.assertIsNone(inserted[0]["raw_object_path"])
        self.assertIsNone(inserted[0]["raw_expires_at"])

    def test_alert_batch_retries_transient_windows_socket_error(self):
        class Query:
            calls = 0

            def upsert(self, _records, on_conflict):
                self.asserted_conflict = on_conflict
                return self

            def execute(self):
                self.calls += 1
                if self.calls == 1:
                    raise OSError(
                        10035,
                        "A non-blocking socket operation could not be completed immediately",
                    )
                return SimpleNamespace(data=[])

        query = Query()
        store = SupabaseStore(SimpleNamespace(table=lambda _name: query))

        store.save_alerts([{"alert_id": "alert-1"}])

        self.assertEqual(query.calls, 2)
        self.assertEqual(query.asserted_conflict, "alert_id")

    def test_restores_frontend_alert_shape_from_persisted_scan(self):
        class Query:
            def select(self, *_args):
                return self

            def eq(self, *_args):
                return self

            def order(self, *_args, **_kwargs):
                return self

            def limit(self, *_args):
                return self

            def execute(self):
                return SimpleNamespace(data=[{
                    "alert_id": "UP-123",
                    "incident_id": "#INC-123",
                    "timestamp": "2026-01-02T03:04:05Z",
                    "src_ip": "192.0.2.1",
                    "dst_ip": "198.51.100.4",
                    "detection_label": "PortScan",
                    "confidence": 0.91,
                    "priority": "P1",
                    "risk_score": 87.5,
                    "flow_count": 8,
                    "status": "awaiting approval",
                }])

        client = SimpleNamespace(table=lambda _name: Query())
        store = SupabaseStore(client)

        alerts = store.get_scan_alerts("scan-123")

        self.assertEqual(alerts[0]["id"], "UP-123")
        self.assertEqual(alerts[0]["time"], "03:04:05")
        self.assertEqual(alerts[0]["sev"], "critical")
        self.assertEqual(alerts[0]["conf"], 91.0)
        self.assertEqual(alerts[0]["flows"], 8)

    def test_loads_incident_detail_from_supabase_for_workflow_actions(self):
        stored_incident = {
            "triage": {"priority": "P1", "risk_score": 87.5},
            "plans": [{"action": "block_ip", "target": "192.0.2.1"}],
            "trace": [{"step": 10, "name": "Human approval", "status": "waiting"}],
            "outcome": "pending",
        }

        class Query:
            def select(self, *_args):
                return self

            def eq(self, *_args):
                return self

            def limit(self, *_args):
                return self

            def execute(self):
                return SimpleNamespace(data=[{
                    "alert_id": "alert-1",
                    "incident_id": "#INC-1",
                    "status": "awaiting approval",
                    "outcome": "pending",
                    "src_ip": "192.0.2.1",
                    "dst_ip": "198.51.100.4",
                    "detection_label": "PortScan",
                    "timestamp": "2026-01-02T03:04:05Z",
                    "confidence": 0.91,
                    "incident_data": stored_incident,
                }])

        incident = SupabaseStore(
            SimpleNamespace(table=lambda _name: Query())
        ).get_incident("#INC-1")

        self.assertEqual(incident["id"], "#INC-1")
        self.assertEqual(incident["step"], 10)
        self.assertEqual(incident["trace"][0]["name"], "Human approval")
        self.assertEqual(incident["alert"]["src_ip"], "192.0.2.1")

    def test_imports_legacy_incidents_and_audit_events_idempotently(self):
        class Query:
            def __init__(self, table_name, writes):
                self.table_name = table_name
                self.writes = writes

            def upsert(self, records, on_conflict):
                self.writes.append((self.table_name, records, on_conflict))
                return self

            def execute(self):
                return SimpleNamespace(data=[])

        writes = []
        client = SimpleNamespace(
            table=lambda name: Query(name, writes)
        )
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "incidents.db"
            with sqlite3.connect(database_path) as db:
                db.executescript("""
                    CREATE TABLE incidents (
                        id TEXT, alert_id TEXT, alert_json TEXT,
                        diagnosis_json TEXT, reasoning_json TEXT,
                        triage_json TEXT, plan_json TEXT, approval_json TEXT,
                        execution_json TEXT, verification_json TEXT,
                        trace_json TEXT, outcome TEXT, retries INTEGER,
                        updated_at TEXT
                    );
                    CREATE TABLE audit_log (
                        id INTEGER, incident_id TEXT, action TEXT,
                        details_json TEXT, created_at TEXT
                    );
                """)
                db.execute(
                    "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "#INC-1", "alert-1",
                        json.dumps({
                            "alert_id": "alert-1",
                            "timestamp": "2026-01-02T03:04:05Z",
                            "src_ip": "192.0.2.1",
                            "dst_ip": "198.51.100.4",
                            "detection_label": "PortScan",
                            "confidence": 0.91,
                            "features": {"flow_count": 8},
                        }),
                        "{}", "{}", json.dumps({"priority": "P1", "risk_score": 87.5}),
                        "[]", None, None, None, "[]", "pending", 0,
                        "2026-01-02T03:04:05Z",
                    ),
                )
                db.execute(
                    "INSERT INTO audit_log VALUES (?, ?, ?, ?, ?)",
                    (7, "#INC-1", "incident_created", '{"priority":"P1"}',
                     "2026-01-02T03:04:05Z"),
                )
            db.close()

            result = SupabaseStore(client).import_legacy_history(
                database_path, batch_size=1
            )

        self.assertEqual(result, {"incidents": 1, "audit_events": 1})
        alert_write = writes[0]
        self.assertEqual(alert_write[0], "nids_alerts")
        self.assertEqual(alert_write[2], "alert_id")
        self.assertEqual(alert_write[1][0]["scan_job_id"], None)
        self.assertEqual(alert_write[1][0]["flow_count"], 8)
        self.assertEqual(alert_write[1][0]["incident_data"]["triage"]["priority"], "P1")
        audit_write = writes[1]
        self.assertEqual(audit_write[0], "nids_audit_log")
        self.assertEqual(audit_write[2], "legacy_source_id")
        self.assertEqual(audit_write[1][0]["legacy_source_id"], "sqlite-audit-7")

    def test_legacy_import_surfaces_malformed_json(self):
        class Query:
            def upsert(self, *_args, **_kwargs):
                return self

            def execute(self):
                return SimpleNamespace(data=[])

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "incidents.db"
            with sqlite3.connect(database_path) as db:
                db.executescript("""
                    CREATE TABLE incidents (
                        id TEXT, alert_id TEXT, alert_json TEXT,
                        diagnosis_json TEXT, reasoning_json TEXT,
                        triage_json TEXT, plan_json TEXT, approval_json TEXT,
                        execution_json TEXT, verification_json TEXT,
                        trace_json TEXT, outcome TEXT, retries INTEGER,
                        updated_at TEXT
                    );
                    CREATE TABLE audit_log (
                        id INTEGER, incident_id TEXT, action TEXT,
                        details_json TEXT, created_at TEXT
                    );
                """)
                db.execute(
                    "INSERT INTO incidents (id, alert_json) VALUES (?, ?)",
                    ("#INC-BAD", "{"),
                )
            db.close()

            store = SupabaseStore(SimpleNamespace(table=lambda _name: Query()))
            with self.assertRaisesRegex(ValueError, "record #INC-BAD"):
                store.import_legacy_history(database_path)


if __name__ == "__main__":
    unittest.main()
