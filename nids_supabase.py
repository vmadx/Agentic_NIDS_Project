from __future__ import annotations

import errno
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse


BUCKET_NAME = "nids-raw-csv"
CSV_RETENTION_DAYS = 30
TUS_CHUNK_SIZE = 6 * 1024 * 1024
SUPABASE_SOCKET_RETRY_ATTEMPTS = 4


def _is_transient_socket_error(exc: Exception) -> bool:
    pending = [exc]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, OSError) and (
            getattr(current, "winerror", None) == 10035
            or current.errno in {errno.EAGAIN, errno.EWOULDBLOCK}
        ):
            return True
        detail = str(current)
        if "WinError 10035" in detail or (
            "non-blocking socket operation could not be completed immediately"
            in detail
        ):
            return True
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return False


def _execute_with_socket_retry(operation: Callable[[], Any]) -> Any:
    for attempt in range(SUPABASE_SOCKET_RETRY_ATTEMPTS):
        try:
            return operation()
        except Exception as exc:
            if (
                attempt + 1 == SUPABASE_SOCKET_RETRY_ATTEMPTS
                or not _is_transient_socket_error(exc)
            ):
                raise
            time.sleep(0.25 * (2 ** attempt))


class SupabaseFileSizeLimitError(RuntimeError):
    """Raised when Supabase rejects a raw object above its configured size limit."""


class SupabaseStorageUploadError(RuntimeError):
    """Raised when a raw CSV cannot be transferred to Supabase Storage."""


class SupabaseStore:
    def __init__(
        self,
        client: Any,
        bucket_name: str = BUCKET_NAME,
        supabase_url: str = "",
        api_key: str = "",
    ) -> None:
        self.client = client
        self.bucket_name = bucket_name
        self.supabase_url = supabase_url.rstrip("/")
        self.api_key = api_key

    def _resumable_upload_url(self) -> str:
        parsed = urlparse(self.supabase_url)
        hostname = parsed.hostname or ""
        if hostname.endswith(".supabase.co") and not hostname.endswith(
            ".storage.supabase.co"
        ):
            project_ref = hostname[:-len(".supabase.co")]
            return f"{parsed.scheme}://{project_ref}.storage.supabase.co/storage/v1/upload/resumable"
        return f"{self.supabase_url}/storage/v1/upload/resumable"

    def upload_raw_csv(self, csv_path: Path, job_id: str, filename: str) -> str:
        safe_name = Path(filename.replace("\\", "/")).name or "upload.csv"
        object_path = f"{job_id}/{safe_name}"
        with csv_path.open("rb") as source:
            if csv_path.stat().st_size > TUS_CHUNK_SIZE:
                from tusclient import client as tus_client
                from tusclient.exceptions import TusCommunicationError

                if not self.supabase_url or not self.api_key:
                    raise RuntimeError("Supabase TUS upload is missing backend credentials.")
                try:
                    upload_client = tus_client.TusClient(
                        self._resumable_upload_url(),
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "apikey": self.api_key,
                            "x-upsert": "false",
                        },
                    )
                    uploader = upload_client.uploader(
                        file_stream=source,
                        chunk_size=TUS_CHUNK_SIZE,
                        metadata={
                            "bucketName": self.bucket_name,
                            "objectName": object_path,
                            "contentType": "text/csv",
                            "cacheControl": "0",
                        },
                    )
                    uploader.upload()
                except TusCommunicationError as exc:
                    if exc.status_code == 413:
                        raise SupabaseFileSizeLimitError(
                            "Supabase Storage rejected the raw CSV because it exceeds "
                            "the project's global file-size limit."
                        ) from exc
                    raise SupabaseStorageUploadError(
                        "Supabase Storage could not receive the raw CSV; "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                except Exception as exc:
                    raise SupabaseStorageUploadError(
                        "Supabase Storage could not receive the raw CSV; "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
            else:
                try:
                    self.client.storage.from_(self.bucket_name).upload(
                        path=object_path,
                        file=source,
                        file_options={
                            "cache-control": "0",
                            "content-type": "text/csv",
                            "upsert": "false",
                        },
                    )
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    if status_code is None:
                        status_code = getattr(
                            getattr(exc, "response", None), "status_code", None
                        )
                    if status_code == 413:
                        raise SupabaseFileSizeLimitError(
                            "Supabase Storage rejected the raw CSV because it exceeds "
                            "the project's global file-size limit."
                        ) from exc
                    raise SupabaseStorageUploadError(
                        "Supabase Storage could not receive the raw CSV; "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
        return object_path

    def delete_raw_csv(self, object_path: str) -> None:
        self.client.storage.from_(self.bucket_name).remove([object_path])

    def create_scan(self, job: dict[str, Any], object_path: str | None) -> None:
        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=CSV_RETENTION_DAYS)
            if object_path
            else None
        )
        self.client.table("nids_scans").insert({
            "job_id": job["job_id"],
            "filename": job["filename"],
            "status": job["status"],
            "stage": job["stage"],
            "message": job["message"],
            "progress": job["progress"],
            "rows_scanned": job["rows_scanned"],
            "total_rows": job["total_rows"],
            "agent_processed": job["agent_processed"],
            "agent_total": job["agent_total"],
            "metrics": job["metrics"],
            "error": job["error"],
            "raw_object_path": object_path,
            "raw_expires_at": expires_at.isoformat() if expires_at else None,
        }).execute()

    def update_scan(self, job_id: str, job: dict[str, Any]) -> None:
        fields = (
            "status", "stage", "message", "progress", "rows_scanned",
            "total_rows", "agent_processed", "agent_total", "metrics", "error",
        )
        updates = {field: job[field] for field in fields if field in job}
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        response = _execute_with_socket_retry(
            lambda: self.client.table("nids_scans").update(updates).eq(
                "job_id", job_id
            ).select("job_id").execute()
        )
        if not response.data:
            raise RuntimeError(f"Scan job {job_id} was not found in Supabase.")

    def save_alerts(self, records: list[dict[str, Any]]) -> None:
        for offset in range(0, len(records), 100):
            batch = records[offset:offset + 100]
            _execute_with_socket_retry(
                lambda: self.client.table("nids_alerts").upsert(
                    batch, on_conflict="alert_id"
                ).execute()
            )

    def make_alert_record(
        self,
        scan_job_id: str | None,
        alert: dict[str, Any],
        incident: dict[str, Any],
    ) -> dict[str, Any]:
        triage = incident.get("triage") or {}
        features = alert.get("features") or {}
        flow_count = features.get("flow_count", alert.get("flow_count", 1))
        if isinstance(flow_count, bool) or not isinstance(flow_count, int) or flow_count < 1:
            raise ValueError("Alert flow_count must be a positive integer.")
        return {
            "alert_id": incident["alert_id"],
            "scan_job_id": scan_job_id,
            "incident_id": incident["id"],
            "timestamp": alert.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            "src_ip": alert.get("src_ip", "unknown"),
            "dst_ip": alert.get("dst_ip", "unknown"),
            "detection_label": alert.get("detection_label", "Unknown"),
            "confidence": alert.get("confidence", 0.0),
            "priority": triage.get("priority", "P3"),
            "risk_score": triage.get("risk_score", 0.0),
            "flow_count": flow_count,
            "status": incident.get("status", "awaiting approval"),
            "outcome": incident.get("outcome", "pending"),
            "incident_data": incident,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def update_incident(self, incident: dict[str, Any]) -> None:
        triage = incident.get("triage") or {}
        response = self.client.table("nids_alerts").update({
            "status": incident.get("status", "awaiting approval"),
            "outcome": incident.get("outcome", "pending"),
            "priority": triage.get("priority", "P3"),
            "risk_score": triage.get("risk_score", 0.0),
            "incident_data": incident,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }).eq("incident_id", incident["id"]).select("incident_id").execute()
        if not response.data:
            raise RuntimeError(
                f"Incident {incident['id']} was not found in Supabase."
            )

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        rows = self.client.table("nids_alerts").select(
            "alert_id,incident_id,status,outcome,src_ip,dst_ip,detection_label,"
            "timestamp,confidence,incident_data"
        ).eq("incident_id", incident_id).limit(1).execute().data or []
        if not rows:
            return None
        row = rows[0]
        incident = row.get("incident_data")
        if not isinstance(incident, dict):
            raise RuntimeError(
                f"Incident {incident_id} has invalid stored detail data."
            )
        incident = dict(incident)
        incident.update({
            "id": incident_id,
            "status": row.get("status") or incident.get("status"),
            "outcome": row.get("outcome") or incident.get("outcome"),
        })
        incident.setdefault(
            "step", 10 if incident.get("outcome") == "pending" else 15
        )
        incident["alert"] = {
            "alert_id": row.get("alert_id"),
            "timestamp": row.get("timestamp"),
            "src_ip": row.get("src_ip"),
            "dst_ip": row.get("dst_ip"),
            "detection_label": row.get("detection_label"),
            "confidence": row.get("confidence"),
        }
        return incident

    def add_audit_event(
        self,
        action: str,
        details: dict[str, Any],
        incident_id: str | None = None,
        scan_job_id: str | None = None,
    ) -> None:
        self.client.table("nids_audit_log").insert({
            "incident_id": incident_id,
            "scan_job_id": scan_job_id,
            "action": action,
            "details": details,
        }).execute()

    @staticmethod
    def _decode_legacy_json(
        row: sqlite3.Row, column: str, default: Any
    ) -> Any:
        value = row[column]
        if value is None or value == "":
            return default
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid JSON in local record {row['id']} field {column}."
            ) from exc

    def import_legacy_history(
        self,
        database_path: Path,
        batch_size: int = 100,
        dry_run: bool = False,
    ) -> dict[str, int]:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("Import batch_size must be a positive integer.")
        if not database_path.is_file():
            raise FileNotFoundError(
                f"Local incident database was not found: {database_path}"
            )

        uri = database_path.resolve().as_uri() + "?mode=ro"
        imported_incidents = 0
        imported_audit_events = 0
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            incident_cursor = db.execute(
                "SELECT id, alert_id, alert_json, diagnosis_json, reasoning_json, "
                "triage_json, plan_json, approval_json, execution_json, "
                "verification_json, trace_json, outcome, retries, updated_at "
                "FROM incidents ORDER BY id"
            )
            while rows := incident_cursor.fetchmany(batch_size):
                records = []
                for row in rows:
                    alert = self._decode_legacy_json(row, "alert_json", {})
                    if not isinstance(alert, dict):
                        raise ValueError(
                            f"Local incident {row['id']} has invalid alert data."
                        )
                    alert_id = row["alert_id"] or alert.get("alert_id")
                    if not alert_id:
                        raise ValueError(
                            f"Local incident {row['id']} is missing its alert ID."
                        )
                    alert["alert_id"] = alert_id
                    alert["timestamp"] = (
                        alert.get("timestamp") or row["updated_at"]
                    )

                    outcome = row["outcome"] or "pending"
                    status = (
                        "awaiting approval" if outcome == "pending"
                        else "rejected" if outcome == "rejected"
                        else outcome
                    )
                    triage = self._decode_legacy_json(
                        row, "triage_json", {}
                    )
                    if not isinstance(triage, dict):
                        raise ValueError(
                            f"Local incident {row['id']} has invalid triage data."
                        )
                    incident = {
                        "id": row["id"],
                        "alert_id": alert_id,
                        "status": status,
                        "outcome": outcome,
                        "triage": triage,
                        "diagnosis": self._decode_legacy_json(
                            row, "diagnosis_json", {}
                        ),
                        "reasoning": self._decode_legacy_json(
                            row, "reasoning_json", {}
                        ),
                        "plans": self._decode_legacy_json(row, "plan_json", []),
                        "approval": self._decode_legacy_json(
                            row, "approval_json", None
                        ),
                        "execution": self._decode_legacy_json(
                            row, "execution_json", None
                        ),
                        "verification": self._decode_legacy_json(
                            row, "verification_json", None
                        ),
                        "trace": self._decode_legacy_json(row, "trace_json", []),
                        "retries": row["retries"],
                        "updated_at": row["updated_at"],
                    }
                    records.append(
                        self.make_alert_record(None, alert, incident)
                    )
                if not dry_run:
                    self.save_alerts(records)
                imported_incidents += len(records)

            audit_cursor = db.execute(
                "SELECT id, incident_id, action, details_json, created_at "
                "FROM audit_log ORDER BY id"
            )
            while rows := audit_cursor.fetchmany(batch_size):
                records = []
                for row in rows:
                    details = self._decode_legacy_json(
                        row, "details_json", {}
                    )
                    records.append({
                        "legacy_source_id": f"sqlite-audit-{row['id']}",
                        "incident_id": row["incident_id"],
                        "action": row["action"],
                        "details": details,
                        "created_at": row["created_at"],
                    })
                if not dry_run:
                    self.client.table("nids_audit_log").upsert(
                        records, on_conflict="legacy_source_id"
                    ).execute()
                imported_audit_events += len(records)

        return {
            "incidents": imported_incidents,
            "audit_events": imported_audit_events,
        }

    def validate_schema(self) -> None:
        self.client.table("nids_scans").select("job_id").limit(1).execute()
        self.client.table("nids_alerts").select("alert_id").limit(1).execute()
        self.client.table("nids_audit_log").select(
            "legacy_source_id"
        ).limit(1).execute()
        self.get_summary()

    def get_scan(self, job_id: str) -> dict[str, Any] | None:
        rows = self.client.table("nids_scans").select("*").eq(
            "job_id", job_id
        ).limit(1).execute().data
        return rows[0] if rows else None

    def get_scan_alerts(self, job_id: str, limit: int = 250) -> list[dict[str, Any]]:
        rows = self.client.table("nids_alerts").select(
            "alert_id,incident_id,timestamp,src_ip,dst_ip,detection_label,"
            "confidence,priority,risk_score,flow_count,status"
        ).eq("scan_job_id", job_id).order(
            "risk_score", desc=True
        ).limit(limit).execute().data or []
        alerts = []
        for row in rows:
            timestamp = str(row.get("timestamp") or "")
            try:
                time_label = datetime.fromisoformat(
                    timestamp.replace("Z", "+00:00")
                ).strftime("%H:%M:%S")
            except ValueError:
                time_label = timestamp[:19]
            priority = row.get("priority", "P3")
            alerts.append({
                "id": row["alert_id"],
                "time": time_label,
                "sev": "critical" if priority == "P1"
                else "high" if priority == "P2" else "medium",
                "label": row.get("detection_label", "Unknown"),
                "src": row.get("src_ip", "unknown"),
                "dst": row.get("dst_ip", "unknown"),
                "score": round(row.get("risk_score", 0)),
                "conf": round(row.get("confidence", 0) * 100, 1),
                "status": row.get("status", "awaiting approval"),
                "incident": row.get("incident_id"),
                "flows": row.get("flow_count", 1),
            })
        return alerts

    def search_alerts(
        self,
        priority: str | None = None,
        label: str | None = None,
        search: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        return self.client.rpc("query_nids_alerts", {
            "p_priority": priority,
            "p_label": label,
            "p_search": search,
            "p_limit": limit,
        }).execute().data or []

    def get_summary(self) -> dict[str, Any]:
        data = self.client.rpc("nids_summary", {}).execute().data
        if not isinstance(data, dict):
            raise RuntimeError("Supabase returned an invalid NIDS summary.")
        return data

    def existing_knowledge_ids(self, ids: list[str]) -> set[str]:
        rows = self.client.table("nids_knowledge").select("id").in_(
            "id", ids
        ).execute().data or []
        return {row["id"] for row in rows}

    def save_knowledge(self, records: list[dict[str, Any]]) -> None:
        if records:
            self.client.table("nids_knowledge").upsert(
                records, on_conflict="id"
            ).execute()

    def search_knowledge(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        return self.client.rpc("match_nids_knowledge", {
            "query_embedding": embedding,
            "match_threshold": 0.25,
            "match_count": limit,
        }).execute().data or []

    def delete_expired_raw_uploads(self) -> int:
        total_deleted = 0
        while True:
            now = datetime.now(timezone.utc).isoformat()
            expired = self.client.table("nids_scans").select(
                "job_id,raw_object_path"
            ).lt("raw_expires_at", now).not_.is_(
                "raw_object_path", "null"
            ).limit(100).execute().data or []
            if not expired:
                return total_deleted

            paths = [row["raw_object_path"] for row in expired]
            self.client.storage.from_(self.bucket_name).remove(paths)
            self.client.table("nids_scans").update({
                "raw_object_path": None,
                "raw_expires_at": None,
                "raw_deleted_at": now,
            }).in_("job_id", [row["job_id"] for row in expired]).execute()
            total_deleted += len(expired)


@lru_cache(maxsize=1)
def get_supabase_store() -> SupabaseStore | None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_SECRET_KEY", "").strip()
    )
    if not url and not key:
        return None
    if not url or not key:
        raise RuntimeError(
            "Set both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
            "(or SUPABASE_SECRET_KEY) in the backend .env file."
        )

    from supabase import create_client

    return SupabaseStore(
        create_client(url, key),
        supabase_url=url,
        api_key=key,
    )
