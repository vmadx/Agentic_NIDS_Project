from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
from typing import Literal
import uuid

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

from model_detection import scan_litnet_csv
from nids_rag import ask_question, stream_question, validate_question
from nids_supabase import (
    SupabaseFileSizeLimitError,
    SupabaseStorageUploadError,
    SupabaseStore,
    get_supabase_store,
)

from agents.nids_agents import diagnosis_agent, reasoning_agent, response_planning_agent
from workflow.nids_workflow import (
    Alert,
    calculate_risk,
    decide_incident,
    get_incident,
    init_db,
    list_ranked_incidents,
    replan_incident,
    revise_incident_plan,
    run_incident,
)

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(__file__).resolve().parent / ".nids_uploads"
SCAN_JOBS: dict[str, dict] = {}
SCAN_JOBS_LOCK = threading.Lock()
INCIDENT_PIPELINE_LOCK = threading.Lock()
RETENTION_STOP = threading.Event()


app = FastAPI(title="Agentic NIDS", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateAlert(BaseModel):
    alert_id: str
    timestamp: str | None = None
    src_ip: str
    dst_ip: str
    detection_label: str
    confidence: float
    features: dict = {}


class Decision(BaseModel):
    verdict: Literal["approve", "modify", "reject"]
    approved_actions: list[dict] | None = None
    note: str = ""


class ReplanRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


class AssistantQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.on_event("startup")
def startup() -> None:
    init_db()
    store = get_supabase_store()
    if store is not None:
        store.validate_schema()
        RETENTION_STOP.clear()
        threading.Thread(
            target=_retention_cleanup_loop,
            args=(store,),
            name="supabase-upload-retention",
            daemon=True,
        ).start()


@app.on_event("shutdown")
def shutdown() -> None:
    RETENTION_STOP.set()


@app.get("/api/v1/health")
def health():
    store = get_supabase_store()
    return {
        "status": "healthy",
        "simulation_mode": True,
        "storage_backend": "supabase" if store is not None else "sqlite",
        "llm_enabled": bool(os.getenv("GOOGLE_API_KEY", "").strip()),
        "rag_enabled": (
            store is not None and bool(os.getenv("GOOGLE_API_KEY", "").strip())
        ),
        "agents": [
            diagnosis_agent.name,
            reasoning_agent.name,
            response_planning_agent.name,
        ],
    }


@app.get("/api/v1/summary")
def summary():
    store = get_supabase_store()
    if store is not None:
        return store.get_summary()

    incidents = list_ranked_incidents(limit=None)
    priority_counts = {"P1": 0, "P2": 0, "P3": 0}
    detection_counts: dict[str, int] = {}
    for incident in incidents:
        priority = incident.get("priority", "P3")
        priority_counts[priority] = priority_counts.get(priority, 0) + 1
        label = incident.get("attack_type", "Unknown")
        detection_counts[label] = detection_counts.get(label, 0) + 1
    with SCAN_JOBS_LOCK:
        recent_scans = sorted(
            (dict(job) for job in SCAN_JOBS.values()),
            key=lambda job: job.get("updated_at", ""),
            reverse=True,
        )[:5]
    return {
        "alert_groups": len(incidents),
        "scan_count": len(SCAN_JOBS),
        "open_incidents": sum(
            incident.get("outcome") == "pending" for incident in incidents
        ),
        "priority_counts": priority_counts,
        "detection_counts": [
            {"label": label, "count": count}
            for label, count in sorted(
                detection_counts.items(), key=lambda item: item[1], reverse=True
            )[:10]
        ],
        "top_sources": [],
        "recent_scans": recent_scans,
    }


@app.get("/api/v1/alerts")
def list_alerts(
    priority: str | None = None,
    label: str | None = None,
    search: str | None = None,
    limit: int = Query(default=50, ge=1, le=50),
):
    store = get_supabase_store()
    if store is not None:
        records = store.search_alerts(priority, label, search, limit)
    else:
        with SCAN_JOBS_LOCK:
            records = [
                alert
                for job in SCAN_JOBS.values()
                for alert in job.get("alerts", [])
            ]
        if priority:
            target = {
                "P1": "critical",
                "P2": "high",
                "P3": "medium",
            }.get(priority.upper(), priority.casefold())
            records = [
                alert for alert in records
                if str(alert.get("sev", "")).casefold() == target
            ]
        if label:
            records = [
                alert for alert in records
                if label.casefold() in str(alert.get("label", "")).casefold()
            ]
        if search:
            target = search.casefold()
            records = [
                alert for alert in records
                if target in " ".join(
                    str(alert.get(key, ""))
                    for key in ("id", "label", "src", "dst", "incident")
                ).casefold()
            ]
        return records[:limit]

    alerts = []
    for record in records:
        timestamp = str(record.get("timestamp") or "")
        try:
            time_label = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            ).strftime("%H:%M:%S")
        except ValueError:
            time_label = timestamp[:19]
        priority_value = record.get("priority", "P3")
        alerts.append({
            "id": record.get("alert_id"),
            "time": time_label,
            "sev": "critical" if priority_value == "P1"
            else "high" if priority_value == "P2" else "medium",
            "label": record.get("detection_label", "Unknown"),
            "src": record.get("src_ip", "unknown"),
            "dst": record.get("dst_ip", "unknown"),
            "score": round(record.get("risk_score", 0)),
            "conf": round(record.get("confidence", 0) * 100, 1),
            "status": record.get("status", "awaiting approval"),
            "incident": record.get("incident_id"),
            "flows": record.get("flow_count", 1),
            "priority": priority_value,
        })
    return alerts


@app.post("/api/v1/alerts")
def create_alert(payload: CreateAlert):
    alert = Alert(
        alert_id=payload.alert_id,
        timestamp=payload.timestamp or datetime.now(timezone.utc).isoformat(),
        src_ip=payload.src_ip,
        dst_ip=payload.dst_ip,
        detection_label=payload.detection_label,
        confidence=max(0.0, min(1.0, payload.confidence / 100 if payload.confidence > 1 else payload.confidence)),
        features=payload.features,
    )
    if alert.detection_label.strip().casefold() in {"benign", "normal", "none", "0"}:
        return {"status": "no_action", "risk": calculate_risk(alert)}
    incident = run_incident(alert)
    store = get_supabase_store()
    if store is not None:
        store.save_alerts([
            store.make_alert_record(None, alert.model_dump(), incident)
        ])
    return incident


@app.get("/api/v1/incidents")
def incidents(limit: int = Query(default=50, ge=1, le=50)):
    store = get_supabase_store()
    if store is not None:
        rows = store.search_alerts(limit=limit)
        return [
            {
                "no": row.get("incident_id"),
                "title": (
                    (row.get("incident_data") or {}).get("diagnosis", {}).get("summary")
                    or row.get("detection_label", "Unknown")
                ),
                "type": row.get("detection_label", "Unknown"),
                "priority": row.get("priority", "P3"),
                "risk": row.get("risk_score", 0),
                "status": row.get("status", "awaiting approval"),
                "outcome": row.get("outcome", "pending"),
                "step": (row.get("incident_data") or {}).get(
                    "step", 10 if row.get("outcome") == "pending" else 15
                ),
                "time": row.get("timestamp") or "",
                "alert_id": row.get("alert_id"),
            }
            for row in rows
        ]

    return [
        {
            "no": item["id"],
            "title": item["attack_type"],
            "type": item["attack_type"],
            "priority": item["priority"],
            "status": item["outcome"] if item["outcome"] != "pending" else "awaiting approval",
            "outcome": item["outcome"],
            "step": 10 if item["outcome"] == "pending" else 15,
            "risk": item["risk_score"],
            "time": item["updated_at"],
        }
        for item in list_ranked_incidents(limit=limit)
    ]


@app.get("/api/v1/incidents/ranked")
def ranked_incidents():
    return list_ranked_incidents()


@app.get("/api/v1/incidents/{incident_id}")
def incident_detail(incident_id: str):
    incident = get_incident(incident_id)
    if incident is None:
        store = get_supabase_store()
        if store is not None:
            incident = store.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@app.get("/api/v1/incidents/{incident_id}/workflow")
def incident_workflow(incident_id: str):
    incident = get_incident(incident_id)
    if incident is None:
        store = get_supabase_store()
        if store is not None:
            incident = store.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {
        "incident_id": incident_id,
        "status": incident.get("status", "unknown"),
        "step": incident.get(
            "step", 10 if incident.get("outcome") == "pending" else 15
        ),
        "trace": incident.get("trace") or [],
    }


def _apply_stored_decision(incident: dict, payload: Decision) -> dict:
    outcome = "rejected" if payload.verdict == "reject" else "resolved"
    actions = (
        payload.approved_actions
        if payload.approved_actions is not None
        else incident.get("plans", [])
    )
    decision = {
        "verdict": payload.verdict,
        "approved_actions": actions,
        "note": payload.note,
    }
    trace = incident.get("trace") or []
    for item in trace:
        step = str(item.get("step"))
        if step == "10":
            item["status"] = "success"
            item["output"] = decision
        elif payload.verdict != "reject" and step in {"11", "12", "13", "15"}:
            item["status"] = "success"
            if step == "11":
                item["output"] = {
                    "state": "simulation_only",
                    "approved_actions": actions,
                    "message": "No live network action was executed.",
                }
        elif payload.verdict == "reject" and step == "15":
            item["status"] = "success"
    incident.update({
        "approval": decision,
        "outcome": outcome,
        "status": outcome,
        "step": 15,
        "trace": trace,
    })
    return incident


def _replan_stored_incident(incident: dict, prompt: str) -> dict:
    return revise_incident_plan(incident, prompt)


@app.post("/api/v1/incidents/{incident_id}/decision")
def incident_decision(incident_id: str, payload: Decision):
    store = get_supabase_store()
    incident = get_incident(incident_id)
    if incident is None and store is not None:
        incident = store.get_incident(incident_id)
        if incident is not None:
            incident = _apply_stored_decision(incident, payload)
    else:
        incident = decide_incident(
            incident_id,
            payload.verdict,
            payload.approved_actions,
            payload.note,
        )
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    if store is not None:
        store.update_incident(incident)
        store.add_audit_event(
            f"human_{payload.verdict}",
            {
                "verdict": payload.verdict,
                "approved_actions": (incident.get("approval") or {}).get(
                    "approved_actions", payload.approved_actions
                ),
                "note": payload.note,
            },
            incident_id=incident["id"],
        )
    return incident


@app.post("/api/v1/incidents/{incident_id}/replan")
def incident_replan(incident_id: str, payload: ReplanRequest):
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Enter a prompt describing how the plan should change.",
        )
    store = get_supabase_store()
    incident = get_incident(incident_id)
    if incident is None and store is not None:
        incident = store.get_incident(incident_id)
        if incident is not None:
            incident = _replan_stored_incident(incident, payload.prompt)
    else:
        incident = replan_incident(incident_id, payload.prompt)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    if store is not None:
        store.update_incident(incident)
        store.add_audit_event(
            "plan_revised",
            {"prompt": payload.prompt},
            incident_id=incident["id"],
        )
    return incident


def _update_scan_job(job_id: str, persist: bool = False, **updates) -> None:
    with SCAN_JOBS_LOCK:
        if job_id in SCAN_JOBS:
            SCAN_JOBS[job_id].update(updates)
            job = dict(SCAN_JOBS[job_id])
        else:
            return
    store = get_supabase_store()
    if persist and store is not None:
        store.update_scan(job_id, job)


def _scan_job_snapshot(job_id: str) -> dict | None:
    with SCAN_JOBS_LOCK:
        job = SCAN_JOBS.get(job_id)
        return dict(job) if job is not None else None


def _safe_upload_error(exc: Exception, store: SupabaseStore) -> str:
    detail = " ".join(str(exc).split())
    for secret in (store.api_key, store.supabase_url):
        if secret:
            detail = detail.replace(secret, "[redacted]")
    return detail[:240] or type(exc).__name__


def _retention_cleanup_loop(store: SupabaseStore) -> None:
    while not RETENTION_STOP.is_set():
        try:
            deleted = store.delete_expired_raw_uploads()
            if deleted:
                logger.info("Deleted %s expired raw CSV uploads from Supabase Storage", deleted)
        except Exception:
            logger.exception("Supabase raw-upload retention cleanup failed")
        RETENTION_STOP.wait(3600)


def _group_threats(threats: list[dict]) -> list[dict]:
    grouped = {}
    for threat in threats:
        key = (
            threat["detection_label"],
            threat["src_ip"],
            threat["dst_ip"],
        )
        group = grouped.get(key)
        if group is None:
            group = {**threat, "flow_count": 0}
            grouped[key] = group
        group["flow_count"] += 1
        if threat["confidence"] > group["confidence"]:
            group["confidence"] = threat["confidence"]
    return list(grouped.values())


def _run_scan_job(job_id: str, csv_path: Path) -> None:
    try:
        store = get_supabase_store()
        _update_scan_job(
            job_id,
            persist=True,
            status="processing",
            stage="detection",
            message="Running the HALCCon checkpoint over every flow.",
        )

        def update_detection_progress(rows_scanned: int) -> None:
            job = _scan_job_snapshot(job_id)
            total_rows = job["total_rows"]
            progress = 5 + int(65 * rows_scanned / max(total_rows, 1))
            _update_scan_job(
                job_id,
                persist=True,
                progress=min(progress, 70),
                rows_scanned=rows_scanned,
            )

        detection = scan_litnet_csv(
            csv_path,
            update_detection_progress,
            total_rows=_scan_job_snapshot(job_id)["total_rows"],
        )
        metrics = detection["metrics"]
        threats = detection["threats"]
        alert_groups = _group_threats(threats)
        metrics["incident_groups"] = len(alert_groups)
        metrics["alerts_created"] = len(alert_groups)
        metrics["priority_counts"] = {"P1": 0, "P2": 0, "P3": 0}
        _update_scan_job(
            job_id,
            stage="agents",
            progress=70 if threats else 100,
            message=(
                f"Detection complete. Starting the incident workflow for "
                f"{len(alert_groups):,} unique alert groups."
            ),
            rows_scanned=metrics["rows_analyzed"],
            metrics=metrics,
            agent_total=len(alert_groups),
            agent_processed=0,
            status="processing" if alert_groups else "complete",
        )

        alert_rows = []
        pending_supabase_alerts = []
        for index, threat in enumerate(alert_groups, start=1):
            alert_id = f"UP-{job_id[:8]}-{index:09d}"
            timestamp = threat["timestamp"] or datetime.now(timezone.utc).isoformat()
            threat["timestamp"] = timestamp
            with INCIDENT_PIPELINE_LOCK:
                incident = run_incident(Alert(
                    alert_id=alert_id,
                    timestamp=timestamp,
                    src_ip=threat["src_ip"],
                    dst_ip=threat["dst_ip"],
                    detection_label=threat["detection_label"],
                    confidence=threat["confidence"],
                    features={"flow_count": threat["flow_count"]},
                ))
            if store is not None:
                pending_supabase_alerts.append(
                    store.make_alert_record(job_id, threat, incident)
                )
            triage = incident["triage"]
            priority = triage["priority"]
            metrics["priority_counts"][priority] += 1
            try:
                time_label = datetime.fromisoformat(
                    timestamp.replace("Z", "+00:00")
                ).strftime("%H:%M:%S")
            except ValueError:
                time_label = timestamp[:19]
            alert_rows.append({
                "id": alert_id,
                "time": time_label,
                "sev": "critical" if priority == "P1"
                else "high" if priority == "P2" else "medium",
                "label": threat["detection_label"],
                "src": threat["src_ip"],
                "dst": threat["dst_ip"],
                "score": round(triage["risk_score"]),
                "conf": round(threat["confidence"] * 100, 1),
                "status": "awaiting approval",
                "incident": incident["id"],
                "flows": threat["flow_count"],
            })

            if index % 25 == 0 or index == len(alert_groups):
                progress = 70 + int(29 * index / len(alert_groups))
                should_persist = index % 100 == 0 or index == len(alert_groups)
                if store is not None and (
                    len(pending_supabase_alerts) >= 100
                    or index == len(alert_groups)
                ):
                    store.save_alerts(pending_supabase_alerts)
                    pending_supabase_alerts.clear()
                _update_scan_job(
                    job_id,
                    persist=should_persist,
                    progress=progress,
                    agent_processed=index,
                    metrics={**metrics, "priority_counts": dict(metrics["priority_counts"])},
                    alerts=alert_rows[:250],
                )

        ranked_alerts = sorted(
            alert_rows,
            key=lambda alert: (alert["score"], alert["conf"]),
            reverse=True,
        )[:250]
        _update_scan_job(
            job_id,
            status="complete",
            stage="complete",
            progress=100,
            message="Detection and agent triage are complete.",
            metrics=metrics,
            agent_processed=len(alert_groups),
            alerts=ranked_alerts,
            persist=True,
        )
    except Exception as exc:
        logger.exception("Scan job %s failed", job_id)
        failure = {
            "status": "failed",
            "stage": "failed",
            "message": "The scan did not complete.",
            "error": str(exc),
        }
        _update_scan_job(job_id, **failure)
        store = get_supabase_store()
        if store is not None:
            try:
                store.update_scan(job_id, failure)
            except Exception:
                logger.exception("Could not persist failed scan job %s", job_id)
    finally:
        csv_path.unlink(missing_ok=True)


@app.post("/api/v1/uploads/analyze")
async def analyze_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.casefold().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV document")

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex
        csv_path = UPLOAD_DIR / f"{job_id}.csv"
        with csv_path.open("wb") as saved_file:
            while chunk := await file.read(1024 * 1024):
                saved_file.write(chunk)
    finally:
        await file.close()

    with csv_path.open("rb") as uploaded_file:
        total_rows = max(sum(1 for _ in uploaded_file) - 1, 0)
    if total_rows == 0:
        csv_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded CSV contains no data rows")

    job = {
        "job_id": job_id,
        "filename": Path(filename.replace("\\", "/")).name,
        "status": "queued",
        "stage": "queued",
        "message": "Upload received. Waiting for the detection model.",
        "progress": 0,
        "rows_scanned": 0,
        "total_rows": total_rows,
        "agent_processed": 0,
        "agent_total": 0,
        "metrics": None,
        "alerts": [],
        "error": None,
    }
    store = get_supabase_store()
    if store is not None:
        object_path = None
        storage_warning = None
        try:
            try:
                object_path = store.upload_raw_csv(
                    csv_path, job_id, job["filename"]
                )
            except (SupabaseFileSizeLimitError, SupabaseStorageUploadError) as exc:
                storage_warning = str(exc)
                logger.warning(
                    "Continuing scan %s without storing its raw CSV: %s",
                    job_id,
                    storage_warning,
                )
            job["raw_file_stored"] = object_path is not None
            job["storage_warning"] = storage_warning
            if storage_warning:
                job["message"] = (
                    f"{storage_warning} The file will be scanned locally; "
                    "scan results and threat details will be saved in Supabase."
                )
            store.create_scan(job, object_path)
        except Exception as exc:
            logger.exception("Could not persist uploaded scan %s in Supabase", job_id)
            if object_path is not None:
                try:
                    store.delete_raw_csv(object_path)
                except Exception:
                    logger.exception("Could not remove incomplete upload %s", job_id)
            csv_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=503,
                detail=(
                    "Could not save the upload to Supabase: "
                    f"{type(exc).__name__}: {_safe_upload_error(exc, store)}"
                ),
            ) from exc

    with SCAN_JOBS_LOCK:
        SCAN_JOBS[job_id] = job
    background_tasks.add_task(_run_scan_job, job_id, csv_path)
    return {
        "job_id": job_id,
        "status": "queued",
        "total_rows": total_rows,
        "raw_file_stored": job.get("raw_file_stored"),
        "storage_warning": job.get("storage_warning"),
        "message": job["message"],
    }


@app.get("/api/v1/uploads/{job_id}")
def upload_scan_status(job_id: str):
    job = _scan_job_snapshot(job_id)
    if job is None:
        store = get_supabase_store()
        persisted = store.get_scan(job_id) if store is not None else None
        if persisted is not None:
            job = {
                key: persisted.get(key)
                for key in (
                    "job_id", "filename", "status", "stage", "message", "progress",
                    "rows_scanned", "total_rows", "agent_processed", "agent_total",
                    "metrics", "error",
                )
            }
            job["alerts"] = store.get_scan_alerts(job_id)
            job["raw_file_stored"] = bool(persisted.get("raw_object_path"))
            if not job["raw_file_stored"]:
                job["storage_warning"] = (
                    "The raw CSV is not available in Supabase; scan results remain stored."
                    if persisted.get("raw_deleted_at")
                    else "The raw CSV was not stored in Supabase; scan results remain stored."
                )
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found")
    return job


@app.post("/api/v1/assistant/query")
def assistant_query(payload: AssistantQuestion):
    store = get_supabase_store()
    try:
        return ask_question(payload.question, store)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/assistant/stream")
async def assistant_stream(payload: AssistantQuestion):
    store = get_supabase_store()
    try:
        validate_question(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def events():
        try:
            async for event in stream_question(payload.question, store):
                yield f"data: {json.dumps(event, ensure_ascii=True)}\n\n"
        except (ValueError, RuntimeError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=True)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )