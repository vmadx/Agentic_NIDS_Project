from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
from typing import Literal
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model_detection import scan_litnet_csv

from agents.nids_agents import diagnosis_agent, reasoning_agent, response_planning_agent
from workflow.nids_workflow import (
    Alert,
    calculate_risk,
    decide_incident,
    get_incident,
    init_db,
    list_ranked_incidents,
    replan_incident,
    run_incident,
)

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(__file__).resolve().parent / ".nids_uploads"
SCAN_JOBS: dict[str, dict] = {}
SCAN_JOBS_LOCK = threading.Lock()
INCIDENT_PIPELINE_LOCK = threading.Lock()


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
    prompt: str


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "simulation_mode": True,
        "agents": [
            diagnosis_agent.name,
            reasoning_agent.name,
            response_planning_agent.name,
        ],
    }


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
    return run_incident(alert)


@app.get("/api/v1/incidents")
def incidents():
    return [
        {
            "id": item["id"],
            "title": item["attack_type"],
            "priority": item["priority"],
            "status": item["outcome"] if item["outcome"] != "pending" else "awaiting approval",
            "step": 10 if item["outcome"] == "pending" else 15,
            "risk": item["risk_score"],
        }
        for item in list_ranked_incidents()
    ]


@app.get("/api/v1/incidents/ranked")
def ranked_incidents():
    return list_ranked_incidents()


@app.get("/api/v1/incidents/{incident_id}")
def incident_detail(incident_id: str):
    incident = get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@app.get("/api/v1/incidents/{incident_id}/workflow")
def incident_workflow(incident_id: str):
    incident = get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"incident_id": incident_id, "status": incident["status"], "step": incident["step"],
            "trace": incident["trace"]}


@app.post("/api/v1/incidents/{incident_id}/decision")
def incident_decision(incident_id: str, payload: Decision):
    incident = decide_incident(incident_id, payload.verdict, payload.approved_actions, payload.note)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@app.post("/api/v1/incidents/{incident_id}/replan")
def incident_replan(incident_id: str, payload: ReplanRequest):
    incident = replan_incident(incident_id, payload.prompt)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


def _update_scan_job(job_id: str, **updates) -> None:
    with SCAN_JOBS_LOCK:
        if job_id in SCAN_JOBS:
            SCAN_JOBS[job_id].update(updates)


def _scan_job_snapshot(job_id: str) -> dict | None:
    with SCAN_JOBS_LOCK:
        job = SCAN_JOBS.get(job_id)
        return dict(job) if job is not None else None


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
        _update_scan_job(
            job_id,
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
        for index, threat in enumerate(alert_groups, start=1):
            alert_id = f"UP-{job_id[:8]}-{index:09d}"
            timestamp = threat["timestamp"] or datetime.now(timezone.utc).isoformat()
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
                _update_scan_job(
                    job_id,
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
        )
    except Exception as exc:
        logger.exception("Scan job %s failed", job_id)
        _update_scan_job(
            job_id,
            status="failed",
            stage="failed",
            message="The scan did not complete.",
            error=str(exc),
        )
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

    with SCAN_JOBS_LOCK:
        SCAN_JOBS[job_id] = {
            "job_id": job_id,
            "filename": Path(filename).name,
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
    background_tasks.add_task(_run_scan_job, job_id, csv_path)
    return {"job_id": job_id, "status": "queued", "total_rows": total_rows}


@app.get("/api/v1/uploads/{job_id}")
def upload_scan_status(job_id: str):
    job = _scan_job_snapshot(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found")
    return job