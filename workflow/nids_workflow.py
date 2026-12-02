from __future__ import annotations

import json
import hashlib
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, Field


DB_PATH = Path(__file__).resolve().parents[1] / "incidents.db"


@contextmanager
def _db_connection() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


class Alert(BaseModel):
    alert_id: str
    timestamp: str
    src_ip: str
    dst_ip: str
    detection_label: str
    confidence: float = Field(ge=0, le=1)
    features: dict = Field(default_factory=dict)


class ResponseOption(BaseModel):
    action: Literal["block_ip", "isolate_host", "rate_limit", "update_fw_rule", "monitor_only"]
    target: str
    rationale: str
    impact: str
    effort: str
    effectiveness: float = Field(ge=0, le=1)


SEVERITY = {
    "BENIGN": 0.05, "PortScan": 0.45, "SSH-Patator": 0.65, "FTP-Patator": 0.65,
    "Web Attack": 0.75, "Infiltration": 0.90, "Bot": 0.70,
    "DoS": 0.80, "DDoS": 0.95, "Heartbleed": 0.95,
}

LITNET_SEVERITY = {
    "http_f": 0.80,
    "icmp_f": 0.80,
    "icmp_smf": 0.95,
    "smtp_b": 0.70,
    "tcp_land": 0.80,
    "tcp_red_w": 0.90,
    "tcp_syn_f": 0.95,
    "tcp_udp_win_p": 0.45,
    "tcp_w32_w": 0.90,
    "udp_0": 0.80,
    "udp_f": 0.95,
    "udp_reaper_w": 0.90,
}


MITRE = {
    "PortScan": ("T1046", "Reconnaissance"),
    "DDoS": ("T1498", "Network Denial of Service"),
    "DoS": ("T1499", "Endpoint Denial of Service"),
    "SSH-Patator": ("T1110", "Brute Force"),
    "FTP-Patator": ("T1110", "Brute Force"),
    "Web Attack": ("T1190", "Exploit Public-Facing Application"),
    "Infiltration": ("T1105", "Ingress Tool Transfer"),
    "Bot": ("T1071", "Application Layer Protocol"),
}

ASSETS = {
    "192.168.10.50": {"criticality": 1.0, "role": "web_server", "protected": True},
    "192.168.10.51": {"criticality": 0.9, "role": "application_server", "protected": False},
    "192.168.10.19": {"criticality": 0.8, "role": "ubuntu_server", "protected": False},
    "192.168.10.3": {"criticality": 1.0, "role": "dns_dc", "protected": True},
    "192.168.10.8": {"criticality": 0.6, "role": "workstation", "protected": False},
    "192.168.10.14": {"criticality": 0.6, "role": "workstation", "protected": False},
}


def init_db() -> None:
    with _db_connection() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS incidents (
            id TEXT PRIMARY KEY, alert_id TEXT UNIQUE, alert_json TEXT, diagnosis_json TEXT,
            reasoning_json TEXT, triage_json TEXT, plan_json TEXT, approval_json TEXT,
            execution_json TEXT, verification_json TEXT, trace_json TEXT,
            outcome TEXT, retries INTEGER DEFAULT 0, updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, action TEXT,
            details_json TEXT, created_at TEXT
        );
        """)


def severity(label: str) -> float:
    normalized_label = label.strip().casefold()
    if normalized_label in {"benign", "normal", "none", "0"}:
        return 0.05
    if normalized_label in LITNET_SEVERITY:
        return LITNET_SEVERITY[normalized_label]
    if label in SEVERITY:
        return SEVERITY[label]
    for prefix, value in SEVERITY.items():
        if prefix != "BENIGN" and label.startswith(prefix):
            return value
    if "Attack" in label or "Attack -" in label:
        return 0.75
    return 0.50


def calculate_risk(alert: Alert) -> dict:
    """
    Explainable 0-100 risk score:
    30% severity, 25% asset criticality, 20% estimated impact,
    15% threat-intelligence match, 10% detector confidence.
    """
    label = alert.detection_label
    asset = ASSETS.get(alert.dst_ip, {"criticality": 0.5})
    severity_score = severity(label)
    confidence = max(0.0, min(1.0, alert.confidence))
    asset_score = asset["criticality"]
    impact_score = min(1.0, severity_score * (0.65 + 0.35 * asset_score))
    ti_match = 1.0 if alert.src_ip == "172.16.0.1" else 0.0

    score = round(100 * (
        0.30 * severity_score + 0.25 * asset_score + 0.20 * impact_score
        + 0.15 * ti_match + 0.10 * confidence
    ), 1)
    priority = "P1" if score >= 75 else "P2" if score >= 45 else "P3"
    components = {
        "severity": round(severity_score * 100, 1),
        "asset_criticality": round(asset_score * 100, 1),
        "impact": round(impact_score * 100, 1),
        "threat_intel": round(ti_match * 100, 1),
        "model_confidence": round(confidence * 100, 1),
    }
    return {"risk_score": score, "priority": priority, "components": components}


def diagnosis(alert: Alert) -> dict:
    asset = ASSETS.get(alert.dst_ip, {"criticality": 0.5, "role": "unknown", "protected": False})
    flow_count = alert.features.get("flow_count", 1)
    observed = (
        f"{flow_count} {alert.detection_label} flows observed"
        if isinstance(flow_count, int) and flow_count > 1
        else f"{alert.detection_label} activity observed"
    )
    return {
        "summary": f"{observed} from {alert.src_ip} targeting "
                   f"{alert.dst_ip}",
        "asset": asset,
        "timeline": ["Alert emitted", "Source/destination correlation complete", "Asset context resolved"],
        "correlations": {"source_repeated": alert.src_ip == "172.16.0.1",
                         "protected_asset": asset.get("protected", False)},
    }


def retrieve_context(label: str) -> list[dict]:
    technique, name = ("uncertain", "No exact match")
    for prefix, mapping in MITRE.items():
        if label.startswith(prefix) or prefix in label:
            technique, name = mapping
            break
    return [{"source": "local-mitre", "technique": technique, "name": name,
             "guidance": "Validate the affected service and use proportionate containment."}]


def reasoning(alert: Alert, diag: dict) -> dict:
    evidence = retrieve_context(alert.detection_label)
    attack_type = alert.detection_label
    confidence = min(0.99, max(0.35, alert.confidence))
    return {
        "attack_type": attack_type,
        "confidence": confidence,
        "hypotheses": [
            {"text": f"The source may be conducting {attack_type} against the destination.",
             "confidence": confidence},
            {"text": "Benign or misclassified traffic remains possible; verify service and flow history.",
             "confidence": 1 - confidence},
        ],
        "evidence": evidence,
        "intent": "Disrupt availability or discover exposed services" if "DoS" in attack_type or "Port" in attack_type
                  else "Gain unauthorized access or access sensitive data",
    }


def plans(alert: Alert, risk: dict) -> list[dict]:
    if alert.src_ip in {"205.174.165.80", "192.168.10.3", "192.168.10.50"}:
        return [{"action": "monitor_only", "target": alert.src_ip,
                 "rationale": "Protected infrastructure: no direct containment.",
                 "impact": "low", "effort": "low", "effectiveness": 0.5}]
    options = [
        {"action": "block_ip", "target": alert.src_ip,
         "rationale": "Contain repeated malicious traffic at the network edge.",
         "impact": "medium", "effort": "low", "effectiveness": 0.88},
        {"action": "rate_limit", "target": alert.dst_ip,
         "rationale": "Preserve service while limiting malicious volume.",
         "impact": "low", "effort": "low", "effectiveness": 0.72},
        {"action": "monitor_only", "target": alert.src_ip,
         "rationale": "Low-risk observation when uncertainty remains.",
         "impact": "none", "effort": "low", "effectiveness": 0.45},
    ]
    if risk["priority"] == "P1":
        return options
    return options[1:]


def trace_for(alert: Alert, triage: dict, plan: list[dict], start_step: int = 1) -> list[dict]:
    names = [
        "Network sources", "Monitoring", "Detection", "Suspicious?", "Diagnosis",
        "Reasoning", "Knowledge retrieval", "Triage", "Response planning",
        "Human approval", "Response execution", "Verification", "Success?",
        "Adapt & escalate", "Audit & storage",
    ]
    trace = []
    for i, name in enumerate(names, 1):
        status = "success" if i <= 9 else "waiting" if i == 10 else "pending"
        if i == 8:
            output = triage
        elif i == 9:
            output = {"plans": plan}
        elif i == 10:
            status = "waiting"
            output = {
                "state": "awaiting approval",
                "queue": "human_approval",
            }
        elif i == 11:
            output = {
                "state": "waiting_for_approval",
                "queue": "execution",
                "waiting_for": "human_approval",
                "requires_approval": True,
            }
        else:
            output = {"incident": alert.alert_id} if i >= 11 else {
                "detection": alert.detection_label, "confidence": alert.confidence}
        trace.append({"step": i, "name": name, "status": status, "output": output,
                      "latency_ms": 20 + i * 7})
    return trace


def run_incident(alert: Alert) -> dict:
    init_db()
    digest = hashlib.sha256(alert.alert_id.encode("utf-8")).hexdigest()[:12].upper()
    incident_id = f"#INC-{digest}"
    diag = diagnosis(alert)
    reason = reasoning(alert, diag)
    triage = calculate_risk(alert)
    plan = plans(alert, triage)
    trace = trace_for(alert, triage, plan)
    record = {
        "id": incident_id, "alert_id": alert.alert_id, "status": "awaiting approval",
        "step": 10, "diagnosis": diag, "reasoning": reason, "triage": triage,
        "plans": plan, "trace": trace, "outcome": "pending",
        "approval": None, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with _db_connection() as db:
        db.execute("""
        INSERT INTO incidents (
            id, alert_id, alert_json, diagnosis_json, reasoning_json, triage_json,
            plan_json, approval_json, execution_json, verification_json, trace_json,
            outcome, retries, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)
        ON CONFLICT(id) DO UPDATE SET
            alert_id=excluded.alert_id,
            diagnosis_json=excluded.diagnosis_json, reasoning_json=excluded.reasoning_json,
            triage_json=excluded.triage_json, plan_json=excluded.plan_json,
            trace_json=excluded.trace_json, approval_json=NULL, outcome='pending',
            retries=0, updated_at=excluded.updated_at
        """, (
            incident_id, alert.alert_id, json.dumps(alert.model_dump()),
            json.dumps(diag), json.dumps(reason), json.dumps(triage),
            json.dumps(plan), None, None, None, json.dumps(trace),
            record["updated_at"],
        ))
        db.execute("INSERT INTO audit_log (incident_id, action, details_json, created_at) VALUES (?, ?, ?, ?)",
                   (incident_id, "incident_created", json.dumps(triage), record["updated_at"]))
    return record


def get_incident(incident_id: str) -> dict | None:
    init_db()
    with _db_connection() as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT * FROM incidents WHERE id=? OR alert_id=? ORDER BY updated_at DESC LIMIT 1",
            (incident_id, incident_id),
        ).fetchone()
        if not row:
            return None
        triage = json.loads(row["triage_json"] or "{}")
        outcome = row["outcome"]
        if outcome == "pending":
            status, step = "awaiting approval", 10
        elif outcome == "rejected":
            status, step = "rejected", 15
        else:
            status, step = outcome, 15
        return {
            "id": row["id"], "alert_id": row["alert_id"], "status": status,
            "alert": json.loads(row["alert_json"] or "{}"),
            "step": step, "diagnosis": json.loads(row["diagnosis_json"] or "{}"),
            "reasoning": json.loads(row["reasoning_json"] or "{}"),
            "triage": triage, "plans": json.loads(row["plan_json"] or "[]"),
            "trace": json.loads(row["trace_json"] or "[]"),
            "outcome": row["outcome"], "approval": json.loads(row["approval_json"] or "null"),
            "updated_at": row["updated_at"],
        }


def list_ranked_incidents(limit: int | None = None) -> list[dict]:
    init_db()
    with _db_connection() as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT id, alert_json, diagnosis_json, reasoning_json, triage_json, "
            "outcome, updated_at FROM incidents ORDER BY updated_at DESC"
        ).fetchall()
    incidents = []
    for row in rows:
        triage = json.loads(row["triage_json"] or "{}")
        reasoning = json.loads(row["reasoning_json"] or "{}")
        incidents.append({
            "id": row["id"],
            "attack_type": reasoning.get("attack_type", "Unknown"),
            "risk_score": triage.get("risk_score", 0),
            "priority": triage.get("priority", "P3"),
            "outcome": row["outcome"],
            "updated_at": row["updated_at"],
        })
    incidents.sort(
        key=lambda item: (
            {"P1": 0, "P2": 1, "P3": 2}.get(item["priority"], 3),
            -item["risk_score"],
        )
    )
    return incidents if limit is None else incidents[:limit]


def decide_incident(incident_id: str, verdict: Literal["approve", "modify", "reject"], actions: list[dict] | None = None,
                   note: str = "") -> dict | None:
    incident = get_incident(incident_id)
    if incident is None:
        return None
    if verdict == "reject":
        outcome, step, status = "rejected", 15, "rejected"
    else:
        outcome, step, status = "resolved", 15, "resolved"
    decision = {"verdict": verdict, "approved_actions": incident["plans"] if actions is None else actions,
               "note": note}
    trace = incident["trace"]
    for item in trace:
        if item["step"] == 10:
            item["status"] = "success"
            item["output"] = decision
        elif verdict != "reject" and item["step"] in (11, 12, 13, 15):
            item["status"] = "success"
            if item["step"] == 11:
                item["output"] = {
                    "state": "simulation_only",
                    "approved_actions": decision["approved_actions"],
                    "message": "No live network action was executed.",
                }
        elif verdict == "reject" and item["step"] == 15:
            item["status"] = "success"

    with _db_connection() as db:
        db.execute(
            "UPDATE incidents SET approval_json=?, outcome=?, trace_json=?, updated_at=? WHERE id=?",
            (json.dumps(decision), outcome, json.dumps(trace),
             time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), incident["id"]),
        )
        db.execute("INSERT INTO audit_log (incident_id, action, details_json, created_at) VALUES (?, ?, ?, ?)",
                   (incident["id"], f"human_{verdict}", json.dumps(decision),
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    incident.update({"approval": decision, "outcome": outcome, "status": status, "step": step, "trace": trace})
    return incident


def revise_incident_plan(incident: dict, prompt: str) -> dict:
    prompt_lower = prompt.lower().strip()
    if not prompt_lower:
        raise ValueError("Enter a prompt describing how the plan should change.")

    plans_before = incident.get("plans") or []
    alert = incident.get("alert") or {}
    source_ip = alert.get("src_ip") or "source"
    destination_ip = alert.get("dst_ip") or "destination"
    revised = []

    if "less disruptive" in prompt_lower or "reversible" in prompt_lower:
        for plan in plans_before:
            revised_plan = dict(plan)
            revised_plan.update({
                "action": "monitor_only",
                "rationale": "Analyst requested a less disruptive, reversible response.",
                "impact": "none",
                "effectiveness": min(
                    float(revised_plan.get("effectiveness", 0.5)), 0.55
                ),
            })
            revised.append(revised_plan)
    elif "rate limit" in prompt_lower:
        for plan in plans_before:
            revised_plan = dict(plan)
            revised_plan.update({
                "action": "rate_limit",
                "rationale": "Analyst requested traffic rate limiting.",
                "impact": "low",
            })
            revised.append(revised_plan)
    elif "block" in prompt_lower:
        for plan in plans_before:
            revised_plan = dict(plan)
            revised_plan.update({
                "action": "block_ip",
                "target": source_ip,
                "rationale": "Analyst requested source-IP containment.",
                "impact": "medium",
            })
            revised.append(revised_plan)
    else:
        alternatives = [
            {
                "action": "update_fw_rule",
                "target": destination_ip,
                "rationale": "Apply a narrowly scoped firewall rule after validating the affected service.",
                "impact": "low",
                "effort": "medium",
                "effectiveness": 0.68,
            },
            {
                "action": "block_ip",
                "target": source_ip,
                "rationale": "Contain the suspected source at the network edge after analyst review.",
                "impact": "medium",
                "effort": "low",
                "effectiveness": 0.82,
            },
            {
                "action": "isolate_host",
                "target": destination_ip,
                "rationale": "Use host isolation only if investigation confirms active compromise.",
                "impact": "high",
                "effort": "medium",
                "effectiveness": 0.85,
            },
            {
                "action": "rate_limit",
                "target": destination_ip,
                "rationale": "Limit suspicious traffic while preserving service availability.",
                "impact": "low",
                "effort": "low",
                "effectiveness": 0.72,
            },
            {
                "action": "monitor_only",
                "target": source_ip,
                "rationale": "Continue observation when evidence does not justify containment.",
                "impact": "none",
                "effort": "low",
                "effectiveness": 0.45,
            },
        ]
        existing_actions = {
            plan.get("action") for plan in plans_before if plan.get("action")
        }
        revised = [
            plan for plan in alternatives
            if plan["action"] not in existing_actions
        ][:max(2, min(3, len(plans_before) or 2))]

    trace = incident.get("trace") or []
    for item in trace:
        step = int(item.get("step", 0))
        if step == 9:
            item["status"] = "success"
            item["output"] = {
                "plans": revised,
                "analyst_prompt": prompt.strip(),
                "queue": "planning_complete",
            }
        elif step == 10:
            item["status"] = "waiting"
            item["output"] = {
                "state": "awaiting approval",
                "queue": "human_approval",
            }
        elif step == 11:
            item["status"] = "pending"
            item["output"] = {
                "state": "waiting_for_approval",
                "queue": "execution",
                "waiting_for": "human_approval",
                "requires_approval": True,
            }
        elif step > 11:
            item["status"] = "pending"

    incident.update({
        "plans": revised,
        "trace": trace,
        "status": "awaiting approval",
        "step": 10,
        "approval": None,
        "outcome": "pending",
    })
    return incident


def replan_incident(incident_id: str, prompt: str) -> dict | None:
    incident = get_incident(incident_id)
    if incident is None:
        return None

    incident = revise_incident_plan(incident, prompt)
    updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _db_connection() as db:
        db.execute(
            "UPDATE incidents SET plan_json=?, approval_json=NULL, trace_json=?, "
            "outcome='pending', updated_at=? WHERE id=?",
            (
                json.dumps(incident["plans"]),
                json.dumps(incident["trace"]),
                updated_at,
                incident["id"],
            ),
        )
        db.execute(
            "INSERT INTO audit_log (incident_id, action, details_json, created_at) "
            "VALUES (?, ?, ?, ?)",
            (incident["id"], "plan_revised", json.dumps({"prompt": prompt}),
             updated_at),
        )
    incident["updated_at"] = updated_at
    return incident
