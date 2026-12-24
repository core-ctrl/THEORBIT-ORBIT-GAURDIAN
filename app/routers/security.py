from fastapi import APIRouter
from typing import List, Dict, Any
from app.schemas.models import (
    SecurityInspectRequest, 
    SecurityInspectResponse,
    DsnProjectScanRequest,
    ScaScanRequest
)
from app.core.security_engine import GuardianSecurityEngine
from app.core.alert_engine import AlertDispatcher

router = APIRouter(prefix="/api/v1/guardian/security", tags=["security"])


@router.post(
    "/inspect",
    response_model=SecurityInspectResponse,
    summary="Inspect HTTP Request for Security Threats",
    description="Analyzes incoming request telemetry for cybersecurity threats: Localhost Spoofing & Header Tampering (X-Forwarded-For injection), High-Volume Burst Flood / DoS Attacks, SQL Injection & Command Injection, Path Traversal. Generates Red/Green source code highlights, actionable killswitches (EM OFF CHEYALI), code patches (EM FIX CHEYALI), and dispatches instant alerts."
)
async def inspect_security(req: SecurityInspectRequest):
    return await GuardianSecurityEngine.inspect(req)


@router.get(
    "/alerts",
    response_model=List[Dict[str, Any]],
    summary="Get Recent Security Alerts",
    description="Returns the most recent security incident alerts and email dispatch logs. Alerts are stored in an in-memory ring buffer (last 50 alerts)."
)
async def get_alerts(limit: int = 20):
    return AlertDispatcher.get_recent_alerts(limit=limit)


@router.post(
    "/alerts/test",
    summary="Trigger Test Security Alert",
    description="Triggers a simulated CRITICAL security alert to verify that in-app banner and email notification dispatch are working correctly."
)
async def trigger_test_alert():
    return AlertDispatcher.dispatch_alert(
        threat_level="CRITICAL",
        title="Test Alert: Localhost Header Spoofing Simulated",
        message="Simulated attacker injected X-Forwarded-For: 127.0.0.1 to attempt administrative bypass.",
        attacker_ip="192.168.1.155",
        targeted_endpoint="/api/v1/internal/admin",
        mitigation_steps=[
            "EM OFF CHEYALI: Disable direct trust of unverified X-Forwarded-For headers",
            "EM FIX CHEYALI: Add cryptographic HMAC signature verification to all internal endpoints",
        ],
    )


@router.post(
    "/clear",
    summary="Clear Security Alert Log",
    description="Clears the in-memory security alert ring buffer. Returns the count of alerts that were cleared."
)
async def clear_alerts():
    cleared_count = AlertDispatcher.clear_alerts()
    return {"message": "Alert log cleared successfully.", "cleared_count": cleared_count}


@router.post(
    "/dsn-scan",
    summary="DSN Onboarding Complete DevSecOps Audit",
    description="Triggered as soon as an application configures its Orbit DSN. Executes SAST (Sonar/Semgrep), SCA (Trivy), and DAST baseline posture checks, returning security score, grade, and action items."
)
async def run_dsn_project_scan(req: DsnProjectScanRequest):
    from app.core.project_scanner import project_security_scanner
    return project_security_scanner.execute_dsn_audit(
        project_id=req.project_id,
        dsn=req.dsn,
        source_files=req.source_files,
        manifest_content=req.manifest_content,
        manifest_type=req.manifest_type,
        endpoint_url=req.endpoint_url
    )


@router.post(
    "/sca-scan",
    summary="Software Composition Analysis (Trivy-style SCA)",
    description="Scans package.json or requirements.txt for known public CVEs and suggests automated version upgrades."
)
async def run_sca_scan(req: ScaScanRequest):
    from app.guardian_engine.sca_engine import sca_engine
    findings = sca_engine.scan_manifest(req.manifest_content, req.manifest_type or "package.json")
    return {
        "manifest_type": req.manifest_type,
        "vulnerabilities_found": len(findings),
        "clean": len(findings) == 0,
        "findings": findings
    }

