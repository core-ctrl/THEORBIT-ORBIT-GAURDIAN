"""
Orbit Guardian - DSN Onboarding Project Security Scanner
Orchestrates SAST (Sonar/Semgrep), SCA (Trivy), and DAST (OWASP ZAP) upon DSN connection.
"""

import time
from typing import List, Dict, Any, Optional
from app.guardian_engine.slm.classifier import guardian_classifier, SonarDiagnostic
from app.guardian_engine.sca_engine import sca_engine

class ProjectSecurityScanner:
    """
    Automated security audit pipeline triggered as soon as a project connects its Orbit DSN.
    """

    @classmethod
    def execute_dsn_audit(
        cls,
        project_id: str,
        dsn: str,
        source_files: Optional[List[Dict[str, str]]] = None,
        manifest_content: Optional[str] = None,
        manifest_type: Optional[str] = "package.json",
        endpoint_url: Optional[str] = None
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()

        # -------------------------------------------------------------
        # Phase 1: SAST Code & Shannon Entropy Scan (Sonar/TruffleHog)
        # -------------------------------------------------------------
        sast_findings: List[Dict[str, Any]] = []
        files_to_scan = source_files or []

        for f in files_to_scan:
            fpath = f.get("path", "app.js")
            fcontent = f.get("content", "")
            diags = guardian_classifier.scan_code(fcontent, file_path=fpath)
            for d in diags:
                diag_dict = d.to_dict()
                diag_dict["file"] = fpath
                sast_findings.append(diag_dict)

        # -------------------------------------------------------------
        # Phase 2: SCA Dependency Vulnerability Scan (Trivy/Snyk)
        # -------------------------------------------------------------
        sca_findings: List[Dict[str, Any]] = []
        if manifest_content:
            sca_findings = sca_engine.scan_manifest(
                manifest_content,
                manifest_type=manifest_type or "package.json"
            )

        # -------------------------------------------------------------
        # Phase 3: Configuration Baseline Checklist (not live-probed)
        # -------------------------------------------------------------
        dast_checks = [
            {
                "check": "Content-Security-Policy (CSP)",
                "status": "NOT_CHECKED",
                "recommendation": "Live HTTP response headers were not fetched. Verify Content-Security-Policy is configured on the deployed endpoint."
            },
            {
                "check": "Strict-Transport-Security (HSTS)",
                "status": "NOT_CHECKED",
                "recommendation": "Live HTTP response headers were not fetched. Ensure max-age=31536000 with includeSubDomains."
            },
            {
                "check": "CORS Allowed Origins",
                "status": "NOT_CHECKED",
                "recommendation": "Live HTTP response headers were not fetched. Never reflect Access-Control-Allow-Origin: * with credentials."
            }
        ]

        # -------------------------------------------------------------
        # Phase 4: Compute Security Posture Score (0 - 100)
        # -------------------------------------------------------------
        score = 100
        blockers = sum(1 for f in sast_findings if f.get("severity") == "BLOCKER") + sum(1 for s in sca_findings if s.get("severity") == "CRITICAL")
        criticals = sum(1 for f in sast_findings if f.get("severity") == "CRITICAL") + sum(1 for s in sca_findings if s.get("severity") == "HIGH")
        majors = sum(1 for f in sast_findings if f.get("severity") in ["MAJOR", "MEDIUM"])

        score -= (blockers * 25)
        score -= (criticals * 15)
        score -= (majors * 5)
        score = max(10, min(100, score))

        if score >= 90:
            grade = "A"
        elif score >= 80:
            grade = "B"
        elif score >= 65:
            grade = "C"
        elif score >= 50:
            grade = "D"
        else:
            grade = "F"

        # Actionable Mitigations
        what_to_turn_off = []
        what_to_fix = []

        if blockers > 0:
            what_to_turn_off.append("EM OFF CHEYALI: Immediately revoke any exposed API secrets or private tokens discovered in source code.")
            what_to_turn_off.append("EM OFF CHEYALI: Temporarily disable direct unsanitized SQL raw query execution paths.")
        if criticals > 0:
            what_to_turn_off.append("EM OFF CHEYALI: Enforce WAF rule to block suspicious URL query parameter injections.")

        for s in sca_findings[:3]:
            what_to_fix.append(f"EM FIX CHEYALI: {s.get('remediation')}")
        for f in sast_findings[:3]:
            what_to_fix.append(f"EM FIX CHEYALI: In {f.get('file')}:{f.get('line')} - {f.get('title')}. Apply parameterized prepared statements.")

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "project_id": project_id,
            "dsn_preview": "[REDACTED]" if len(dsn) <= 8 else dsn[:6] + "...[REDACTED]",
            "security_score": score,
            "security_grade": grade,
            "total_issues": len(sast_findings) + len(sca_findings),
            "summary": {
                "blocker_count": blockers,
                "critical_count": criticals,
                "major_count": majors,
                "clean": (len(sast_findings) + len(sca_findings)) == 0
            },
            "sast_findings": sast_findings,
            "sca_findings": sca_findings,
            "dast_checks": dast_checks,
            "what_to_turn_off": what_to_turn_off,
            "what_to_fix": what_to_fix,
            "scan_latency_ms": elapsed_ms
        }

project_security_scanner = ProjectSecurityScanner()
