from fastapi import APIRouter
from app.schemas.guardian import (
    AnalyzeRequest, AnalyzeResponse,
    HealRequest, HealResponse,
    AnomalyRequest, AnomalyResponse,
    GuardianStatusResponse,
    SreChatRequest, SreChatResponse,
    SecurityInspectRequest, SecurityInspectResponse,
    AvailableModelsResponse, ModelOption,
    CodeScanRequest, CodeScanResponse, CodeDiagnosticItem,
    CodeFixRequest, CodeFixResponse
)
from app.guardian_engine.adapter import guardian_adapter
from app.guardian_engine.slm.classifier import guardian_classifier
from app.guardian_engine.slm.diff_engine import diff_engine
import time

router = APIRouter(prefix="/api/v1/guardian", tags=["guardian"])


@router.get("/status", response_model=GuardianStatusResponse)
async def guardian_status():
    return GuardianStatusResponse(
        status="ready",
        model_connected=guardian_adapter.is_custom_model_connected(),
        version="1.0.0-open-hook",
        open_hooks=[
            "POST /api/v1/guardian/analyze",
            "POST /api/v1/guardian/heal",
            "POST /api/v1/guardian/anomalies",
            "POST /api/v1/guardian/sre-chat",
            "POST /api/v1/guardian/security/inspect",
            "GET  /api/v1/guardian/models",
        ]
    )

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_error(req: AnalyzeRequest):
    return await guardian_adapter.analyze(req)

@router.post("/heal", response_model=HealResponse)
async def heal_issue(req: HealRequest):
    return await guardian_adapter.heal(req)

@router.post("/anomalies", response_model=AnomalyResponse)
async def detect_anomalies(req: AnomalyRequest):
    return await guardian_adapter.detect_anomaly(req)

@router.post("/code/scan", response_model=CodeScanResponse)
async def scan_code(req: CodeScanRequest):
    """
    Orbit Guardian SLM - Real-Time Code Inspection.
    Scans code for SQL Injection, XSS, Hardcoded Credentials, and unhandled errors.
    """
    start_t = time.perf_counter()
    diag_objects = guardian_classifier.scan_code(req.code, file_path=req.file_path or "app.js")
    latency = round((time.perf_counter() - start_t) * 1000, 2)

    diag_items = [
        CodeDiagnosticItem(
            line=d.line,
            column=d.column,
            severity=d.severity,
            category=d.category,
            title=d.title,
            explanation=d.explanation,
            suggested_patch=d.suggested_patch
        )
        for d in diag_objects
    ]

    clean = len(diag_items) == 0
    summary = "No configured rule matched; this scan cannot establish that the code is vulnerability-free." if clean else f"Guardian matched {len(diag_items)} potential issue pattern(s). Review each finding in context."

    return CodeScanResponse(
        file_path=req.file_path or "app.js",
        diagnostics=diag_items,
        clean=clean,
        summary=summary,
        scan_latency_ms=latency
    )

@router.post("/code/fix", response_model=CodeFixResponse)
async def fix_code(req: CodeFixRequest):
    """
    Orbit Guardian SLM - In-Place Code Patching.
    Applies proposed line fix and generates unified git diff.
    """
    patched_code, diff = diff_engine.apply_line_fix(req.code, req.target_line, req.replacement)
    return CodeFixResponse(
        patched_code=patched_code,
        diff=diff,
        status="patched" if diff else "no_change"
    )


@router.post("/sre-chat", response_model=SreChatResponse)
async def sre_chat(req: SreChatRequest):
    """Guardian SRE Copilot — answers operational/SRE questions with context."""
    import os, httpx, json

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    context_parts = []
    if req.recent_errors:
        context_parts.append(f"Recent errors:\n{json.dumps(req.recent_errors[:5], indent=2)}")
    if req.recent_metrics:
        context_parts.append(f"Recent metrics:\n{json.dumps(req.recent_metrics, indent=2)}")
    context_str = "\n\n".join(context_parts) or "No additional context provided."

    if anthropic_key:
        try:
            user_prompt = (
                f"SRE Question: {req.question}\n\n"
                f"Context:\n{context_str}"
            )
            system_prompt = (
                "You are Orbit Guardian AI Copilot — an expert Site Reliability Engineer. "
                "Answer operational questions concisely with actionable steps. "
                "Format your response in Markdown with clear headers."
            )
            async with httpx.AsyncClient(timeout=20.0) as client:
                res = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": anthropic_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json"
                    },
                    json={
                        "model": "claude-3-5-sonnet-20241022",
                        "max_tokens": 1200,
                        "messages": [{"role": "user", "content": user_prompt}],
                        "system": system_prompt
                    }
                )
                if res.status_code == 200:
                    data = res.json()
                    text = "".join([c.get("text", "") for c in data.get("content", [])])
                    return SreChatResponse(
                        answer=text,
                        action_items=["Review logs", "Check metrics dashboard"],
                        provider="claude-3-5-sonnet"
                    )
        except Exception:
            pass

    # Heuristic fallback
    q = req.question.lower()
    if "latency" in q or "slow" in q or "performance" in q:
        answer = "## Latency Investigation\n\n1. Check P95/P99 latency in the metrics tab.\n2. Review recent deployments — compare before/after.\n3. Inspect database query times and N+1 patterns.\n4. Check for memory pressure causing GC pauses."
        items = ["Inspect APM traces", "Review slow query logs", "Check deployment timeline"]
    elif "error" in q or "crash" in q or "exception" in q:
        answer = "## Error Investigation\n\n1. Open the Issues tab and filter by `unresolved`.\n2. Group errors by fingerprint to identify top offenders.\n3. Review the stack trace and culprit for each error.\n4. Use Guardian Analyze to get an AI-powered root cause."
        items = ["Triage unresolved issues", "Run Guardian Analyze", "Check error rate trend"]
    elif "deploy" in q or "release" in q:
        answer = "## Deployment Health\n\n1. Check the Deployments tab for recent release status.\n2. Compare error rate before and after the deploy.\n3. Roll back if error spike >20% post-deploy.\n4. Verify environment variables and config changes."
        items = ["Review deployment status", "Compare error rate delta", "Validate config changes"]
    else:
        answer = f"## SRE Copilot Response\n\nRegarding: *{req.question}*\n\nStart by checking the **Overview** dashboard for system health signals, then drill into the relevant section (Issues, Metrics, Logs, Deployments) for deeper investigation."
        items = ["Check Overview dashboard", "Review recent alerts", "Inspect system metrics"]

    return SreChatResponse(
        answer=answer,
        action_items=items,
        root_cause_hypothesis=None,
        provider="guardian-heuristic-engine"
    )


@router.post("/security/inspect", response_model=SecurityInspectResponse)
async def security_inspect(req: SecurityInspectRequest):
    """Guardian Cybersec Engine — inspects requests for threat patterns."""
    import re
    threats = []
    threat_level = "NONE"
    is_threat = False

    url = req.url or "/"
    payload_str = str(req.payload or "")
    headers = req.headers or {}

    # SQL Injection
    sql_patterns = [r"(union\s+select|drop\s+table|insert\s+into|';\s*--|1=1|or\s+1=1)", r"(xp_cmdshell|exec\s*\(|waitfor\s+delay)"]
    for pat in sql_patterns:
        if re.search(pat, url + payload_str, re.IGNORECASE):
            threats.append("SQL_INJECTION")

    # XSS
    if re.search(r"(<script|javascript:|on\w+=|<iframe|<img.*onerror)", url + payload_str, re.IGNORECASE):
        threats.append("XSS")

    # Path traversal
    if re.search(r"(\.\./|\.\.\\|%2e%2e)", url, re.IGNORECASE):
        threats.append("PATH_TRAVERSAL")

    # Rate abuse
    if req.request_rate_per_sec and req.request_rate_per_sec > 50:
        threats.append("RATE_ABUSE")

    # Suspicious headers
    suspicious_ua = ["sqlmap", "nikto", "nmap", "masscan", "zgrab"]
    ua = headers.get("user-agent", "").lower()
    if any(s in ua for s in suspicious_ua):
        threats.append("SCANNER_DETECTED")

    if threats:
        is_threat = True
        threat_level = "CRITICAL" if len(threats) >= 2 else "HIGH" if "SQL_INJECTION" in threats or "XSS" in threats else "MEDIUM"

    what_to_fix = []
    what_to_turn_off = []
    if "SQL_INJECTION" in threats:
        what_to_fix.append("Use parameterized queries / ORM — never interpolate user input into SQL.")
        what_to_turn_off.append("Disable verbose database error messages in production.")
    if "XSS" in threats:
        what_to_fix.append("Sanitize/escape all user-controlled output using a trusted library.")
        what_to_turn_off.append("Remove any inline script execution from dynamic content.")
    if "PATH_TRAVERSAL" in threats:
        what_to_fix.append("Canonicalize paths and validate against allowed directories.")
    if "RATE_ABUSE" in threats:
        what_to_fix.append("Implement rate limiting (e.g., 100 req/min per IP) with exponential backoff.")
        what_to_turn_off.append("Temporarily block source IP at CDN/WAF level.")

    attack_summary = (
        f"Detected {len(threats)} threat pattern(s): {', '.join(threats)} on `{url}` from IP `{req.client_ip}`."
        if threats else "No malicious patterns detected."
    )

    return SecurityInspectResponse(
        is_threat=is_threat,
        threat_level=threat_level,
        threat_types=threats,
        attack_summary=attack_summary,
        attacker_ip=req.client_ip or "127.0.0.1",
        targeted_endpoint=url,
        what_to_turn_off=what_to_turn_off,
        what_to_fix=what_to_fix,
        alert_dispatched=False,
        provider="guardian-cybersec-engine",
        latency_ms=2
    )


@router.get("/models", response_model=AvailableModelsResponse)
async def available_models():
    """Returns which AI models are available for Guardian tasks."""
    import os
    has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
    return AvailableModelsResponse(
        default_model="guardian-native-ai",
        models=[
            ModelOption(
                id="guardian-native-ai",
                name="Guardian Native AI",
                provider_type="heuristic",
                badge="Built-in",
                available=True,
                description="Fast, offline pattern-matching engine. Always available."
            ),
            ModelOption(
                id="claude-3-5-sonnet",
                name="Claude 3.5 Sonnet",
                provider_type="anthropic",
                badge="Anthropic",
                available=has_anthropic,
                description="High-quality root cause analysis with code fixes. Requires ANTHROPIC_API_KEY."
            ),
            ModelOption(
                id="custom-model",
                name="Custom Guardian Model",
                provider_type="custom",
                badge="Custom",
                available=guardian_adapter.is_custom_model_connected(),
                description="Your own fine-tuned model injected via the open Guardian hook."
            ),
        ]
    )

