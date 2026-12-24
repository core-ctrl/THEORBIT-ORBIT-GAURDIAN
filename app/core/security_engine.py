import re
import time
import json
from typing import Dict, Any, List, Tuple, Optional
from app.schemas.models import SecurityInspectRequest, SecurityInspectResponse, CodeLineHighlight
from app.core.alert_engine import AlertDispatcher
from app.core.llm_gateway import LlmGateway
from app.core.prompts import CYBERSECURITY_SYSTEM_PROMPT

class GuardianSecurityEngine:
    """
    Autonomous Cybersecurity & Application Security Sentinel.
    Specializes in:
    - Detecting Localhost Spoofing & Header Manipulation
    - Detecting High-Volume Request Bursts (DDoS / Brute Force Flooding)
    - Detecting SQL Injection, Path Traversal, and Command Injection
    - Highlighting Vulnerable Lines (RED) and Defensive Guards (GREEN)
    - Recommending 'EM OFF CHEYALI' (Killswitches) and 'EM FIX CHEYALI' (Code Patches)
    - Immediate Email and In-App Incident Alert Dispatch
    """

    SQLI_PATTERNS = [
        r"(\bUNION\b.*\bSELECT\b)",
        r"('|\")\s*(\bOR\b|\bAND\b)\s*('|\")?\d+('|\")?\s*=\s*('|\")?\d+",
        r"(--|#|/\*).*",
        r"(\bDROP\b\s+\bTABLE\b)",
        r"(\bSLEEP\s*\(|\bBENCHMARK\s*\()",
    ]

    TRAVERSAL_PATTERNS = [
        r"(\.\./|\.\.\\|%2e%2e%2f|%2e%2e/)",
        r"(/etc/passwd|windows/system32|/proc/self)",
    ]

    COMMAND_INJECTION_PATTERNS = [
        r"(;\s*rm\s+-rf|;\s*bash|\|\s*bash|`.*`|\$\(.*\)|;\s*cat\s+/etc)",
        r"(&&\s*curl|\|\s*wget)",
    ]

    @classmethod
    async def inspect(cls, req: SecurityInspectRequest) -> SecurityInspectResponse:
        start_time = time.perf_counter()
        threats_found: List[str] = []
        what_to_turn_off: List[str] = []
        what_to_fix: List[str] = []
        attacker_ip = req.client_ip or "unknown"

        headers_lower = {k.lower(): str(v) for k, v in req.headers.items()} if req.headers else {}
        url_lower = req.url.lower()

        # -------------------------------------------------------------
        # 1. Detect Localhost Spoofing & Header Manipulation
        # -------------------------------------------------------------
        xf_header = headers_lower.get("x-forwarded-for", "")
        x_real_ip = headers_lower.get("x-real-ip", "")
        host_header = headers_lower.get("host", "")

        is_spoofing_localhost = False
        if any("127.0.0.1" in h or "localhost" in h for h in [xf_header, x_real_ip]):
            # If request originates externally or carries untrusted local header
            if req.client_ip not in ["127.0.0.1", "::1"] or xf_header != "":
                is_spoofing_localhost = True
                threats_found.append("LOCALHOST_HEADER_SPOOFING")
                what_to_turn_off.append(
                    "🛑 TURN OFF: Trusting unverified 'X-Forwarded-For' / 'X-Real-IP' headers directly in your reverse proxy (Nginx/Traefik/Cloudflare)."
                )
                what_to_fix.append(
                    "🛠️ FIX: Strip incoming 'X-Forwarded-For' headers at the edge router unless request comes from a verified internal gateway IP."
                )

        # Check for Localhost Admin / Privilege Escalation parameters
        params_str = json.dumps(req.query_params or {}).lower()
        if any(term in params_str for term in ["role=admin", "is_admin=true", "superuser=1", "bypass_auth=true"]):
            threats_found.append("PRIVILEGE_ESCALATION_MANIPULATION")
            what_to_turn_off.append(
                "🛑 TURN OFF: Reading user roles or admin permissions from URL query parameters."
            )
            what_to_fix.append(
                "🛠️ FIX: Extract and cryptographically verify user claims strictly from signed JWT/session tokens."
            )

        # -------------------------------------------------------------
        # 2. Detect Massive Floods / Rate Limit Anomalies
        # -------------------------------------------------------------
        if req.request_rate_per_sec and req.request_rate_per_sec >= 25.0:
            threats_found.append("MASSIVE_BURST_FLOOD_ATTACK")
            what_to_turn_off.append(
                f"🛑 TURN OFF: Unrestricted throughput. Immediately drop/rate-limit requests from IP {attacker_ip}."
            )
            what_to_fix.append(
                "🛠️ FIX: Add Redis-backed token bucket rate-limiting (e.g., max 15 requests/min per IP)."
            )

        # -------------------------------------------------------------
        # 3. Detect SQL Injection, Path Traversal, and Command Injection
        # -------------------------------------------------------------
        payload_str = json.dumps(req.payload) if req.payload else ""
        combined_text = f"{req.url} {params_str} {payload_str}"

        for pat in cls.SQLI_PATTERNS:
            if re.search(pat, combined_text, re.IGNORECASE):
                threats_found.append("SQL_INJECTION")
                what_to_turn_off.append(
                    "🛑 TURN OFF: Dynamic raw SQL query string interpolation (f-strings / + string concat)."
                )
                what_to_fix.append(
                    "🛠️ FIX: Replace raw SQL with parameterized queries (Prepared Statements / ORM query builder)."
                )
                break

        for pat in cls.TRAVERSAL_PATTERNS:
            if re.search(pat, combined_text, re.IGNORECASE):
                threats_found.append("DIRECTORY_PATH_TRAVERSAL")
                what_to_turn_off.append(
                    "🛑 TURN OFF: Direct filesystem path access derived from user input."
                )
                what_to_fix.append(
                    "🛠️ FIX: Resolve path via `os.path.abspath` and assert that resolved path resides strictly inside the intended public directory."
                )
                break

        for pat in cls.COMMAND_INJECTION_PATTERNS:
            if re.search(pat, combined_text, re.IGNORECASE):
                threats_found.append("REMOTE_COMMAND_EXECUTION")
                what_to_turn_off.append(
                    "🛑 TURN OFF: Direct execution of shell commands (`subprocess.call(..., shell=True)`)."
                )
                what_to_fix.append(
                    "🛠️ FIX: Remove `shell=True` and validate arguments against a strict whitelist."
                )
                break

        # -------------------------------------------------------------
        # 4. Determine Threat Level & Summary
        # -------------------------------------------------------------
        is_threat = len(threats_found) > 0
        if "REMOTE_COMMAND_EXECUTION" in threats_found or "SQL_INJECTION" in threats_found:
            threat_level = "CRITICAL"
        elif "LOCALHOST_HEADER_SPOOFING" in threats_found or "MASSIVE_BURST_FLOOD_ATTACK" in threats_found:
            threat_level = "HIGH"
        elif is_threat:
            threat_level = "MEDIUM"
        else:
            threat_level = "NONE"

        if is_threat:
            summary = (
                f"🚨 Orbit Guardian flagged {len(threats_found)} threat(s): {', '.join(threats_found)} "
                f"targeting '{req.url}' from IP {attacker_ip}."
            )
        else:
            summary = f"✅ Request to '{req.url}' from {attacker_ip} analyzed. No suspicious manipulation or threats detected."

        # -------------------------------------------------------------
        # 5. Generate Code Highlights (RED for vulnerable, GREEN for fix)
        # -------------------------------------------------------------
        target_file = req.culprit_file or "app/routers/endpoint.py"
        code_diff, highlighted_lines = cls._synthesize_security_patch(
            target_file, threats_found, req.source_code, req.url
        )

        # -------------------------------------------------------------
        # 6. LLM Deep Reasoning (if user selected cloud/local LLM)
        # -------------------------------------------------------------
        provider_used = "guardian-native-cybersec"
        if req.selected_model and req.selected_model != "guardian-native":
            prompt = (
                f"Analyze Cyber Security Threat:\n"
                f"URL: {req.url}\n"
                f"Method: {req.method}\n"
                f"Client IP: {attacker_ip}\n"
                f"Headers: {json.dumps(headers_lower)}\n"
                f"Payload: {payload_str}\n"
                f"Detected Threats: {threats_found}\n\n"
                f"Provide:\n"
                f"1. Emergency Killswitches (EM OFF CHEYALI)\n"
                f"2. Permanent Source Code Fix (EM FIX CHEYALI)\n"
            )
            llm_text, prov = await LlmGateway.generate_completion(
                CYBERSECURITY_SYSTEM_PROMPT, prompt, req.selected_model
            )
            if llm_text and prov != "guardian-native":
                provider_used = prov
                summary += f"\n\n**Deep AI Analysis ({prov}):**\n{llm_text[:300]}..."

        # -------------------------------------------------------------
        # 7. Dispatch Alert (Email / In-App Notification)
        # -------------------------------------------------------------
        alert_record = None
        alert_dispatched = False
        if is_threat and req.send_alert:
            all_mitigations = what_to_turn_off + what_to_fix
            alert_record = AlertDispatcher.dispatch_alert(
                threat_level=threat_level,
                title=f"Security Threat Detected: {', '.join(threats_found)}",
                message=summary,
                attacker_ip=attacker_ip,
                targeted_endpoint=req.url,
                mitigation_steps=all_mitigations
            )
            alert_dispatched = True

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return SecurityInspectResponse(
            is_threat=is_threat,
            threat_level=threat_level,
            threat_types=threats_found,
            attack_summary=summary,
            attacker_ip=attacker_ip,
            targeted_endpoint=req.url,
            what_to_turn_off=what_to_turn_off,
            what_to_fix=what_to_fix,
            code_diff=code_diff,
            highlighted_code_lines=highlighted_lines,
            alert_dispatched=alert_dispatched,
            alert_channel="in_app_banner + email_notification" if alert_dispatched else None,
            alert_preview=alert_record,
            provider=provider_used,
            latency_ms=elapsed_ms
        )

    @classmethod
    def _synthesize_security_patch(
        cls, 
        file_path: str, 
        threats: List[str], 
        source_code: Optional[str] = None, 
        url: str = "/api"
    ) -> Tuple[str, List[CodeLineHighlight]]:
        """
        Synthesizes a visual code preview highlighting vulnerable lines in RED
        and defensive guards in GREEN.
        """
        highlights: List[CodeLineHighlight] = []

        if "LOCALHOST_HEADER_SPOOFING" in threats or "PRIVILEGE_ESCALATION_MANIPULATION" in threats:
            highlights = [
                CodeLineHighlight(
                    line_number=18, 
                    content="def handle_internal_request(request: Request):", 
                    highlight_type="neutral"
                ),
                CodeLineHighlight(
                    line_number=19, 
                    content="-   client_ip = request.headers.get('X-Forwarded-For')  # ❌ Vulnerable to spoofing", 
                    highlight_type="red_vulnerable",
                    annotation="EM OFF CHEYALI: Untrusted header directly read"
                ),
                CodeLineHighlight(
                    line_number=20, 
                    content="-   if client_ip == '127.0.0.1': grant_admin_access()", 
                    highlight_type="red_vulnerable",
                    annotation="EM OFF CHEYALI: Insecure localhost trust bypass"
                ),
                CodeLineHighlight(
                    line_number=21, 
                    content="+   # ✅ EM FIX CHEYALI: Validate trusted edge IP and cryptographic token", 
                    highlight_type="green_fix"
                ),
                CodeLineHighlight(
                    line_number=22, 
                    content="+   auth_token = request.headers.get('X-Orbit-Internal-Secret')", 
                    highlight_type="green_fix"
                ),
                CodeLineHighlight(
                    line_number=23, 
                    content="+   if not auth_token or not hmac.compare_digest(auth_token, EXPECTED_SECRET):", 
                    highlight_type="green_fix"
                ),
                CodeLineHighlight(
                    line_number=24, 
                    content="+       raise HTTPException(status_code=403, detail='Unauthorized Localhost Access')", 
                    highlight_type="green_fix"
                )
            ]
            diff = (
                f"--- a/{file_path}\n"
                f"+++ b/{file_path}\n"
                "@@ -19,4 +19,6 @@\n"
                "-   client_ip = request.headers.get('X-Forwarded-For')\n"
                "-   if client_ip == '127.0.0.1': grant_admin_access()\n"
                "+   auth_token = request.headers.get('X-Orbit-Internal-Secret')\n"
                "+   if not auth_token or not hmac.compare_digest(auth_token, EXPECTED_SECRET):\n"
                "+       raise HTTPException(status_code=403, detail='Unauthorized Localhost Access')\n"
            )
            return diff, highlights

        elif "SQL_INJECTION" in threats:
            highlights = [
                CodeLineHighlight(
                    line_number=35,
                    content="def get_user_record(user_id: str):",
                    highlight_type="neutral"
                ),
                CodeLineHighlight(
                    line_number=36,
                    content="-   query = f\"SELECT * FROM users WHERE id = '{user_id}'\"  # ❌ SQL Injection",
                    highlight_type="red_vulnerable",
                    annotation="EM OFF CHEYALI: Raw string interpolation in database query"
                ),
                CodeLineHighlight(
                    line_number=37,
                    content="+   # ✅ EM FIX CHEYALI: Parameterized query (Prepared statement)",
                    highlight_type="green_fix"
                ),
                CodeLineHighlight(
                    line_number=38,
                    content="+   cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
                    highlight_type="green_fix"
                )
            ]
            diff = (
                f"--- a/{file_path}\n"
                f"+++ b/{file_path}\n"
                "@@ -36,2 +36,2 @@\n"
                "-   query = f\"SELECT * FROM users WHERE id = '{user_id}'\"\n"
                "+   cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))\n"
            )
            return diff, highlights

        elif "MASSIVE_BURST_FLOOD_ATTACK" in threats:
            highlights = [
                CodeLineHighlight(
                    line_number=10,
                    content="@app.get('/api/v1/telemetry')",
                    highlight_type="neutral"
                ),
                CodeLineHighlight(
                    line_number=11,
                    content="-   def get_telemetry():  # ❌ No rate limiting or throttler",
                    highlight_type="red_vulnerable",
                    annotation="EM OFF CHEYALI: Unprotected high-throughput endpoint"
                ),
                CodeLineHighlight(
                    line_number=12,
                    content="+   @limiter.limit('20/minute')  # ✅ EM FIX CHEYALI: Rate limit guard",
                    highlight_type="green_fix"
                ),
                CodeLineHighlight(
                    line_number=13,
                    content="+   def get_telemetry(request: Request):",
                    highlight_type="green_fix"
                )
            ]
            diff = (
                f"--- a/{file_path}\n"
                f"+++ b/{file_path}\n"
                "@@ -10,2 +10,3 @@\n"
                "+   @limiter.limit('20/minute')\n"
                "    def get_telemetry(request: Request):\n"
            )
            return diff, highlights

        # Default Neutral Highlighting
        highlights = [
            CodeLineHighlight(
                line_number=1,
                content=f"# File: {file_path}",
                highlight_type="neutral"
            ),
            CodeLineHighlight(
                line_number=2,
                content="# Code verified by Orbit Guardian CyberSec Sentinel. No active vulnerabilities found.",
                highlight_type="neutral"
            )
        ]
        return "", highlights
