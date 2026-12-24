# Orbit Guardian AI - Complete API Reference Manual

> **Version**: `3.0.0-cybersec-sentinel`  
> **Base URL**: `http://localhost:8020`  
> **Interactive Documentation**: `http://localhost:8020/docs` (Swagger UI), `http://localhost:8020/redoc` (ReDoc)

---

## Architecture & Authentication Overview

### Service Context
Orbit Guardian is designed as an internal microservice / sidecar for the Orbit Observability Platform. It is queried directly by the Java Core Backend (`localhost:8000`) and the Next.js Frontend (`localhost:3000`).

### Authentication & Authorization
- **Python Reference State**: Unauthenticated (intended for loopback/private VPC only).
- **Rust Runtime State (Deny-by-Default)**: All `/api/v1/guardian/*` routes and WebSocket endpoints require either:
  1. `Authorization: Bearer <Orbit JWT>` signed with `ORBIT_SECRET` (matching Java `JwtService`), or
  2. `X-Orbit-Service-Token: <ORBIT_GUARDIAN_SERVICE_TOKEN>` paired with `X-Orbit-User-Id` (and `X-Orbit-Authorized-Project-Id` for project-scoped endpoints) sent by the Orbit Java Backend.
- **Project Ownership & Admin Scoping**: Requests carrying `project_id` are verified server-side; cross-tenant requests fail with `403 Forbidden`. Alert-clearing (`POST /api/v1/guardian/security/clear`, `/alerts/clear`) and test-alert endpoints (`POST /api/v1/guardian/security/alerts/test`) require `ADMIN`/`OWNER` or service-token authorization.
- **Health Probes**: `GET /health`, `GET /api/v1/guardian/status`, and `GET /api/v1/guardian/health` remain accessible for container orchestrator healthchecks without exposing secrets.

### Rate Limiting Recommendations
- **Telemetry Ingestion & Inspection (`/security/inspect`)**: Up to 1,000 requests/sec per client IP when backed by reverse proxy caching.
- **AI Analysis & Healing (`/analyze`, `/heal`)**: Rate limit to 30 requests/min per project ID to prevent LLM quota exhaustion.
- **Anomaly Detection (`/anomalies`)**: Up to 300 requests/min.
- **SRE Chat (`/chat`)**: Up to 60 requests/min per user session.

---

## Standard Error Response Format

When validation fails on any endpoint, FastAPI returns standard `422 Unprocessable Entity` responses structured according to the OpenAPI specification.

### HTTP 422 Unprocessable Entity
```json
{
  "detail": [
    {
      "loc": [
        "body",
        "values"
      ],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

### HTTP 500 Internal Server Error (Fallback Protection)
Orbit Guardian implements automated fail-safe fallbacks in all endpoints. Instead of propagating HTTP 500 errors to callers, the multi-model gateway automatically switches to `guardian-native` offline heuristics. In the rare event of an unhandled crash:
```json
{
  "detail": "Internal processing failure in Guardian AST engine"
}
```

---

## Endpoint Catalog

1. [`GET /health`](#1-get-health)
2. [`GET /api/v1/guardian/status`](#2-get-apiv1guardianstatus)
3. [`GET /api/v1/guardian/models`](#3-get-apiv1guardianmodels)
4. [`POST /api/v1/guardian/analyze`](#4-post-apiv1guardiananalyze)
5. [`POST /api/v1/guardian/heal`](#5-post-apiv1guardianheal)
6. [`POST /api/v1/guardian/anomalies`](#6-post-apiv1guardiananomalies)
7. [`POST /api/v1/guardian/chat`](#7-post-apiv1guardianchat)
8. [`POST /api/v1/guardian/security/inspect`](#8-post-apiv1guardiansecurityinspect)
9. [`GET /api/v1/guardian/security/alerts`](#9-get-apiv1guardiansecurityalerts)
10. [`POST /api/v1/guardian/security/alerts/clear`](#10-post-apiv1guardiansecurityalertsclear)
11. [`POST /api/v1/guardian/security/alerts/test`](#11-post-apiv1guardiansecurityalertstest)

---

### 1. `GET /health`

**Description**: Basic liveness and readiness probe for container orchestrators (Kubernetes, Docker Swarm) and external load balancers.

#### Request
```bash
curl -X GET http://localhost:8020/health
```

#### Response `200 OK`
```json
{
  "status": "healthy",
  "version": "3.0.0-cybersec-sentinel",
  "active_providers": [
    "guardian-native"
  ],
  "capabilities": [
    "Cybersecurity & Localhost Request Tampering Inspection",
    "Multi-Model Switching (Native, Gemini, Claude, GPT-4o, Ollama)",
    "Instant Email & In-App Security Incident Alerting",
    "Source Code Highlighting: Red (Vulnerable) & Green (Defensive Fix)",
    "Actionable 'EM OFF CHEYALI' (Killswitches) & 'EM FIX CHEYALI' (Patches)",
    "Deep Stack Trace AST Diagnosis & Autonomous Self-Healing Git Diffs",
    "Statistical Z-Score Telemetry Anomaly Detection",
    "Interactive SRE Copilot Chat"
  ]
}
```

---

### 2. `GET /api/v1/guardian/status`

**Description**: Returns full system status, active provider chain, and registered capabilities. Alias of `/health`.

#### Request
```bash
curl -X GET http://localhost:8020/api/v1/guardian/status
```

#### Response `200 OK`
```json
{
  "status": "healthy",
  "version": "3.0.0-cybersec-sentinel",
  "active_providers": [
    "guardian-native"
  ],
  "capabilities": [
    "Cybersecurity & Localhost Request Tampering Inspection",
    "Multi-Model Switching (Native, Gemini, Claude, GPT-4o, Ollama)",
    "Instant Email & In-App Security Incident Alerting",
    "Source Code Highlighting: Red (Vulnerable) & Green (Defensive Fix)",
    "Actionable 'EM OFF CHEYALI' (Killswitches) & 'EM FIX CHEYALI' (Patches)",
    "Deep Stack Trace AST Diagnosis & Autonomous Self-Healing Git Diffs",
    "Statistical Z-Score Telemetry Anomaly Detection",
    "Interactive SRE Copilot Chat"
  ]
}
```

---

### 3. `GET /api/v1/guardian/models`

**Description**: Lists all AI models available to the platform, including their configuration status (whether API keys are present) and provider details. Used by the frontend dropdown.

#### Request
```bash
curl -X GET http://localhost:8020/api/v1/guardian/models
```

#### Response `200 OK`
```json
{
  "default_model": "guardian-native",
  "models": [
    {
      "id": "guardian-native",
      "name": "Orbit Guardian Native (CyberSec & SRE - Offline/Zero Cost)",
      "provider": "native",
      "is_configured": true,
      "description": "Deterministic AST heuristic analysis engine running locally with zero latency and zero API cost."
    },
    {
      "id": "google-gemini",
      "name": "Google Gemini 1.5 Flash",
      "provider": "google",
      "is_configured": false,
      "description": "High-throughput contextual analysis and pattern recognition."
    },
    {
      "id": "anthropic-claude",
      "name": "Anthropic Claude 3.5 Sonnet",
      "provider": "anthropic",
      "is_configured": false,
      "description": "State-of-the-art code synthesis, patch formulation, and architectural reasoning."
    },
    {
      "id": "openai-gpt4",
      "name": "OpenAI GPT-4o",
      "provider": "openai",
      "is_configured": false,
      "description": "Multimodal generalist reasoning for anomaly forensics and log diagnosis."
    },
    {
      "id": "ollama-local",
      "name": "Ollama Local (LLaMA 3 / DeepSeek)",
      "provider": "ollama",
      "is_configured": false,
      "description": "Self-hosted private models running on localhost:11434 with zero data exfiltration."
    }
  ]
}
```

---

### 4. `POST /api/v1/guardian/analyze`

**Description**: Performs deep root-cause error analysis on stack traces, exceptions, and culprit code snippets using the specified or default AI model.

#### Request Payload Schema
```json
{
  "type": "string (Required - Exception class name)",
  "title": "string (Required - Error message)",
  "culprit": "string (Optional - File and function where error originated)",
  "stack_trace": "array of objects (Optional - Structured frames with file, line, code)",
  "selected_model": "string (Optional - guardian-native, google-gemini, anthropic-claude, openai-gpt4, ollama-local)"
}
```

#### Example Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "type": "NullPointerException",
    "title": "Cannot invoke User.getEmail() because user is null",
    "culprit": "com.orbit.core.service.UserService:sendWelcomeEmail",
    "stack_trace": [
      {
        "file": "UserService.java",
        "line": 84,
        "function": "sendWelcomeEmail",
        "code": "String email = user.getEmail();"
      }
    ],
    "selected_model": "guardian-native"
  }'
```

#### Response `200 OK`
```json
{
  "root_cause": "NullPointerException: Object reference 'user' is null at invocation time.",
  "detailed_explanation": "In UserService:sendWelcomeEmail (line 84), the user object was dereferenced before ensuring it was successfully fetched from the repository.",
  "suggested_fix": "Add an Optional.orElseThrow() or defensive null check prior to accessing user attributes.",
  "formatted_markdown": "### Root Cause\n`user` was null when calling `.getEmail()`.\n\n```java\nif (user == null) {\n    throw new IllegalArgumentException(\"User not found\");\n}\n```",
  "confidence": 0.95,
  "provider": "guardian-native",
  "latency_ms": 3.8
}
```

---

### 5. `POST /api/v1/guardian/heal`

**Description**: Autonomous self-healing code synthesizer. Produces unified git diff patches, commit messages, PR descriptions, and test cases.

#### Request Payload Schema
```json
{
  "issue_id": "string (Required - Issue tracking ID)",
  "project_id": "string (Required - Project identifier)",
  "title": "string (Required - Issue summary)",
  "culprit": "string (Required - Path to file needing remediation)",
  "stack_trace": "string (Optional - Raw stack trace text)",
  "selected_model": "string (Optional - Target AI model)"
}
```

#### Example Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/heal \
  -H "Content-Type: application/json" \
  -d '{
    "issue_id": "ISS-501",
    "project_id": "PROJ-CORE",
    "title": "NullPointerException in UserService",
    "culprit": "src/main/java/com/orbit/core/service/UserService.java"
  }'
```

#### Response `200 OK`
```json
{
  "status": "ready",
  "patch_diff": "--- a/src/main/java/com/orbit/core/service/UserService.java\n+++ b/src/main/java/com/orbit/core/service/UserService.java\n@@ -83,2 +83,4 @@\n+    if (user == null) {\n+        log.warn(\"Cannot send welcome email: user is null\");\n+        return;\n+    }\n     String email = user.getEmail();\n",
  "affected_file": "src/main/java/com/orbit/core/service/UserService.java",
  "commit_message": "fix(user): guard against null user in sendWelcomeEmail",
  "pr_title": "[Orbit Guardian] Fix NPE in UserService.sendWelcomeEmail",
  "pr_body": "## Summary of Autonomous Remediation\n\n- Added null-safety guard clause to `sendWelcomeEmail`\n- Prevents runtime 500 error on unconfirmed accounts\n\nGenerated autonomously by Orbit Guardian v3.0.",
  "test_suggestions": [
    "userService.sendWelcomeEmail(null); // should exit without exception",
    "userService.sendWelcomeEmail(validUser); // should deliver email"
  ]
}
```

---

### 6. `POST /api/v1/guardian/anomalies`

**Description**: Runs high-performance statistical Z-Score anomaly detection over streaming telemetry time-series using NumPy.

#### Mathematical Foundation
$$Z = \frac{|x - \mu|}{\sigma}$$
- $\mu$: Baseline mean of the series
- $\sigma$: Population standard deviation
- Outlier condition: $Z > \text{sensitivity}$ (default $\text{sensitivity} = 2.5$)

#### Request Payload Schema
```json
{
  "project_id": "string (Required)",
  "metric_name": "string (Required - e.g. cpu_usage, latency_ms)",
  "values": "array of floats (Required - at least 2 points)",
  "timestamps": "array of strings (Optional)",
  "sensitivity": "float (Optional - default: 2.5)"
}
```

#### Example Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/anomalies \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "PROJ-CORE",
    "metric_name": "latency_ms",
    "values": [55.2, 54.8, 56.1, 53.9, 55.0, 480.0],
    "sensitivity": 2.5
  }'
```

#### Response `200 OK`
```json
{
  "is_anomaly": true,
  "confidence": 0.98,
  "anomaly_indices": [5],
  "baseline_mean": 125.83,
  "latest_value": 480.0,
  "summary": "Statistical anomaly detected: 1 data points exceed Z-Score threshold of 2.50 (Max Z: 2.92)."
}
```

---

### 7. `POST /api/v1/guardian/chat`

**Description**: Conversational SRE Copilot assistant. Provides diagnostic insight and troubleshooting instructions during production incidents.

#### Request Payload Schema
```json
{
  "question": "string (Required - User question)",
  "project_id": "string (Optional - Scopes context to specific project)",
  "recent_errors": "array of objects (Optional - Recent error events)",
  "recent_metrics": "object (Optional - Telemetry metrics map)",
  "selected_model": "string (Optional)"
}
```

#### Example Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Why is the JVM heap usage climbing steadily over the past 2 hours?",
    "project_id": "PROJ-CORE"
  }'
```

#### Response `200 OK`
```json
{
  "answer": "A steady monotonic increase in JVM tenured generation heap usage indicates an active object retention leak, frequently caused by un-evicted static cache maps or open Stream/ResultSet connections.",
  "action_items": [
    "Trigger heap dump via jcmd or Spring Actuator /actuator/heapdump",
    "Inspect top retained objects in Eclipse Memory Analyzer (MAT)",
    "Verify that Caffeine/Guava caches have explicit maximumSize or expireAfterWrite configured"
  ],
  "root_cause_hypothesis": "Unbounded cache retention in application heap",
  "provider": "guardian-native"
}
```

---

### 8. `POST /api/v1/guardian/security/inspect`

**Description**: CyberSec Watchdog HTTP inspection endpoint. Analyzes incoming HTTP requests for tampering, spoofing, injection, and flood attacks.

#### Request Payload Schema
```json
{
  "url": "string (Required - Request path)",
  "method": "string (Required - GET, POST, PUT, DELETE, etc.)",
  "client_ip": "string (Required - Ingress IP)",
  "headers": "object (Optional - Request headers map)",
  "payload": "any (Optional - Request body / payload)",
  "query_params": "object (Optional - Query parameters map)",
  "request_rate_per_sec": "float (Optional - Current RPS from this IP)",
  "culprit_file": "string (Optional - Target file if known)",
  "selected_model": "string (Optional)",
  "send_alert": "boolean (Optional - Default: false)"
}
```

#### Example Request (Localhost Spoofing Attack)
```bash
curl -X POST http://localhost:8020/api/v1/guardian/security/inspect \
  -H "Content-Type: application/json" \
  -d '{
    "url": "/api/v1/admin/users",
    "method": "GET",
    "client_ip": "198.51.100.42",
    "headers": {
      "X-Forwarded-For": "127.0.0.1",
      "User-Agent": "Mozilla/5.0"
    },
    "request_rate_per_sec": 12.0,
    "send_alert": true
  }'
```

#### Response `200 OK`
```json
{
  "is_threat": true,
  "threat_level": "CRITICAL",
  "threat_types": [
    "Localhost Spoofing & Header Tampering"
  ],
  "attack_summary": "Untrusted client IP 198.51.100.42 attempted internal trust bypass by injecting header X-Forwarded-For: 127.0.0.1.",
  "attacker_ip": "198.51.100.42",
  "targeted_endpoint": "/api/v1/admin/users",
  "what_to_turn_off": [
    "EM OFF CHEYALI: Disable direct trust of unverified X-Forwarded-For headers",
    "EM OFF CHEYALI: Disable remote access to internal administrative routes"
  ],
  "what_to_fix": [
    "EM FIX CHEYALI: Restrict reverse proxy trust strictly to upstream ingress IPs",
    "EM FIX CHEYALI: Implement cryptographic token signing for inter-service communication"
  ],
  "code_diff": "--- a/gateway/proxy.py\n+++ b/gateway/proxy.py\n@@ -10,1 +10,2 @@\n-client_ip = request.headers.get('X-Forwarded-For')\n+trusted_proxies = {'10.0.0.1'}\n+client_ip = request.remote_addr if request.remote_addr not in trusted_proxies else request.headers.get('X-Forwarded-For')\n",
  "alert_dispatched": true,
  "provider": "guardian-native",
  "latency_ms": 2.45
}
```

---

### 9. `GET /api/v1/guardian/security/alerts`

**Description**: Retrieves recent security incident records from the in-memory ring buffer (up to 50 alerts).

#### Query Parameters
- `limit` (integer, default: 20): Maximum number of alerts to return.

#### Request
```bash
curl -X GET "http://localhost:8020/api/v1/guardian/security/alerts?limit=10"
```

#### Response `200 OK`
```json
[
  {
    "id": "ALT-91823741",
    "timestamp": "2026-10-19T16:03:52Z",
    "threat_level": "CRITICAL",
    "title": "Localhost Header Spoofing Detected",
    "message": "Attacker IP 198.51.100.42 targeted /api/v1/admin/users with spoofed header X-Forwarded-For: 127.0.0.1.",
    "attacker_ip": "198.51.100.42",
    "targeted_endpoint": "/api/v1/admin/users",
    "email_sent": false
  }
]
```

---

### 10. `POST /api/v1/guardian/security/clear` (alias: `.../security/alerts/clear`)

**Description**: Clears all records from the in-memory security alert ring buffer (requires `ADMIN`/`OWNER` or internal service token).

#### Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/security/clear \
  -H "Authorization: Bearer <admin-jwt>"
```

#### Response `200 OK`
```json
{
  "message": "Alert log cleared successfully.",
  "cleared_count": 1
}
```

---

### 11. `POST /api/v1/guardian/security/alerts/test`

**Description**: Fires a simulated critical threat alert to verify notification channels (in-app banner generation and SMTP email delivery; requires `ADMIN`/`OWNER` or internal service token).

#### Request
```bash
curl -X POST http://localhost:8020/api/v1/guardian/security/alerts/test \
  -H "Authorization: Bearer <admin-jwt>"
```

#### Response `200 OK`
Returns the `AlertDispatcher` record (`alert_id`, `timestamp`, `threat_level`, `title`, `message`, `attacker_ip`, `targeted_endpoint`, `mitigation_steps`, `email_payload`, `in_app_banner`).

---

### 12. Additional Mounted Endpoints (Verified in Executable Code)

- `GET /api/v1/guardian/health` — Alias of `/health`.
- `POST /api/v1/guardian/security/dsn-scan` — DSN onboarding SAST + SCA + DAST baseline audit (`project_id` ownership verified, DSN redacted in response).
- `POST /api/v1/guardian/security/sca-scan` — Scans `package.json` or `requirements.txt` for known CVEs.
- `POST /api/v1/guardian/code/scan` — SAST + entropy scan (500 KB limit; returns HTTP `413` if exceeded).
- `POST /api/v1/guardian/code/fix` — Single-line patch preview and unified git diff.
- `GET /api/v1/guardian/code/sample-files` — Sample workspace files for IDE preview.
- `GET /api/v1/guardian/neural/status` — Native 30M SLM runtime status (`live` when `safetensors` weights are loaded, `demo` otherwise).
- `GET /neural-core`, `GET /visualize`, `GET /interactive-brain` — Serves static 3D visualizer HTML.
- `WS /api/v1/guardian/ws/visualize`, `WS /ws/neural-stream` — Authenticated WebSocket stream (`Authorization: Bearer <jwt>`, `X-Orbit-Service-Token`, or `?token=<jwt>`).

> **Note on `/models`, `/heal`, and `/anomalies` contracts**:
> - `GET /api/v1/guardian/models` returns `ModelOption` fields `{id, name, provider_type, badge, available, description}`.
> - `POST /api/v1/guardian/heal` returns `status` in `{"needs_context", "unavailable", "analysis_only"}` with empty `patch_diff` (never modifies files or invents unverified patches).
> - `POST /api/v1/guardian/anomalies` requires `values` length `>= 3`, finite floats, and `0 < sensitivity <= 10`, evaluating leave-one-out Z-scores (`score >= sensitivity`).
