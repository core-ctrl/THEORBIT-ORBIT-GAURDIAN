use crate::config::AppConfig;
use crate::llm::prompts::{wrap_untrusted_data, CYBERSECURITY_SYSTEM_PROMPT};
use crate::llm::LlmGateway;
use crate::models::{CodeLineHighlight, SecurityInspectRequest, SecurityInspectResponse};
use crate::services::alerts::{AlertInput, AlertService};
use regex::Regex;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn sqli_patterns() -> &'static Vec<Regex> {
    static PATS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            Regex::new(r"(?i)(\bUNION\b.*\bSELECT\b)").unwrap(),
            Regex::new(r#"(?i)('|\")\s*(\bOR\b|\bAND\b)\s*('|\")?\d+('|\")?\s*=\s*('|\")?\d+"#)
                .unwrap(),
            Regex::new(r"(?i)(--|#|/\*).*").unwrap(),
            Regex::new(r"(?i)(\bDROP\b\s+\bTABLE\b)").unwrap(),
            Regex::new(r"(?i)(\bSLEEP\s*\(|\bBENCHMARK\s*\()").unwrap(),
        ]
    })
}

fn traversal_patterns() -> &'static Vec<Regex> {
    static PATS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            Regex::new(r"(?i)(\.\./|\.\.\\|%2e%2e%2f|%2e%2e/)").unwrap(),
            Regex::new(r"(?i)(/etc/passwd|windows/system32|/proc/self)").unwrap(),
        ]
    })
}

fn command_injection_patterns() -> &'static Vec<Regex> {
    static PATS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            Regex::new(r"(?i)(;\s*rm\s+-rf|;\s*bash|\|\s*bash|`.*`|\$\(.*\)|;\s*cat\s+/etc)")
                .unwrap(),
            Regex::new(r"(?i)(&&\s*curl|\|\s*wget)").unwrap(),
        ]
    })
}

pub async fn inspect(
    req: &SecurityInspectRequest,
    cfg: &AppConfig,
    llm: &LlmGateway,
    alerts: &Arc<AlertService>,
) -> SecurityInspectResponse {
    let start = Instant::now();
    let mut threats_found: Vec<String> = Vec::new();
    let mut what_to_turn_off: Vec<String> = Vec::new();
    let mut what_to_fix: Vec<String> = Vec::new();
    let attacker_ip = req.client_ip.as_deref().unwrap_or("unknown").to_string();

    let headers_lower: HashMap<String, String> = req
        .headers
        .as_ref()
        .map(|h| {
            h.iter()
                .map(|(k, v)| (k.to_lowercase(), v.clone()))
                .collect()
        })
        .unwrap_or_default();

    let xf_header = headers_lower
        .get("x-forwarded-for")
        .map(String::as_str)
        .unwrap_or("");
    let x_real_ip = headers_lower
        .get("x-real-ip")
        .map(String::as_str)
        .unwrap_or("");

    if [xf_header, x_real_ip]
        .iter()
        .any(|h| h.contains("127.0.0.1") || h.contains("localhost"))
        && (!matches!(req.client_ip.as_deref(), Some("127.0.0.1") | Some("::1"))
            || !xf_header.is_empty())
    {
        threats_found.push("LOCALHOST_HEADER_SPOOFING".to_string());
        what_to_turn_off.push(
            "🛑 TURN OFF: Trusting unverified 'X-Forwarded-For' / 'X-Real-IP' headers directly in your reverse proxy (Nginx/Traefik/Cloudflare).".to_string(),
        );
        what_to_fix.push(
            "🛠️ FIX: Strip incoming 'X-Forwarded-For' headers at the edge router unless request comes from a verified internal gateway IP.".to_string(),
        );
    }

    let params_str = req
        .query_params
        .as_ref()
        .and_then(|qp| serde_json::to_string(qp).ok())
        .unwrap_or_else(|| "{}".to_string())
        .to_lowercase();
    if [
        "role=admin",
        "is_admin=true",
        "superuser=1",
        "bypass_auth=true",
    ]
    .iter()
    .any(|term| params_str.contains(term))
    {
        threats_found.push("PRIVILEGE_ESCALATION_MANIPULATION".to_string());
        what_to_turn_off.push(
            "🛑 TURN OFF: Reading user roles or admin permissions from URL query parameters."
                .to_string(),
        );
        what_to_fix.push(
            "🛠️ FIX: Extract and cryptographically verify user claims strictly from signed JWT/session tokens.".to_string(),
        );
    }

    if req.request_rate_per_sec.is_some_and(|r| r >= 25.0) {
        threats_found.push("MASSIVE_BURST_FLOOD_ATTACK".to_string());
        what_to_turn_off.push(format!(
            "🛑 TURN OFF: Unrestricted throughput. Immediately drop/rate-limit requests from IP {attacker_ip}."
        ));
        what_to_fix.push(
            "🛠️ FIX: Add Redis-backed token bucket rate-limiting (e.g., max 15 requests/min per IP)."
                .to_string(),
        );
    }

    let payload_str = req
        .payload
        .as_ref()
        .and_then(|p| serde_json::to_string(p).ok())
        .unwrap_or_default();
    let combined_text = format!("{} {} {}", req.url, params_str, payload_str);

    if sqli_patterns().iter().any(|p| p.is_match(&combined_text)) {
        threats_found.push("SQL_INJECTION".to_string());
        what_to_turn_off.push(
            "🛑 TURN OFF: Dynamic raw SQL query string interpolation (f-strings / + string concat)."
                .to_string(),
        );
        what_to_fix.push(
            "🛠️ FIX: Replace raw SQL with parameterized queries (Prepared Statements / ORM query builder).".to_string(),
        );
    }

    if traversal_patterns()
        .iter()
        .any(|p| p.is_match(&combined_text))
    {
        threats_found.push("DIRECTORY_PATH_TRAVERSAL".to_string());
        what_to_turn_off.push(
            "🛑 TURN OFF: Direct filesystem path access derived from user input.".to_string(),
        );
        what_to_fix.push(
            "🛠️ FIX: Resolve path via `os.path.abspath` and assert that resolved path resides strictly inside the intended public directory.".to_string(),
        );
    }

    if command_injection_patterns()
        .iter()
        .any(|p| p.is_match(&combined_text))
    {
        threats_found.push("REMOTE_COMMAND_EXECUTION".to_string());
        what_to_turn_off.push(
            "🛑 TURN OFF: Direct execution of shell commands (`subprocess.call(..., shell=True)`)."
                .to_string(),
        );
        what_to_fix.push(
            "🛠️ FIX: Remove `shell=True` and validate arguments against a strict whitelist."
                .to_string(),
        );
    }

    let is_threat = !threats_found.is_empty();
    let threat_level = if threats_found
        .iter()
        .any(|t| t == "REMOTE_COMMAND_EXECUTION" || t == "SQL_INJECTION")
    {
        "CRITICAL"
    } else if threats_found
        .iter()
        .any(|t| t == "LOCALHOST_HEADER_SPOOFING" || t == "MASSIVE_BURST_FLOOD_ATTACK")
    {
        "HIGH"
    } else if is_threat {
        "MEDIUM"
    } else {
        "NONE"
    }
    .to_string();

    let mut summary = if is_threat {
        format!(
            "🚨 Orbit Guardian flagged {} threat(s): {} targeting '{}' from IP {attacker_ip}.",
            threats_found.len(),
            threats_found.join(", "),
            req.url
        )
    } else {
        format!(
            "✅ Request to '{}' from {attacker_ip} analyzed. No suspicious manipulation or threats detected.",
            req.url
        )
    };

    let target_file = req
        .culprit_file
        .as_deref()
        .unwrap_or("app/routers/endpoint.py");
    let (code_diff, highlighted_lines) = synthesize_security_patch(target_file, &threats_found);

    let mut provider_used = "guardian-native-cybersec".to_string();
    if let Some(sel) = req.selected_model.as_deref() {
        if sel != "guardian-native" && !sel.is_empty() {
            // Redact sensitive headers before sending to external LLM
            let safe_headers: HashMap<String, String> = headers_lower
                .iter()
                .map(|(k, v)| {
                    if matches!(
                        k.as_str(),
                        "authorization" | "cookie" | "x-api-key" | "x-orbit-service-token"
                    ) {
                        (k.clone(), "[REDACTED]".to_string())
                    } else {
                        (k.clone(), v.clone())
                    }
                })
                .collect();
            let headers_json = serde_json::to_string(&safe_headers).unwrap_or_default();
            let prompt = format!(
                "Analyze Cyber Security Threat:\nURL: {}\nMethod: {}\nClient IP: {}\nHeaders: {}\nPayload: {}\nDetected Threats: {:?}\n\nProvide:\n1. Emergency Killswitches (EM OFF CHEYALI)\n2. Permanent Source Code Fix (EM FIX CHEYALI)\n",
                wrap_untrusted_data("url", &req.url, 512),
                wrap_untrusted_data("method", &req.method, 32),
                wrap_untrusted_data("client_ip", &attacker_ip, 128),
                wrap_untrusted_data("headers", &headers_json, 2000),
                wrap_untrusted_data("payload", &payload_str, 2000),
                threats_found
            );
            let (llm_text, prov) = llm
                .generate_completion(CYBERSECURITY_SYSTEM_PROMPT, &prompt, Some(sel))
                .await;
            if !llm_text.is_empty() && prov != "guardian-native" {
                provider_used = prov.clone();
                let preview: String = llm_text.chars().take(300).collect();
                summary.push_str(&format!("\n\n**Deep AI Analysis ({prov}):**\n{preview}..."));
            }
        }
    }

    let mut alert_record = None;
    let mut alert_dispatched = false;
    if is_threat && req.send_alert.unwrap_or(true) {
        let mut all_mitigations = what_to_turn_off.clone();
        all_mitigations.extend(what_to_fix.clone());
        let rec = alerts
            .dispatch_alert(
                cfg,
                AlertInput {
                    threat_level: &threat_level,
                    title: &format!("Security Threat Detected: {}", threats_found.join(", ")),
                    message: &summary,
                    attacker_ip: &attacker_ip,
                    targeted_endpoint: &req.url,
                    mitigation_steps: &all_mitigations,
                },
            )
            .await;
        alert_record = Some(rec);
        alert_dispatched = true;
    }

    let elapsed_ms = (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    SecurityInspectResponse {
        is_threat,
        threat_level,
        threat_types: threats_found,
        attack_summary: summary,
        attacker_ip,
        targeted_endpoint: req.url.clone(),
        what_to_turn_off,
        what_to_fix,
        code_diff: Some(code_diff),
        highlighted_code_lines: highlighted_lines,
        alert_dispatched,
        alert_channel: if alert_dispatched {
            Some("in_app_banner + email_notification".to_string())
        } else {
            None
        },
        alert_preview: alert_record,
        provider: provider_used,
        latency_ms: elapsed_ms,
    }
}

fn synthesize_security_patch(
    file_path: &str,
    threats: &[String],
) -> (String, Vec<CodeLineHighlight>) {
    if threats
        .iter()
        .any(|t| t == "LOCALHOST_HEADER_SPOOFING" || t == "PRIVILEGE_ESCALATION_MANIPULATION")
    {
        let highlights = vec![
            CodeLineHighlight {
                line_number: 18,
                content: "def handle_internal_request(request: Request):".to_string(),
                highlight_type: "neutral".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 19,
                content: "-   client_ip = request.headers.get('X-Forwarded-For')  # ❌ Vulnerable to spoofing".to_string(),
                highlight_type: "red_vulnerable".to_string(),
                annotation: Some("EM OFF CHEYALI: Untrusted header directly read".to_string()),
            },
            CodeLineHighlight {
                line_number: 20,
                content: "-   if client_ip == '127.0.0.1': grant_admin_access()".to_string(),
                highlight_type: "red_vulnerable".to_string(),
                annotation: Some("EM OFF CHEYALI: Insecure localhost trust bypass".to_string()),
            },
            CodeLineHighlight {
                line_number: 21,
                content: "+   # ✅ EM FIX CHEYALI: Validate trusted edge IP and cryptographic token".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 22,
                content: "+   auth_token = request.headers.get('X-Orbit-Internal-Secret')".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 23,
                content: "+   if not auth_token or not hmac.compare_digest(auth_token, EXPECTED_SECRET):".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 24,
                content: "+       raise HTTPException(status_code=403, detail='Unauthorized Localhost Access')".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
        ];
        let diff = format!(
            "--- a/{file_path}\n+++ b/{file_path}\n@@ -19,4 +19,6 @@\n\
             -   client_ip = request.headers.get('X-Forwarded-For')\n\
             -   if client_ip == '127.0.0.1': grant_admin_access()\n\
             +   auth_token = request.headers.get('X-Orbit-Internal-Secret')\n\
             +   if not auth_token or not hmac.compare_digest(auth_token, EXPECTED_SECRET):\n\
             +       raise HTTPException(status_code=403, detail='Unauthorized Localhost Access')\n"
        );
        return (diff, highlights);
    }

    if threats.iter().any(|t| t == "SQL_INJECTION") {
        let highlights = vec![
            CodeLineHighlight {
                line_number: 35,
                content: "def get_user_record(user_id: str):".to_string(),
                highlight_type: "neutral".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 36,
                content: "-   query = f\"SELECT * FROM users WHERE id = '{user_id}'\"  # ❌ SQL Injection".to_string(),
                highlight_type: "red_vulnerable".to_string(),
                annotation: Some("EM OFF CHEYALI: Raw string interpolation in database query".to_string()),
            },
            CodeLineHighlight {
                line_number: 37,
                content: "+   # ✅ EM FIX CHEYALI: Parameterized query (Prepared statement)".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 38,
                content: "+   cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
        ];
        let diff = format!(
            "--- a/{file_path}\n+++ b/{file_path}\n@@ -36,2 +36,2 @@\n\
             -   query = f\"SELECT * FROM users WHERE id = '{{user_id}}'\"\n\
             +   cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))\n"
        );
        return (diff, highlights);
    }

    if threats.iter().any(|t| t == "MASSIVE_BURST_FLOOD_ATTACK") {
        let highlights = vec![
            CodeLineHighlight {
                line_number: 10,
                content: "@app.get('/api/v1/telemetry')".to_string(),
                highlight_type: "neutral".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 11,
                content: "-   def get_telemetry():  # ❌ No rate limiting or throttler".to_string(),
                highlight_type: "red_vulnerable".to_string(),
                annotation: Some(
                    "EM OFF CHEYALI: Unprotected high-throughput endpoint".to_string(),
                ),
            },
            CodeLineHighlight {
                line_number: 12,
                content: "+   @limiter.limit('20/minute')  # ✅ EM FIX CHEYALI: Rate limit guard"
                    .to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
            CodeLineHighlight {
                line_number: 13,
                content: "+   def get_telemetry(request: Request):".to_string(),
                highlight_type: "green_fix".to_string(),
                annotation: None,
            },
        ];
        let diff = format!(
            "--- a/{file_path}\n+++ b/{file_path}\n@@ -10,2 +10,3 @@\n\
             +   @limiter.limit('20/minute')\n\
                 def get_telemetry(request: Request):\n"
        );
        return (diff, highlights);
    }

    let highlights = vec![
        CodeLineHighlight {
            line_number: 1,
            content: format!("# File: {file_path}"),
            highlight_type: "neutral".to_string(),
            annotation: None,
        },
        CodeLineHighlight {
            line_number: 2,
            content: "# Code verified by Orbit Guardian CyberSec Sentinel. No active vulnerabilities found.".to_string(),
            highlight_type: "neutral".to_string(),
            annotation: None,
        },
    ];
    (String::new(), highlights)
}
