use crate::llm::prompts::{wrap_untrusted_data, DIAGNOSIS_SYSTEM_PROMPT};
use crate::llm::LlmGateway;
use crate::models::{AnalysisRequest, AnalysisResponse};
use serde_json::json;
use std::time::Instant;

pub struct HeuristicResult {
    pub root_cause: String,
    pub explanation: String,
    pub code_fix: String,
}

pub fn heuristic_diagnose(
    error_type: &str,
    message: &str,
    culprit: Option<&str>,
) -> HeuristicResult {
    let culprit_str = culprit.unwrap_or("unknown_file:unknown_function");
    let combined = format!("{error_type} {message}").to_lowercase();

    if combined.contains("division") || combined.contains("zero") {
        HeuristicResult {
            root_cause: format!("Division by zero evaluated inside `{culprit_str}`."),
            explanation: "A mathematical division operation (`/` or `//`) was executed where the denominator evaluated to 0. In most runtime engines (Python, Java, Node.js), this triggers an unhandled arithmetic exception.".to_string(),
            code_fix: "```python\n# Safe Division Check:\ndef calculate_ratio(numerator, denominator, default=0.0):\n    if not denominator or denominator == 0:\n        return default\n    return numerator / denominator\n```".to_string(),
        }
    } else if ["nullpointer", "none", "attributeerror", "undefined"]
        .iter()
        .any(|k| combined.contains(k))
    {
        HeuristicResult {
            root_cause: format!("Null / None reference dereference in `{culprit_str}`."),
            explanation: "Code attempted to read a property or call a method on a variable that evaluated to null or None. This commonly happens when a database query, API response, or cache lookup returns empty/None.".to_string(),
            code_fix: "```python\n# Defensive Null/None Guard:\nrecord = fetch_record_from_source(record_id)\nif record is not None:\n    value = record.get_property()\nelse:\n    logger.warning(f'Record not found for {record_id}')\n    value = default_fallback\n```".to_string(),
        }
    } else if ["keyerror", "indexerror", "index out of range"]
        .iter()
        .any(|k| combined.contains(k))
    {
        HeuristicResult {
            root_cause: format!("Missing key or out-of-bounds offset lookup in `{culprit_str}`."),
            explanation: "A dictionary key or list index was accessed directly without verifying that the index or key exists. In collections with dynamic sizes, unvalidated indexing causes abrupt application crashes.".to_string(),
            code_fix: "```python\n# For Dictionary Lookups:\ntarget_value = collection.get('key_name', default_fallback)\n\n# For Array/List Indexing:\nif target_index < len(items_list):\n    target_value = items_list[target_index]\n```".to_string(),
        }
    } else if ["timeout", "deadline", "timed out"]
        .iter()
        .any(|k| combined.contains(k))
    {
        HeuristicResult {
            root_cause: format!("Downstream service network connection or socket timeout in `{culprit_str}`."),
            explanation: "A network call or database query exceeded its configured deadline before receiving a response. This indicates downstream network saturation, deadlocks, or slow unindexed queries.".to_string(),
            code_fix: "```python\n# Resilience with Retries & Circuit Breaking:\nimport httpx\ntransport = httpx.AsyncHTTPTransport(retries=3)\nasync with httpx.AsyncClient(timeout=5.0, transport=transport) as client:\n    response = await client.get(service_url)\n```".to_string(),
        }
    } else if [
        "database is locked",
        "connection refused",
        "operationalerror",
    ]
    .iter()
    .any(|k| combined.contains(k))
    {
        HeuristicResult {
            root_cause: format!("Database lock contention or pool exhaustion in `{culprit_str}`."),
            explanation: "Multiple concurrent workers attempted to acquire exclusive write locks or saturated the connection pool. Typical in SQLite under high concurrency or PostgreSQL pool exhaustion without pooling.".to_string(),
            code_fix: "```python\n# Use Connection Pooling & Async Queueing:\n# Route telemetry writes through an async batch queue rather than direct synchronous commits.\n```".to_string(),
        }
    } else {
        HeuristicResult {
            root_cause: format!("Unhandled runtime `{error_type}` in `{culprit_str}`."),
            explanation: format!("An unhandled exception was captured during execution: {message}"),
            code_fix: format!(
                "```python\ntry:\n    execute_guarded_operation()\nexcept Exception as exc:\n    logger.error(f'Handled failure in {culprit_str}: {{exc}}', exc_info=True)\n    # Graceful degradation logic\n```"
            ),
        }
    }
}

pub async fn analyze(req: &AnalysisRequest, llm: &LlmGateway) -> AnalysisResponse {
    let start = Instant::now();
    let culprit_str = req.culprit.as_deref().unwrap_or("unknown:culprit");
    let stack_raw = match &req.stack_trace {
        Some(st) => serde_json::to_string_pretty(st).unwrap_or_else(|_| "[]".to_string()),
        None => "No stack trace provided.".to_string(),
    };
    let env_str = req.environment.as_deref().unwrap_or("production");

    let user_prompt = format!(
        "Exception: {}\nMessage: {}\nCulprit: {}\nEnvironment: {}\nStack Trace:\n{}",
        wrap_untrusted_data("exception_type", &req.err_type, 256),
        wrap_untrusted_data("exception_message", &req.title, 1024),
        wrap_untrusted_data("culprit", culprit_str, 512),
        wrap_untrusted_data("environment", env_str, 128),
        wrap_untrusted_data("stack_trace", &stack_raw, 8000),
    );

    let (llm_text, provider) = llm
        .generate_completion(
            DIAGNOSIS_SYSTEM_PROMPT,
            &user_prompt,
            req.selected_model.as_deref(),
        )
        .await;
    let elapsed_ms = (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    if !llm_text.is_empty() && provider != "none" && provider != "guardian-native" {
        return AnalysisResponse {
            root_cause: format!("AI Identified Root Cause in `{culprit_str}`"),
            detailed_explanation: "Deep model analysis extracted from exception stack frames."
                .to_string(),
            suggested_fix: "See formatted code fix below.".to_string(),
            formatted_markdown: llm_text,
            confidence: 0.0,
            provider: provider.clone(),
            latency_ms: elapsed_ms,
            highlighted_code: Some(json!({
                "culprit": culprit_str,
                "model_used": provider,
            })),
        };
    }

    let h = heuristic_diagnose(&req.err_type, &req.title, req.culprit.as_deref());
    let markdown = format!(
        "### 🔍 Root Cause Analysis\n\n{}\n\n### 💡 Detailed Explanation\n\n{}\n\n### 🛠️ Suggested Code Fix\n\n{}",
        h.root_cause, h.explanation, h.code_fix
    );

    AnalysisResponse {
        root_cause: h.root_cause,
        detailed_explanation: h.explanation,
        suggested_fix: h.code_fix,
        formatted_markdown: markdown,
        confidence: 0.0,
        provider: "guardian-native".to_string(),
        latency_ms: elapsed_ms,
        highlighted_code: Some(json!({
            "culprit": culprit_str,
            "model_used": "guardian-native",
        })),
    }
}
