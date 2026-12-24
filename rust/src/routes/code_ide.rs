use crate::engines::{diff, sast};
use crate::error::ApiError;
use crate::models::{
    CodeDiagnosticItem, CodeFixRequest, CodeFixResponse, CodeScanRequest, CodeScanResponse,
};
use crate::routes::AppState;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use serde_json::{json, Value};
use std::time::Instant;

pub async fn scan_code(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CodeScanRequest>,
) -> Result<Json<CodeScanResponse>, ApiError> {
    state.require_auth(&headers, "code_scan").await?;

    if req.code.len() > state.cfg.max_code_scan_bytes {
        return Err(ApiError::PayloadTooLarge(
            "Payload too large: Source code exceeds 500 KB limit for live IDE scanning."
                .to_string(),
        ));
    }

    let file_path = req.file_path.unwrap_or_else(|| "app.js".to_string());
    let fp_clone = file_path.clone();
    let code = req.code;
    let start = Instant::now();

    let diag_objects = tokio::task::spawn_blocking(move || sast::scan_code(&code, &fp_clone))
        .await
        .map_err(|e| ApiError::Internal(format!("Code scan task failed: {e}")))?;

    let latency = (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    let diag_items: Vec<CodeDiagnosticItem> = diag_objects
        .into_iter()
        .map(|d| CodeDiagnosticItem {
            line: d.line,
            column: d.column,
            end_line: Some(d.end_line),
            end_column: Some(d.end_column),
            rule_key: Some(d.rule_key),
            rule_name: Some(d.rule_name),
            issue_type: Some(d.issue_type),
            severity: d.severity,
            category: d.category,
            cwe: d.cwe,
            owasp: d.owasp,
            title: d.title,
            explanation: d.explanation,
            effort_minutes: Some(d.effort_minutes),
            suggested_patch: d.suggested_patch,
            compliant_code: d.compliant_code,
        })
        .collect();

    let total_effort: u32 = diag_items
        .iter()
        .map(|d| d.effort_minutes.unwrap_or(0))
        .sum();
    let clean = diag_items.is_empty();
    let summary = if clean {
        "Heuristic scan: 0 configured pattern matches (does not guarantee code is vulnerability-free)".to_string()
    } else {
        format!(
            "Heuristic scan: {} pattern finding(s), Est. remediation: {} min",
            diag_items.len(),
            total_effort
        )
    };

    Ok(Json(CodeScanResponse {
        file_path,
        diagnostics: diag_items,
        clean,
        summary,
        scan_latency_ms: latency,
        total_remediation_effort_minutes: total_effort,
    }))
}

pub async fn fix_code(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CodeFixRequest>,
) -> Result<Json<CodeFixResponse>, ApiError> {
    state.require_auth(&headers, "code_fix").await?;
    let file_name = req.file_path.as_deref().unwrap_or("app.js");
    let (patched_code, diff_str) =
        diff::apply_line_fix(&req.code, req.target_line, &req.replacement, file_name);
    Ok(Json(CodeFixResponse {
        patched_code,
        status: if diff_str.is_empty() {
            "no_change"
        } else {
            "patched"
        }
        .to_string(),
        diff: diff_str,
    }))
}

pub async fn get_sample_files(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    state.require_auth(&headers, "code_samples").await?;
    Ok(Json(json!({
        "files": [
            {
                "path": "lib/orbit.js",
                "name": "orbit.js",
                "content": "import { initOrbit } from \"@orbit/sdk\";\n\n// Initialize Orbit Observability SDK for production\nexport const orbit = initOrbit({\n  dsn: process.env.NEXT_PUBLIC_ORBIT_DSN,\n  environment: process.env.NODE_ENV || \"production\",\n  tracesSampleRate: 1.0,\n});\n"
            },
            {
                "path": "pages/_app.js",
                "name": "_app.js",
                "content": "import \"@/styles/globals.css\";\nimport { orbit } from \"@/lib/orbit\";\n\nexport default function App({ Component, pageProps }) {\n  return <Component {...pageProps} />;\n}\n"
            },
            {
                "path": "pages/api/movies.js",
                "name": "movies.js",
                "content": "import { db } from \"@/lib/db\";\n\nexport default async function handler(req, res) {\n  const { query } = req.query;\n\n  // Unsafe query vulnerable to SQL Injection (Sonar S3649)\n  const sql = `SELECT * FROM movies WHERE title = '${query}'`;\n  const result = await db.query(sql);\n\n  res.status(200).json(result.rows);\n}\n"
            }
        ]
    })))
}
