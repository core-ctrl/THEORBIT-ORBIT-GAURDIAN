use crate::engines::{dsn_scanner, sca};
use crate::error::ApiError;
use crate::models::{
    DsnProjectScanRequest, ScaScanRequest, SecurityInspectRequest, SecurityInspectResponse,
};
use crate::routes::AppState;
use crate::services::alerts::AlertInput;
use crate::services::security;
use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
pub struct AlertsQuery {
    #[serde(default = "default_alert_limit")]
    pub limit: usize,
}

fn default_alert_limit() -> usize {
    20
}

pub async fn inspect_security(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SecurityInspectRequest>,
) -> Result<Json<SecurityInspectResponse>, ApiError> {
    let ctx = state.require_auth(&headers, "security_inspect").await?;
    if let Some(pid) = req
        .project_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        state.require_project(&ctx, pid).await?;
    }
    if req.url.trim().is_empty() {
        return Err(ApiError::validation(
            "url",
            "Field must not be empty",
            "value_error",
        ));
    }
    Ok(Json(
        security::inspect(&req, &state.cfg, &state.llm, &state.alerts).await,
    ))
}

pub async fn get_alerts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AlertsQuery>,
) -> Result<Json<Vec<Value>>, ApiError> {
    state.require_auth(&headers, "security_alerts").await?;
    Ok(Json(state.alerts.get_recent_alerts(query.limit).await))
}

pub async fn trigger_test_alert(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let ctx = state.require_auth(&headers, "security_alerts_test").await?;
    state.require_admin(&ctx)?;
    let mitigations = vec![
        "EM OFF CHEYALI: Disable direct trust of unverified X-Forwarded-For headers".to_string(),
        "EM FIX CHEYALI: Add cryptographic HMAC signature verification to all internal endpoints"
            .to_string(),
    ];
    let rec = state
        .alerts
        .dispatch_alert(
            &state.cfg,
            AlertInput {
                threat_level: "CRITICAL",
                title: "Test Alert: Localhost Header Spoofing Simulated",
                message: "Simulated attacker injected X-Forwarded-For: 127.0.0.1 to attempt administrative bypass.",
                attacker_ip: "192.168.1.155",
                targeted_endpoint: "/api/v1/internal/admin",
                mitigation_steps: &mitigations,
            },
        )
        .await;
    Ok(Json(rec))
}

pub async fn clear_alerts(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let ctx = state.require_auth(&headers, "security_clear").await?;
    state.require_admin(&ctx)?;
    let cleared = state.alerts.clear_alerts().await;
    Ok(Json(json!({
        "message": "Alert log cleared successfully.",
        "cleared_count": cleared,
    })))
}

pub async fn run_dsn_project_scan(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<DsnProjectScanRequest>,
) -> Result<Json<dsn_scanner::DsnAuditReport>, ApiError> {
    let ctx = state.require_auth(&headers, "dsn_scan").await?;
    state.require_project(&ctx, &req.project_id).await?;
    let files = req.source_files.unwrap_or_default();
    let manifest_type = req
        .manifest_type
        .unwrap_or_else(|| "package.json".to_string());
    let report = tokio::task::spawn_blocking(move || {
        dsn_scanner::execute_dsn_audit(
            &req.project_id,
            &req.dsn,
            &files,
            req.manifest_content.as_deref(),
            &manifest_type,
            req.endpoint_url.as_deref(),
        )
    })
    .await
    .map_err(|e| ApiError::Internal(format!("DSN audit task failed: {e}")))?;
    Ok(Json(report))
}

pub async fn run_sca_scan(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ScaScanRequest>,
) -> Result<Json<Value>, ApiError> {
    state.require_auth(&headers, "sca_scan").await?;
    let m_type = req
        .manifest_type
        .clone()
        .unwrap_or_else(|| "package.json".to_string());
    let findings = sca::scan_manifest(&req.manifest_content, &m_type);
    Ok(Json(json!({
        "manifest_type": req.manifest_type,
        "vulnerabilities_found": findings.len(),
        "clean": findings.is_empty(),
        "findings": findings,
    })))
}
