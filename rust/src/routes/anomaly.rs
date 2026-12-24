use crate::error::ApiError;
use crate::models::{AnomalyRequest, AnomalyResponse};
use crate::routes::AppState;
use crate::services::anomaly;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;

pub async fn detect_anomalies(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnomalyRequest>,
) -> Result<Json<AnomalyResponse>, ApiError> {
    let ctx = state.require_auth(&headers, "anomalies").await?;
    state.require_project(&ctx, &req.project_id).await?;
    anomaly::validate_anomaly_request(&req)?;
    Ok(Json(anomaly::detect(&req)))
}
