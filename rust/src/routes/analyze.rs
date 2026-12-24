use crate::error::ApiError;
use crate::models::{AnalysisRequest, AnalysisResponse};
use crate::routes::AppState;
use crate::services::analyzer;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;

pub async fn analyze_error(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnalysisRequest>,
) -> Result<Json<AnalysisResponse>, ApiError> {
    let ctx = state.require_auth(&headers, "analyze").await?;
    if let Some(pid) = req
        .project_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        state.require_project(&ctx, pid).await?;
    }
    if req.err_type.trim().is_empty() {
        return Err(ApiError::validation(
            "type",
            "Field must not be empty",
            "value_error",
        ));
    }
    if req.title.trim().is_empty() {
        return Err(ApiError::validation(
            "title",
            "Field must not be empty",
            "value_error",
        ));
    }
    Ok(Json(analyzer::analyze(&req, &state.llm).await))
}
