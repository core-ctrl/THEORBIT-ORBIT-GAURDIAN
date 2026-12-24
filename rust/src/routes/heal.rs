use crate::error::ApiError;
use crate::models::{HealRequest, HealResponse};
use crate::routes::AppState;
use crate::services::healer;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;

pub async fn auto_heal(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<HealRequest>,
) -> Result<Json<HealResponse>, ApiError> {
    let ctx = state.require_auth(&headers, "heal").await?;
    state.require_project(&ctx, &req.project_id).await?;
    if req.issue_id.trim().is_empty() {
        return Err(ApiError::validation(
            "issue_id",
            "Field must not be empty",
            "value_error",
        ));
    }
    Ok(Json(healer::heal(&req, &state.models)))
}
