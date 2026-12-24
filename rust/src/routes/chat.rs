use crate::error::ApiError;
use crate::models::{SreChatRequest, SreChatResponse};
use crate::routes::AppState;
use crate::services::assistant;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;

pub async fn sre_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SreChatRequest>,
) -> Result<Json<SreChatResponse>, ApiError> {
    let ctx = state.require_auth(&headers, "chat").await?;
    if let Some(pid) = req
        .project_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        state.require_project(&ctx, pid).await?;
    }
    if req.question.trim().is_empty() {
        return Err(ApiError::validation(
            "question",
            "Field must not be empty",
            "value_error",
        ));
    }
    Ok(Json(assistant::chat(&req, &state.llm).await))
}
