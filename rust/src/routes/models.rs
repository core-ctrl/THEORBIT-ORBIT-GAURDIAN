use crate::error::ApiError;
use crate::models::AvailableModelsResponse;
use crate::routes::AppState;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;

pub async fn get_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<AvailableModelsResponse>, ApiError> {
    state.require_auth(&headers, "models").await?;
    Ok(Json(AvailableModelsResponse {
        default_model: "guardian-native".to_string(),
        models: state.llm.get_available_models(),
    }))
}
