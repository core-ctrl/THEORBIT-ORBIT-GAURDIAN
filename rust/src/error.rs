use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ValidationErrorItem {
    pub loc: Vec<String>,
    pub msg: String,
    #[serde(rename = "type")]
    pub err_type: String,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum ErrorDetail {
    Message(String),
    Validation(Vec<ValidationErrorItem>),
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub detail: ErrorDetail,
}

#[derive(Debug)]
pub enum ApiError {
    Unauthorized(String),
    Forbidden(String),
    PayloadTooLarge(String),
    TooManyRequests(String),
    Validation(Vec<ValidationErrorItem>),
    BadRequest(String),
    Internal(String),
}

impl ApiError {
    pub fn validation(field: &str, msg: impl Into<String>, err_type: &str) -> Self {
        Self::Validation(vec![ValidationErrorItem {
            loc: vec!["body".to_string(), field.to_string()],
            msg: msg.into(),
            err_type: err_type.to_string(),
        }])
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, detail) = match self {
            ApiError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, ErrorDetail::Message(m)),
            ApiError::Forbidden(m) => (StatusCode::FORBIDDEN, ErrorDetail::Message(m)),
            ApiError::PayloadTooLarge(m) => {
                (StatusCode::PAYLOAD_TOO_LARGE, ErrorDetail::Message(m))
            }
            ApiError::TooManyRequests(m) => {
                (StatusCode::TOO_MANY_REQUESTS, ErrorDetail::Message(m))
            }
            ApiError::Validation(items) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                ErrorDetail::Validation(items),
            ),
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, ErrorDetail::Message(m)),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, ErrorDetail::Message(m)),
        };
        (status, Json(ErrorBody { detail })).into_response()
    }
}
