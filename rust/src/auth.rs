use crate::config::AppConfig;
use crate::error::ApiError;
use axum::http::HeaderMap;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use hmac::{Hmac, Mac};
use reqwest::Client;
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use sha2::{Sha256, Sha384, Sha512};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;
type HmacSha384 = Hmac<Sha384>;
type HmacSha512 = Hmac<Sha512>;

#[derive(Debug, Clone)]
pub enum AuthKind {
    Jwt {
        raw_token: String,
        authorized_projects: Vec<String>,
    },
    Service {
        authorized_project_id: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct AuthContext {
    pub user_id: String,
    pub role: String,
    pub kind: AuthKind,
}

#[derive(Debug, Deserialize, Serialize)]
struct JwtHeader {
    alg: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct OrbitClaims {
    pub sub: Option<String>,
    pub email: Option<String>,
    pub role: Option<String>,
    pub sid: Option<String>,
    pub exp: Option<u64>,
    #[serde(default)]
    pub project_ids: Option<Vec<String>>,
}

/// Derives the HMAC signing key identically to Orbit Java `JwtService.getSigningKey()`.
/// Keys shorter than 32 bytes are zero-padded to 32 bytes.
pub fn derive_java_compatible_key(secret: &str) -> Vec<u8> {
    let raw = secret.as_bytes();
    if raw.len() >= 32 {
        raw.to_vec()
    } else {
        let mut padded = vec![0u8; 32];
        padded[..raw.len()].copy_from_slice(raw);
        padded
    }
}

pub fn verify_orbit_jwt(token: &str, secret: &str) -> Result<OrbitClaims, ApiError> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return Err(ApiError::Unauthorized(
            "Invalid authentication token.".into(),
        ));
    }

    let header_bytes = URL_SAFE_NO_PAD
        .decode(parts[0])
        .map_err(|_| ApiError::Unauthorized("Invalid authentication token.".into()))?;
    let header: JwtHeader = serde_json::from_slice(&header_bytes)
        .map_err(|_| ApiError::Unauthorized("Invalid authentication token.".into()))?;

    let signing_input = format!("{}.{}", parts[0], parts[1]);
    let sig_bytes = URL_SAFE_NO_PAD
        .decode(parts[2])
        .map_err(|_| ApiError::Unauthorized("Invalid authentication token.".into()))?;
    let key = derive_java_compatible_key(secret);

    let verified = match header.alg.as_str() {
        "HS256" => {
            let mut mac = HmacSha256::new_from_slice(&key)
                .map_err(|_| ApiError::Unauthorized("Invalid signing key.".into()))?;
            mac.update(signing_input.as_bytes());
            let expected = mac.finalize().into_bytes();
            expected.as_slice().ct_eq(&sig_bytes).into()
        }
        "HS384" => {
            let mut mac = HmacSha384::new_from_slice(&key)
                .map_err(|_| ApiError::Unauthorized("Invalid signing key.".into()))?;
            mac.update(signing_input.as_bytes());
            let expected = mac.finalize().into_bytes();
            expected.as_slice().ct_eq(&sig_bytes).into()
        }
        "HS512" => {
            let mut mac = HmacSha512::new_from_slice(&key)
                .map_err(|_| ApiError::Unauthorized("Invalid signing key.".into()))?;
            mac.update(signing_input.as_bytes());
            let expected = mac.finalize().into_bytes();
            expected.as_slice().ct_eq(&sig_bytes).into()
        }
        _ => false,
    };

    if !verified {
        return Err(ApiError::Unauthorized("Invalid or tampered token.".into()));
    }

    let claims_bytes = URL_SAFE_NO_PAD
        .decode(parts[1])
        .map_err(|_| ApiError::Unauthorized("Invalid token payload.".into()))?;
    let claims: OrbitClaims = serde_json::from_slice(&claims_bytes)
        .map_err(|_| ApiError::Unauthorized("Invalid token payload.".into()))?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    match claims.exp {
        Some(exp) if exp > now => {}
        _ => {
            return Err(ApiError::Unauthorized(
                "Authentication token expired.".into(),
            ))
        }
    }

    let sub = claims.sub.as_deref().unwrap_or("").trim();
    if sub.is_empty() {
        return Err(ApiError::Unauthorized("Token missing subject.".into()));
    }

    Ok(claims)
}

/// Authenticate every operational request. Deny by default.
pub fn authenticate_headers(headers: &HeaderMap, cfg: &AppConfig) -> Result<AuthContext, ApiError> {
    // 1. Trusted internal service token from Java Core backend
    if let Some(expected_service_tok) = &cfg.service_token {
        if let Some(supplied) = headers
            .get("x-orbit-service-token")
            .and_then(|v| v.to_str().ok())
        {
            let expected_bytes = expected_service_tok.expose_secret().as_bytes();
            let supplied_bytes = supplied.as_bytes();
            if !expected_bytes.is_empty()
                && expected_bytes.len() == supplied_bytes.len()
                && bool::from(expected_bytes.ct_eq(supplied_bytes))
            {
                let user_id = headers
                    .get("x-orbit-user-id")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ApiError::Unauthorized(
                            "Service request missing verified X-Orbit-User-Id.".into(),
                        )
                    })?
                    .to_string();

                let role = headers
                    .get("x-orbit-user-role")
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.trim().to_uppercase())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "MEMBER".to_string());

                let authorized_project_id = headers
                    .get("x-orbit-authorized-project-id")
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());

                return Ok(AuthContext {
                    user_id,
                    role,
                    kind: AuthKind::Service {
                        authorized_project_id,
                    },
                });
            }
            return Err(ApiError::Unauthorized("Invalid service token.".into()));
        }
    }

    // 2. Bearer JWT from Orbit frontend or proxied client
    let auth_header = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("Authentication required.".into()))?;

    let token = auth_header
        .strip_prefix("Bearer ")
        .or_else(|| auth_header.strip_prefix("bearer "))
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| ApiError::Unauthorized("Bearer token required.".into()))?;

    let jwt_secret = cfg.orbit_jwt_secret.as_ref().ok_or_else(|| {
        ApiError::Unauthorized(
            "Guardian authentication is not configured (set ORBIT_SECRET or ORBIT_GUARDIAN_SERVICE_TOKEN)."
                .into(),
        )
    })?;

    let claims = verify_orbit_jwt(token, jwt_secret.expose_secret())?;
    let user_id = claims.sub.unwrap_or_default();
    let role = claims
        .role
        .unwrap_or_else(|| "MEMBER".to_string())
        .to_uppercase();
    let authorized_projects = claims.project_ids.unwrap_or_default();

    Ok(AuthContext {
        user_id,
        role,
        kind: AuthKind::Jwt {
            raw_token: token.to_string(),
            authorized_projects,
        },
    })
}

/// Enforce admin/owner/service privilege for alert-buffer mutations & diagnostics triggers.
pub fn require_admin_or_service(ctx: &AuthContext) -> Result<(), ApiError> {
    match &ctx.kind {
        AuthKind::Service { .. } => Ok(()),
        AuthKind::Jwt { .. } => {
            if matches!(
                ctx.role.as_str(),
                "ADMIN" | "OWNER" | "ROLE_ADMIN" | "ROLE_OWNER"
            ) {
                Ok(())
            } else {
                Err(ApiError::Forbidden(
                    "Administrator or service authorization required.".into(),
                ))
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct OrgDto {
    id: String,
}

#[derive(Debug, Deserialize)]
struct ProjectDto {
    id: String,
}

/// Verify server-side that the authenticated principal owns or is a member of `project_id`.
/// Never trusts client-supplied `project_id` alone.
pub async fn authorize_project_access(
    ctx: &AuthContext,
    project_id: &str,
    cfg: &AppConfig,
    http: &Client,
) -> Result<(), ApiError> {
    let clean_id = project_id.trim();
    if clean_id.is_empty() {
        return Err(ApiError::Forbidden(
            "Project ID is required for authorization.".into(),
        ));
    }

    match &ctx.kind {
        AuthKind::Service {
            authorized_project_id,
        } => {
            if authorized_project_id.as_deref() == Some(clean_id) {
                return Ok(());
            }
            Err(ApiError::Forbidden(
                "Project access was not authorized by the upstream core service.".into(),
            ))
        }
        AuthKind::Jwt {
            raw_token,
            authorized_projects,
        } => {
            if authorized_projects.iter().any(|p| p == clean_id) {
                return Ok(());
            }

            let Some(core_url) = &cfg.orbit_core_api_url else {
                return Err(ApiError::Forbidden(
                    "Project ownership could not be verified server-side.".into(),
                ));
            };

            let base = core_url.trim_end_matches('/');
            let org_resp = http
                .get(format!("{base}/organizations"))
                .bearer_auth(raw_token)
                .timeout(std::time::Duration::from_secs(3))
                .send()
                .await
                .map_err(|_| {
                    ApiError::Forbidden(
                        "Unable to verify project ownership with Orbit core.".into(),
                    )
                })?;

            if !org_resp.status().is_success() {
                return Err(ApiError::Forbidden(
                    "Project ownership verification denied.".into(),
                ));
            }

            let orgs: Vec<OrgDto> = org_resp.json().await.map_err(|_| {
                ApiError::Forbidden("Invalid ownership response from Orbit core.".into())
            })?;

            for org in orgs {
                let proj_resp = http
                    .get(format!("{base}/projects"))
                    .query(&[("org_id", org.id.as_str())])
                    .bearer_auth(raw_token)
                    .timeout(std::time::Duration::from_secs(3))
                    .send()
                    .await
                    .map_err(|_| {
                        ApiError::Forbidden(
                            "Unable to verify project membership with Orbit core.".into(),
                        )
                    })?;

                if proj_resp.status().is_success() {
                    if let Ok(projects) = proj_resp.json::<Vec<ProjectDto>>().await {
                        if projects.iter().any(|p| p.id == clean_id) {
                            return Ok(());
                        }
                    }
                }
            }

            Err(ApiError::Forbidden(
                "You do not have access to the specified project.".into(),
            ))
        }
    }
}
