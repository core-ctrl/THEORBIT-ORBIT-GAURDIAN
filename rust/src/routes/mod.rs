use crate::auth::{
    authenticate_headers, authorize_project_access, require_admin_or_service, AuthContext,
};
use crate::config::AppConfig;
use crate::error::ApiError;
use crate::inference::ModelRegistry;
use crate::llm::LlmGateway;
use crate::rate_limit::RateLimiter;
use crate::services::alerts::AlertService;
use axum::http::HeaderMap;
use reqwest::Client;
use std::sync::Arc;

pub mod analyze;
pub mod anomaly;
pub mod chat;
pub mod code_ide;
pub mod heal;
pub mod health;
pub mod models;
pub mod neural_stream;
pub mod security;

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<AppConfig>,
    pub http: Client,
    pub llm: LlmGateway,
    pub alerts: Arc<AlertService>,
    pub models: Arc<ModelRegistry>,
    pub rate_limiter: Arc<RateLimiter>,
}

impl AppState {
    pub fn new(cfg: AppConfig) -> Self {
        let cfg = Arc::new(cfg);
        let http = Client::builder()
            .pool_max_idle_per_host(16)
            .build()
            .expect("reqwest Client build");
        let llm = LlmGateway::new(http.clone(), Arc::clone(&cfg));
        let alerts = Arc::new(AlertService::new());
        let models = Arc::new(ModelRegistry::load_from_config(&cfg));
        let rate_limiter = Arc::new(RateLimiter::new(cfg.rate_limit_rpm));
        Self {
            cfg,
            http,
            llm,
            alerts,
            models,
            rate_limiter,
        }
    }

    pub async fn require_auth(
        &self,
        headers: &HeaderMap,
        route_group: &str,
    ) -> Result<AuthContext, ApiError> {
        let ctx = authenticate_headers(headers, &self.cfg)?;
        let key = format!("{route_group}:{}", ctx.user_id);
        if !self.rate_limiter.allow(&key).await {
            return Err(ApiError::TooManyRequests(
                "Rate limit exceeded. Please wait before retrying.".to_string(),
            ));
        }
        Ok(ctx)
    }

    pub async fn require_project(
        &self,
        ctx: &AuthContext,
        project_id: &str,
    ) -> Result<(), ApiError> {
        authorize_project_access(ctx, project_id, &self.cfg, &self.http).await
    }

    pub fn require_admin(&self, ctx: &AuthContext) -> Result<(), ApiError> {
        require_admin_or_service(ctx)
    }
}

async fn require_http_auth(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<axum::response::Response, ApiError> {
    authenticate_headers(req.headers(), &state.cfg)?;
    Ok(next.run(req).await)
}

pub fn build_router(state: AppState) -> axum::Router {
    use axum::extract::DefaultBodyLimit;
    use axum::http::{header, HeaderValue, Method};
    use axum::middleware;
    use axum::routing::{get, post};
    use tower_http::cors::{AllowOrigin, CorsLayer};
    use tower_http::services::ServeDir;
    use tower_http::trace::TraceLayer;

    let max_body = state.cfg.max_body_bytes;
    let origins: Vec<HeaderValue> = state
        .cfg
        .cors_origins
        .iter()
        .filter_map(|o| HeaderValue::from_str(o).ok())
        .collect();

    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            header::ACCEPT,
            header::HeaderName::from_static("x-orbit-service-token"),
            header::HeaderName::from_static("x-orbit-user-id"),
            header::HeaderName::from_static("x-orbit-user-role"),
            header::HeaderName::from_static("x-orbit-authorized-project-id"),
        ])
        .allow_credentials(true);

    let protected = axum::Router::new()
        // Models
        .route("/api/v1/guardian/models", get(models::get_models))
        // Core SRE & Analysis
        .route("/api/v1/guardian/analyze", post(analyze::analyze_error))
        .route("/api/v1/guardian/heal", post(heal::auto_heal))
        .route(
            "/api/v1/guardian/anomalies",
            post(anomaly::detect_anomalies),
        )
        .route("/api/v1/guardian/chat", post(chat::sre_chat))
        // Security Watchdog & Audits
        .route(
            "/api/v1/guardian/security/inspect",
            post(security::inspect_security),
        )
        .route(
            "/api/v1/guardian/security/alerts",
            get(security::get_alerts),
        )
        .route(
            "/api/v1/guardian/security/alerts/test",
            post(security::trigger_test_alert),
        )
        .route(
            "/api/v1/guardian/security/clear",
            post(security::clear_alerts),
        )
        .route(
            "/api/v1/guardian/security/alerts/clear",
            post(security::clear_alerts),
        )
        .route(
            "/api/v1/guardian/security/dsn-scan",
            post(security::run_dsn_project_scan),
        )
        .route(
            "/api/v1/guardian/security/sca-scan",
            post(security::run_sca_scan),
        )
        // IDE Code Scan & Fix
        .route("/api/v1/guardian/code/scan", post(code_ide::scan_code))
        .route("/api/v1/guardian/code/fix", post(code_ide::fix_code))
        .route(
            "/api/v1/guardian/code/sample-files",
            get(code_ide::get_sample_files),
        )
        // Neural status
        .route(
            "/api/v1/guardian/neural/status",
            get(neural_stream::get_neural_status),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_http_auth,
        ));

    let mut router = axum::Router::new()
        // Public health & visualizer HTML / WebSockets (WS handles ?token= auth)
        .route("/health", get(health::health))
        .route("/api/v1/guardian/status", get(health::guardian_status))
        .route("/api/v1/guardian/health", get(health::guardian_status))
        .route("/neural-core", get(neural_stream::serve_neural_visualizer))
        .route("/visualize", get(neural_stream::serve_neural_visualizer))
        .route(
            "/interactive-brain",
            get(neural_stream::serve_neural_visualizer),
        )
        .route(
            "/api/v1/guardian/ws/visualize",
            get(neural_stream::ws_neural_stream),
        )
        .route("/ws/neural-stream", get(neural_stream::ws_neural_stream))
        .merge(protected);

    if state.cfg.visualizer_dir.exists() {
        router = router.nest_service("/static", ServeDir::new(&state.cfg.visualizer_dir));
    }

    router
        .layer(DefaultBodyLimit::max(max_body))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
