use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use hmac::{Hmac, Mac};
use http_body_util::BodyExt;
use orbit_guardian::auth::derive_java_compatible_key;
use orbit_guardian::config::AppConfig;
use orbit_guardian::routes::{build_router, AppState};
use secrecy::SecretString;
use serde_json::{json, Value};
use sha2::Sha256;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tower::ServiceExt;

fn test_config(core_url: Option<String>) -> AppConfig {
    let mut cfg = AppConfig::from_env();
    cfg.orbit_jwt_secret = Some(SecretString::from(
        "test-orbit-jwt-secret-key-for-tests".to_string(),
    ));
    cfg.service_token = Some(SecretString::from("test-service-secret-token".to_string()));
    cfg.orbit_core_api_url = core_url;
    cfg.anthropic_api_key = None;
    cfg.openai_api_key = None;
    cfg.gemini_api_key = None;
    cfg.alert_smtp_host = String::new();
    cfg.rate_limit_rpm = 120;
    cfg
}

fn sign_jwt(
    secret: &str,
    sub: &str,
    role: &str,
    exp_offset_secs: i64,
    project_ids: Option<Vec<&str>>,
) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    let mut payload_val = json!({
        "sub": sub,
        "email": "user@orbit.local",
        "role": role,
        "exp": (now + exp_offset_secs) as u64,
    });
    if let Some(pids) = project_ids {
        payload_val["project_ids"] = json!(pids);
    }
    let payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload_val).unwrap());
    let signing_input = format!("{header}.{payload}");
    let key = derive_java_compatible_key(secret);
    let mut mac = Hmac::<Sha256>::new_from_slice(&key).unwrap();
    mac.update(signing_input.as_bytes());
    let sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    format!("{signing_input}.{sig}")
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_is_public_and_operational_routes_deny_by_default() {
    let app = build_router(AppState::new(test_config(None)));

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let body = read_json(health_res).await;
    assert_eq!(body["status"], "healthy");

    // Operational routes reject missing credentials with 401
    for (method, uri) in [
        ("GET", "/api/v1/guardian/models"),
        ("GET", "/api/v1/guardian/security/alerts"),
        ("GET", "/api/v1/guardian/neural/status"),
        ("POST", "/api/v1/guardian/chat"),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED, "{method} {uri}");
    }
}

#[tokio::test]
async fn rejects_expired_and_tampered_tokens_and_cross_tenant_projects() {
    let secret = "test-orbit-jwt-secret-key-for-tests";
    let app = build_router(AppState::new(test_config(None)));

    let expired = sign_jwt(secret, "user-1", "MEMBER", -60, Some(vec!["proj-1"]));
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/guardian/models")
                .header("Authorization", format!("Bearer {expired}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // Valid token for proj-1 attempting access to proj-2 must be 403 Forbidden
    let valid = sign_jwt(secret, "user-1", "MEMBER", 600, Some(vec!["proj-1"]));
    let cross = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/anomalies")
                .header("Authorization", format!("Bearer {valid}"))
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "project_id": "proj-2",
                        "metric_name": "cpu",
                        "values": [10.0, 11.0, 50.0]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cross.status(), StatusCode::FORBIDDEN);

    // Non-admin cannot clear alerts (403), admin can (200)
    let clear_member = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/security/clear")
                .header("Authorization", format!("Bearer {valid}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(clear_member.status(), StatusCode::FORBIDDEN);

    let admin_tok = sign_jwt(secret, "admin-1", "ADMIN", 600, None);
    let clear_admin = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/security/clear")
                .header("Authorization", format!("Bearer {admin_tok}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(clear_admin.status(), StatusCode::OK);
}

#[tokio::test]
async fn end_to_end_routes_validation_oversized_and_concurrent_alerts() {
    let secret = "test-orbit-jwt-secret-key-for-tests";
    let app = build_router(AppState::new(test_config(None)));
    let tok = sign_jwt(secret, "user-1", "ADMIN", 600, Some(vec!["proj-1"]));

    // 1. Validation error (422) on NaN/out-of-range sensitivity
    let bad_anom = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/anomalies")
                .header("Authorization", format!("Bearer {tok}"))
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "project_id": "proj-1",
                        "metric_name": "cpu",
                        "values": [10.0, 11.0, 12.0],
                        "sensitivity": 25.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_anom.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // 2. Code scan 500 KB limit -> 413
    let huge = "a".repeat(500_100);
    let oversized = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/code/scan")
                .header("Authorization", format!("Bearer {tok}"))
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({ "code": huge, "file_path": "big.js" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 3. Heal without weights -> honest unavailable status
    let heal_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/heal")
                .header("Authorization", format!("Bearer {tok}"))
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "issue_id": "ISS-1",
                        "project_id": "proj-1",
                        "title": "SQLi",
                        "culprit": "app.js:12",
                        "code_context": "const q = 'SELECT * FROM u WHERE id=' + id;"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(heal_res.status(), StatusCode::OK);
    let heal_json = read_json(heal_res).await;
    assert_eq!(heal_json["status"], "unavailable");
    assert_eq!(heal_json["patch_diff"], "");

    // 4. Concurrent security inspections & ring-buffer cap (50)
    let mut handles = Vec::new();
    for i in 0..60 {
        let app_c = app.clone();
        let tok_c = tok.clone();
        handles.push(tokio::spawn(async move {
            app_c
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/v1/guardian/security/inspect")
                        .header("Authorization", format!("Bearer {tok_c}"))
                        .header("Content-Type", "application/json")
                        .body(Body::from(
                            json!({
                                "url": format!("/api/v1/users/{i}"),
                                "method": "GET",
                                "client_ip": "198.51.100.10",
                                "headers": {"X-Forwarded-For": "127.0.0.1"},
                                "send_alert": true
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.await.unwrap().status(), StatusCode::OK);
    }
    let alerts_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/guardian/security/alerts?limit=50")
                .header("Authorization", format!("Bearer {tok}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(alerts_res.status(), StatusCode::OK);
    let alerts = read_json(alerts_res).await;
    assert_eq!(alerts.as_array().unwrap().len(), 50);
}

#[tokio::test]
async fn provider_timeout_and_malformed_response_fall_back_safely_without_leaking_keys() {
    // Mock slow/broken Gemini + Anthropic servers
    let mock_router = axum::Router::new().route(
        "/v1beta/models/{model}",
        axum::routing::post(|req: Request<Body>| async move {
            // Ensure API key is NEVER passed in the URL query string
            assert!(
                req.uri().query().is_none(),
                "API key must not be in URL query"
            );
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            (StatusCode::INTERNAL_SERVER_ERROR, "broken")
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_router).await;
    });

    let mut cfg = test_config(None);
    cfg.gemini_api_key = Some(SecretString::from(
        "super-secret-gemini-key-xyz".to_string(),
    ));
    cfg.gemini_base_url = format!("http://{mock_addr}");
    cfg.llm_timeout_secs = 1;
    cfg.ollama_base_url = format!("http://{mock_addr}");
    cfg.ollama_timeout_secs = 1;

    let app = build_router(AppState::new(cfg));
    let tok = sign_jwt(
        "test-orbit-jwt-secret-key-for-tests",
        "user-1",
        "MEMBER",
        600,
        None,
    );

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/guardian/chat")
                .header("Authorization", format!("Bearer {tok}"))
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "question": "Why are latency metrics high?",
                        "selected_model": "google-gemini"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = read_json(res).await;
    assert_eq!(body["provider"], "guardian-native");
    let raw = body.to_string();
    assert!(!raw.contains("super-secret-gemini-key-xyz"));
}

#[tokio::test]
async fn websocket_neural_stream_auth_and_demo_frames() {
    let app = build_router(AppState::new(test_config(None)));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });

    // Unauthenticated WS upgrade rejected
    let unauth =
        tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/guardian/ws/visualize")).await;
    assert!(unauth.is_err());

    // Authenticated WS upgrade receives connected + ping/pong + demo token
    let tok = sign_jwt(
        "test-orbit-jwt-secret-key-for-tests",
        "user-1",
        "MEMBER",
        600,
        None,
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(format!(
        "ws://{addr}/api/v1/guardian/ws/visualize?token={tok}"
    ))
    .await
    .unwrap();

    let first = ws.next().await.unwrap().unwrap();
    let connected: Value = serde_json::from_str(first.to_text().unwrap()).unwrap();
    assert_eq!(connected["type"], "connected");
    assert_eq!(connected["is_demo"], true);

    ws.send(WsMessage::Text(
        json!({"action": "ping"}).to_string().into(),
    ))
    .await
    .unwrap();
    let pong_msg = ws.next().await.unwrap().unwrap();
    let pong: Value = serde_json::from_str(pong_msg.to_text().unwrap()).unwrap();
    assert_eq!(pong["type"], "pong");

    let _ = ws.close(None).await;
    let _ = shutdown_tx.send(());
    server.await.unwrap();
}
