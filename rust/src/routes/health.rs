use crate::models::GuardianHealthResponse;
use crate::routes::AppState;
use axum::extract::State;
use axum::Json;

pub async fn health(State(state): State<AppState>) -> Json<GuardianHealthResponse> {
    Json(GuardianHealthResponse {
        status: "healthy".to_string(),
        version: "3.0.0-cybersec-sentinel".to_string(),
        active_providers: state.llm.get_configured_providers(),
        capabilities: vec![
            "Cybersecurity & Localhost Request Tampering Inspection".to_string(),
            "Multi-Model Switching (Native, Gemini, Claude, GPT-4o, Ollama)".to_string(),
            "Instant Email & In-App Security Incident Alerting".to_string(),
            "Source Code Highlighting: Red (Vulnerable) & Green (Defensive Fix)".to_string(),
            "Actionable 'EM OFF CHEYALI' (Killswitches) & 'EM FIX CHEYALI' (Patches)".to_string(),
            "Deep Stack Trace AST Diagnosis & Autonomous Self-Healing Git Diffs".to_string(),
            "Statistical Z-Score Telemetry Anomaly Detection".to_string(),
            "Interactive SRE Copilot Chat".to_string(),
        ],
    })
}

pub async fn guardian_status(state: State<AppState>) -> Json<GuardianHealthResponse> {
    health(state).await
}
