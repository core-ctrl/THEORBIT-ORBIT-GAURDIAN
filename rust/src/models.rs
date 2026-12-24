use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

// ==========================================
// Health & Models
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GuardianHealthResponse {
    pub status: String,
    pub version: String,
    pub active_providers: Vec<String>,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelOption {
    pub id: String,
    pub name: String,
    pub provider_type: String,
    pub badge: Option<String>,
    pub available: bool,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AvailableModelsResponse {
    pub default_model: String,
    pub models: Vec<ModelOption>,
}

// ==========================================
// Diagnostics & Self-Healing
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisRequest {
    #[serde(rename = "type")]
    pub err_type: String,
    pub title: String,
    #[serde(default)]
    pub culprit: Option<String>,
    #[serde(default)]
    pub stack_trace: Option<Vec<HashMap<String, Value>>>,
    #[serde(default = "default_env")]
    pub environment: Option<String>,
    #[serde(default = "default_platform")]
    pub platform: Option<String>,
    #[serde(default)]
    pub user_context: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub selected_model: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
}

fn default_env() -> Option<String> {
    Some("production".to_string())
}

fn default_platform() -> Option<String> {
    Some("python".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnalysisResponse {
    pub root_cause: String,
    pub detailed_explanation: String,
    pub suggested_fix: String,
    pub formatted_markdown: String,
    pub confidence: f64,
    pub provider: String,
    pub latency_ms: f64,
    #[serde(default)]
    pub highlighted_code: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealRequest {
    pub issue_id: String,
    pub project_id: String,
    pub title: String,
    #[serde(default)]
    pub culprit: Option<String>,
    #[serde(default)]
    pub code_context: Option<String>,
    #[serde(default)]
    pub stack_trace: Option<String>,
    #[serde(default)]
    pub selected_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HealResponse {
    pub status: String,
    pub patch_diff: String,
    pub affected_file: String,
    pub commit_message: String,
    pub pr_title: String,
    pub pr_body: String,
    pub test_suggestions: Vec<String>,
    #[serde(default)]
    pub what_to_turn_off: Option<Vec<String>>,
    #[serde(default)]
    pub what_to_fix: Option<Vec<String>>,
}

// ==========================================
// Statistical Anomaly Detection
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyRequest {
    pub project_id: String,
    pub metric_name: String,
    pub values: Vec<f64>,
    #[serde(default)]
    pub timestamps: Option<Vec<String>>,
    #[serde(default = "default_sensitivity")]
    pub sensitivity: Option<f64>,
}

fn default_sensitivity() -> Option<f64> {
    Some(2.5)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnomalyResponse {
    pub is_anomaly: bool,
    pub confidence: f64,
    pub anomaly_indices: Vec<usize>,
    pub baseline_mean: f64,
    pub latest_value: f64,
    pub summary: String,
}

// ==========================================
// SRE Copilot Chat
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SreChatRequest {
    pub question: String,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub recent_errors: Option<Vec<HashMap<String, Value>>>,
    #[serde(default)]
    pub recent_metrics: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub selected_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SreChatResponse {
    pub answer: String,
    pub action_items: Vec<String>,
    pub root_cause_hypothesis: Option<String>,
    pub provider: String,
}

// ==========================================
// Cybersecurity & Tampering Watchdog
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityInspectRequest {
    pub url: String,
    #[serde(default = "default_method")]
    pub method: String,
    #[serde(default = "default_client_ip")]
    pub client_ip: Option<String>,
    #[serde(default)]
    pub headers: Option<HashMap<String, String>>,
    #[serde(default)]
    pub payload: Option<Value>,
    #[serde(default)]
    pub query_params: Option<HashMap<String, String>>,
    #[serde(default = "default_rps")]
    pub request_rate_per_sec: Option<f64>,
    #[serde(default)]
    pub culprit_file: Option<String>,
    #[serde(default)]
    pub source_code: Option<String>,
    #[serde(default)]
    pub selected_model: Option<String>,
    #[serde(default = "default_send_alert")]
    pub send_alert: Option<bool>,
    #[serde(default)]
    pub project_id: Option<String>,
}

fn default_method() -> String {
    "GET".to_string()
}
fn default_client_ip() -> Option<String> {
    Some("127.0.0.1".to_string())
}
fn default_rps() -> Option<f64> {
    Some(1.0)
}
fn default_send_alert() -> Option<bool> {
    Some(true)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeLineHighlight {
    pub line_number: usize,
    pub content: String,
    pub highlight_type: String,
    pub annotation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SecurityInspectResponse {
    pub is_threat: bool,
    pub threat_level: String,
    pub threat_types: Vec<String>,
    pub attack_summary: String,
    pub attacker_ip: String,
    pub targeted_endpoint: String,
    pub what_to_turn_off: Vec<String>,
    pub what_to_fix: Vec<String>,
    pub code_diff: Option<String>,
    pub highlighted_code_lines: Vec<CodeLineHighlight>,
    pub alert_dispatched: bool,
    pub alert_channel: Option<String>,
    pub alert_preview: Option<Value>,
    pub provider: String,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnSourceFile {
    #[serde(default = "default_file_path")]
    pub path: String,
    #[serde(default)]
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnProjectScanRequest {
    pub project_id: String,
    pub dsn: String,
    #[serde(default)]
    pub source_files: Option<Vec<DsnSourceFile>>,
    #[serde(default)]
    pub manifest_content: Option<String>,
    #[serde(default = "default_manifest_type")]
    pub manifest_type: Option<String>,
    #[serde(default)]
    pub endpoint_url: Option<String>,
}

fn default_manifest_type() -> Option<String> {
    Some("package.json".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaScanRequest {
    pub manifest_content: String,
    #[serde(default = "default_manifest_type")]
    pub manifest_type: Option<String>,
}

// ==========================================
// Code IDE SAST / Diff Schemas
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeDiagnosticItem {
    pub line: usize,
    pub column: usize,
    pub end_line: Option<usize>,
    pub end_column: Option<usize>,
    pub rule_key: Option<String>,
    pub rule_name: Option<String>,
    pub issue_type: Option<String>,
    pub severity: String,
    pub category: String,
    pub cwe: Vec<String>,
    pub owasp: Vec<String>,
    pub title: String,
    pub explanation: String,
    pub effort_minutes: Option<u32>,
    pub suggested_patch: Option<String>,
    pub compliant_code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeScanRequest {
    pub code: String,
    #[serde(default = "default_file_path_opt")]
    pub file_path: Option<String>,
    #[serde(default = "default_language")]
    pub language: Option<String>,
}

fn default_file_path() -> String {
    "app.js".to_string()
}
fn default_file_path_opt() -> Option<String> {
    Some("app.js".to_string())
}
fn default_language() -> Option<String> {
    Some("javascript".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeScanResponse {
    pub file_path: String,
    pub diagnostics: Vec<CodeDiagnosticItem>,
    pub clean: bool,
    pub summary: String,
    pub scan_latency_ms: f64,
    pub total_remediation_effort_minutes: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeFixRequest {
    pub code: String,
    pub target_line: usize,
    pub replacement: String,
    #[serde(default = "default_file_path_opt")]
    pub file_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeFixResponse {
    pub patched_code: String,
    pub diff: String,
    pub status: String,
}
