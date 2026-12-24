use orbit_guardian::models::{
    AnalysisResponse, AnomalyRequest, AnomalyResponse, AvailableModelsResponse,
    GuardianHealthResponse, HealResponse, ModelOption, SecurityInspectRequest,
    SecurityInspectResponse, SreChatRequest, SreChatResponse,
};
use serde_json::{json, Value};

/// Contract tests verifying exact wire compatibility with Java Core
/// `com.orbit.core.dto.IssueDtos` and `com.orbit.core.service.GuardianClientService`.

#[test]
fn java_ai_insight_response_deserialization_contract() {
    let payload = json!({
        "root_cause": "Division by zero evaluated inside `app/calc.py:divide`.",
        "detailed_explanation": "A mathematical division operation...",
        "suggested_fix": "```python\nif b == 0: return 0.0\n```",
        "formatted_markdown": "### Root Cause\n...",
        "confidence": 0.88,
        "provider": "guardian-native",
        "latency_ms": 1.25,
        "highlighted_code": {"culprit": "app/calc.py:divide", "model_used": "guardian-native"}
    });

    let parsed: AnalysisResponse = serde_json::from_value(payload).unwrap();
    assert_eq!(parsed.provider, "guardian-native");
    assert!((parsed.confidence - 0.88).abs() < 1e-6);

    // Java IssueDtos.AiInsightResponse reads snake_case JSON properties:
    let roundtrip: Value = serde_json::to_value(&parsed).unwrap();
    for field in [
        "root_cause",
        "detailed_explanation",
        "suggested_fix",
        "formatted_markdown",
        "confidence",
        "provider",
        "latency_ms",
    ] {
        assert!(roundtrip.get(field).is_some(), "missing field {field}");
    }
}

#[test]
fn java_heal_response_deserialization_contract() {
    let resp = HealResponse {
        status: "unavailable".to_string(),
        patch_diff: String::new(),
        affected_file: "UserService.java".to_string(),
        commit_message: String::new(),
        pr_title: String::new(),
        pr_body: "Guardian SLM weights are not loaded.".to_string(),
        test_suggestions: vec![],
        what_to_turn_off: Some(vec![]),
        what_to_fix: Some(vec![]),
    };
    let v: Value = serde_json::to_value(&resp).unwrap();
    for field in [
        "status",
        "patch_diff",
        "affected_file",
        "commit_message",
        "pr_title",
        "pr_body",
        "test_suggestions",
    ] {
        assert!(
            v.get(field).is_some(),
            "missing Java HealResponse field {field}"
        );
    }
}

#[test]
fn java_anomaly_contract_serialization_and_deserialization() {
    let java_req = json!({
        "project_id": "proj-1",
        "metric_name": "latency_ms",
        "values": [55.2, 54.8, 56.1, 53.9, 55.0, 480.0],
        "timestamps": null,
        "sensitivity": 2.5
    });
    let parsed_req: AnomalyRequest = serde_json::from_value(java_req).unwrap();
    let res = orbit_guardian::services::anomaly::detect(&parsed_req);
    let v: Value = serde_json::to_value(&res).unwrap();
    assert_eq!(v["is_anomaly"], true);
    assert_eq!(v["anomaly_indices"], json!([5]));
    assert!(v.get("baseline_mean").is_some());
    assert!(v.get("latest_value").is_some());
    assert!(v.get("confidence").is_some());
    assert!(v.get("summary").is_some());

    let _: AnomalyResponse = serde_json::from_value(v).unwrap();
}

#[test]
fn java_sre_chat_contract() {
    let java_req = json!({
        "question": "Why is latency high?",
        "project_id": "proj-1",
        "recent_errors": [{"title": "TimeoutError"}],
        "recent_metrics": {"cpu": 92},
        "selected_model": "guardian-native"
    });
    let _: SreChatRequest = serde_json::from_value(java_req).unwrap();
    let resp = SreChatResponse {
        answer: "Offline response".to_string(),
        action_items: vec!["Check traces".to_string()],
        root_cause_hypothesis: None,
        provider: "guardian-native".to_string(),
    };
    let v: Value = serde_json::to_value(&resp).unwrap();
    assert!(v.get("answer").is_some());
    assert!(v.get("action_items").is_some());
    assert!(v.get("root_cause_hypothesis").is_some());
    assert!(v.get("provider").is_some());
}

#[test]
fn java_security_inspect_contract() {
    let java_req = json!({
        "url": "/api/v1/admin/users",
        "method": "GET",
        "client_ip": "198.51.100.42",
        "headers": {"X-Forwarded-For": "127.0.0.1"},
        "payload": null,
        "query_params": {},
        "request_rate_per_sec": 12.0,
        "culprit_file": null,
        "selected_model": "guardian-native",
        "send_alert": false
    });
    let _: SecurityInspectRequest = serde_json::from_value(java_req).unwrap();

    let v: Value = serde_json::to_value(&SecurityInspectResponse {
        is_threat: true,
        threat_level: "HIGH".to_string(),
        threat_types: vec!["LOCALHOST_HEADER_SPOOFING".to_string()],
        attack_summary: "Flagged".to_string(),
        attacker_ip: "198.51.100.42".to_string(),
        targeted_endpoint: "/api/v1/admin/users".to_string(),
        what_to_turn_off: vec![],
        what_to_fix: vec![],
        code_diff: Some(String::new()),
        highlighted_code_lines: vec![],
        alert_dispatched: false,
        alert_channel: None,
        alert_preview: None,
        provider: "guardian-native-cybersec".to_string(),
        latency_ms: 0.4,
    })
    .unwrap();
    for field in [
        "is_threat",
        "threat_level",
        "threat_types",
        "attack_summary",
        "attacker_ip",
        "targeted_endpoint",
        "what_to_turn_off",
        "what_to_fix",
        "code_diff",
        "alert_dispatched",
        "alert_channel",
        "provider",
        "latency_ms",
    ] {
        assert!(
            v.get(field).is_some(),
            "missing SecurityInspectResponse field {field}"
        );
    }
}

#[test]
fn java_available_models_and_health_contract() {
    let models = AvailableModelsResponse {
        default_model: "guardian-native".to_string(),
        models: vec![ModelOption {
            id: "guardian-native".to_string(),
            name: "Orbit Guardian Native".to_string(),
            provider_type: "native".to_string(),
            badge: Some("Built-in".to_string()),
            available: true,
            description: "Deterministic engine".to_string(),
        }],
    };
    let mv: Value = serde_json::to_value(&models).unwrap();
    assert_eq!(mv["default_model"], "guardian-native");
    assert_eq!(mv["models"][0]["provider_type"], "native");

    let health = GuardianHealthResponse {
        status: "healthy".to_string(),
        version: "3.0.0-cybersec-sentinel".to_string(),
        active_providers: vec!["guardian-native".to_string()],
        capabilities: vec![],
    };
    let hv: Value = serde_json::to_value(&health).unwrap();
    assert_eq!(hv["status"], "healthy");
}
