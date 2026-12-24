use crate::llm::prompts::{wrap_untrusted_data, SRE_COPILOT_SYSTEM_PROMPT};
use crate::llm::LlmGateway;
use crate::models::{SreChatRequest, SreChatResponse};

pub async fn chat(req: &SreChatRequest, llm: &LlmGateway) -> SreChatResponse {
    let mut context_str = String::new();
    let has_errors = req.recent_errors.as_ref().is_some_and(|e| !e.is_empty());
    let has_metrics = req.recent_metrics.as_ref().is_some_and(|m| !m.is_empty());

    if let Some(errs) = &req.recent_errors {
        let slice = &errs[..errs.len().min(5)];
        if let Ok(json_str) = serde_json::to_string_pretty(slice) {
            context_str.push_str("\nRecent Errors:\n");
            context_str.push_str(&wrap_untrusted_data("recent_errors", &json_str, 4000));
        }
    }
    if let Some(metrics) = &req.recent_metrics {
        if let Ok(json_str) = serde_json::to_string_pretty(metrics) {
            context_str.push_str("\nRecent Metrics:\n");
            context_str.push_str(&wrap_untrusted_data("recent_metrics", &json_str, 4000));
        }
    }

    let user_prompt = format!(
        "User Question:\n{}\nTelemetry Context:\n{}",
        wrap_untrusted_data("question", &req.question, 4000),
        context_str
    );

    let (llm_text, provider) = llm
        .generate_completion(
            SRE_COPILOT_SYSTEM_PROMPT,
            &user_prompt,
            req.selected_model.as_deref(),
        )
        .await;

    if !llm_text.is_empty() && provider != "none" && provider != "guardian-native" {
        return SreChatResponse {
            answer: llm_text,
            action_items: vec![
                "Review the affected endpoint traces".to_string(),
                "Verify database connection pool limits".to_string(),
            ],
            root_cause_hypothesis: Some(
                "Correlated telemetry suggests load spike on downstream services.".to_string(),
            ),
            provider,
        };
    }

    let context_note = if has_errors || has_metrics {
        "I can only use the telemetry context attached to this request."
    } else {
        "No telemetry context was attached, so I cannot assess current service health."
    };

    SreChatResponse {
        answer: format!(
            "**Guardian offline assistant**\n\n\
             I couldn't use a configured language model for this reply. {context_note} \
             Treat this as a general troubleshooting prompt, not a security or health determination."
        ),
        action_items: vec![
            "Review the project telemetry and recent events in the dashboard".to_string(),
            "Retry after a language model is available if you need a reasoned analysis".to_string(),
        ],
        root_cause_hypothesis: None,
        provider: "guardian-native".to_string(),
    }
}
