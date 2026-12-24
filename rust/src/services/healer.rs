use crate::engines::tokenizer::{fnv1a_token_id, tokenize};
use crate::inference::ModelRegistry;
use crate::models::{HealRequest, HealResponse};

/// Experimental repair review classifier.
/// Never invents synthetic patches or fabricates model predictions when weights are absent.
pub fn heal(req: &HealRequest, models: &ModelRegistry) -> HealResponse {
    let culprit_file = req
        .culprit
        .as_deref()
        .and_then(|c| c.split(':').next())
        .unwrap_or("")
        .to_string();

    let Some(code_ctx) = req
        .code_context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return HealResponse {
            status: "needs_context".to_string(),
            patch_diff: String::new(),
            affected_file: culprit_file,
            commit_message: String::new(),
            pr_title: String::new(),
            pr_body: "Provide the relevant source code before requesting a repair review."
                .to_string(),
            test_suggestions: Vec::new(),
            what_to_turn_off: Some(Vec::new()),
            what_to_fix: Some(vec![
                "Include the source context and review any recommendation before applying changes."
                    .to_string(),
            ]),
        };
    };

    let Some(slm) = &models.slm_classifier else {
        return HealResponse {
            status: "unavailable".to_string(),
            patch_diff: String::new(),
            affected_file: culprit_file,
            commit_message: String::new(),
            pr_title: String::new(),
            pr_body: "Guardian SLM weights are not loaded; repair classification is unavailable."
                .to_string(),
            test_suggestions: Vec::new(),
            what_to_turn_off: Some(Vec::new()),
            what_to_fix: Some(vec![
                "Provision verified SLM safetensors weights or review the source manually."
                    .to_string(),
            ]),
        };
    };

    let tokens = tokenize(code_ctx);
    let token_ids: Vec<usize> = tokens
        .iter()
        .map(|t| fnv1a_token_id(&t.value, slm.config.vocab_size))
        .collect();
    let pred = slm.predict_vulnerability(&token_ids);

    HealResponse {
        status: "analysis_only".to_string(),
        patch_diff: String::new(),
        affected_file: culprit_file,
        commit_message: String::new(),
        pr_title: String::new(),
        pr_body: format!(
            "Guardian's experimental classifier proposed the category `{}`. \
             This result is not calibrated or validated against a repository. \
             No source file was modified and no pull request was created.",
            pred.predicted_category
        ),
        test_suggestions: Vec::new(),
        what_to_turn_off: Some(Vec::new()),
        what_to_fix: Some(vec![
            "Treat this as an unverified review signal. Confirm the finding, implement a fix, and run project tests.".to_string(),
        ]),
    }
}
