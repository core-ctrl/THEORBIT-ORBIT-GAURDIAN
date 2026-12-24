pub mod prompts;

use crate::config::AppConfig;
use crate::models::ModelOption;
use reqwest::Client;
use secrecy::ExposeSecret;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tracing::{debug, warn};

pub const VALID_MODEL_IDS: &[&str] = &[
    "guardian-native",
    "local-instruct",
    "google-gemini",
    "anthropic-claude",
    "openai-gpt4",
    "ollama-local",
];

#[derive(Clone)]
pub struct LlmGateway {
    http: Client,
    cfg: Arc<AppConfig>,
    concurrency: Arc<Semaphore>,
}

impl LlmGateway {
    pub fn new(http: Client, cfg: Arc<AppConfig>) -> Self {
        let permits = cfg.llm_max_concurrency.max(1);
        Self {
            http,
            cfg,
            concurrency: Arc::new(Semaphore::new(permits)),
        }
    }

    pub fn get_available_models(&self) -> Vec<ModelOption> {
        vec![
            ModelOption {
                id: "guardian-native".to_string(),
                name: "Orbit Guardian Native (CyberSec & SRE)".to_string(),
                provider_type: "native".to_string(),
                badge: Some("Built-in (Zero Cost)".to_string()),
                available: true,
                description: "Deterministic offline cybersecurity inspection, AST heuristics, and statistical Z-Score anomaly engine.".to_string(),
            },
            ModelOption {
                id: "google-gemini".to_string(),
                name: "Google Gemini 1.5 Flash".to_string(),
                provider_type: "cloud_llm".to_string(),
                badge: Some("High Speed".to_string()),
                available: self.cfg.has_gemini(),
                description: "Google's fast multimodal model with large context window for log and code analysis.".to_string(),
            },
            ModelOption {
                id: "anthropic-claude".to_string(),
                name: "Claude 3.5 Sonnet".to_string(),
                provider_type: "cloud_llm".to_string(),
                badge: Some("Deep Thinking".to_string()),
                available: self.cfg.has_anthropic(),
                description: "Anthropic's flagship code generation, vulnerability patching, and reasoning model.".to_string(),
            },
            ModelOption {
                id: "openai-gpt4".to_string(),
                name: "OpenAI GPT-4o".to_string(),
                provider_type: "cloud_llm".to_string(),
                badge: Some("Omni".to_string()),
                available: self.cfg.has_openai(),
                description: "OpenAI high-intelligence model for multi-tier vulnerability diagnosis and root-cause tracing.".to_string(),
            },
            ModelOption {
                id: "ollama-local".to_string(),
                name: "Ollama Local (LLaMA 3 / DeepSeek)".to_string(),
                provider_type: "local_llm".to_string(),
                badge: Some("100% Private (Local)".to_string()),
                available: true,
                description: "Local open-source weights running via Ollama with zero external telemetry.".to_string(),
            },
            ModelOption {
                id: "local-instruct".to_string(),
                name: "Orbit Local Instruct (Rust Native / Llama Server)".to_string(),
                provider_type: "local_llm".to_string(),
                badge: Some("100% Private (Local)".to_string()),
                available: self.cfg.llama_server_url.is_some(),
                description: "Local instruct inference via llama-server when configured; falls back cleanly to Guardian Native when absent.".to_string(),
            },
        ]
    }

    pub fn get_configured_providers(&self) -> Vec<String> {
        let mut providers = vec!["guardian-native".to_string()];
        if self.cfg.llama_server_url.is_some() {
            providers.push("local-instruct".to_string());
        }
        if self.cfg.has_anthropic() {
            providers.push("anthropic-claude".to_string());
        }
        if self.cfg.has_openai() {
            providers.push("openai-gpt4".to_string());
        }
        if self.cfg.has_gemini() {
            providers.push("google-gemini".to_string());
        }
        providers.push("ollama-local".to_string());
        providers
    }

    pub async fn generate_completion(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        preferred_model: Option<&str>,
    ) -> (String, String) {
        let mut pref = preferred_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if let Some(ref m) = pref {
            if !VALID_MODEL_IDS.contains(&m.as_str()) {
                warn!(requested_model = %m, "Unknown model id requested; falling back to provider chain");
                pref = Some("local-instruct".to_string());
            }
        }

        if pref.as_deref() == Some("guardian-native") {
            return (String::new(), "guardian-native".to_string());
        }

        let _permit = match self.concurrency.acquire().await {
            Ok(p) => p,
            Err(_) => return (String::new(), "guardian-native".to_string()),
        };

        let mut order: Vec<&str> = Vec::new();
        if let Some(ref p) = pref {
            match p.as_str() {
                "local-instruct" => order.push("local-instruct"),
                "google-gemini" => order.push("google-gemini"),
                "anthropic-claude" => order.push("anthropic-claude"),
                "openai-gpt4" => order.push("openai-gpt4"),
                "ollama-local" => order.push("ollama-local"),
                _ => {}
            }
        } else {
            if self.cfg.has_gemini() {
                order.push("google-gemini");
            }
            if self.cfg.has_anthropic() {
                order.push("anthropic-claude");
            }
            if self.cfg.has_openai() {
                order.push("openai-gpt4");
            }
        }

        for candidate in [
            "local-instruct",
            "google-gemini",
            "anthropic-claude",
            "openai-gpt4",
            "ollama-local",
        ] {
            if !order.contains(&candidate) {
                order.push(candidate);
            }
        }

        for provider_id in order {
            let res = match provider_id {
                "local-instruct" => self.call_local_instruct(system_prompt, user_prompt).await,
                "google-gemini" => self.call_gemini(system_prompt, user_prompt).await,
                "anthropic-claude" => self.call_claude(system_prompt, user_prompt).await,
                "openai-gpt4" => self.call_openai(system_prompt, user_prompt).await,
                "ollama-local" => self.call_ollama(system_prompt, user_prompt).await,
                _ => None,
            };
            if let Some((text, used)) = res {
                if !text.trim().is_empty() {
                    return (text, used);
                }
            }
        }

        (String::new(), "guardian-native".to_string())
    }

    async fn call_local_instruct(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<(String, String)> {
        let url = self.cfg.llama_server_url.as_deref()?;
        let endpoint = format!("{}/completion", url.trim_end_matches('/'));
        let prompt = format!(
            "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let resp = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_secs(self.cfg.ollama_timeout_secs))
            .json(&json!({
                "prompt": prompt,
                "n_predict": 350,
                "temperature": 0.6,
                "top_p": 0.9,
                "stream": false,
                "stop": ["<|im_end|>", "<|endoftext|>"]
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            debug!(status = %resp.status(), "local-instruct returned non-200");
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let text = body.get("content")?.as_str()?.trim().to_string();
        if text.is_empty() {
            None
        } else {
            Some((text, "local-instruct".to_string()))
        }
    }

    async fn call_claude(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<(String, String)> {
        let key = self.cfg.anthropic_api_key.as_ref()?.expose_secret();
        if key.is_empty() {
            return None;
        }
        let endpoint = format!(
            "{}/v1/messages",
            self.cfg.anthropic_base_url.trim_end_matches('/')
        );
        let resp = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_secs(self.cfg.llm_timeout_secs))
            .header("x-api-key", key)
            .header("anthropic-version", "2023-06-01")
            .json(&json!({
                "model": self.cfg.claude_model,
                "max_tokens": 1800,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}]
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            warn!(status = %resp.status(), "Anthropic provider request failed");
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let mut text = String::new();
        if let Some(arr) = data.get("content").and_then(|c| c.as_array()) {
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    text.push_str(t);
                }
            }
        }
        if text.is_empty() {
            None
        } else {
            Some((text, "anthropic-claude-3-5-sonnet".to_string()))
        }
    }

    async fn call_openai(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<(String, String)> {
        let key = self.cfg.openai_api_key.as_ref()?.expose_secret();
        if key.is_empty() {
            return None;
        }
        let endpoint = format!(
            "{}/v1/chat/completions",
            self.cfg.openai_base_url.trim_end_matches('/')
        );
        let resp = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_secs(self.cfg.llm_timeout_secs))
            .bearer_auth(key)
            .json(&json!({
                "model": self.cfg.openai_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": 1800
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            warn!(status = %resp.status(), "OpenAI provider request failed");
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let text = data
            .get("choices")?
            .get(0)?
            .get("message")?
            .get("content")?
            .as_str()?
            .to_string();
        Some((text, "openai-gpt-4o".to_string()))
    }

    /// Calls Google Gemini passing the API key in the `x-goog-api-key` header (never in the URL).
    async fn call_gemini(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<(String, String)> {
        let key = self.cfg.gemini_api_key.as_ref()?.expose_secret();
        if key.is_empty() {
            return None;
        }
        let endpoint = format!(
            "{}/v1beta/models/{}:generateContent",
            self.cfg.gemini_base_url.trim_end_matches('/'),
            self.cfg.gemini_model
        );
        let resp = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_secs(self.cfg.llm_timeout_secs))
            .header("x-goog-api-key", key)
            .json(&json!({
                "systemInstruction": {
                    "parts": [{"text": system_prompt}]
                },
                "contents": [
                    {"role": "user", "parts": [{"text": user_prompt}]}
                ]
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            warn!(status = %resp.status(), "Gemini provider request failed");
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let text = data
            .get("candidates")?
            .get(0)?
            .get("content")?
            .get("parts")?
            .get(0)?
            .get("text")?
            .as_str()?
            .to_string();
        Some((text, "google-gemini-1.5-flash".to_string()))
    }

    async fn call_ollama(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<(String, String)> {
        let endpoint = format!(
            "{}/api/chat",
            self.cfg.ollama_base_url.trim_end_matches('/')
        );
        let resp = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_secs(self.cfg.ollama_timeout_secs))
            .json(&json!({
                "model": self.cfg.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "stream": false
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            debug!(status = %resp.status(), "Ollama provider request failed");
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let text = data.get("message")?.get("content")?.as_str()?.to_string();
        if text.is_empty() {
            None
        } else {
            Some((text, format!("ollama-{}", self.cfg.ollama_model)))
        }
    }
}
