use secrecy::{ExposeSecret, SecretString};
use std::env;
use std::fmt;
use std::path::PathBuf;

/// Runtime configuration loaded from environment variables.
/// Secrets are wrapped in `SecretString` and redacted in `Debug` output.
#[derive(Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub cors_origins: Vec<String>,

    // Auth & Tenancy
    pub orbit_jwt_secret: Option<SecretString>,
    pub service_token: Option<SecretString>,
    pub orbit_core_api_url: Option<String>,

    // Request / Concurrency / Rate limits
    pub max_body_bytes: usize,
    pub max_code_scan_bytes: usize,
    pub rate_limit_rpm: u32,
    pub llm_max_concurrency: usize,
    pub llm_timeout_secs: u64,
    pub ollama_timeout_secs: u64,

    // LLM Providers
    pub anthropic_api_key: Option<SecretString>,
    pub claude_model: String,
    pub anthropic_base_url: String,
    pub openai_api_key: Option<SecretString>,
    pub openai_model: String,
    pub openai_base_url: String,
    pub gemini_api_key: Option<SecretString>,
    pub gemini_model: String,
    pub gemini_base_url: String,
    pub ollama_base_url: String,
    pub ollama_model: String,

    // SMTP Alerting
    pub alert_email_to: String,
    pub alert_smtp_host: String,
    pub alert_smtp_port: u16,
    pub alert_smtp_user: String,
    pub alert_smtp_pass: Option<SecretString>,

    // Model & Visualizer Paths
    pub visualizer_dir: PathBuf,
    pub native_tokenizer_path: PathBuf,
    pub native_weights_path: PathBuf,
    pub slm_weights_path: PathBuf,
    pub llama_server_url: Option<String>,
}

impl fmt::Debug for AppConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("cors_origins", &self.cors_origins)
            .field(
                "orbit_jwt_secret",
                &self.orbit_jwt_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "service_token",
                &self.service_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("orbit_core_api_url", &self.orbit_core_api_url)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("rate_limit_rpm", &self.rate_limit_rpm)
            .field("llm_max_concurrency", &self.llm_max_concurrency)
            .field(
                "anthropic_api_key",
                &self.anthropic_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "openai_api_key",
                &self.openai_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "gemini_api_key",
                &self.gemini_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("ollama_base_url", &self.ollama_base_url)
            .field("alert_smtp_host", &self.alert_smtp_host)
            .field(
                "alert_smtp_pass",
                &self.alert_smtp_pass.as_ref().map(|_| "[REDACTED]"),
            )
            .field("visualizer_dir", &self.visualizer_dir)
            .field("native_tokenizer_path", &self.native_tokenizer_path)
            .finish()
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn secret_env(name: &str) -> Option<SecretString> {
    non_empty_env(name).map(SecretString::from)
}

impl AppConfig {
    pub fn from_env() -> Self {
        let host = non_empty_env("HOST").unwrap_or_else(|| "127.0.0.1".to_string());
        let port = non_empty_env("PORT")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8020);

        let cors_raw = non_empty_env("ORBIT_CORS_ORIGINS")
            .unwrap_or_else(|| "http://localhost:3000,http://localhost:8000".to_string());
        let cors_origins = cors_raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s != "*")
            .collect();

        // Support running either from repo root or from rust/ subdirectory
        let default_base = if PathBuf::from("guardian").exists() {
            PathBuf::from(".")
        } else if PathBuf::from("../guardian").exists() {
            PathBuf::from("..")
        } else {
            PathBuf::from(".")
        };

        let visualizer_dir = non_empty_env("GUARDIAN_VISUALIZER_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| default_base.join("guardian").join("visualizer"));
        let native_tokenizer_path = non_empty_env("GUARDIAN_NATIVE_TOKENIZER_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                default_base
                    .join("guardian")
                    .join("tokenizer")
                    .join("tokenizer.json")
            });
        let native_weights_path = non_empty_env("GUARDIAN_NATIVE_WEIGHTS_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                default_base
                    .join("guardian")
                    .join("weights")
                    .join("native_model.safetensors")
            });
        let slm_weights_path = non_empty_env("GUARDIAN_SLM_WEIGHTS_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                default_base
                    .join("weights")
                    .join("guardian_slm_weights.safetensors")
            });

        Self {
            host,
            port,
            cors_origins,
            orbit_jwt_secret: secret_env("ORBIT_SECRET"),
            service_token: secret_env("ORBIT_GUARDIAN_SERVICE_TOKEN"),
            orbit_core_api_url: non_empty_env("ORBIT_CORE_API_URL"),
            max_body_bytes: non_empty_env("GUARDIAN_MAX_BODY_BYTES")
                .and_then(|v| v.parse().ok())
                .unwrap_or(2 * 1024 * 1024),
            max_code_scan_bytes: 500_000,
            rate_limit_rpm: non_empty_env("GUARDIAN_RATE_LIMIT_RPM")
                .and_then(|v| v.parse().ok())
                .unwrap_or(300),
            llm_max_concurrency: non_empty_env("GUARDIAN_LLM_MAX_CONCURRENCY")
                .and_then(|v| v.parse().ok())
                .unwrap_or(16),
            llm_timeout_secs: non_empty_env("GUARDIAN_LLM_TIMEOUT_SECS")
                .and_then(|v| v.parse().ok())
                .unwrap_or(25),
            ollama_timeout_secs: non_empty_env("GUARDIAN_OLLAMA_TIMEOUT_SECS")
                .and_then(|v| v.parse().ok())
                .unwrap_or(30),
            anthropic_api_key: secret_env("ANTHROPIC_API_KEY"),
            claude_model: non_empty_env("CLAUDE_MODEL")
                .unwrap_or_else(|| "claude-3-5-sonnet-20241022".to_string()),
            anthropic_base_url: non_empty_env("ANTHROPIC_BASE_URL")
                .unwrap_or_else(|| "https://api.anthropic.com".to_string()),
            openai_api_key: secret_env("OPENAI_API_KEY"),
            openai_model: non_empty_env("OPENAI_MODEL").unwrap_or_else(|| "gpt-4o".to_string()),
            openai_base_url: non_empty_env("OPENAI_BASE_URL")
                .unwrap_or_else(|| "https://api.openai.com".to_string()),
            gemini_api_key: secret_env("GEMINI_API_KEY"),
            gemini_model: non_empty_env("GEMINI_MODEL")
                .unwrap_or_else(|| "gemini-1.5-flash".to_string()),
            gemini_base_url: non_empty_env("GEMINI_BASE_URL")
                .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string()),
            ollama_base_url: non_empty_env("OLLAMA_BASE_URL")
                .unwrap_or_else(|| "http://localhost:11434".to_string()),
            ollama_model: non_empty_env("OLLAMA_MODEL").unwrap_or_else(|| "llama3".to_string()),
            alert_email_to: non_empty_env("ALERT_EMAIL_TO")
                .unwrap_or_else(|| "sre-alerts@orbit.internal".to_string()),
            alert_smtp_host: non_empty_env("ALERT_SMTP_HOST").unwrap_or_default(),
            alert_smtp_port: non_empty_env("ALERT_SMTP_PORT")
                .and_then(|v| v.parse().ok())
                .unwrap_or(587),
            alert_smtp_user: non_empty_env("ALERT_SMTP_USER").unwrap_or_default(),
            alert_smtp_pass: secret_env("ALERT_SMTP_PASS"),
            visualizer_dir,
            native_tokenizer_path,
            native_weights_path,
            slm_weights_path,
            llama_server_url: non_empty_env("GUARDIAN_LLAMA_SERVER_URL"),
        }
    }

    pub fn has_anthropic(&self) -> bool {
        self.anthropic_api_key
            .as_ref()
            .is_some_and(|s| !s.expose_secret().is_empty())
    }

    pub fn has_openai(&self) -> bool {
        self.openai_api_key
            .as_ref()
            .is_some_and(|s| !s.expose_secret().is_empty())
    }

    pub fn has_gemini(&self) -> bool {
        self.gemini_api_key
            .as_ref()
            .is_some_and(|s| !s.expose_secret().is_empty())
    }

    pub fn smtp_configured(&self) -> bool {
        !self.alert_smtp_host.is_empty()
            && !self.alert_smtp_user.is_empty()
            && self
                .alert_smtp_pass
                .as_ref()
                .is_some_and(|p| !p.expose_secret().is_empty())
    }
}
