use crate::config::AppConfig;
use chrono::Utc;
use lettre::message::header::ContentType;
use lettre::transport::smtp::authentication::Credentials;
use lettre::{AsyncSmtpTransport, AsyncTransport, Message, Tokio1Executor};
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::{RwLock, Semaphore};
use tracing::{error, info, warn};
use uuid::Uuid;

const MAX_RECENT_ALERTS: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertDeliveryStatus {
    pub attempted: bool,
    pub delivered: bool,
    pub error: Option<String>,
}

/// Concurrency-safe in-memory ring buffer + reliable async SMTP dispatcher.
pub struct AlertService {
    recent: RwLock<VecDeque<Value>>,
    smtp_concurrency: Semaphore,
}

impl Default for AlertService {
    fn default() -> Self {
        Self::new()
    }
}

pub struct AlertInput<'a> {
    pub threat_level: &'a str,
    pub title: &'a str,
    pub message: &'a str,
    pub attacker_ip: &'a str,
    pub targeted_endpoint: &'a str,
    pub mitigation_steps: &'a [String],
}

impl AlertService {
    pub fn new() -> Self {
        Self {
            recent: RwLock::new(VecDeque::with_capacity(MAX_RECENT_ALERTS)),
            smtp_concurrency: Semaphore::new(4),
        }
    }

    pub async fn dispatch_alert(self: &Arc<Self>, cfg: &AppConfig, input: AlertInput<'_>) -> Value {
        let AlertInput {
            threat_level,
            title,
            message,
            attacker_ip,
            targeted_endpoint,
            mitigation_steps,
        } = input;
        let short_id = Uuid::new_v4().simple().to_string();
        let alert_id = format!("sec-alert-{}", &short_id[..8]);
        let now_iso = Utc::now().to_rfc3339();

        let steps_text = mitigation_steps
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n");
        let email_subject = format!("[ORBIT GUARDIAN {threat_level}] {title}");
        let email_body = format!(
            "Orbit Guardian Security Sentinel Alert\n\
             Timestamp: {now_iso}\n\
             Threat Level: {threat_level}\n\
             Attacker / Client IP: {attacker_ip}\n\
             Target Endpoint: {targeted_endpoint}\n\n\
             Incident Summary:\n{message}\n\n\
             Immediate Actions Required (EM OFF / EM FIX CHEYALI):\n\
             {steps_text}\n\n\
             -- Orbit Autonomous Guardian"
        );

        let smtp_configured = cfg.smtp_configured();
        let urgency = if matches!(threat_level, "CRITICAL" | "HIGH") {
            "critical"
        } else {
            "warning"
        };

        let alert_record = json!({
            "alert_id": alert_id,
            "timestamp": now_iso,
            "threat_level": threat_level,
            "title": title,
            "message": message,
            "attacker_ip": attacker_ip,
            "targeted_endpoint": targeted_endpoint,
            "mitigation_steps": mitigation_steps,
            "email_payload": {
                "to": cfg.alert_email_to,
                "subject": email_subject,
                "body": email_body,
                "sent": false,
                "delivery_status": if smtp_configured { "queued" } else { "simulated" },
                "smtp_configured": smtp_configured,
                "mode": if smtp_configured { "real_smtp" } else { "simulated" },
            },
            "in_app_banner": {
                "visible": true,
                "urgency": urgency,
                "display_text": format!("[{threat_level}] {title} from IP {attacker_ip}"),
            }
        });

        {
            let mut guard = self.recent.write().await;
            guard.push_front(alert_record.clone());
            while guard.len() > MAX_RECENT_ALERTS {
                guard.pop_back();
            }
        }

        if smtp_configured {
            let this = Arc::clone(self);
            let cfg_clone = cfg.clone();
            let id_clone = alert_id.clone();
            let subj_clone = email_subject.clone();
            let body_clone = email_body.clone();
            tokio::spawn(async move {
                let Ok(_permit) = this.smtp_concurrency.acquire().await else {
                    return;
                };
                match send_smtp_email(&cfg_clone, &subj_clone, &body_clone).await {
                    Ok(()) => {
                        info!(alert_id = %id_clone, "SMTP alert email delivered");
                        this.update_delivery_status(&id_clone, true, "delivered", None)
                            .await;
                    }
                    Err(err) => {
                        error!(alert_id = %id_clone, error = %err, "SMTP alert delivery failed");
                        this.update_delivery_status(&id_clone, false, "failed", Some(err))
                            .await;
                    }
                }
            });
        }

        alert_record
    }

    async fn update_delivery_status(
        &self,
        alert_id: &str,
        sent: bool,
        status: &str,
        error: Option<String>,
    ) {
        let mut guard = self.recent.write().await;
        for item in guard.iter_mut() {
            if item.get("alert_id").and_then(|v| v.as_str()) == Some(alert_id) {
                if let Some(ep) = item
                    .get_mut("email_payload")
                    .and_then(|v| v.as_object_mut())
                {
                    ep.insert("sent".to_string(), json!(sent));
                    ep.insert("delivery_status".to_string(), json!(status));
                    if let Some(err_msg) = &error {
                        ep.insert("delivery_error".to_string(), json!(err_msg));
                    }
                }
                break;
            }
        }
    }

    pub async fn get_recent_alerts(&self, limit: usize) -> Vec<Value> {
        let guard = self.recent.read().await;
        guard
            .iter()
            .take(limit.min(MAX_RECENT_ALERTS))
            .cloned()
            .collect()
    }

    pub async fn clear_alerts(&self) -> usize {
        let mut guard = self.recent.write().await;
        let count = guard.len();
        guard.clear();
        warn!(cleared_count = count, "Guardian alert ring buffer cleared");
        count
    }
}

async fn send_smtp_email(cfg: &AppConfig, subject: &str, body: &str) -> Result<(), String> {
    let pass = cfg
        .alert_smtp_pass
        .as_ref()
        .map(|s| s.expose_secret().to_string())
        .unwrap_or_default();

    let from_addr: lettre::message::Mailbox = cfg
        .alert_smtp_user
        .parse()
        .map_err(|e| format!("Invalid SMTP sender address: {e}"))?;
    let to_addr: lettre::message::Mailbox = cfg
        .alert_email_to
        .parse()
        .map_err(|e| format!("Invalid alert recipient address: {e}"))?;

    let email = Message::builder()
        .from(from_addr)
        .to(to_addr)
        .subject(subject)
        .header(ContentType::TEXT_PLAIN)
        .body(body.to_string())
        .map_err(|e| format!("Failed to construct email message: {e}"))?;

    let creds = Credentials::new(cfg.alert_smtp_user.clone(), pass);
    let mailer = AsyncSmtpTransport::<Tokio1Executor>::starttls_relay(&cfg.alert_smtp_host)
        .map_err(|e| format!("Failed to configure SMTP relay: {e}"))?
        .port(cfg.alert_smtp_port)
        .credentials(creds)
        .timeout(Some(std::time::Duration::from_secs(10)))
        .build();

    mailer
        .send(email)
        .await
        .map(|_| ())
        .map_err(|e| format!("SMTP send error: {e}"))
}
