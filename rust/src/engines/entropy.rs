use regex::Regex;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize)]
pub struct SecretFinding {
    pub line: usize,
    pub column: usize,
    pub rule_key: String,
    pub provider: String,
    pub severity: String,
    pub cwe: Vec<String>,
    pub title: String,
    pub explanation: String,
    pub entropy: f64,
    pub token_preview: String,
}

struct SignatureRule {
    provider: &'static str,
    regex: Regex,
    severity: &'static str,
    cwe: &'static str,
}

pub fn calculate_shannon_entropy(data: &str) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freqs: HashMap<char, usize> = HashMap::new();
    let mut len = 0usize;
    for ch in data.chars() {
        *freqs.entry(ch).or_insert(0) += 1;
        len += 1;
    }
    let len_f = len as f64;
    let mut entropy = 0.0f64;
    for count in freqs.values() {
        let p = (*count as f64) / len_f;
        entropy -= p * p.log2();
    }
    (entropy * 1000.0).round() / 1000.0
}

fn known_signatures() -> &'static Vec<SignatureRule> {
    static SIGS: OnceLock<Vec<SignatureRule>> = OnceLock::new();
    SIGS.get_or_init(|| {
        vec![
            SignatureRule {
                provider: "AWS Access Key",
                regex: Regex::new(r"AKIA[0-9A-Z]{16}").unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-798",
            },
            SignatureRule {
                provider: "GitHub Token",
                regex: Regex::new(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}").unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-798",
            },
            SignatureRule {
                provider: "OpenAI API Key",
                regex: Regex::new(r"sk-[a-zA-Z0-9]{32,}").unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-798",
            },
            SignatureRule {
                provider: "Stripe Live Key",
                regex: Regex::new(r"sk_live_[0-9a-zA-Z]{24,}").unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-798",
            },
            SignatureRule {
                provider: "Slack Bot Token",
                regex: Regex::new(r"xoxb-[0-9]{11,13}-[0-9]{11,13}-[a-zA-Z0-9]{24}").unwrap(),
                severity: "CRITICAL",
                cwe: "CWE-798",
            },
            SignatureRule {
                provider: "Private RSA/EC Key",
                regex: Regex::new(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----").unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-312",
            },
            SignatureRule {
                provider: "Database URI with Credentials",
                regex: Regex::new(r"(?:postgres|mysql|mongodb(?:\+srv)?)://[^:]+:[^@]+@[^/]+")
                    .unwrap(),
                severity: "BLOCKER",
                cwe: "CWE-256",
            },
        ]
    })
}

fn string_literal_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"["']([A-Za-z0-9_\-/+=]{20,})["']"#).unwrap())
}

fn redact_preview(val: &str, prefix_chars: usize, suffix_chars: usize) -> String {
    let chars: Vec<char> = val.chars().collect();
    if chars.len() <= prefix_chars + suffix_chars {
        return "[REDACTED]".to_string();
    }
    let pre: String = chars[..prefix_chars].iter().collect();
    let suf: String = chars[chars.len() - suffix_chars..].iter().collect();
    format!("{pre}...{suf}")
}

/// Byte offset to 1-based char column.
fn byte_to_col(line: &str, byte_idx: usize) -> usize {
    line[..byte_idx.min(line.len())].chars().count() + 1
}

pub fn scan_for_secrets(line: &str, line_number: usize) -> Vec<SecretFinding> {
    let mut findings = Vec::new();

    for sig in known_signatures() {
        if let Some(m) = sig.regex.find(line) {
            let col = byte_to_col(line, m.start());
            findings.push(SecretFinding {
                line: line_number,
                column: col,
                rule_key: "secret:S798".to_string(),
                provider: sig.provider.to_string(),
                severity: sig.severity.to_string(),
                cwe: vec![sig.cwe.to_string()],
                title: format!("Exposed {} Detected", sig.provider),
                explanation: format!(
                    "Live credential matching known {} pattern was discovered directly in source code.",
                    sig.provider
                ),
                entropy: calculate_shannon_entropy(m.as_str()),
                token_preview: redact_preview(m.as_str(), 4, 2),
            });
        }
    }

    for caps in string_literal_regex().captures_iter(line) {
        let Some(full) = caps.get(0) else { continue };
        let Some(cand_m) = caps.get(1) else { continue };
        let candidate = cand_m.as_str();
        if candidate.contains('/')
            && !candidate.starts_with("postgres")
            && candidate.matches('/').count() > 2
        {
            continue;
        }
        let entropy = calculate_shannon_entropy(candidate);
        if entropy >= 4.3 && candidate.chars().count() >= 24 {
            let col = byte_to_col(line, full.start());
            if !findings.iter().any(|f| f.column == col) {
                findings.push(SecretFinding {
                    line: line_number,
                    column: col,
                    rule_key: "secret:ENTROPY".to_string(),
                    provider: "High-Entropy Secret Token".to_string(),
                    severity: "CRITICAL".to_string(),
                    cwe: vec!["CWE-798".to_string()],
                    title: format!("High-Entropy Secret Detected (Entropy: {entropy})"),
                    explanation: format!(
                        "High Shannon bit-entropy ({entropy} bits/char) indicates an unencrypted random cryptographic secret."
                    ),
                    entropy,
                    token_preview: redact_preview(candidate, 4, 2),
                });
            }
        }
    }

    findings
}
