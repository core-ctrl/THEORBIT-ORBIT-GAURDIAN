use crate::engines::entropy::scan_for_secrets;
use fancy_regex::Regex;
use serde::Serialize;
use std::sync::OnceLock;

pub const MAX_FILE_BYTES: usize = 500_000;

#[derive(Debug, Clone, Serialize)]
pub struct SonarDiagnostic {
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
    pub rule_key: String,
    pub rule_name: String,
    pub issue_type: String,
    pub severity: String,
    pub category: String,
    pub cwe: Vec<String>,
    pub owasp: Vec<String>,
    pub title: String,
    pub explanation: String,
    pub effort_minutes: u32,
    pub suggested_patch: Option<String>,
    pub compliant_code: Option<String>,
    pub non_compliant_code: Option<String>,
}

struct SecurityRule {
    rule_key: &'static str,
    rule_name: &'static str,
    issue_type: &'static str,
    severity: &'static str,
    category: &'static str,
    cwe: &'static [&'static str],
    owasp: &'static [&'static str],
    effort_minutes: u32,
    patterns: Vec<Regex>,
    title: &'static str,
    explanation: &'static str,
    compliant: &'static str,
}

fn rules() -> &'static Vec<SecurityRule> {
    static RULES: OnceLock<Vec<SecurityRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            SecurityRule {
                rule_key: "security:S3649",
                rule_name: "Database queries should not be vulnerable to injection attacks",
                issue_type: "VULNERABILITY",
                severity: "BLOCKER",
                category: "SQL_INJECTION",
                cwe: &["CWE-89"],
                owasp: &["A03:2021-Injection"],
                effort_minutes: 20,
                patterns: vec![
                    Regex::new(r"(?i)(?:select|insert|update|delete|drop)\b.*?\$\{[^}]+\}").unwrap(),
                    Regex::new(r#"(?i)(?:select|insert|update|delete|drop)\b.*?['"]\s*\+\s*[a-zA-Z0-9_$]+"#).unwrap(),
                    Regex::new(r"(?i)db\.query\(\s*`[^`]*\$\{").unwrap(),
                    Regex::new(r#"(?i)(?:execute|cursor\.execute)\s*\(\s*f["'].*?\{.*?\}["']"#).unwrap(),
                ],
                title: "Potential SQL injection pattern",
                explanation: "A dynamic SQL construction pattern matched. This rule does not trace whether the value is attacker controlled; review the data flow and use parameterized queries where needed.",
                compliant: "const sql = 'SELECT * FROM users WHERE email = $1'; await db.query(sql, [email]);",
            },
            SecurityRule {
                rule_key: "security:S2068",
                rule_name: "Credentials should not be hard-coded into source files",
                issue_type: "VULNERABILITY",
                severity: "BLOCKER",
                category: "SECRET_LEAK",
                cwe: &["CWE-798", "CWE-259"],
                owasp: &["A07:2021-Identification and Authentication Failures"],
                effort_minutes: 10,
                patterns: vec![
                    Regex::new(r#"(?i)(?:api_key|apikey|secret|password|auth_token|private_key)\s*=\s*["'][A-Za-z0-9_/\-+=]{16,}["']"#).unwrap(),
                    Regex::new(r"(?:sk_live|sk_test|AKIA|ghp_|glpat-|xoxb-)[A-Za-z0-9_\-]{16,}").unwrap(),
                ],
                title: "Potential hardcoded credential",
                explanation: "A credential-like value matched this rule. Verify whether it is a real secret; rotate it if exposed and move secrets to managed configuration.",
                compliant: "const API_KEY = process.env.SERVICE_API_KEY;",
            },
            SecurityRule {
                rule_key: "security:S5147",
                rule_name: "Web applications should not be vulnerable to Cross-Site Scripting (XSS)",
                issue_type: "VULNERABILITY",
                severity: "CRITICAL",
                category: "XSS",
                cwe: &["CWE-79"],
                owasp: &["A03:2021-Injection"],
                effort_minutes: 15,
                patterns: vec![
                    Regex::new(r#"(?i)dangerouslySetInnerHTML\s*=\s*\{\s*\{\s*__html:\s*(?!\s*["']).*?\}"#).unwrap(),
                    Regex::new(r#"(?i)\b(?:innerHTML|outerHTML)\s*=\s*(?!\s*["']).*?"#).unwrap(),
                    Regex::new(r"(?i)document\.write\s*\(.*?\);?").unwrap(),
                ],
                title: "Potential cross-site scripting pattern",
                explanation: "A dynamic HTML insertion pattern matched. This rule does not trace data sources or sanitization; review whether the value is untrusted and correctly sanitized for its output context.",
                compliant: "import DOMPurify from 'dompurify';\n<div dangerouslySetInnerHTML={{ __html: DOMPurify.sanitize(userContent) }} />",
            },
            SecurityRule {
                rule_key: "security:S2076",
                rule_name: "Operating system commands should not be constructed from untrusted inputs",
                issue_type: "VULNERABILITY",
                severity: "BLOCKER",
                category: "COMMAND_INJECTION",
                cwe: &["CWE-78"],
                owasp: &["A03:2021-Injection"],
                effort_minutes: 30,
                patterns: vec![
                    Regex::new(r"(?i)(?:exec|execSync)\s*\(\s*`[^`]*\$\{").unwrap(),
                    Regex::new(r"(?i)(?:exec|execSync)\s*\([^)]*\+\s*[a-zA-Z0-9_$]+").unwrap(),
                    Regex::new(r"(?i)subprocess\.(?:Popen|call|run)\s*\([^)]*shell\s*=\s*True").unwrap(),
                    Regex::new(r#"(?i)os\.system\s*\([^)]*f["']"#).unwrap(),
                ],
                title: "Potential command injection pattern",
                explanation: "A dynamically constructed shell command matched. Review the data flow; avoid a shell and pass validated arguments to a process API where possible.",
                compliant: "import { execFile } from 'child_process';\nexecFile('ping', ['-c', '1', host], callback);",
            },
            SecurityRule {
                rule_key: "security:S2083",
                rule_name: "I/O function calls should not be vulnerable to Path Traversal",
                issue_type: "VULNERABILITY",
                severity: "CRITICAL",
                category: "PATH_TRAVERSAL",
                cwe: &["CWE-22"],
                owasp: &["A01:2021-Broken Access Control"],
                effort_minutes: 15,
                patterns: vec![
                    Regex::new(r"(?i)fs\.(?:readFile|readFileSync|createReadStream)\s*\(\s*`[^`]*\$\{").unwrap(),
                    Regex::new(r#"(?i)open\s*\(\s*f["'].*?\{.*?\}["']"#).unwrap(),
                    Regex::new(r"(?i)path\.join\([^)]*req\.(?:query|params|body)").unwrap(),
                ],
                title: "Potential path traversal pattern",
                explanation: "A path construction pattern matched. Review whether the value is attacker controlled and enforce containment within an approved base directory.",
                compliant: "const safePath = path.resolve(BASE_DIR, path.basename(userInput));",
            },
            SecurityRule {
                rule_key: "bug:S2259",
                rule_name: "Null pointers should not be dereferenced",
                issue_type: "BUG",
                severity: "MAJOR",
                category: "NULL_SAFETY",
                cwe: &["CWE-476"],
                owasp: &[],
                effort_minutes: 5,
                patterns: vec![
                    Regex::new(r"[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+(?!\?)").unwrap(),
                ],
                title: "Potential null dereference pattern",
                explanation: "A deep property access pattern matched. This rule does not know the runtime type guarantees; review whether intermediate values can be null or undefined.",
                compliant: "const city = response?.data?.user?.address?.city ?? 'Default';",
            },
        ]
    })
}

pub fn scan_code(code: &str, file_path: &str) -> Vec<SonarDiagnostic> {
    if code.is_empty() || code.len() > MAX_FILE_BYTES {
        return Vec::new();
    }
    if [".min.js", ".min.css", ".bundle.js", ".map"]
        .iter()
        .any(|ext| file_path.ends_with(ext))
    {
        return Vec::new();
    }

    let mut diagnostics = Vec::new();
    for (idx_0, line) in code.lines().enumerate() {
        let idx = idx_0 + 1;
        let line_strip = line.trim();
        if line_strip.is_empty()
            || line_strip.starts_with("//")
            || line_strip.starts_with('#')
            || line_strip.starts_with("/*")
        {
            continue;
        }

        for sec in scan_for_secrets(line, idx) {
            diagnostics.push(SonarDiagnostic {
                line: idx,
                column: sec.column,
                end_line: idx,
                end_column: sec.column + 20,
                rule_key: sec.rule_key,
                rule_name: "Cryptographic secret or credential exposed in plaintext".to_string(),
                issue_type: "VULNERABILITY".to_string(),
                severity: sec.severity,
                category: "SECRET_LEAK".to_string(),
                cwe: sec.cwe,
                owasp: vec!["A07:2021-Identification and Authentication Failures".to_string()],
                title: sec.title,
                explanation: format!("Line {idx}: {}", sec.explanation),
                effort_minutes: 10,
                suggested_patch: None,
                compliant_code: Some("const SECRET = process.env.ORBIT_API_SECRET;".to_string()),
                non_compliant_code: Some(line_strip.to_string()),
            });
        }

        for rule in rules() {
            let mut matched = false;
            for pat in &rule.patterns {
                if let Ok(Some(m)) = pat.find(line) {
                    let col = line[..m.start()].chars().count().saturating_add(1);
                    let end_col = (line[..m.end()].chars().count() + 1).max(col + 1);
                    diagnostics.push(SonarDiagnostic {
                        line: idx,
                        column: col,
                        end_line: idx,
                        end_column: end_col,
                        rule_key: rule.rule_key.to_string(),
                        rule_name: rule.rule_name.to_string(),
                        issue_type: rule.issue_type.to_string(),
                        severity: rule.severity.to_string(),
                        category: rule.category.to_string(),
                        cwe: rule.cwe.iter().map(|s| s.to_string()).collect(),
                        owasp: rule.owasp.iter().map(|s| s.to_string()).collect(),
                        title: rule.title.to_string(),
                        explanation: format!("Line {idx}: {}", rule.explanation),
                        effort_minutes: rule.effort_minutes,
                        suggested_patch: None,
                        compliant_code: Some(rule.compliant.to_string()),
                        non_compliant_code: Some(line_strip.to_string()),
                    });
                    matched = true;
                    break;
                }
            }
            if matched {
                break;
            }
        }
    }
    diagnostics
}
