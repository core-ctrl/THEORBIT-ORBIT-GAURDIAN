use crate::engines::sast::{scan_code, SonarDiagnostic};
use crate::engines::sca::{scan_manifest, ScaFinding};
use crate::models::DsnSourceFile;
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct DastCheck {
    pub check: String,
    pub status: String,
    pub recommendation: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DsnAuditSummary {
    pub blocker_count: usize,
    pub critical_count: usize,
    pub major_count: usize,
    pub clean: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DsnSastFinding {
    #[serde(flatten)]
    pub diag: SonarDiagnostic,
    pub file: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DsnAuditReport {
    pub project_id: String,
    pub dsn_preview: String,
    pub security_score: i32,
    pub security_grade: String,
    pub total_issues: usize,
    pub summary: DsnAuditSummary,
    pub sast_findings: Vec<DsnSastFinding>,
    pub sca_findings: Vec<ScaFinding>,
    pub dast_checks: Vec<DastCheck>,
    pub what_to_turn_off: Vec<String>,
    pub what_to_fix: Vec<String>,
    pub scan_latency_ms: f64,
}

fn redact_dsn_preview(dsn: &str) -> String {
    let chars: Vec<char> = dsn.chars().collect();
    if chars.len() <= 8 {
        "[REDACTED]".to_string()
    } else {
        let prefix: String = chars[..6].iter().collect();
        format!("{prefix}...[REDACTED]")
    }
}

pub fn execute_dsn_audit(
    project_id: &str,
    dsn: &str,
    source_files: &[DsnSourceFile],
    manifest_content: Option<&str>,
    manifest_type: &str,
    _endpoint_url: Option<&str>,
) -> DsnAuditReport {
    let start = Instant::now();

    let mut sast_findings = Vec::new();
    for f in source_files {
        for diag in scan_code(&f.content, &f.path) {
            sast_findings.push(DsnSastFinding {
                diag,
                file: f.path.clone(),
            });
        }
    }

    let sca_findings = match manifest_content {
        Some(m) if !m.is_empty() => scan_manifest(m, manifest_type),
        _ => Vec::new(),
    };

    let dast_checks = vec![
        DastCheck {
            check: "Content-Security-Policy (CSP)".to_string(),
            status: "NOT_CHECKED".to_string(),
            recommendation:
                "Live HTTP response headers were not fetched. Verify Content-Security-Policy is configured on the deployed endpoint."
                    .to_string(),
        },
        DastCheck {
            check: "Strict-Transport-Security (HSTS)".to_string(),
            status: "NOT_CHECKED".to_string(),
            recommendation:
                "Live HTTP response headers were not fetched. Ensure max-age=31536000 with includeSubDomains."
                    .to_string(),
        },
        DastCheck {
            check: "CORS Allowed Origins".to_string(),
            status: "NOT_CHECKED".to_string(),
            recommendation:
                "Live HTTP response headers were not fetched. Never reflect Access-Control-Allow-Origin: * with credentials."
                    .to_string(),
        },
    ];

    let blockers = sast_findings
        .iter()
        .filter(|f| f.diag.severity == "BLOCKER")
        .count()
        + sca_findings
            .iter()
            .filter(|s| s.severity == "CRITICAL")
            .count();
    let criticals = sast_findings
        .iter()
        .filter(|f| f.diag.severity == "CRITICAL")
        .count()
        + sca_findings.iter().filter(|s| s.severity == "HIGH").count();
    let majors = sast_findings
        .iter()
        .filter(|f| matches!(f.diag.severity.as_str(), "MAJOR" | "MEDIUM"))
        .count();

    let mut score: i32 = 100;
    score -= (blockers as i32) * 25;
    score -= (criticals as i32) * 15;
    score -= (majors as i32) * 5;
    score = score.clamp(10, 100);

    let grade = if score >= 90 {
        "A"
    } else if score >= 80 {
        "B"
    } else if score >= 65 {
        "C"
    } else if score >= 50 {
        "D"
    } else {
        "F"
    };

    let mut what_to_turn_off = Vec::new();
    let mut what_to_fix = Vec::new();

    if blockers > 0 {
        what_to_turn_off.push(
            "EM OFF CHEYALI: Immediately revoke any exposed API secrets or private tokens discovered in source code.".to_string(),
        );
        what_to_turn_off.push(
            "EM OFF CHEYALI: Temporarily disable direct unsanitized SQL raw query execution paths."
                .to_string(),
        );
    }
    if criticals > 0 {
        what_to_turn_off.push(
            "EM OFF CHEYALI: Enforce WAF rule to block suspicious URL query parameter injections."
                .to_string(),
        );
    }

    for s in sca_findings.iter().take(3) {
        what_to_fix.push(format!("EM FIX CHEYALI: {}", s.remediation));
    }
    for f in sast_findings.iter().take(3) {
        what_to_fix.push(format!(
            "EM FIX CHEYALI: In {}:{} - {}. Apply parameterized prepared statements.",
            f.file, f.diag.line, f.diag.title
        ));
    }

    let total_issues = sast_findings.len() + sca_findings.len();
    let elapsed_ms = (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    DsnAuditReport {
        project_id: project_id.to_string(),
        dsn_preview: redact_dsn_preview(dsn),
        security_score: score,
        security_grade: grade.to_string(),
        total_issues,
        summary: DsnAuditSummary {
            blocker_count: blockers,
            critical_count: criticals,
            major_count: majors,
            clean: total_issues == 0,
        },
        sast_findings,
        sca_findings,
        dast_checks,
        what_to_turn_off,
        what_to_fix,
        scan_latency_ms: elapsed_ms,
    }
}
