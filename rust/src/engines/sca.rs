use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
struct CveEntry {
    ecosystem: &'static str,
    package: &'static str,
    vulnerable_below: &'static str,
    fixed_version: &'static str,
    cve: &'static str,
    cvss: f64,
    severity: &'static str,
    title: &'static str,
    description: &'static str,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ScaFinding {
    pub ecosystem: String,
    pub package: String,
    pub installed_version: String,
    pub fixed_version: String,
    pub cve_id: String,
    pub cvss: f64,
    pub severity: String,
    pub title: String,
    pub description: String,
    pub remediation: String,
}

const KNOWN_CVES: &[CveEntry] = &[
    CveEntry {
        ecosystem: "npm",
        package: "axios",
        vulnerable_below: "1.7.4",
        fixed_version: "1.7.4",
        cve: "CVE-2023-45857",
        cvss: 7.5,
        severity: "HIGH",
        title: "Axios Cross-Site Request Forgery & SSRF Vulnerability",
        description: "Axios before 1.7.4 allows Server-Side Request Forgery (SSRF) and credential leakage when following cross-origin redirects.",
    },
    CveEntry {
        ecosystem: "npm",
        package: "lodash",
        vulnerable_below: "4.17.21",
        fixed_version: "4.17.21",
        cve: "CVE-2021-23337",
        cvss: 7.2,
        severity: "HIGH",
        title: "Lodash Command Injection via template",
        description: "Lodash versions prior to 4.17.21 are vulnerable to Command Injection via the template function.",
    },
    CveEntry {
        ecosystem: "npm",
        package: "jsonwebtoken",
        vulnerable_below: "9.0.0",
        fixed_version: "9.0.0",
        cve: "CVE-2022-23529",
        cvss: 9.8,
        severity: "CRITICAL",
        title: "JsonWebToken Insecure Key Retrieval & Remote Code Execution",
        description: "jsonwebtoken prior to 9.0.0 allows attackers to achieve arbitrary code execution via maliciously crafted public key objects.",
    },
    CveEntry {
        ecosystem: "npm",
        package: "express",
        vulnerable_below: "4.19.2",
        fixed_version: "4.19.2",
        cve: "CVE-2024-29041",
        cvss: 6.5,
        severity: "MEDIUM",
        title: "Express Open Redirect Vulnerability",
        description: "Express before 4.19.2 allows unvalidated redirect loops when resolving malformed URLs.",
    },
    CveEntry {
        ecosystem: "npm",
        package: "socket.io",
        vulnerable_below: "4.6.2",
        fixed_version: "4.6.2",
        cve: "CVE-2023-32695",
        cvss: 7.5,
        severity: "HIGH",
        title: "Socket.IO Uncaught Exception Denial of Service",
        description: "Unhandled exceptions during WebSocket connection handshake can crash Node process.",
    },
    CveEntry {
        ecosystem: "pypi",
        package: "urllib3",
        vulnerable_below: "2.0.7",
        fixed_version: "2.0.7",
        cve: "CVE-2023-45803",
        cvss: 8.1,
        severity: "HIGH",
        title: "Urllib3 Cookie / Proxy Authorization Leak",
        description: "urllib3 redirects do not strip the Proxy-Authorization header, leaking basic auth credentials.",
    },
    CveEntry {
        ecosystem: "pypi",
        package: "requests",
        vulnerable_below: "2.31.0",
        fixed_version: "2.31.0",
        cve: "CVE-2023-32681",
        cvss: 6.1,
        severity: "MEDIUM",
        title: "Requests Proxy-Authorization Leak on HTTPS Redirect",
        description: "Requests leaks sensitive headers to an unintended destination during redirects.",
    },
    CveEntry {
        ecosystem: "pypi",
        package: "flask",
        vulnerable_below: "2.2.5",
        fixed_version: "2.2.5",
        cve: "CVE-2023-30861",
        cvss: 7.5,
        severity: "HIGH",
        title: "Flask Session Cookie Insecurity with Missing SECRET_KEY",
        description: "Flask default session signing allows replay attacks if developer omitted SECRET_KEY.",
    },
];

fn digits_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\d+").unwrap())
}

fn npm_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[~^><= ]+").unwrap())
}

fn pypi_line_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^([a-zA-Z0-9_\-]+)\s*(?:==|>=|<=|~=)\s*([0-9\.]+)").unwrap())
}

pub fn is_vulnerable(current_version: &str, vulnerable_below: &str) -> bool {
    let parse_3 = |s: &str| -> [u64; 3] {
        let mut out = [0u64; 3];
        for (i, m) in digits_regex().find_iter(s).take(3).enumerate() {
            out[i] = m.as_str().parse::<u64>().unwrap_or(0);
        }
        out
    };
    parse_3(current_version) < parse_3(vulnerable_below)
}

pub fn scan_manifest(manifest_content: &str, manifest_type: &str) -> Vec<ScaFinding> {
    let mut findings = Vec::new();

    if manifest_type == "package.json" {
        if let Ok(Value::Object(root)) = serde_json::from_str::<Value>(manifest_content) {
            let mut deps: BTreeMap<String, String> = BTreeMap::new();
            for section in ["dependencies", "devDependencies"] {
                if let Some(Value::Object(map)) = root.get(section) {
                    for (k, v) in map {
                        let raw = match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        deps.insert(k.clone(), raw);
                    }
                }
            }
            for (pkg_name, raw_ver) in deps {
                let clean_ver = npm_prefix_regex().replace(&raw_ver, "").to_string();
                for cve in KNOWN_CVES {
                    if cve.ecosystem == "npm"
                        && cve.package.eq_ignore_ascii_case(&pkg_name)
                        && is_vulnerable(&clean_ver, cve.vulnerable_below)
                    {
                        findings.push(ScaFinding {
                            ecosystem: "npm".to_string(),
                            package: pkg_name.clone(),
                            installed_version: clean_ver.clone(),
                            fixed_version: cve.fixed_version.to_string(),
                            cve_id: cve.cve.to_string(),
                            cvss: cve.cvss,
                            severity: cve.severity.to_string(),
                            title: cve.title.to_string(),
                            description: cve.description.to_string(),
                            remediation: format!(
                                "Upgrade {pkg_name} to >={} in package.json",
                                cve.fixed_version
                            ),
                        });
                    }
                }
            }
        }
    } else if manifest_type == "requirements.txt" || manifest_type == "pypi" {
        for raw_line in manifest_content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(caps) = pypi_line_regex().captures(line) {
                let pkg_name = &caps[1];
                let clean_ver = &caps[2];
                for cve in KNOWN_CVES {
                    if cve.ecosystem == "pypi"
                        && cve.package.eq_ignore_ascii_case(pkg_name)
                        && is_vulnerable(clean_ver, cve.vulnerable_below)
                    {
                        findings.push(ScaFinding {
                            ecosystem: "pypi".to_string(),
                            package: pkg_name.to_string(),
                            installed_version: clean_ver.to_string(),
                            fixed_version: cve.fixed_version.to_string(),
                            cve_id: cve.cve.to_string(),
                            cvss: cve.cvss,
                            severity: cve.severity.to_string(),
                            title: cve.title.to_string(),
                            description: cve.description.to_string(),
                            remediation: format!(
                                "Upgrade {pkg_name} to >={} in requirements.txt",
                                cve.fixed_version
                            ),
                        });
                    }
                }
            }
        }
    }

    findings
}
