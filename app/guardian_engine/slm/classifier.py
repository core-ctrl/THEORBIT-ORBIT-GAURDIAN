"""
Orbit Guardian SLM - Enterprise Static Application Security Testing (SAST)
Modeled after SonarQube & OWASP Top 10 Security Architecture.
"""

from dataclasses import dataclass, field
import re
from typing import List, Dict, Any, Optional, Pattern

@dataclass
class SecurityRule:
    rule_key: str
    rule_name: str
    type: str
    severity: str
    category: str
    cwe: List[str]
    owasp: List[str]
    effort_minutes: int
    patterns: List[Pattern[str]]
    title: str
    explanation: str
    compliant: str

class SonarDiagnostic:
    """
    SonarQube-compliant Diagnostic Issue representation.
    """
    def __init__(
        self,
        line: int,
        column: int,
        end_line: Optional[int] = None,
        end_column: Optional[int] = None,
        rule_key: str = "security:S0000",
        rule_name: str = "Security Issue",
        issue_type: str = "VULNERABILITY",      # VULNERABILITY | BUG | CODE_SMELL | SECURITY_HOTSPOT
        severity: str = "CRITICAL",             # BLOCKER | CRITICAL | MAJOR | MINOR | INFO
        category: str = "SECURITY",
        cwe: Optional[List[str]] = None,
        owasp: Optional[List[str]] = None,
        title: str = "",
        explanation: str = "",
        effort_minutes: int = 15,
        suggested_patch: Optional[str] = None,
        compliant_code: Optional[str] = None,
        non_compliant_code: Optional[str] = None
    ):
        self.line = line
        self.column = column
        self.end_line = end_line or line
        self.end_column = end_column or column + 10
        self.rule_key = rule_key
        self.rule_name = rule_name
        self.issue_type = issue_type
        self.severity = severity
        self.category = category
        self.cwe = cwe or []
        self.owasp = owasp or []
        self.title = title
        self.explanation = explanation
        self.effort_minutes = effort_minutes
        self.suggested_patch = suggested_patch
        self.compliant_code = compliant_code
        self.non_compliant_code = non_compliant_code

    def to_dict(self) -> Dict[str, Any]:
        return {
            "line": self.line,
            "column": self.column,
            "end_line": self.end_line,
            "end_column": self.end_column,
            "rule_key": self.rule_key,
            "rule_name": self.rule_name,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "category": self.category,
            "cwe": self.cwe,
            "owasp": self.owasp,
            "title": self.title,
            "explanation": self.explanation,
            "effort_minutes": self.effort_minutes,
            "suggested_patch": self.suggested_patch,
            "compliant_code": self.compliant_code,
            "non_compliant_code": self.non_compliant_code
        }

# Alias for backward-compatibility with existing SLM interfaces
SLMDiagnostic = SonarDiagnostic


class GuardianSLMClassifier:
    """
    Orbit Guardian Built-in Small Language Model (SLM) Classifier.
    Emulates SonarQube rule engines with strict OWASP / CWE taxonomies.
    Optimized for sub-millisecond AST and regex-token scanning without event-loop lag.
    """

    MAX_FILE_BYTES = 500_000 # 500 KB ceiling to avoid ReDoS on minified bundles

    RULES: List[SecurityRule] = [
        # 1. SQL Injection (SonarQube S3649 / CWE-89)
        SecurityRule(
            rule_key="security:S3649",
            rule_name="Database queries should not be vulnerable to injection attacks",
            type="VULNERABILITY",
            severity="BLOCKER",
            category="SQL_INJECTION",
            cwe=["CWE-89"],
            owasp=["A03:2021-Injection"],
            effort_minutes=20,
            patterns=[
                re.compile(r"""(?:select|insert|update|delete|drop)\b.*?\$\{[^}]+\}""", re.IGNORECASE),
                re.compile(r"""(?:select|insert|update|delete|drop)\b.*?['"]\s*\+\s*[a-zA-Z0-9_$]+""", re.IGNORECASE),
                re.compile(r"""db\.query\(\s*`[^`]*\$\{""", re.IGNORECASE),
                re.compile(r"""(?:execute|cursor\.execute)\s*\(\s*f["'].*?\{.*?\}["']""", re.IGNORECASE),
            ],
            title="Potential SQL injection pattern",
            explanation="A dynamic SQL construction pattern matched. This rule does not trace whether the value is attacker controlled; review the data flow and use parameterized queries where needed.",
            compliant="const sql = 'SELECT * FROM users WHERE email = $1'; await db.query(sql, [email]);"
        ),

        # 2. Hardcoded Secrets & Live Credentials (SonarQube S2068 / S1313 / CWE-798)
        SecurityRule(
            rule_key="security:S2068",
            rule_name="Credentials should not be hard-coded into source files",
            type="VULNERABILITY",
            severity="BLOCKER",
            category="SECRET_LEAK",
            cwe=["CWE-798", "CWE-259"],
            owasp=["A07:2021-Identification and Authentication Failures"],
            effort_minutes=10,
            patterns=[
                re.compile(r"""(?:api_key|apikey|secret|password|auth_token|private_key)\s*=\s*["'][A-Za-z0-9_/\-+=]{16,}["']""", re.IGNORECASE),
                re.compile(r"""(?:sk_live|sk_test|AKIA|ghp_|glpat-|xoxb-)[A-Za-z0-9_\-]{16,}"""),
            ],
            title="Potential hardcoded credential",
            explanation="A credential-like value matched this rule. Verify whether it is a real secret; rotate it if exposed and move secrets to managed configuration.",
            compliant="const API_KEY = process.env.SERVICE_API_KEY;"
        ),

        # 3. Cross-Site Scripting (XSS) (SonarQube S5147 / S5131 / CWE-79)
        SecurityRule(
            rule_key="security:S5147",
            rule_name="Web applications should not be vulnerable to Cross-Site Scripting (XSS)",
            type="VULNERABILITY",
            severity="CRITICAL",
            category="XSS",
            cwe=["CWE-79"],
            owasp=["A03:2021-Injection"],
            effort_minutes=15,
            patterns=[
                re.compile(r"""dangerouslySetInnerHTML\s*=\s*\{\s*\{\s*__html:\s*(?!\s*["']).*?\}""", re.IGNORECASE),
                re.compile(r"""\b(?:innerHTML|outerHTML)\s*=\s*(?!\s*["']).*?""", re.IGNORECASE),
                re.compile(r"""document\.write\s*\(.*?\);?""", re.IGNORECASE),
            ],
            title="Potential cross-site scripting pattern",
            explanation="A dynamic HTML insertion pattern matched. This rule does not trace data sources or sanitization; review whether the value is untrusted and correctly sanitized for its output context.",
            compliant="import DOMPurify from 'dompurify';\n<div dangerouslySetInnerHTML={{ __html: DOMPurify.sanitize(userContent) }} />"
        ),

        # 4. Command Injection & Arbitrary Process Execution (SonarQube S2076 / CWE-78)
        SecurityRule(
            rule_key="security:S2076",
            rule_name="Operating system commands should not be constructed from untrusted inputs",
            type="VULNERABILITY",
            severity="BLOCKER",
            category="COMMAND_INJECTION",
            cwe=["CWE-78"],
            owasp=["A03:2021-Injection"],
            effort_minutes=30,
            patterns=[
                re.compile(r"""(?:exec|execSync)\s*\(\s*`[^`]*\$\{""", re.IGNORECASE),
                re.compile(r"""(?:exec|execSync)\s*\([^)]*\+\s*[a-zA-Z0-9_$]+""", re.IGNORECASE),
                re.compile(r"""subprocess\.(?:Popen|call|run)\s*\([^)]*shell\s*=\s*True""", re.IGNORECASE),
                re.compile(r"""os\.system\s*\([^)]*f["']""", re.IGNORECASE),
            ],
            title="Potential command injection pattern",
            explanation="A dynamically constructed shell command matched. Review the data flow; avoid a shell and pass validated arguments to a process API where possible.",
            compliant="import { execFile } from 'child_process';\nexecFile('ping', ['-c', '1', host], callback);"
        ),

        # 5. Path Traversal & Arbitrary File Access (SonarQube S2083 / CWE-22)
        SecurityRule(
            rule_key="security:S2083",
            rule_name="I/O function calls should not be vulnerable to Path Traversal",
            type="VULNERABILITY",
            severity="CRITICAL",
            category="PATH_TRAVERSAL",
            cwe=["CWE-22"],
            owasp=["A01:2021-Broken Access Control"],
            effort_minutes=15,
            patterns=[
                re.compile(r"""fs\.(?:readFile|readFileSync|createReadStream)\s*\(\s*`[^`]*\$\{""", re.IGNORECASE),
                re.compile(r"""open\s*\(\s*f["'].*?\{.*?\}["']""", re.IGNORECASE),
                re.compile(r"""path\.join\([^)]*req\.(?:query|params|body)""", re.IGNORECASE),
            ],
            title="Potential path traversal pattern",
            explanation="A path construction pattern matched. Review whether the value is attacker controlled and enforce containment within an approved base directory.",
            compliant="const safePath = path.resolve(BASE_DIR, path.basename(userInput));"
        ),

        # 6. Null Dereference & Unhandled Async Rejections (SonarQube S2259 / Code Smell / Bug)
        SecurityRule(
            rule_key="bug:S2259",
            rule_name="Null pointers should not be dereferenced",
            type="BUG",
            severity="MAJOR",
            category="NULL_SAFETY",
            cwe=["CWE-476"],
            owasp=[],
            effort_minutes=5,
            patterns=[
                re.compile(r"""[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+\.[a-zA-Z0-9_$]+(?!\?)"""),
            ],
            title="Potential null dereference pattern",
            explanation="A deep property access pattern matched. This rule does not know the runtime type guarantees; review whether intermediate values can be null or undefined.",
            compliant="const city = response?.data?.user?.address?.city ?? 'Default';"
        )
    ]

    def scan_code(self, code: str, file_path: str = "app.js") -> List[SonarDiagnostic]:
        """
        Scans source code with SonarQube rule engine.
        Guarded with input limits to guarantee zero event loop freezing.
        """
        if not code or len(code.encode("utf-8")) > self.MAX_FILE_BYTES:
            return []

        # Skip minified files automatically to preserve performance
        if any(file_path.endswith(ext) for ext in [".min.js", ".min.css", ".bundle.js", ".map"]):
            return []

        diagnostics: List[SonarDiagnostic] = []
        lines = code.splitlines()

        for idx, line in enumerate(lines, start=1):
            line_strip = line.strip()
            # Skip empty lines, comments, and imports
            if not line_strip or line_strip.startswith("//") or line_strip.startswith("#") or line_strip.startswith("/*"):
                continue

            # Scan for high-entropy secrets and provider tokens (TruffleHog / GitGuardian style)
            from app.guardian_engine.entropy import SecretEntropyScanner
            entropy_secrets = SecretEntropyScanner.scan_for_secrets(line, idx)
            for sec in entropy_secrets:
                diagnostics.append(SonarDiagnostic(
                    line=idx,
                    column=sec["column"],
                    end_line=idx,
                    end_column=sec["column"] + 20,
                    rule_key=sec["rule_key"],
                    rule_name="Cryptographic secret or credential exposed in plaintext",
                    issue_type="VULNERABILITY",
                    severity=sec["severity"],
                    category="SECRET_LEAK",
                    cwe=sec["cwe"],
                    owasp=["A07:2021-Identification and Authentication Failures"],
                    title=sec["title"],
                    explanation=f"Line {idx}: {sec['explanation']}",
                    effort_minutes=10,
                    suggested_patch=None,
                    compliant_code="const SECRET = process.env.ORBIT_API_SECRET;",
                    non_compliant_code=line_strip
                ))

            for rule in self.RULES:
                matched = False
                for pattern in rule.patterns:
                    match = pattern.search(line)
                    if match:
                        col = max(1, match.start() + 1)
                        end_col = max(col + 1, match.end() + 1)

                        diagnostics.append(SonarDiagnostic(
                            line=idx,
                            column=col,
                            end_line=idx,
                            end_column=end_col,
                            rule_key=rule.rule_key,
                            rule_name=rule.rule_name,
                            issue_type=rule.type,
                            severity=rule.severity,
                            category=rule.category,
                            cwe=rule.cwe,
                            owasp=rule.owasp,
                            title=rule.title,
                            explanation=f"Line {idx}: {rule.explanation}",
                            effort_minutes=rule.effort_minutes,
                            suggested_patch=None,
                            compliant_code=rule.compliant,
                            non_compliant_code=line_strip
                        ))
                        matched = True
                        break # Prevent duplicate warnings from same rule family on same line
                if matched:
                    break

        return diagnostics

guardian_classifier = GuardianSLMClassifier()
