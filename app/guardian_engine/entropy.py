"""
Orbit Guardian - Shannon Entropy & High-Entropy Secret Detection Engine
Modeled after TruffleHog & GitGuardian mechanisms.
"""

import math
import re
from typing import List, Dict, Any, Optional

def calculate_shannon_entropy(data: str) -> float:
    """
    Calculates the Shannon Entropy of a string:
    H(X) = - sum(p(x) * log2(p(x)))
    Higher entropy indicates random/cryptographic keys vs standard English text.
    """
    if not data:
        return 0.0
    entropy = 0.0
    length = len(data)
    frequencies: Dict[str, int] = {}
    for char in data:
        frequencies[char] = frequencies.get(char, 0) + 1
    for count in frequencies.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 3)

class SecretEntropyScanner:
    """
    Detects exposed secrets via mathematical Shannon Entropy and high-confidence provider signatures.
    """

    KNOWN_SIGNATURES = [
        {"provider": "AWS Access Key", "prefix": r"AKIA[0-9A-Z]{16}", "severity": "BLOCKER", "cwe": "CWE-798"},
        {"provider": "GitHub Token", "prefix": r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}", "severity": "BLOCKER", "cwe": "CWE-798"},
        {"provider": "OpenAI API Key", "prefix": r"sk-[a-zA-Z0-9]{32,}", "severity": "BLOCKER", "cwe": "CWE-798"},
        {"provider": "Stripe Live Key", "prefix": r"sk_live_[0-9a-zA-Z]{24,}", "severity": "BLOCKER", "cwe": "CWE-798"},
        {"provider": "Slack Bot Token", "prefix": r"xoxb-[0-9]{11,13}-[0-9]{11,13}-[a-zA-Z0-9]{24}", "severity": "CRITICAL", "cwe": "CWE-798"},
        {"provider": "Private RSA/EC Key", "prefix": r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----", "severity": "BLOCKER", "cwe": "CWE-312"},
        {"provider": "Database URI with Credentials", "prefix": r"(?:postgres|mysql|mongodb(?:\+srv)?)://[^:]+:[^@]+@[^/]+", "severity": "BLOCKER", "cwe": "CWE-256"},
    ]

    STRING_LITERAL_REGEX = re.compile(r"""(?:["'])([A-Za-z0-9_\-\/+=]{20,})(?:["'])""")

    @classmethod
    def scan_for_secrets(cls, line: str, line_number: int) -> List[Dict[str, Any]]:
        findings = []

        # 1. Check known provider prefixes
        for sig in cls.KNOWN_SIGNATURES:
            match = re.search(sig["prefix"], line)
            if match:
                findings.append({
                    "line": line_number,
                    "column": match.start() + 1,
                    "rule_key": "secret:S798",
                    "provider": sig["provider"],
                    "severity": sig["severity"],
                    "cwe": [sig["cwe"]],
                    "title": f"Exposed {sig['provider']} Detected",
                    "explanation": f"Live credential matching known {sig['provider']} pattern was discovered directly in source code.",
                    "entropy": calculate_shannon_entropy(match.group(0)),
                    "token_preview": match.group(0)[:8] + "..." + match.group(0)[-4:]
                })

        # 2. Check high-entropy strings (Shannon Entropy >= 4.3 for Base64/Hex tokens)
        for match in cls.STRING_LITERAL_REGEX.finditer(line):
            candidate = match.group(1)
            # Skip common URLs, file paths, or CSS classes
            if "/" in candidate and not candidate.startswith("postgres"):
                if candidate.count("/") > 2:
                    continue
            entropy = calculate_shannon_entropy(candidate)
            if entropy >= 4.3 and len(candidate) >= 24:
                # Avoid duplicates if already flagged by provider prefix
                if not any(f["column"] == match.start() + 1 for f in findings):
                    findings.append({
                        "line": line_number,
                        "column": match.start() + 1,
                        "rule_key": "secret:ENTROPY",
                        "provider": "High-Entropy Secret Token",
                        "severity": "CRITICAL",
                        "cwe": ["CWE-798"],
                        "title": f"High-Entropy Secret Detected (Entropy: {entropy})",
                        "explanation": f"High Shannon bit-entropy ({entropy} bits/char) indicates an unencrypted random cryptographic secret.",
                        "entropy": entropy,
                        "token_preview": candidate[:6] + "..." + candidate[-4:]
                    })

        return findings
