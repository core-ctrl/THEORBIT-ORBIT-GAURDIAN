"""
Orbit Guardian - Software Composition Analysis (SCA) Engine
Modeled after Trivy, Snyk, and OSV open-source vulnerability databases.
"""

from dataclasses import dataclass
import json
import re
from typing import List, Dict, Any, Optional

@dataclass
class CveEntry:
    ecosystem: str
    package: str
    vulnerable_below: str
    fixed_version: str
    cve: str
    cvss: float
    severity: str
    title: str
    description: str

class ScaEngine:
    """
    Parses manifest files (package.json, requirements.txt) and checks for known CVEs.
    """

    KNOWN_CVES: List[CveEntry] = [
        # JavaScript / Node.js Ecosystem
        CveEntry(
            ecosystem="npm",
            package="axios",
            vulnerable_below="1.7.4",
            fixed_version="1.7.4",
            cve="CVE-2023-45857",
            cvss=7.5,
            severity="HIGH",
            title="Axios Cross-Site Request Forgery & SSRF Vulnerability",
            description="Axios before 1.7.4 allows Server-Side Request Forgery (SSRF) and credential leakage when following cross-origin redirects."
        ),
        CveEntry(
            ecosystem="npm",
            package="lodash",
            vulnerable_below="4.17.21",
            fixed_version="4.17.21",
            cve="CVE-2021-23337",
            cvss=7.2,
            severity="HIGH",
            title="Lodash Command Injection via template",
            description="Lodash versions prior to 4.17.21 are vulnerable to Command Injection via the template function."
        ),
        CveEntry(
            ecosystem="npm",
            package="jsonwebtoken",
            vulnerable_below="9.0.0",
            fixed_version="9.0.0",
            cve="CVE-2022-23529",
            cvss=9.8,
            severity="CRITICAL",
            title="JsonWebToken Insecure Key Retrieval & Remote Code Execution",
            description="jsonwebtoken prior to 9.0.0 allows attackers to achieve arbitrary code execution via maliciously crafted public key objects."
        ),
        CveEntry(
            ecosystem="npm",
            package="express",
            vulnerable_below="4.19.2",
            fixed_version="4.19.2",
            cve="CVE-2024-29041",
            cvss=6.5,
            severity="MEDIUM",
            title="Express Open Redirect Vulnerability",
            description="Express before 4.19.2 allows unvalidated redirect loops when resolving malformed URLs."
        ),
        CveEntry(
            ecosystem="npm",
            package="socket.io",
            vulnerable_below="4.6.2",
            fixed_version="4.6.2",
            cve="CVE-2023-32695",
            cvss=7.5,
            severity="HIGH",
            title="Socket.IO Uncaught Exception Denial of Service",
            description="Unhandled exceptions during WebSocket connection handshake can crash Node process."
        ),

        # Python Ecosystem
        CveEntry(
            ecosystem="pypi",
            package="urllib3",
            vulnerable_below="2.0.7",
            fixed_version="2.0.7",
            cve="CVE-2023-45803",
            cvss=8.1,
            severity="HIGH",
            title="Urllib3 Cookie / Proxy Authorization Leak",
            description="urllib3 redirects do not strip the Proxy-Authorization header, leaking basic auth credentials."
        ),
        CveEntry(
            ecosystem="pypi",
            package="requests",
            vulnerable_below="2.31.0",
            fixed_version="2.31.0",
            cve="CVE-2023-32681",
            cvss=6.1,
            severity="MEDIUM",
            title="Requests Proxy-Authorization Leak on HTTPS Redirect",
            description="Requests leaks sensitive headers to an unintended destination during redirects."
        ),
        CveEntry(
            ecosystem="pypi",
            package="flask",
            vulnerable_below="2.2.5",
            fixed_version="2.2.5",
            cve="CVE-2023-30861",
            cvss=7.5,
            severity="HIGH",
            title="Flask Session Cookie Insecurity with Missing SECRET_KEY",
            description="Flask default session signing allows replay attacks if developer omitted SECRET_KEY."
        )
    ]

    @classmethod
    def scan_manifest(cls, manifest_content: str, manifest_type: str = "package.json") -> List[Dict[str, Any]]:
        findings = []

        if manifest_type == "package.json":
            try:
                data = json.loads(manifest_content)
                dependencies: Dict[str, str] = {}
                dependencies.update(data.get("dependencies", {}))
                dependencies.update(data.get("devDependencies", {}))

                for pkg_name, raw_version in dependencies.items():
                    clean_ver = re.sub(r"^[~^><= ]+", "", str(raw_version))
                    for cve in cls.KNOWN_CVES:
                        if cve.ecosystem == "npm" and cve.package.lower() == pkg_name.lower():
                            if cls._is_vulnerable(clean_ver, cve.vulnerable_below):
                                findings.append({
                                    "ecosystem": "npm",
                                    "package": pkg_name,
                                    "installed_version": clean_ver,
                                    "fixed_version": cve.fixed_version,
                                    "cve_id": cve.cve,
                                    "cvss": cve.cvss,
                                    "severity": cve.severity,
                                    "title": cve.title,
                                    "description": cve.description,
                                    "remediation": f"Upgrade {pkg_name} to >={cve.fixed_version} in package.json"
                                })
            except Exception:
                pass

        elif manifest_type in ["requirements.txt", "pypi"]:
            lines = manifest_content.splitlines()
            for line in lines:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                match = re.match(r"^([a-zA-Z0-9_\-]+)\s*(?:==|>=|<=|~=)\s*([0-9\.]+)", line)
                if match:
                    pkg_name, clean_ver = match.group(1), match.group(2)
                    for cve in cls.KNOWN_CVES:
                        if cve.ecosystem == "pypi" and cve.package.lower() == pkg_name.lower():
                            if cls._is_vulnerable(clean_ver, cve.vulnerable_below):
                                findings.append({
                                    "ecosystem": "pypi",
                                    "package": pkg_name,
                                    "installed_version": clean_ver,
                                    "fixed_version": cve.fixed_version,
                                    "cve_id": cve.cve,
                                    "cvss": cve.cvss,
                                    "severity": cve.severity,
                                    "title": cve.title,
                                    "description": cve.description,
                                    "remediation": f"Upgrade {pkg_name} to >={cve.fixed_version} in requirements.txt"
                                })

        return findings

    @classmethod
    def _is_vulnerable(cls, current_version: str, vulnerable_below: str) -> bool:
        """Compares semver integers."""
        try:
            curr_parts = [int(p) for p in re.findall(r"\d+", current_version)[:3]]
            vuln_parts = [int(p) for p in re.findall(r"\d+", vulnerable_below)[:3]]
            while len(curr_parts) < 3:
                curr_parts.append(0)
            while len(vuln_parts) < 3:
                vuln_parts.append(0)
            return curr_parts < vuln_parts
        except Exception:
            return False

sca_engine = ScaEngine()
