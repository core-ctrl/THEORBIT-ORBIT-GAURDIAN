import json
from app.core.project_scanner import project_security_scanner

sample_files = [
    {
        "path": "pages/api/movies.js",
        "content": """
const q = "SELECT * FROM movies WHERE id = " + req.query.id;
const key = "sk_live_991823719827391827391827391";
"""
    }
]

manifest = """{
    "dependencies": {
        "axios": "0.21.1",
        "jsonwebtoken": "8.5.1"
    }
}"""

res = project_security_scanner.execute_dsn_audit(
    project_id="proj_orbit_demo",
    dsn="orbit_live_sec_88921a910f2c",
    source_files=sample_files,
    manifest_content=manifest,
    manifest_type="package.json",
    endpoint_url="https://demo.theorbit.in"
)

print("--- DSN CONNECT AUDIT REPORT ---")
print(f"Project: {res['project_id']} | Score: {res['security_score']}/100 | Grade: {res['security_grade']}")
print(f"Total Issues Found: {res['total_issues']} (SAST: {len(res['sast_findings'])}, SCA: {len(res['sca_findings'])})")
print("Immediate Mitigations (EM OFF CHEYALI):", res["what_to_turn_off"])
print("Code Fixes (EM FIX CHEYALI):", res["what_to_fix"])
