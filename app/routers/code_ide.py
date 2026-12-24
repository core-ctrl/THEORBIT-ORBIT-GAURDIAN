import asyncio
import time
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.guardian_engine.slm.classifier import guardian_classifier
from app.guardian_engine.slm.diff_engine import diff_engine

router = APIRouter(prefix="/api/v1/guardian/code", tags=["code-ide"])

class CodeDiagnosticItem(BaseModel):
    line: int
    column: int
    end_line: Optional[int] = None
    end_column: Optional[int] = None
    rule_key: Optional[str] = "security:S0000"
    rule_name: Optional[str] = "Security Finding"
    issue_type: Optional[str] = "VULNERABILITY"
    severity: str
    category: str
    cwe: Optional[List[str]] = Field(default_factory=list)
    owasp: Optional[List[str]] = Field(default_factory=list)
    title: str
    explanation: str
    effort_minutes: Optional[int] = 15
    suggested_patch: Optional[str] = None
    compliant_code: Optional[str] = None

class CodeScanRequest(BaseModel):
    code: str
    file_path: Optional[str] = "app.js"
    language: Optional[str] = "javascript"

class CodeScanResponse(BaseModel):
    file_path: str
    diagnostics: List[CodeDiagnosticItem]
    clean: bool
    summary: str
    scan_latency_ms: float
    total_remediation_effort_minutes: int = 0

class CodeFixRequest(BaseModel):
    code: str
    target_line: int
    replacement: str
    file_path: Optional[str] = "app.js"

class CodeFixResponse(BaseModel):
    patched_code: str
    diff: str
    status: str

@router.post("/scan", response_model=CodeScanResponse)
async def scan_code(req: CodeScanRequest):
    """
    Orbit Guardian SLM - Real-Time Code Inspection (SonarQube & OWASP SAST).
    Executes in a non-blocking thread to prevent asyncio event-loop starvation.
    """
    if len(req.code.encode("utf-8")) > 500_000:
        raise HTTPException(
            status_code=413,
            detail="Payload too large: Source code exceeds 500 KB limit for live IDE scanning."
        )

    start_t = time.perf_counter()
    
    # Non-blocking CPU offload to thread pool
    diag_objects = await asyncio.to_thread(
        guardian_classifier.scan_code,
        req.code,
        req.file_path or "app.js"
    )
    
    latency = round((time.perf_counter() - start_t) * 1000, 2)

    diag_items = [
        CodeDiagnosticItem(
            line=d.line,
            column=d.column,
            end_line=d.end_line,
            end_column=d.end_column,
            rule_key=d.rule_key,
            rule_name=d.rule_name,
            issue_type=d.issue_type,
            severity=d.severity,
            category=d.category,
            cwe=d.cwe,
            owasp=d.owasp,
            title=d.title,
            explanation=d.explanation,
            effort_minutes=d.effort_minutes,
            suggested_patch=d.suggested_patch,
            compliant_code=d.compliant_code
        )
        for d in diag_objects
    ]

    total_effort = sum(d.effort_minutes or 0 for d in diag_items)
    clean = len(diag_items) == 0
    summary = (
        "Heuristic scan: 0 configured pattern matches (does not guarantee code is vulnerability-free)"
        if clean
        else f"Heuristic scan: {len(diag_items)} pattern finding(s), Est. remediation: {total_effort} min"
    )

    return CodeScanResponse(
        file_path=req.file_path or "app.js",
        diagnostics=diag_items,
        clean=clean,
        summary=summary,
        scan_latency_ms=latency,
        total_remediation_effort_minutes=total_effort
    )

@router.post("/fix", response_model=CodeFixResponse)
async def fix_code(req: CodeFixRequest):
    """
    Orbit Guardian SLM - In-Place Patch Application.
    Generates unified Git diff and returns patched source code.
    """
    patched_code, diff = diff_engine.apply_line_fix(req.code, req.target_line, req.replacement)
    return CodeFixResponse(
        patched_code=patched_code,
        diff=diff,
        status="patched" if diff else "no_change"
    )

@router.get("/sample-files")
async def get_sample_files():
    """Returns sample source files for the connected project workspace."""
    return {
        "files": [
            {
                "path": "lib/orbit.js",
                "name": "orbit.js",
                "content": """import { initOrbit } from "@orbit/sdk";

// Initialize Orbit Observability SDK for production
export const orbit = initOrbit({
  dsn: process.env.NEXT_PUBLIC_ORBIT_DSN,
  environment: process.env.NODE_ENV || "production",
  tracesSampleRate: 1.0,
});
"""
            },
            {
                "path": "pages/_app.js",
                "name": "_app.js",
                "content": """import "@/styles/globals.css";
import { orbit } from "@/lib/orbit";

export default function App({ Component, pageProps }) {
  return <Component {...pageProps} />;
}
"""
            },
            {
                "path": "pages/api/movies.js",
                "name": "movies.js",
                "content": """import { db } from "@/lib/db";

export default async function handler(req, res) {
  const { query } = req.query;

  // Unsafe query vulnerable to SQL Injection (Sonar S3649)
  const sql = `SELECT * FROM movies WHERE title = '${query}'`;
  const result = await db.query(sql);

  res.status(200).json(result.rows);
}
"""
            }
        ]
    }
