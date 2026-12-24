from fastapi import APIRouter
from app.schemas.models import GuardianHealthResponse
from app.core.llm_gateway import LlmGateway

router = APIRouter(tags=["health"])

@router.get(
    "/health",
    response_model=GuardianHealthResponse,
    summary="Service Health & Capability Check",
    description="Performs basic liveness check and returns active AI providers and system capabilities."
)
async def health():
    return GuardianHealthResponse(
        status="healthy",
        version="3.0.0-cybersec-sentinel",
        active_providers=LlmGateway.get_configured_providers(),
        capabilities=[
            "Cybersecurity & Localhost Request Tampering Inspection",
            "Multi-Model Switching (Native, Gemini, Claude, GPT-4o, Ollama)",
            "Instant Email & In-App Security Incident Alerting",
            "Source Code Highlighting: Red (Vulnerable) & Green (Defensive Fix)",
            "Actionable 'EM OFF CHEYALI' (Killswitches) & 'EM FIX CHEYALI' (Patches)",
            "Deep Stack Trace AST Diagnosis & Autonomous Self-Healing Git Diffs",
            "Statistical Z-Score Telemetry Anomaly Detection",
            "Interactive SRE Copilot Chat"
        ]
    )

@router.get(
    "/api/v1/guardian/status",
    response_model=GuardianHealthResponse,
    summary="Guardian Status & Capability Matrix",
    description="Returns detailed health status, enabled AI providers, and full capability matrix."
)
@router.get(
    "/api/v1/guardian/health",
    response_model=GuardianHealthResponse,
    summary="Guardian Health Route Alias",
    description="Returns detailed health status for frontend useHealth hook."
)
async def guardian_status():
    return await health()
