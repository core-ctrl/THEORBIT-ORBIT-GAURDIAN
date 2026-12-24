from fastapi import APIRouter
from app.schemas.models import SreChatRequest, SreChatResponse
from app.modules.assistant import GuardianAssistant

router = APIRouter(prefix="/api/v1/guardian", tags=["chat"])

@router.post(
    "/chat",
    response_model=SreChatResponse,
    summary="SRE Copilot Incident Diagnosis Chat",
    description="Conversational AI assistant for on-call SRE engineers to diagnose incidents, inspect recent runtime errors, query telemetry metrics, and recommend immediate remediation steps."
)
async def sre_chat(req: SreChatRequest):
    return await GuardianAssistant.chat(req)
