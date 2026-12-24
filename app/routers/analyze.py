from fastapi import APIRouter
from app.schemas.models import AnalysisRequest, AnalysisResponse
from app.modules.analyzer import GuardianAnalyzer

router = APIRouter(prefix="/api/v1/guardian", tags=["analysis"])

@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="AI Root-Cause Error Analysis",
    description="Analyzes exception details, stack traces, and culprit files using multi-model AI or local AST heuristics to produce root-cause explanations and actionable fix recommendations."
)
async def analyze_error(req: AnalysisRequest):
    return await GuardianAnalyzer.analyze(req)
