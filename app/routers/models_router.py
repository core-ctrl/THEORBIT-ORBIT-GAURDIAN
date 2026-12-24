from fastapi import APIRouter
from app.schemas.models import AvailableModelsResponse
from app.core.llm_gateway import LlmGateway

router = APIRouter(prefix="/api/v1/guardian", tags=["models"])

@router.get(
    "/models",
    response_model=AvailableModelsResponse,
    summary="List Available AI Models",
    description="Returns the list of selectable AI models (Guardian Native, Google Gemini, Anthropic Claude, OpenAI GPT-4o, Ollama Local) along with configuration status for frontend model switching."
)
async def get_models():
    """
    Returns the list of selectable AI Models for the Orbit UI dropdown:
    - Orbit Guardian Native (CyberSec & SRE - Offline/Zero Cost)
    - Google Gemini
    - Anthropic Claude
    - OpenAI GPT-4o
    - Ollama Local
    """
    models = LlmGateway.get_available_models()
    return AvailableModelsResponse(
        default_model="guardian-native",
        models=models
    )
