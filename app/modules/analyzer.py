import time
import json
from app.schemas.models import AnalysisRequest, AnalysisResponse
from app.core.prompts import DIAGNOSIS_SYSTEM_PROMPT
from app.core.llm_gateway import LlmGateway
from app.core.heuristic_engine import HeuristicDiagnosticEngine

class GuardianAnalyzer:

    @classmethod
    async def analyze(cls, req: AnalysisRequest) -> AnalysisResponse:
        start_time = time.perf_counter()
        culprit_str = req.culprit or "unknown:culprit"

        stack_str = json.dumps(req.stack_trace, indent=2) if req.stack_trace else "No stack trace provided."
        user_prompt = (
            f"Exception: {req.type}\n"
            f"Message: {req.title}\n"
            f"Culprit: {culprit_str}\n"
            f"Environment: {req.environment}\n"
            f"Stack Trace:\n{stack_str}"
        )

        llm_text, provider = await LlmGateway.generate_completion(
            DIAGNOSIS_SYSTEM_PROMPT, 
            user_prompt, 
            preferred_model=req.selected_model
        )
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if llm_text and provider not in ["none", "guardian-native"]:
            return AnalysisResponse(
                root_cause=f"AI Identified Root Cause in `{culprit_str}`",
                detailed_explanation="Deep model analysis extracted from exception stack frames.",
                suggested_fix="See formatted code fix below.",
                formatted_markdown=llm_text,
                confidence=0.0,
                provider=provider,
                latency_ms=elapsed_ms,
                highlighted_code={
                    "culprit": culprit_str,
                    "model_used": provider
                }
            )

        # Fallback to deterministic native heuristic engine
        h_result = HeuristicDiagnosticEngine.diagnose(req.type, req.title, req.culprit)
        markdown = (
            f"### 🔍 Root Cause Analysis\n\n{h_result['root_cause']}\n\n"
            f"### 💡 Detailed Explanation\n\n{h_result['explanation']}\n\n"
            f"### 🛠️ Suggested Code Fix\n\n{h_result['code_fix']}"
        )

        return AnalysisResponse(
            root_cause=h_result["root_cause"],
            detailed_explanation=h_result["explanation"],
            suggested_fix=h_result["code_fix"],
            formatted_markdown=markdown,
            confidence=0.0,
            provider="guardian-native",
            latency_ms=elapsed_ms,
            highlighted_code={
                "culprit": culprit_str,
                "model_used": "guardian-native"
            }
        )
