import json
from app.schemas.models import SreChatRequest, SreChatResponse
from app.core.prompts import SRE_COPILOT_SYSTEM_PROMPT
from app.core.llm_gateway import LlmGateway

class GuardianAssistant:

    @classmethod
    async def chat(cls, req: SreChatRequest) -> SreChatResponse:
        context_str = ""
        if req.recent_errors:
            context_str += f"\nRecent Errors:\n{json.dumps(req.recent_errors[:5], indent=2)}"
        if req.recent_metrics:
            context_str += f"\nRecent Metrics:\n{json.dumps(req.recent_metrics, indent=2)}"

        user_prompt = f"User Question: {req.question}\nTelemetry Context:\n{context_str}"
        llm_text, provider = await LlmGateway.generate_completion(
            SRE_COPILOT_SYSTEM_PROMPT, 
            user_prompt, 
            preferred_model=req.selected_model
        )

        if llm_text and provider not in ["none", "guardian-native"]:
            return SreChatResponse(
                answer=llm_text,
                action_items=["Review the affected endpoint traces", "Verify database connection pool limits"],
                root_cause_hypothesis="Correlated telemetry suggests load spike on downstream services.",
                provider=provider
            )

        # This fallback has no live model reasoning. Keep it explicit and avoid
        # inventing telemetry state or root-cause conclusions.
        has_context = bool(req.recent_errors or req.recent_metrics)
        context_note = (
            "I can only use the telemetry context attached to this request."
            if has_context else
            "No telemetry context was attached, so I cannot assess current service health."
        )
        return SreChatResponse(
            answer=(
                "**Guardian offline assistant**\n\n"
                f"I couldn't use a configured language model for this reply. {context_note} "
                "Treat this as a general troubleshooting prompt, not a security or health determination."
            ),
            action_items=[
                "Review the project telemetry and recent events in the dashboard",
                "Retry after a language model is available if you need a reasoned analysis"
            ],
            root_cause_hypothesis=None,
            provider="guardian-native"
        )
