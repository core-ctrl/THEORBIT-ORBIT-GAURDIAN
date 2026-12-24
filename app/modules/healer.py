from app.schemas.models import HealRequest, HealResponse
from app.guardian_engine.slm.model import guardian_neural_slm
from app.guardian_engine.slm.tokenizer import guardian_tokenizer


class GuardianHealer:
    """Expose the experimental classifier without claiming to produce a safe patch."""

    @classmethod
    async def heal(cls, req: HealRequest) -> HealResponse:
        culprit_file = req.culprit.split(":")[0] if req.culprit else ""
        if not req.code_context or not req.code_context.strip():
            return HealResponse(
                status="needs_context",
                patch_diff="",
                affected_file=culprit_file,
                commit_message="",
                pr_title="",
                pr_body="Provide the relevant source code before requesting a repair review.",
                test_suggestions=[],
                what_to_turn_off=[],
                what_to_fix=["Include the source context and review any recommendation before applying changes."],
            )

        try:
            tokens = guardian_tokenizer.tokenize(req.code_context)
            token_ids = [
                abs(hash(token.value)) % guardian_neural_slm.config.vocab_size
                for token in tokens
            ]
            prediction = guardian_neural_slm.predict_vulnerability(token_ids)
            category = prediction.get("predicted_category", "unknown")
        except Exception:
            return HealResponse(
                status="unavailable",
                patch_diff="",
                affected_file=culprit_file,
                commit_message="",
                pr_title="",
                pr_body="Guardian could not complete its experimental code classification.",
                test_suggestions=[],
                what_to_turn_off=[],
                what_to_fix=["Retry when the Guardian model is available, or review the source manually."],
            )

        return HealResponse(
            status="analysis_only",
            patch_diff="",
            affected_file=culprit_file,
            commit_message="",
            pr_title="",
            pr_body=(
                f"Guardian's experimental classifier proposed the category `{category}`. "
                "This result is not calibrated or validated against a repository. "
                "No source file was modified and no pull request was created."
            ),
            test_suggestions=[],
            what_to_turn_off=[],
            what_to_fix=["Treat this as an unverified review signal. Confirm the finding, implement a fix, and run project tests."],
        )
