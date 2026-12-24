"""
Guardian Engine Adapter: Bridges legacy unified router with modular sub-engines.
"""

from typing import Any
from app.modules.analyzer import GuardianAnalyzer
from app.modules.healer import GuardianHealer
from app.modules.anomaly import GuardianAnomalyEngine
from app.core.llm_gateway import LlmGateway

class GuardianAdapter:
    @staticmethod
    def is_custom_model_connected() -> bool:
        return True

    @staticmethod
    async def analyze(req: Any) -> Any:
        return await GuardianAnalyzer.analyze(req)

    @staticmethod
    async def heal(req: Any) -> Any:
        return await GuardianHealer.heal(req)

    @staticmethod
    def detect_anomaly(req: Any) -> Any:
        return GuardianAnomalyEngine.detect(req)

guardian_adapter = GuardianAdapter()
