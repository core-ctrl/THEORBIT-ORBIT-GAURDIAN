from fastapi import APIRouter
from app.schemas.models import AnomalyRequest, AnomalyResponse
from app.modules.anomaly import GuardianAnomalyEngine

router = APIRouter(prefix="/api/v1/guardian", tags=["anomaly"])

@router.post(
    "/anomalies",
    response_model=AnomalyResponse,
    summary="Z-Score Statistical Telemetry Anomaly Detection",
    description="Applies statistical Z-Score analysis using NumPy over time-series telemetry to detect anomalies, calculate baseline means, identify outlier indices, and compute detection confidence."
)
async def detect_anomalies(req: AnomalyRequest):
    return GuardianAnomalyEngine.detect(req)
