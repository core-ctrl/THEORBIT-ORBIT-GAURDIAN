import math

import numpy as np
from typing import List
from app.schemas.models import AnomalyRequest, AnomalyResponse


class GuardianAnomalyEngine:
    """Rule-based leave-one-out outlier detection for a supplied metric series."""

    @classmethod
    def detect(cls, req: AnomalyRequest) -> AnomalyResponse:
        values = req.values or []
        threshold = req.sensitivity if req.sensitivity is not None else 2.5
        if len(values) < 3:
            latest = float(values[-1]) if values else 0.0
            return AnomalyResponse(
                is_anomaly=False,
                confidence=0.0,
                anomaly_indices=[],
                baseline_mean=float(values[0]) if values else 0.0,
                latest_value=latest,
                summary="Insufficient data points for outlier analysis (minimum 3 required).",
            )

        series = np.asarray(values, dtype=float)
        scores = np.zeros(len(series), dtype=float)
        for index, value in enumerate(series):
            reference = np.delete(series, index)
            ref_mean = float(np.mean(reference))
            ref_std = float(np.std(reference, ddof=0))
            delta = abs(float(value) - ref_mean)
            scores[index] = delta / ref_std if ref_std > 0 else (math.inf if delta > 0 else 0.0)

        flagged = [int(index) for index, score in enumerate(scores) if score >= threshold]
        latest_score = float(scores[-1])
        is_anomaly = bool(flagged)
        reference_latest = np.delete(series, len(series) - 1)
        baseline_mean = float(np.mean(reference_latest))
        latest = float(series[-1])
        max_score = float(np.max(scores))

        # Retained for wire compatibility; this is a normalized rule score, not a probability.
        score_value = 0.99 if not math.isfinite(max_score) else min(0.99, max_score / (2 * threshold))
        confidence = round(max(0.0, score_value), 2)

        if latest_score >= threshold:
            summary = (
                f"OUTLIER: latest value {latest:.2f} is {latest_score:.2f} standard deviations "
                f"from the prior-sample mean {baseline_mean:.2f} (threshold: {threshold}σ)."
            )
        elif is_anomaly:
            summary = f"HISTORICAL OUTLIER: {len(flagged)} sample(s) exceeded the configured {threshold}σ rule."
        else:
            summary = f"NO RULE-BASED OUTLIER: no sample exceeded the configured {threshold}σ rule."

        return AnomalyResponse(
            is_anomaly=is_anomaly,
            confidence=confidence,
            anomaly_indices=flagged,
            baseline_mean=round(baseline_mean, 2),
            latest_value=round(latest, 2),
            summary=summary,
        )
