use crate::error::{ApiError, ValidationErrorItem};
use crate::models::{AnomalyRequest, AnomalyResponse};

pub fn validate_anomaly_request(req: &AnomalyRequest) -> Result<(), ApiError> {
    let mut errs = Vec::new();
    for (idx, &v) in req.values.iter().enumerate() {
        if !v.is_finite() {
            errs.push(ValidationErrorItem {
                loc: vec!["body".to_string(), "values".to_string(), idx.to_string()],
                msg: "Input should be a finite number".to_string(),
                err_type: "finite_number".to_string(),
            });
        }
    }
    if let Some(s) = req.sensitivity {
        if !s.is_finite() || s <= 0.0 || s > 10.0 {
            errs.push(ValidationErrorItem {
                loc: vec!["body".to_string(), "sensitivity".to_string()],
                msg: "Input should be greater than 0 and less than or equal to 10".to_string(),
                err_type: "value_error".to_string(),
            });
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(ApiError::Validation(errs))
    }
}

/// Rule-based leave-one-out outlier detection matching Python `GuardianAnomalyEngine`.
pub fn detect(req: &AnomalyRequest) -> AnomalyResponse {
    let values = &req.values;
    let threshold = req.sensitivity.unwrap_or(2.5);

    if values.len() < 3 {
        let latest = values.last().copied().unwrap_or(0.0);
        let base = values.first().copied().unwrap_or(0.0);
        return AnomalyResponse {
            is_anomaly: false,
            confidence: 0.0,
            anomaly_indices: Vec::new(),
            baseline_mean: base,
            latest_value: latest,
            summary: "Insufficient data points for outlier analysis (minimum 3 required)."
                .to_string(),
        };
    }

    let n = values.len();
    let mut scores = vec![0.0f64; n];
    let mut ref_mean_last = 0.0f64;

    for (idx, &val) in values.iter().enumerate() {
        let ref_len = (n - 1) as f64;
        let sum: f64 = values
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != idx)
            .map(|(_, &v)| v)
            .sum();
        let ref_mean = sum / ref_len;
        if idx == n - 1 {
            ref_mean_last = ref_mean;
        }
        let var: f64 = values
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != idx)
            .map(|(_, &v)| {
                let d = v - ref_mean;
                d * d
            })
            .sum::<f64>()
            / ref_len;
        let ref_std = var.sqrt();
        let delta = (val - ref_mean).abs();
        scores[idx] = if ref_std > 0.0 {
            delta / ref_std
        } else if delta > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
    }

    let flagged: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| if s >= threshold { Some(i) } else { None })
        .collect();
    let latest_score = scores[n - 1];
    let is_anomaly = !flagged.is_empty();
    let latest = values[n - 1];
    let max_score = scores.iter().copied().fold(0.0f64, f64::max);

    let score_value = if !max_score.is_finite() {
        0.99
    } else {
        (max_score / (2.0 * threshold)).min(0.99)
    };
    let confidence = (score_value.max(0.0) * 100.0).round() / 100.0;
    let baseline_mean_r = (ref_mean_last * 100.0).round() / 100.0;
    let latest_r = (latest * 100.0).round() / 100.0;

    let summary = if latest_score >= threshold {
        format!(
            "OUTLIER: latest value {latest:.2} is {latest_score:.2} standard deviations from the prior-sample mean {ref_mean_last:.2} (threshold: {threshold}σ)."
        )
    } else if is_anomaly {
        format!(
            "HISTORICAL OUTLIER: {} sample(s) exceeded the configured {threshold}σ rule.",
            flagged.len()
        )
    } else {
        format!("NO RULE-BASED OUTLIER: no sample exceeded the configured {threshold}σ rule.")
    };

    AnomalyResponse {
        is_anomaly,
        confidence,
        anomaly_indices: flagged,
        baseline_mean: baseline_mean_r,
        latest_value: latest_r,
        summary,
    }
}
