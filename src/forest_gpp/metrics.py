"""Prediction metrics used across validation designs."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(observed) < 2 or np.var(observed) <= 0:
        return float("nan")
    return float(r2_score(observed, predicted))


def regression_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    training_observed: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Calculate manuscript prediction and calibration metrics."""

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    training = observed if training_observed is None else np.asarray(training_observed, dtype=float)
    rmse = float(math.sqrt(mean_squared_error(observed, predicted)))
    mae = float(mean_absolute_error(observed, predicted))
    if np.std(observed) > 0 and np.std(predicted) > 0:
        pearson_r = float(np.corrcoef(observed, predicted)[0, 1])
    else:
        pearson_r = float("nan")
    if np.var(predicted) > 0:
        slope = float(np.cov(predicted, observed, ddof=0)[0, 1] / np.var(predicted))
        intercept = float(np.mean(observed) - slope * np.mean(predicted))
    else:
        slope = float("nan")
        intercept = float("nan")
    training_range = float(np.max(training) - np.min(training))
    return {
        "n_test": int(len(observed)),
        "r2": safe_r2(observed, predicted),
        "pearson_r": pearson_r,
        "rmse": rmse,
        "mae": mae,
        "bias_pred_minus_obs": float(np.mean(predicted - observed)),
        "calibration_slope_obs_on_pred": slope,
        "calibration_intercept_obs_on_pred": intercept,
        "training_response_range": training_range,
    }
