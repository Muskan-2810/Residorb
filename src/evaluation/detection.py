
import numpy as np


def calculate_prediction_errors(actual, predicted):
    """Calculate absolute prediction errors."""

    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths must match.")

    return np.abs(actual - predicted)


def ewma_smoothing(errors, alpha=0.3):
    """Smooth prediction errors using EWMA."""

    errors = np.asarray(errors, dtype=np.float64).reshape(-1)

    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    if len(errors) == 0:
        return np.array([])

    smoothed = np.zeros_like(errors)
    smoothed[0] = errors[0]

    for i in range(1, len(errors)):
        smoothed[i] = (
            alpha * errors[i]
            + (1 - alpha) * smoothed[i - 1]
        )

    return smoothed


def dynamic_threshold(errors, window_size=100, multiplier=3):
    """
    Calculate a trailing adaptive threshold.

    This is an initial unsupervised heuristic, not a
    validated final thresholding method.
    """

    errors = np.asarray(errors, dtype=np.float64).reshape(-1)

    if window_size < 2:
        raise ValueError("Window size must be at least 2.")

    thresholds = np.full(len(errors), np.nan)

    for i in range(len(errors)):
        start = max(0, i - window_size)

        history = errors[start:i]

        if len(history) < 2:
            continue

        mean = np.mean(history)
        std = np.std(history)

        thresholds[i] = mean + multiplier * std

    flags = np.zeros(len(errors), dtype=bool)

    valid = np.isfinite(thresholds)

    flags[valid] = errors[valid] > thresholds[valid]

    return thresholds, flags
