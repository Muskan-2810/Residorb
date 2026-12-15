
import numpy as np


def persistence_baseline(train_values, test_values):
    """
    Predict each test observation using the previous observation.
    The first test prediction uses the last training observation.
    """

    train_values = np.asarray(train_values, dtype=np.float64).reshape(-1)
    test_values = np.asarray(test_values, dtype=np.float64).reshape(-1)

    if len(train_values) == 0:
        raise ValueError("Training data cannot be empty.")

    previous_values = np.concatenate([
        train_values[-1:],
        test_values[:-1]
    ])

    errors = np.abs(test_values - previous_values)

    return {
        "predictions": previous_values,
        "errors": errors
    }


def three_sigma_baseline(train_values, test_values):
    """
    Calculate training mean and standard deviation.
    Flag test observations outside mean +/- 3 standard deviations.
    """

    train_values = np.asarray(train_values, dtype=np.float64).reshape(-1)
    test_values = np.asarray(test_values, dtype=np.float64).reshape(-1)

    if len(train_values) == 0:
        raise ValueError("Training data cannot be empty.")

    mean = np.mean(train_values)
    std = np.std(train_values)

    if std == 0 or not np.isfinite(std):
        return {
            "mean": mean,
            "std": std,
            "lower_threshold": np.nan,
            "upper_threshold": np.nan,
            "scores": np.full(len(test_values), np.nan),
            "flags": np.zeros(len(test_values), dtype=bool),
            "status": "UNAVAILABLE_CONSTANT_TRAIN"
        }

    scores = np.abs((test_values - mean) / std)
    flags = scores > 3

    return {
        "mean": mean,
        "std": std,
        "lower_threshold": mean - 3 * std,
        "upper_threshold": mean + 3 * std,
        "scores": scores,
        "flags": flags,
        "status": "OK"
    }
