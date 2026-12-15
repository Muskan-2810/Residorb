

def flags_to_intervals(flags):
    """Convert consecutive True values into inclusive intervals."""

    intervals = []
    start = None

    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            intervals.append([start, i - 1])
            start = None

    if start is not None:
        intervals.append([start, len(flags) - 1])

    return intervals


def evaluate_events(predicted_intervals, actual_intervals):
    """
    One-to-one event matching based on temporal overlap.
    Each predicted event can match at most one actual event.
    """

    candidates = []

    for p_idx, pred in enumerate(predicted_intervals):
        for a_idx, actual in enumerate(actual_intervals):

            overlap = min(pred[1], actual[1]) - max(pred[0], actual[0]) + 1

            if overlap > 0:
                candidates.append((overlap, p_idx, a_idx))

    # Match the pairs with the largest overlap first.
    candidates.sort(reverse=True)

    matched_predictions = set()
    matched_actuals = set()
    matched_pairs = []

    for overlap, p_idx, a_idx in candidates:

        if p_idx not in matched_predictions and a_idx not in matched_actuals:
            matched_predictions.add(p_idx)
            matched_actuals.add(a_idx)
            matched_pairs.append({
                "predicted": predicted_intervals[p_idx],
                "actual": actual_intervals[a_idx],
                "overlap_samples": overlap
            })

    detected = [
        pred for i, pred in enumerate(predicted_intervals)
        if i in matched_predictions
    ]

    false_alarms = [
        pred for i, pred in enumerate(predicted_intervals)
        if i not in matched_predictions
    ]

    missed = [
        actual for i, actual in enumerate(actual_intervals)
        if i not in matched_actuals
    ]

    precision = (
        len(detected) / len(predicted_intervals)
        if predicted_intervals else 0.0
    )

    recall = (
        len(matched_actuals) / len(actual_intervals)
        if actual_intervals else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "detected": detected,
        "missed": missed,
        "false_alarms": false_alarms,
        "matched_pairs": matched_pairs
    }
