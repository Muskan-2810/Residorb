
import ast
import pandas as pd

from huggingface_hub import hf_hub_download


REPO_ID = "appleparan/telemanom"


def _parse_intervals(value):
    """Convert anomaly interval data into a Python list."""
    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    return ast.literal_eval(str(value))


def _parse_classes(value):
    """Parse anomaly classes, including unquoted CSV list values."""
    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    text = str(value).strip()

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    return [
        item.strip().strip("'\"")
        for item in text.split(",")
        if item.strip()
    ]


def load_anomaly_labels(repo_id=REPO_ID):
    """Download and parse official anomaly labels."""
    labels_path = hf_hub_download(
        repo_id=repo_id,
        filename="labeled_anomalies.csv",
        repo_type="dataset"
    )

    labels_df = pd.read_csv(labels_path)

    labels_df["anomaly_sequences"] = (
        labels_df["anomaly_sequences"].apply(_parse_intervals)
    )

    labels_df["class"] = labels_df["class"].apply(_parse_classes)

    return labels_df


def load_channel_data(channel_id, labels_df=None, repo_id=REPO_ID):
    """Load train, test and official labels for one channel."""

    train_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"data/train/{channel_id}.parquet",
        repo_type="dataset"
    )

    test_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"data/test/{channel_id}.parquet",
        repo_type="dataset"
    )

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    if labels_df is None:
        labels_df = load_anomaly_labels(repo_id)

    matching = labels_df[labels_df["chan_id"] == channel_id]

    if matching.empty:
        raise ValueError(f"No official labels found for {channel_id}")

    label = matching.iloc[0]

    if "timestep" not in train_df.columns:
        raise ValueError("Training data is missing timestep column")

    if "timestep" not in test_df.columns:
        raise ValueError("Test data is missing timestep column")

    if "value" not in train_df.columns or "value" not in test_df.columns:
        raise ValueError("Telemetry value column is missing")

    return {
        "channel_id": channel_id,
        "spacecraft": label["spacecraft"],
        "train": train_df,
        "test": test_df,
        "anomaly_intervals": label["anomaly_sequences"],
        "anomaly_classes": label["class"],
        "num_values": int(label["num_values"])
    }
