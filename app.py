
import streamlit as st
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "data" / "reports"

st.set_page_config(
    page_title="Residorb | Telemetry Monitoring",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ Residorb")
st.subheader("Spacecraft Telemetry Anomaly Monitoring System")
st.caption("NASA SMAP & MSL Benchmark | Experimental Research Prototype")

alerts = pd.read_csv(REPORTS / "explainable_alerts.csv")
metrics = pd.read_csv(REPORTS / "final_baseline_metrics.csv")

m = metrics.iloc[0]

st.markdown("### Benchmark Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Channels Evaluated", int(m["channels_evaluated"]))
c2.metric("Actual Events", int(m["actual_events"]))
c3.metric("Detected Events", int(m["detected_events"]))
c4.metric("Candidate Alerts", len(alerts))

st.markdown("### Event-level Performance")
c1, c2, c3 = st.columns(3)
c1.metric("Event Precision", f'{m["event_precision"]:.2%}')
c2.metric("Event Recall", f'{m["event_recall"]:.2%}')
c3.metric("False Alarm Events", int(m["false_alarm_events"]))

st.info(
    "These are experimental benchmark results. "
    "The system provides anomaly-candidate alerts for monitoring "
    "and decision support, not spacecraft control."
)

st.markdown("---")
st.markdown("### Alert Explorer")

spacecraft = st.selectbox(
    "Select spacecraft",
    ["All"] + sorted(alerts["spacecraft"].unique().tolist())
)

filtered = alerts.copy()

if spacecraft != "All":
    filtered = filtered[filtered["spacecraft"] == spacecraft]

channels = ["All"] + sorted(filtered["channel"].unique().tolist())
channel = st.selectbox("Select channel", channels)

if channel != "All":
    filtered = filtered[filtered["channel"] == channel]

min_duration = st.slider("Minimum alert duration", 1, 100, 1)
filtered = filtered[filtered["duration_samples"] >= min_duration]

st.write(f"Showing **{len(filtered)}** candidate alerts")

st.dataframe(filtered, use_container_width=True, hide_index=True)

st.markdown("### Channel-wise Alert Distribution")
distribution = (
    alerts.groupby("spacecraft")
    .size()
    .reset_index(name="Alert Count")
)
st.bar_chart(distribution.set_index("spacecraft"))

st.markdown("### Longest Alert Intervals")
st.dataframe(
    alerts.nlargest(10, "duration_samples")[
        ["channel", "spacecraft", "start_index",
         "end_index", "duration_samples"]
    ],
    use_container_width=True,
    hide_index=True
)

st.caption("Residorb | Experimental Telemetry Anomaly Detection")
