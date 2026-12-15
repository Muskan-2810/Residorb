# Residorb
## Spacecraft Telemetry Anomaly Detection and Monitoring System

Residorb is a research-oriented prototype for detecting unusual patterns in spacecraft telemetry time-series data using the NASA SMAP and MSL benchmark.

### Objectives
- Analyze spacecraft telemetry.
- Detect unusual temporal patterns.
- Evaluate anomaly detection performance.
- Generate explainable anomaly-candidate alerts.
- Provide an interactive monitoring dashboard.

### Dataset
- 55 SMAP channels
- 27 MSL channels
- 82 total channels
- 105 labelled anomaly intervals
- 62 point anomalies
- 43 contextual anomalies

Dataset: https://github.com/khundman/telemanom

### Methodology
1. Data loading and quality auditing.
2. Persistence-based prediction error.
3. EWMA smoothing.
4. Rolling standard deviation.
5. Combined threshold-based detection.
6. Interval extraction.
7. Event-level evaluation.
8. Explainable alert generation.

Benchmark labels are used for evaluation, not for detector training.

### Experimental Results

The current baseline was evaluated on 66 channels with variable training signals. Sixteen constant-training channels were excluded.

| Metric | Result |
|---|---:|
| Channels evaluated | 66 |
| Actual events | 85 |
| Predicted events | 607 |
| Detected events | 35 |
| False alarm events | 572 |
| Missed events | 50 |
| Event precision | 5.77% |
| Event recall | 41.18% |

These are experimental results, not production-level performance. False alarm reduction and broader validation remain pending.

An LSTM experiment on A-5 performed worse than the persistence baseline and is not used as the final detector.

### Dashboard
The Streamlit dashboard provides:
- Benchmark metrics
- Spacecraft filters
- Channel-wise alert exploration
- Alert tables
- Alert distribution charts
- Longest detected intervals

### Installation

```bash
git clone https://github.com/Muskan-2810/Residorb.git
cd Residorb
pip install -r requirements.txt
