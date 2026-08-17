# Predictive Maintenance Anomaly Detection - Model Metrics

_Generated: 2026-08-17 08:37:35_

> All figures below come directly from running this repo's pipeline (`python run_all.py`) on simulated sensor data. Nothing here is hardcoded.

## Dataset

- Total simulated sensor readings: **5,600**
- Train / test split (grouped by machine, 70/30): 3,800 / 1,800

## Detection Accuracy

- Engineered-feature model accuracy (0.5 probability threshold): **90.9%**

## False-Positive Rate: Baseline vs. Feature-Engineered Model

Both models are compared at a matched detection rate (recall = 90%) so the false-positive comparison isn't skewed by picking different operating points.

| Model | Threshold | Recall | False-Positive Rate |
|---|---|---|---|
| Baseline (raw point-in-time readings) | 0.214 | 90.2% | 54.5% |
| Engineered (rolling/trend features) | 0.206 | 90.2% | 37.6% |

**False-positive rate reduction from feature engineering: 31.1%**

## Notes

- Data is entirely synthetic (see `generate_sensor_data.py`), generated with a fixed random seed for reproducibility.
- Train/test split is grouped by machine ID, not by row, so rolling features can't leak information across the split.
- "Baseline" model uses only the current vibration/temperature/pressure/rpm reading. "Engineered" model adds rolling mean/std/max, rate-of-change, and time-since-last-anomaly features built from each machine's recent history.
