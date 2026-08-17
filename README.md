# Predictive Maintenance Anomaly Detection

A small, self-contained machine learning project that predicts equipment
failure from rotating-equipment sensor data (vibration, temperature,
pressure, RPM), and demonstrates how feature engineering on sensor *trends*
(rather than raw point-in-time readings) reduces false-positive alerts.

> **Disclaimer:** This is a portfolio/demo project. All data is
> **synthetically simulated** by `generate_sensor_data.py` — there is no real
> equipment, sensor, or employer data involved anywhere in this repo. It
> exists to demonstrate an end-to-end ML workflow (data simulation, feature
> engineering, model training/evaluation, and honest before/after
> comparison), not to represent a production monitoring system.

## What it does

1. **`generate_sensor_data.py`** — Simulates a fleet of rotating equipment
   (e.g. pumps/motors) reporting vibration, temperature, pressure, and RPM
   readings over time. Some machines are simulated to fail; in the lead-up to
   a failure, sensors gradually drift away from their normal operating band
   (rising vibration/temperature, dropping pressure, unstable RPM) over a
   "precursor window," similar to real degradation patterns. Readings inside
   that window are labeled `failure_imminent = 1`. Uses a fixed random seed
   for reproducibility. Sensor noise is autocorrelated (AR(1)), not pure
   white noise, so it behaves more like real sensor jitter.

2. **`feature_engineering.py`** — Builds rolling/trend features per machine
   from the raw readings: short- and longer-window rolling means, rolling
   std (volatility), rolling max, rate-of-change (diffs), and
   time-since-last-anomalous-reading. These are signals a model looking at a
   single point-in-time reading simply doesn't have access to.

3. **`train_model.py`** — Trains two `RandomForestClassifier` models on a
   machine-grouped train/test split (so no machine's data leaks across the
   split):
   - **Baseline**: raw point-in-time sensor readings only.
   - **Engineered**: raw readings + rolling/trend features.

   Reports the engineered model's detection accuracy, then compares both
   models' **false-positive rates at a matched detection rate (recall)** —
   the fair way to ask "does feature engineering cut false alarms without
   sacrificing detection?"

4. **`compare_baseline_vs_engineered.py`** — Standalone entry point for just
   the baseline-vs-engineered comparison (reuses `train_model.py`'s logic).

5. **`run_all.py`** — Runs the full pipeline end-to-end, prints a console
   summary, and writes `output/model_metrics.md`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
python run_all.py
```

This regenerates the data, engineers features, trains both models, prints a
summary to the console, and writes `output/model_metrics.md`.

Individual steps can also be run on their own:

```bash
python generate_sensor_data.py
python feature_engineering.py
python train_model.py
python compare_baseline_vs_engineered.py
```

## Results

_All numbers below are copied directly from an actual run of `python
run_all.py` — nothing is hardcoded. Re-running will reproduce these numbers
exactly (fixed random seed), and see `output/model_metrics.md` for the
generated report._

- **Total simulated sensor readings:** 5,600 (28 simulated machines × 200
  readings each)
- **Detection accuracy** (engineered-feature model, held-out test set):
  **90.9%**
- **False-positive rate at matched detection rate (90% recall):**
  - Baseline model (raw readings only): **54.5%**
  - Engineered-feature model: **37.6%**
  - **False-positive rate reduction: 31.1%**

The train/test split is grouped by machine ID (not by row), so the
engineered model's rolling features can't leak information about a specific
machine's failure event across the split — the improvement over the
baseline model reflects genuine generalization to unseen machines.

## Project structure

```
generate_sensor_data.py            # simulate sensor readings -> data/sensor_readings.csv
feature_engineering.py             # build rolling/trend features -> data/features.csv
train_model.py                     # train + evaluate baseline vs. engineered models
compare_baseline_vs_engineered.py  # standalone baseline-vs-engineered comparison
run_all.py                         # orchestrates the full pipeline, writes output/model_metrics.md
requirements.txt
data/                              # generated CSVs (gitignored contents not excluded; small demo files)
output/
  model_metrics.md                 # generated metrics report
```

## Tech stack

- Python 3
- pandas / numpy for data simulation and feature engineering
- scikit-learn (`RandomForestClassifier`) for modeling
