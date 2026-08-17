"""
feature_engineering.py

Builds trend/rolling features from the raw sensor readings in
data/sensor_readings.csv. A naive "point-in-time" model only ever sees a
single reading in isolation, which makes it hard to distinguish "sensor is a
little noisy" from "sensor is trending toward failure." Rolling / trend
features give the model visibility into recent history for each machine, which
is what lets it catch gradual degradation before it becomes obvious in a
single reading.

Engineered features (per machine, computed on time-ordered readings):
  - rolling mean (short window of 2 readings, longer window of 4 readings)
  - rolling std (short-term volatility, window of 4)
  - rolling max (window of 4)
  - rate of change (1-step diff)
  - rate of change over a short lag (2-step diff)
  - time-since-last-anomaly: readings since the sensor last crossed a
    "high" threshold (elevated vibration/temperature or depressed pressure)

Output: data/features.csv
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INPUT_PATH = os.path.join(DATA_DIR, "sensor_readings.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "features.csv")

RAW_SENSOR_COLS = ["vibration_mm_s", "temperature_c", "pressure_psi", "rpm"]

# Thresholds used for the "time since last anomalous reading" feature.
# Chosen loosely above normal operating noise band (see generate_sensor_data.py).
HIGH_THRESHOLDS = {
    "vibration_mm_s": 3.2,
    "temperature_c": 66.0,
}
LOW_THRESHOLDS = {
    "pressure_psi": 100.0,
}


def time_since_last_anomaly(flags):
    """Given a boolean array (True = anomalous reading), return, for each
    index, the number of steps since the most recent True (0 if this step is
    True itself). Uses a large sentinel value if no prior anomaly exists."""
    out = np.full(len(flags), fill_value=len(flags), dtype=float)
    last_seen = None
    for i, f in enumerate(flags):
        if f:
            last_seen = i
            out[i] = 0
        elif last_seen is not None:
            out[i] = i - last_seen
    return out


def engineer_features_for_machine(g):
    g = g.sort_values("reading_index").reset_index(drop=True)

    for col in RAW_SENSOR_COLS:
        g[f"{col}_roll_mean_short"] = g[col].rolling(2, min_periods=1).mean()
        g[f"{col}_roll_mean_long"] = g[col].rolling(4, min_periods=1).mean()
        g[f"{col}_roll_std"] = g[col].rolling(4, min_periods=2).std().fillna(0)
        g[f"{col}_roll_max"] = g[col].rolling(4, min_periods=1).max()
        g[f"{col}_diff1"] = g[col].diff(1).fillna(0)
        g[f"{col}_diff_lag"] = g[col].diff(2).fillna(0)

    vib_anom = g["vibration_mm_s"] > HIGH_THRESHOLDS["vibration_mm_s"]
    temp_anom = g["temperature_c"] > HIGH_THRESHOLDS["temperature_c"]
    pres_anom = g["pressure_psi"] < LOW_THRESHOLDS["pressure_psi"]
    any_anom = (vib_anom | temp_anom | pres_anom).to_numpy()

    g["time_since_last_anomaly"] = time_since_last_anomaly(any_anom)

    return g


def main():
    df = pd.read_csv(INPUT_PATH)

    parts = []
    for machine_id, g in df.groupby("machine_id"):
        g_feat = engineer_features_for_machine(g)
        g_feat["machine_id"] = machine_id
        parts.append(g_feat)
    engineered = pd.concat(parts, ignore_index=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    engineered.to_csv(OUTPUT_PATH, index=False)

    n_features = len([c for c in engineered.columns
                       if c not in ("machine_id", "reading_index", "timestamp_min",
                                    "failure_imminent", "failure_event")])
    print(f"Engineered {n_features} features across {len(engineered)} readings.")
    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
