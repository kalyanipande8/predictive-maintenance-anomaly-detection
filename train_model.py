"""
train_model.py

Trains two classifiers on the simulated sensor data to predict
`failure_imminent`:

  1. BASELINE model  - trained only on raw, point-in-time sensor readings
                        (vibration, temperature, pressure, rpm at the current
                        instant). This is what a naive threshold/point model
                        would have access to.

  2. ENGINEERED model - trained on the same raw readings PLUS the rolling /
                        trend features from feature_engineering.py (rolling
                        mean/std/max, rate-of-change, time-since-last-anomaly).

Both models are RandomForestClassifiers, split by machine (GroupShuffleSplit)
so that no machine's readings leak across the train/test boundary - this
matters because rolling features are computed within a machine's own history.

We then compare the two models at a MATCHED detection rate (recall): for a
target recall (default 0.90), we find the probability threshold each model
needs to hit that recall on the test set, and compare their false-positive
rates at that threshold. This is the honest way to answer "does feature
engineering reduce false alarms without sacrificing detection?" - if we
just compared different-threshold false positive rates, an all-else-equal
comparison would be meaningless.

Run standalone (uses default 0.5 threshold for the headline accuracy number)
or via run_all.py, which also writes output/model_metrics.md.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, roc_curve, confusion_matrix

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FEATURES_PATH = os.path.join(DATA_DIR, "features.csv")

RANDOM_SEED = 42
TARGET_RECALL = 0.90  # matched detection rate used to compare false-positive rates

RAW_SENSOR_COLS = ["vibration_mm_s", "temperature_c", "pressure_psi", "rpm"]

ENGINEERED_EXTRA_COLS = [
    "vibration_mm_s_roll_mean_short", "vibration_mm_s_roll_mean_long", "vibration_mm_s_roll_std",
    "vibration_mm_s_roll_max", "vibration_mm_s_diff1", "vibration_mm_s_diff_lag",
    "temperature_c_roll_mean_short", "temperature_c_roll_mean_long", "temperature_c_roll_std",
    "temperature_c_roll_max", "temperature_c_diff1", "temperature_c_diff_lag",
    "pressure_psi_roll_mean_short", "pressure_psi_roll_mean_long", "pressure_psi_roll_std",
    "pressure_psi_roll_max", "pressure_psi_diff1", "pressure_psi_diff_lag",
    "rpm_roll_mean_short", "rpm_roll_mean_long", "rpm_roll_std",
    "rpm_roll_max", "rpm_diff1", "rpm_diff_lag",
    "time_since_last_anomaly",
]

LABEL_COL = "failure_imminent"


def load_data():
    df = pd.read_csv(FEATURES_PATH)
    return df


def group_split(df):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["machine_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def train_rf(X_train, y_train):
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=4,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def threshold_for_target_recall(y_true, y_proba, target_recall):
    """Find the lowest probability threshold whose recall is >= target_recall.
    Falls back to 0.5 if the target recall is unreachable."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    eligible = [(t, f) for t, tp, f in zip(thresholds, tpr, fpr) if tp >= target_recall]
    if not eligible:
        return 0.5
    # thresholds are returned in decreasing order; pick the highest threshold
    # (most conservative) that still clears the recall bar, to minimize FPs.
    eligible.sort(key=lambda pair: pair[0], reverse=True)
    return eligible[0][0]


def evaluate_at_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y_true, y_pred)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "false_positive_rate": fpr,
        "recall": recall,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run():
    df = load_data()
    train_df, test_df = group_split(df)

    y_train, y_test = train_df[LABEL_COL], test_df[LABEL_COL]

    # ---- Baseline model: raw point-in-time readings only ----
    baseline_cols = RAW_SENSOR_COLS
    X_train_base, X_test_base = train_df[baseline_cols], test_df[baseline_cols]
    baseline_clf = train_rf(X_train_base, y_train)
    baseline_proba = baseline_clf.predict_proba(X_test_base)[:, 1]

    # ---- Engineered model: raw + rolling/trend features ----
    engineered_cols = RAW_SENSOR_COLS + ENGINEERED_EXTRA_COLS
    X_train_eng, X_test_eng = train_df[engineered_cols], test_df[engineered_cols]
    engineered_clf = train_rf(X_train_eng, y_train)
    engineered_proba = engineered_clf.predict_proba(X_test_eng)[:, 1]

    # ---- Headline detection accuracy (engineered model, default 0.5 threshold) ----
    headline = evaluate_at_threshold(y_test, engineered_proba, 0.5)

    # ---- Matched-recall false positive comparison ----
    base_thresh = threshold_for_target_recall(y_test, baseline_proba, TARGET_RECALL)
    eng_thresh = threshold_for_target_recall(y_test, engineered_proba, TARGET_RECALL)

    base_metrics = evaluate_at_threshold(y_test, baseline_proba, base_thresh)
    eng_metrics = evaluate_at_threshold(y_test, engineered_proba, eng_thresh)

    if base_metrics["false_positive_rate"] > 0:
        fp_reduction_pct = (
            (base_metrics["false_positive_rate"] - eng_metrics["false_positive_rate"])
            / base_metrics["false_positive_rate"] * 100
        )
    else:
        fp_reduction_pct = 0.0

    results = {
        "n_total_readings": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "headline_accuracy": headline["accuracy"],
        "target_recall": TARGET_RECALL,
        "baseline": base_metrics,
        "engineered": eng_metrics,
        "fp_reduction_pct": fp_reduction_pct,
    }
    return results, baseline_clf, engineered_clf


def main():
    results, _, _ = run()

    print("=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)
    print(f"Total readings: {results['n_total_readings']}")
    print(f"Train / Test split (by machine): {results['n_train']} / {results['n_test']}")
    print()
    print(f"Engineered-feature model detection accuracy (0.5 threshold): "
          f"{results['headline_accuracy']:.1%}")
    print()
    print(f"-- Matched-recall comparison (target recall = {results['target_recall']:.0%}) --")
    b, e = results["baseline"], results["engineered"]
    print(f"Baseline model   | threshold={b['threshold']:.3f} | "
          f"recall={b['recall']:.1%} | false-positive rate={b['false_positive_rate']:.1%}")
    print(f"Engineered model | threshold={e['threshold']:.3f} | "
          f"recall={e['recall']:.1%} | false-positive rate={e['false_positive_rate']:.1%}")
    print(f"False-positive rate reduction: {results['fp_reduction_pct']:.1f}%")


if __name__ == "__main__":
    main()
