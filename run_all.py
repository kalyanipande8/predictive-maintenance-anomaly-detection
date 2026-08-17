"""
run_all.py

Orchestrates the full pipeline end-to-end:
  1. Generate simulated sensor data      -> data/sensor_readings.csv
  2. Engineer trend/rolling features     -> data/features.csv
  3. Train baseline + engineered models, evaluate, compare
  4. Print a console summary and write output/model_metrics.md

Run with:  python run_all.py
"""

import os
import sys
import subprocess
from datetime import datetime

import train_model

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
METRICS_PATH = os.path.join(OUTPUT_DIR, "model_metrics.md")


def run_step(script_name):
    print(f"\n--- Running {script_name} ---")
    result = subprocess.run(
        [sys.executable, os.path.join(PROJECT_DIR, script_name)],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"{script_name} failed")


def write_metrics_report(results):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    b, e = results["baseline"], results["engineered"]

    lines = [
        "# Predictive Maintenance Anomaly Detection - Model Metrics",
        "",
        f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        "> All figures below come directly from running this repo's pipeline "
        "(`python run_all.py`) on simulated sensor data. Nothing here is hardcoded.",
        "",
        "## Dataset",
        "",
        f"- Total simulated sensor readings: **{results['n_total_readings']:,}**",
        f"- Train / test split (grouped by machine, 70/30): "
        f"{results['n_train']:,} / {results['n_test']:,}",
        "",
        "## Detection Accuracy",
        "",
        f"- Engineered-feature model accuracy (0.5 probability threshold): "
        f"**{results['headline_accuracy']:.1%}**",
        "",
        "## False-Positive Rate: Baseline vs. Feature-Engineered Model",
        "",
        f"Both models are compared at a matched detection rate "
        f"(recall = {results['target_recall']:.0%}) so the false-positive "
        f"comparison isn't skewed by picking different operating points.",
        "",
        "| Model | Threshold | Recall | False-Positive Rate |",
        "|---|---|---|---|",
        f"| Baseline (raw point-in-time readings) | {b['threshold']:.3f} | "
        f"{b['recall']:.1%} | {b['false_positive_rate']:.1%} |",
        f"| Engineered (rolling/trend features) | {e['threshold']:.3f} | "
        f"{e['recall']:.1%} | {e['false_positive_rate']:.1%} |",
        "",
        f"**False-positive rate reduction from feature engineering: "
        f"{results['fp_reduction_pct']:.1f}%**",
        "",
        "## Notes",
        "",
        "- Data is entirely synthetic (see `generate_sensor_data.py`), generated "
        "with a fixed random seed for reproducibility.",
        "- Train/test split is grouped by machine ID, not by row, so rolling "
        "features can't leak information across the split.",
        "- \"Baseline\" model uses only the current vibration/temperature/pressure/rpm "
        "reading. \"Engineered\" model adds rolling mean/std/max, rate-of-change, "
        "and time-since-last-anomaly features built from each machine's recent history.",
    ]

    with open(METRICS_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nWrote metrics report: {METRICS_PATH}")


def main():
    run_step("generate_sensor_data.py")
    run_step("feature_engineering.py")

    print("\n--- Training & evaluating models ---")
    results, _, _ = train_model.run()

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Total simulated sensor readings: {results['n_total_readings']:,}")
    print(f"Detection accuracy (engineered model): {results['headline_accuracy']:.1%}")
    b, e = results["baseline"], results["engineered"]
    print(f"False-positive rate - baseline:   {b['false_positive_rate']:.1%}")
    print(f"False-positive rate - engineered: {e['false_positive_rate']:.1%}")
    print(f"False-positive rate reduction:    {results['fp_reduction_pct']:.1f}%")
    print("=" * 60)

    write_metrics_report(results)


if __name__ == "__main__":
    main()
