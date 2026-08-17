"""
compare_baseline_vs_engineered.py

Standalone entry point that runs the baseline-vs-engineered-features
comparison (see train_model.py for the actual training/evaluation logic) and
prints a focused summary. Useful if you just want the false-positive-rate
comparison without the full pipeline.
"""

from train_model import run


def main():
    results, _, _ = run()

    b, e = results["baseline"], results["engineered"]
    print("Baseline (raw point-in-time readings only) vs. Engineered (rolling/trend features)")
    print("-" * 80)
    print(f"{'Metric':<28}{'Baseline':>15}{'Engineered':>18}")
    print(f"{'Threshold (matched recall)':<28}{b['threshold']:>15.3f}{e['threshold']:>18.3f}")
    print(f"{'Recall (detection rate)':<28}{b['recall']:>14.1%}{e['recall']:>17.1%}")
    print(f"{'False-positive rate':<28}{b['false_positive_rate']:>14.1%}{e['false_positive_rate']:>17.1%}")
    print("-" * 80)
    print(f"False-positive rate reduction from feature engineering: {results['fp_reduction_pct']:.1f}%")


if __name__ == "__main__":
    main()
