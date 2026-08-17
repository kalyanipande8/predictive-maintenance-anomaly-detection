"""
generate_sensor_data.py

Simulates sensor readings from a fleet of rotating equipment (e.g. pumps /
motors) instrumented with vibration, temperature, pressure, and RPM sensors.

This is SYNTHETIC data generated purely for portfolio/demo purposes. It is
not real equipment telemetry.

Each "machine" runs for a fixed number of time steps. A fraction of machines
experience a failure event during their run. In the run-up to a failure,
sensor readings drift away from their normal operating baseline (rising
vibration & temperature, dipping pressure, unstable RPM) over a precursor
window, simulating the kind of gradual degradation pattern that predictive
maintenance systems are built to catch. The `failure_imminent` label marks
readings that fall inside that precursor window (i.e. the readings a model
should learn to recognize as "heading toward failure").

Output: data/sensor_readings.csv
"""

import numpy as np
import pandas as pd
import os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_MACHINES = 28
READINGS_PER_MACHINE = 200          # -> 28 * 200 = 5,600 total readings
FAILURE_FRACTION = 0.65             # fraction of machines that fail during their run
PRECURSOR_WINDOW = 60                # readings before failure that show drift
READING_INTERVAL_MIN = 10           # minutes between readings

# Normal operating baselines (roughly realistic for a mid-size rotating unit)
BASELINE = {
    "vibration_mm_s": 2.2,   # mm/s RMS
    "temperature_c": 62.0,   # deg C
    "pressure_psi": 110.0,   # psi
    "rpm": 1780.0,           # rpm
}
NOISE_STD = {
    "vibration_mm_s": 0.55,
    "temperature_c": 2.7,
    "pressure_psi": 5.5,
    "rpm": 31.0,
}

# Sensor noise is autocorrelated (AR(1)) rather than pure white noise, like
# real-world sensor drift/jitter -- this means short rolling-window smoothing
# can't fully cancel it out, which keeps the baseline-vs-engineered comparison
# realistic instead of trivially separable.
NOISE_AR_PHI = 0.3

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "data", "sensor_readings.csv")


def simulate_machine(machine_id, rng, will_fail):
    """Simulate one machine's run and return a list of reading dicts."""
    rows = []

    # Each machine has a slightly different baseline (unit-to-unit variation)
    unit_offset = {
        "vibration_mm_s": rng.normal(0, 0.15),
        "temperature_c": rng.normal(0, 2.0),
        "pressure_psi": rng.normal(0, 3.0),
        "rpm": rng.normal(0, 20.0),
    }

    # Pick a failure time somewhere in the middle-to-late part of the run so
    # there's room for a full precursor window beforehand.
    if will_fail:
        failure_step = int(rng.integers(PRECURSOR_WINDOW + 10, READINGS_PER_MACHINE - 5))
    else:
        failure_step = None

    # Pre-generate AR(1) autocorrelated noise series for each channel so that
    # nearby readings share some noise structure (as real sensor jitter does),
    # instead of being independent from one reading to the next.
    ar_noise = {}
    for ch, std in NOISE_STD.items():
        innovations = rng.normal(0, std, size=READINGS_PER_MACHINE)
        series = np.zeros(READINGS_PER_MACHINE)
        series[0] = innovations[0]
        for t in range(1, READINGS_PER_MACHINE):
            series[t] = NOISE_AR_PHI * series[t - 1] + np.sqrt(1 - NOISE_AR_PHI ** 2) * innovations[t]
        ar_noise[ch] = series

    for step in range(READINGS_PER_MACHINE):
        label = 0
        drift_frac = 0.0

        if failure_step is not None:
            steps_to_failure = failure_step - step
            if 0 <= steps_to_failure <= PRECURSOR_WINDOW:
                # Drift ramps from 0 (at start of precursor window) to 1 (at failure),
                # with some jitter so the ramp isn't perfectly monotonic (real
                # degradation trends are noisy, not clean lines).
                base_drift = 1.0 - (steps_to_failure / PRECURSOR_WINDOW)
                drift_frac = float(np.clip(base_drift + rng.normal(0, 0.18), 0, 1))
                label = 1

        # Base signal + unit offset + autocorrelated noise
        vibration = (
            BASELINE["vibration_mm_s"] + unit_offset["vibration_mm_s"]
            + drift_frac * 2.4                      # ramps up pre-failure
            + ar_noise["vibration_mm_s"][step]
        )
        temperature = (
            BASELINE["temperature_c"] + unit_offset["temperature_c"]
            + drift_frac * 12.0                      # overheating pre-failure
            + ar_noise["temperature_c"][step]
        )
        pressure = (
            BASELINE["pressure_psi"] + unit_offset["pressure_psi"]
            - drift_frac * 9.6                       # pressure loss pre-failure
            + ar_noise["pressure_psi"][step]
        )
        rpm = (
            BASELINE["rpm"] + unit_offset["rpm"]
            - drift_frac * 48.0                        # RPM sags / becomes unstable
            + ar_noise["rpm"][step] * (1 + drift_frac)
        )

        rows.append({
            "machine_id": machine_id,
            "reading_index": step,
            "timestamp_min": step * READING_INTERVAL_MIN,
            "vibration_mm_s": round(max(vibration, 0), 3),
            "temperature_c": round(temperature, 2),
            "pressure_psi": round(max(pressure, 0), 2),
            "rpm": round(max(rpm, 0), 1),
            "failure_imminent": label,
            "failure_event": 1 if (failure_step is not None and step == failure_step) else 0,
        })

    return rows


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    n_failing = int(round(N_MACHINES * FAILURE_FRACTION))
    fail_flags = [True] * n_failing + [False] * (N_MACHINES - n_failing)
    rng.shuffle(fail_flags)

    all_rows = []
    for machine_id in range(1, N_MACHINES + 1):
        will_fail = fail_flags[machine_id - 1]
        all_rows.extend(simulate_machine(machine_id, rng, will_fail))

    df = pd.DataFrame(all_rows)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    n_total = len(df)
    n_pos = int(df["failure_imminent"].sum())
    n_machines_failed = sum(fail_flags)

    print(f"Generated {n_total} sensor readings across {N_MACHINES} machines "
          f"({n_machines_failed} experienced a failure event).")
    print(f"Failure-imminent readings: {n_pos} ({n_pos / n_total:.1%} of total)")
    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
