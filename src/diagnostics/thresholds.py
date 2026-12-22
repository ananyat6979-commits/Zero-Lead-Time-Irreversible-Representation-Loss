import json
from pathlib import Path

THRESHOLD_PATH = Path("results/phase5_thresholds.json")


def load_thresholds():
    if not THRESHOLD_PATH.exists():
        raise RuntimeError(
            "Thresholds not calibrated. "
            "Run run_phase5_calibrate_thresholds.py first."
        )
    return json.loads(THRESHOLD_PATH.read_text())


def classify_risk(metric_name: str, delta_value: float):
    thresholds = load_thresholds().get(metric_name)

    if thresholds is None:
        raise ValueError(f"No thresholds defined for '{metric_name}'")

    # Risk is the distance from zero in either direction. The two thresholds are sorted,
    # because which of them has the larger magnitude depends on the calibration.

    magnitude = abs(delta_value)
    lo, hi = sorted([abs(thresholds["warning"]), abs(thresholds["high_risk"])])

    if magnitude <= lo:
        return "SAFE"
    elif magnitude <= hi:
        return "WARNING"
    else:
        return "HIGH_RISK"
