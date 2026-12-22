import json
from pathlib import Path

# Writes results/phase5_thresholds_js_based.json (JS divergence, twice the Phase 3.5 maximum).
# run_phase5_calibrate_thresholds.py writes results/phase5_thresholds.json (tail-mass deltas).
# The two are not interchangeable: the warm-start scripts need the second one.

def load(path: Path):
    with path.open() as f:
        return json.load(f)

def classify(js, safe, high):
    if js <= safe:
        return "SAFE"
    elif js <= high:
        return "WARNING"
    else:
        return "HIGH_RISK"

def main():
    phase35 = load(Path("results/phase35_diagnostics.json"))
    phase36 = load(Path("results/phase36_diagnostics.json"))

    if not phase35:
        raise RuntimeError("Phase 3.5 diagnostics missing")

    js_vals = [d["js_divergence"] for d in phase35]
    safe = max(js_vals)
    high = safe * 2

    # Guardrail: Phase 3.5 must be SAFE
    for d in phase35:
        assert classify(d["js_divergence"], safe, high) == "SAFE"

    thresholds = {
        "thresholds": {
            "safe": safe,
            "high_risk": high,
        },
        "derived_from": "phase3.5",
        "notes": "Max JS divergence under reversible regime",
    }

    alerts = []
    for d in phase36:
        alerts.append({
            "iteration": d["iteration"],
            "risk_state": classify(
                d["js_divergence"], safe, high
            ),
            "metrics": {
                "js_divergence": d["js_divergence"],
                "tail_mass": d["tail_mass"],
            },
        })

    Path("results").mkdir(exist_ok=True)
    with open("results/phase5_thresholds_js_based.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    with open("results/phase5_alerts_js_based.json", "w") as f:
        json.dump(alerts, f, indent=2)

if __name__ == "__main__":
    main()
