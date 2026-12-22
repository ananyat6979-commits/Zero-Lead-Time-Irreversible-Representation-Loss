"""
PHASE 5.26: DELTA-BASED THRESHOLD CALIBRATION (LOCKED)

Calibrates WARNING / HIGH_RISK thresholds on
Δ(metric) relative to the clean reference distribution (D0).
"""

import json
from pathlib import Path

from src.metrics.distribution import zipf_tail_mass
from src.experiments.self_training import run_self_training
from src.experiments.config import ExperimentConfig

DATA_PATH = Path("data/processed/pride_and_prejudice.tokens.txt")
OUT_PATH = Path("results/phase5_thresholds.json")

N_BOOT = 50
K_WARNING = 1.0
K_HIGH = 3.0

# The baseline is one real self-training step at the ALPHA of the warm-start scripts, because
# a bootstrap resample of the corpus has about twice the shift. The mean shift is negative
# (tail mass shrinks), so a threshold further into the tail is mu - K*sd.
ALPHA = 0.1


def load_tokens(p):
    return p.read_text(encoding="utf-8", errors="replace").splitlines()


def mean_std(xs):
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / len(xs)
    return mu, var ** 0.5


def main():
    tokens = load_tokens(DATA_PATH)
    base_tail = zipf_tail_mass(tokens)

    deltas = []
    for seed in range(N_BOOT):
        config = ExperimentConfig(
            model_type="unigram",
            alpha=ALPHA,
            iterations=1,
            sample_size=20,
            random_seed=seed,
        )
        datasets = run_self_training(tokens, config)
        sample = datasets[1]
        deltas.append(zipf_tail_mass(sample) - base_tail)

    mu, sd = mean_std(deltas)

    thresholds = {
        "tail_mass_delta": {
            "warning": mu - K_WARNING * sd,
            "high_risk": mu - K_HIGH * sd,
        }
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(thresholds, indent=2))
    print(f"Saved calibrated delta thresholds to {OUT_PATH}")


if __name__ == "__main__":
    main()