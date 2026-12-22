"""
What does the frequency cutoff do, and what does self-training do?

Runs self-training with and without the cutoff at the same alpha over many seeds,
next to two baselines that involve no self-training:

- cutoff_only: the original text without its rare words, and nothing else
- clean_*:     a sample from a model trained once on the original text

and two recoveries of the constrained run: retraining on the original text with the
cutoff kept, and with the cutoff removed.

Writes results/matched_comparison.json with a mean and a 95% interval over seeds.
"""

import argparse
import math
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats

from src.experiments.model_factory import build_model
from src.experiments.self_training import run_self_training
from src.experiments.settings import CUTOFF, FORWARD_RUN
from src.experiments.utils import write_json
from src.metrics.distribution import empirical_distribution, js_divergence
from src.models.constraints import apply_frequency_cutoff

TOKEN_PATH = Path("data/processed/pride_and_prejudice.tokens.txt")
OUT_PATH = Path("results/matched_comparison.json")


def summarize(values):
    mean = float(np.mean(values))
    half = float(stats.t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / math.sqrt(len(values)))
    return {"mean": round(mean, 5), "ci95": [round(mean - half, 5), round(mean + half, 5)]}


def measure(tokens, original_dist):
    dist = empirical_distribution(tokens)
    return {
        "js_divergence": js_divergence(original_dist, dist),
        "types_kept": sum(token in dist for token in original_dist) / len(original_dist),
    }


def sample_after_training(tokens, model_config, size, seed):
    model = build_model(FORWARD_RUN.model_type, model_config)
    model.train(tokens)
    return model.sample(size, random.Random(seed))


def compare(original, seeds, config=FORWARD_RUN, cutoff=CUTOFF):
    original_dist = empirical_distribution(original)
    kept = apply_frequency_cutoff(Counter(original), cutoff["min_token_count"])
    size = len(original)

    curves = {"unconstrained": [], "constrained": []}
    points = {name: [] for name in ("clean_unconstrained", "clean_constrained", "recovered_cutoff_kept", "recovered_cutoff_removed")}
    for seed in range(seeds):
        run = replace(config, random_seed=seed)
        for name, model_config in (("unconstrained", None), ("constrained", cutoff)):
            datasets = run_self_training(original, run, model_config=model_config)
            curves[name].append([measure(d, original_dist) for d in datasets])
        # A seed outside the range above, so that no sample repeats the first self-training step
        extra = seeds + seed
        retraining_text = datasets[-1] + original
        for name, tokens, model_config in (
            ("clean_unconstrained", original, None),
            ("clean_constrained", original, cutoff),
            ("recovered_cutoff_kept", retraining_text, cutoff),
            ("recovered_cutoff_removed", retraining_text, None),
        ):
            points[name].append(measure(sample_after_training(tokens, model_config, size, extra), original_dist))

    metrics = ("js_divergence", "types_kept")
    last = {name: [run[-1]["js_divergence"] for run in runs] for name, runs in curves.items()}
    return {
        "alpha": config.alpha,
        "seeds": seeds,
        "min_token_count": cutoff["min_token_count"],
        "cutoff_only": measure([t for t in original if t in kept], original_dist),
        "curves": {name: {m: [summarize([run[k][m] for run in runs]) for k in range(config.iterations + 1)] for m in metrics}
                   for name, runs in curves.items()},
        "points": {name: {m: summarize([v[m] for v in values]) for m in metrics} for name, values in points.items()},
        "constrained_minus_unconstrained_js": summarize(np.subtract(last["constrained"], last["unconstrained"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    original = TOKEN_PATH.read_text(encoding="utf-8").splitlines()
    results = [compare(original, args.seeds, replace(FORWARD_RUN, alpha=alpha)) for alpha in (0.5, 0.8)]
    write_json(results, OUT_PATH)
    for r in results:
        print(f"alpha={r['alpha']}  dropping rare words only: JS {r['cutoff_only']['js_divergence']:.4f}")
        for name, curve in r["curves"].items():
            print(f"  {name:<26} JS {curve['js_divergence'][-1]}  types kept {curve['types_kept'][-1]['mean']:.3f}")
        for name, point in r["points"].items():
            print(f"  {name:<26} JS {point['js_divergence']}  types kept {point['types_kept']['mean']:.3f}")
        print(f"  constrained minus unconstrained: {r['constrained_minus_unconstrained_js']}")


if __name__ == "__main__":
    main()
