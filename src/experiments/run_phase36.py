from pathlib import Path
from src.experiments.self_training import run_self_training
from src.metrics.distribution import empirical_distribution, js_divergence, zipf_tail_mass
from src.experiments.settings import CUTOFF, FORWARD_RUN
from src.experiments.utils import write_diagnostics

def load_tokens(path):
    return path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()


def main():
    original = load_tokens(
        Path("data/processed/pride_and_prejudice.tokens.txt")
    )
    original_dist = empirical_distribution(original)

    datasets = run_self_training(
        original,
        FORWARD_RUN,
        model_config=CUTOFF,
    )

    diagnostics = []
    for i, tokens in enumerate(datasets):
        diagnostics.append({
            "iteration": i,
            "js_divergence": js_divergence(
                original_dist,
                empirical_distribution(tokens),
            ),
            "tail_mass": zipf_tail_mass(tokens),
        })

    write_diagnostics(
        diagnostics,
        Path("results/phase36_diagnostics.json")
    )

if __name__ == "__main__":
    main()
