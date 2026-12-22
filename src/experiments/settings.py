from src.experiments.config import ExperimentConfig

# One configuration for the unconstrained and the constrained run.
# alpha is the share of original tokens in every mixture, so any difference
# between the two runs has to come from the frequency cutoff alone.
FORWARD_RUN = ExperimentConfig(
    model_type="unigram",
    alpha=0.5,
    iterations=10,
    sample_size=20,
    random_seed=42,
)
CUTOFF = {"min_token_count": 3}
