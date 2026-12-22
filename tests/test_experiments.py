import json
import random
from collections import Counter

import pytest

from src.data.load_gutenberg import load_raw_text
from src.diagnostics import thresholds
from src.experiments import run_phase3, run_phase36
from src.experiments.config import ExperimentConfig
from src.experiments.mixture import mix_tokens
from src.experiments.run_matched_comparison import compare, summarize
from src.experiments.self_training import run_self_training
from src.experiments.settings import CUTOFF, FORWARD_RUN
from src.metrics.distribution import empirical_distribution, js_divergence, zipf_tail_mass
from src.models.ngram import UnigramLM


@pytest.fixture(scope="module")
def text():
    """Word frequencies that fall off like 1 / rank, so that many words are rare."""
    words = [f"w{r}" for r in range(1, 1500) for _ in range(max(1, 600 // r))]
    random.Random(0).shuffle(words)
    return words


def test_js_divergence_limits():
    assert js_divergence({"a": 1.0}, {"a": 1.0}) == 0
    assert js_divergence({"a": 1.0}, {"b": 1.0}) == pytest.approx(1)


def test_tail_mass_counts_the_rarest_types():
    assert zipf_tail_mass(["a"] * 9 + ["b"], tail_fraction=0.5) == pytest.approx(0.1)


def test_mixture_keeps_the_share_of_original_tokens():
    mixed = mix_tokens(["o"] * 10, ["s"] * 5, 0.5)
    assert Counter(mixed) == {"o": 5, "s": 5}
    with pytest.raises(ValueError, match="requires 5 synthetic"):
        mix_tokens(["o"] * 10, ["s"] * 4, 0.5)


def test_cutoff_drops_rare_words_only():
    model = UnigramLM(min_token_count=3)
    model.train(["a"] * 3 + ["b"] * 2)
    assert dict(model.counts) == {"a": 3} and model.total == 3


def test_self_training_is_reproducible_and_keeps_its_size(text):
    config = ExperimentConfig("unigram", 0.5, 2, 20, 7)
    first, second = run_self_training(text, config), run_self_training(text, config)
    assert first == second and [len(d) for d in first] == [len(text)] * 3


def test_both_forward_runs_use_one_configuration(monkeypatch, tmp_path):
    seen = []

    def record(original_tokens=None, config=None, model_config=None):
        seen.append((config, model_config))
        return [["a"], ["a"]]

    monkeypatch.chdir(tmp_path)
    for module in (run_phase3, run_phase36):
        monkeypatch.setattr(module, "load_tokens", lambda _path: ["a"])
        monkeypatch.setattr(module, "run_self_training",
                            lambda *a, **k: record(*a, **k))
        module.main()
    assert seen == [(FORWARD_RUN, None), (FORWARD_RUN, CUTOFF)]


def test_comparison_separates_the_cutoff_from_self_training(text):
    result = compare(text, seeds=3, config=ExperimentConfig("unigram", 0.5, 3, 20, 0))
    original = empirical_distribution(text)
    common = [t for t, n in Counter(text).items() if n >= 3]
    assert result["cutoff_only"]["types_kept"] == pytest.approx(len(common) / len(original))
    assert result["curves"]["constrained"]["js_divergence"][0]["mean"] == 0
    points = {k: v["js_divergence"]["mean"] for k, v in result["points"].items()}
    assert points["clean_constrained"] > points["clean_unconstrained"]
    kept, removed = (
        [row["js_gap"]["mean"] for row in result["recovery"][name]] for name in ("cutoff_kept", "cutoff_removed")
    )
    assert kept[-1] < kept[0]
    # From three copies on, every original word passes a cutoff of 3
    assert kept[2:] == removed[2:]


def test_interval_is_a_t_interval():
    assert summarize([1.0, 2.0, 3.0]) == {"mean": 2.0, "ci95": [-0.48414, 4.48414]}


@pytest.mark.parametrize("word", ["THE", "THIS"])
def test_both_gutenberg_markers_are_recognised(tmp_path, word):
    path = tmp_path / "book.txt"
    path.write_text(f"licence\n*** START OF {word} PROJECT GUTENBERG EBOOK X ***\nIt is a truth\n*** END OF {word} PROJECT GUTENBERG EBOOK X ***\nlicence\n")
    assert load_raw_text(path) == "It is a truth"


@pytest.mark.parametrize(("delta", "risk"), [(0, "SAFE"), (-0.002, "WARNING"), (0.002, "WARNING"), (-0.01, "HIGH_RISK")])
def test_risk_is_the_distance_from_zero(tmp_path, monkeypatch, delta, risk):
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"tail_mass_delta": {"warning": -0.001, "high_risk": -0.003}}))
    monkeypatch.setattr(thresholds, "THRESHOLD_PATH", path)
    assert thresholds.classify_risk("tail_mass_delta", delta) == risk
