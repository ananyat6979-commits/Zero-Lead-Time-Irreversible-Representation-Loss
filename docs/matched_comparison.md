# Matched comparison: what the cutoff does and what self-training does

The earlier figures compared an unconstrained run at alpha 0.8 with a constrained run at alpha 0.5. Alpha is the share of original text in each mixture, so the constrained run also saw far more generated text. Both runs now read one configuration, `src/experiments/settings.py`.

![Divergence over ten iterations, with and without the cutoff](../figures/matched_comparison.png)

JS divergence from the original text in bits, after ten iterations, mean of 50 seeds. Every 95% interval is within 0.0001 of its mean.

| Run | alpha 0.5 | alpha 0.8 |
|---|---|---|
| Self-training without the cutoff | 0.0479 | 0.0144 |
| Self-training with the cutoff | 0.0389 | 0.0112 |

Baselines without any self-training:

| Text | JS divergence | Word types kept |
|---|---|---|
| Original text without words seen fewer than 3 times | 0.0466 | 30.9% |
| Sample of a clean model | 0.0272 | 89.9% |
| Sample of a clean model with the cutoff | 0.0531 | 30.8% |

Recovery of the constrained run at alpha 0.5, by retraining on its last text plus the original text:

| Recovery | JS divergence | Word types kept |
|---|---|---|
| Cutoff kept | 0.0473 | 39.9% |
| Cutoff removed | 0.0288 | 79.8% |

## What follows

- At equal alpha the cutoff did not increase the divergence. After ten iterations it was lower with the cutoff, by 0.0090 at alpha 0.5 and 0.0032 at alpha 0.8. Only in the first step at alpha 0.5 was it higher with the cutoff (0.0261 against 0.0210).
- The cutoff alone, applied once to clean text, removes 69% of the word types. The loss does not need self-training.
- With the cutoff removed, retraining brings the divergence back to 0.0288, close to the 0.0272 of a clean model. With the cutoff kept, a model that was never contaminated also cannot reproduce the rare words.

These results do not support a separate irreversible regime in this system. They cover one book, one unigram model and one cutoff.

Reproduce with `python -m src.experiments.run_matched_comparison --seeds 50` and `python -m src.experiments.plot_matched_comparison`.
