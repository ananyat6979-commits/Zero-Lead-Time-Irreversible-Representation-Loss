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

Recovery of the constrained run, by retraining on its last text plus copies of the original. The gap is measured against a clean model that saw as many words. Every 95% interval is within 0.0001 of its mean.

| Copies of the original | alpha 0.5, cutoff kept | alpha 0.5, cutoff removed | alpha 0.8, cutoff kept | alpha 0.8, cutoff removed |
|---|---|---|---|---|
| 1 | 0.0077 | 0.0044 | 0.0017 | 0.0011 |
| 2 | 0.0097 | 0.0023 | 0.0032 | 0.0006 |
| 5 | 0.0008 | 0.0008 | 0.0002 | 0.0002 |
| 10 | 0.0004 | 0.0004 | 0.0001 | 0.0001 |

![Remaining gap after retraining with more clean text](../figures/recovery.png)

## What follows

- At equal alpha the cutoff did not increase the divergence. After ten iterations it was lower with the cutoff, by 0.0090 at alpha 0.5 and 0.0032 at alpha 0.8. Only in the first step at alpha 0.5 was it higher with the cutoff (0.0261 against 0.0210).
- The cutoff alone, applied once to clean text, removes 69% of the word types. The loss does not need self-training.
- More clean text repairs the damage with the cutoff in place. The gap is small but still above zero after ten copies, because the contaminated text is still part of the training data.
- With one or two copies the repair is slower with the cutoff kept. From three copies on, every original word occurs at least 3 times and passes the cutoff.

These results do not support a separate irreversible regime in this system. They cover one book, one unigram model and one cutoff.

Reproduce with `python -m src.experiments.run_matched_comparison --seeds 50` and `python -m src.experiments.plot_matched_comparison`.
