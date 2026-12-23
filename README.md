# Does a word cutoff make self-training damage irreversible?

A small, fully reproducible experiment on a language model that is retrained on its own output. The short answer is no. The first version of this repository said yes, and that claim is withdrawn below.

![Divergence over ten self-training iterations, with and without the cutoff](figures/matched_comparison.png)

## The question

A unigram model learns word frequencies from *Pride and Prejudice*, generates new text, and is trained again on a mixture of the original and generated text. Repeating this makes the text drift from the original.

Some pipelines also drop rare words before training. Here, a cutoff removes every word seen fewer than 3 times. Does that turn a repairable drift into permanent damage?

## The answer

All numbers are means over 50 seeds. Drift is the Jensen-Shannon divergence from the original word distribution, in bits. Alpha is the share of original text in each mixture.

**1. At equal alpha, the cutoff does not add drift over ten iterations.**

| After 10 iterations | alpha 0.5 | alpha 0.8 |
|---|---|---|
| Without the cutoff | 0.0479 | 0.0144 |
| With the cutoff | 0.0389 | 0.0112 |

**2. The cutoff alone removes the rare words.** Applied once to the clean book, with no self-training, it removes 69% of the word types and gives a divergence of 0.0466.

**3. The damage can be repaired.** The contaminated model is retrained on its last text plus copies of the original. The gap is the divergence it has left over a model that saw as many words and was never contaminated.

![Remaining gap after retraining with more clean text](figures/recovery.png)

| Copies of the original | Gap, cutoff kept | Gap, cutoff removed |
|---|---|---|
| 1 | 0.0077 | 0.0044 |
| 2 | 0.0097 | 0.0023 |
| 5 | 0.0008 | 0.0008 |
| 10 | 0.0004 | 0.0004 |

With one or two copies, keeping the cutoff does slow the repair. From three copies on, every original word passes a cutoff of 3, so the cutoff no longer has any effect.

## What was withdrawn

This project first described a "zero-lead-time irreversible representation loss" and said that early warning was impossible. Three problems explain that result:

- The two runs being compared had different settings. The run with the cutoff used alpha 0.5 and the run without it used alpha 0.8, so it also saw far more generated text.
- The rare words were removed by the cutoff itself. That loss was read as an effect of self-training.
- The curve in the original figure was typed in by hand and jumped at once. The measured curve rises over several iterations.

The full account is in [docs/withdrawn_claim.md](docs/withdrawn_claim.md).

## Reproduce

Python 3.11. Save the plain text of *Pride and Prejudice* from [Project Gutenberg](https://www.gutenberg.org/ebooks/1342) as `data/raw/pride_and_prejudice.txt`, then run:

```bash
pip install -r requirements.txt
python -m src.data.load_gutenberg
python -m src.experiments.run_matched_comparison --seeds 50
python -m src.experiments.plot_matched_comparison
```

The comparison takes a few minutes on one CPU core. Every value is saved with its 95% interval in [results/matched_comparison.json](results/matched_comparison.json). Another edition of the book gives slightly different numbers.

Run the tests with `pip install pytest` and `python -m pytest`.

## Limits

One book, one unigram model, whitespace tokens and one cutoff value. A unigram model has no context and no hidden state, so these results say nothing direct about large language models. The intervals cover sampling noise between seeds, not a change of book or model.

## Where things are

- `src/experiments/settings.py`: the one configuration both runs share
- `src/experiments/run_matched_comparison.py`: the experiment behind every number on this page
- [src/experiments/README.md](src/experiments/README.md): the earlier exploratory scripts and what each one writes
- [docs/matched_comparison.md](docs/matched_comparison.md): the full results

## License

MIT, see [LICENSE](LICENSE). The book is not part of this repository.
