# Results

`matched_comparison.json` holds every number quoted in the main README. It is a list with one entry per alpha (0.5 and 0.8). Each mean comes with a 95% interval over 50 seeds.

- `curves`: divergence and word types kept at each iteration, with and without the cutoff
- `cutoff_only`: the original text without its rare words, with no self-training
- `points`: one sample of a clean model, with and without the cutoff
- `recovery`: retraining on the contaminated text plus 1, 2, 5 or 10 copies of the original, next to a control of the same size that was never contaminated

The other scripts also write here. Their output is not tracked, because each one is a single run with one seed.
