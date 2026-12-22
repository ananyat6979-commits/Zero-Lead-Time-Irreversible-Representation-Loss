# Phase 3.5: recovery of the unconstrained run

This page first said that a model retrained on clean text has a divergence of about zero. That was wrong. A sample is never identical to the text its model learned from: one sample of a clean model already has a divergence of 0.0272.

The fair question is whether a recovered model does worse than a clean model trained on as many words. [matched_comparison.md](matched_comparison.md) answers it over 50 seeds.
