"""
A unigram language model.

It is intentionally naive.
Transparency > performance.
"""

from collections import Counter
import math
from src.models.constraints import apply_frequency_cutoff


class UnigramLM:
    def __init__(self, min_token_count=None):
        self.counts = Counter()
        self.total = 0
        self.min_token_count = min_token_count


    def train(self, tokens):
        self.counts.update(tokens)

        if self.min_token_count is not None:
            self.counts = apply_frequency_cutoff(
                self.counts,
                self.min_token_count
            )

        self.total = sum(self.counts.values())
    
        if self.min_token_count is not None:
            assert all(
                count >= self.min_token_count
                for count in self.counts.values()
    )


    
    def prob(self, tok):
        vocab_size = len(self.counts)
        return (self.counts.get(tok, 0) + 1) / (self.total + vocab_size)


    def sample(self, sample_size, rng):
        tokens = list(self.counts.keys())
        probs = [self.prob(t) for t in tokens]
        return rng.choices(tokens, probs, k=sample_size)
    

    def cross_entropy(self, tokens):
        entropy = 0.0
        for tok in tokens:
            p = self.prob(tok)
            entropy -= math.log2(p)
        return entropy / len(tokens)
