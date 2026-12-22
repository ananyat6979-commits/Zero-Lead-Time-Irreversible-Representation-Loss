from collections import Counter

def apply_frequency_cutoff(counts: Counter, min_count: int) -> Counter:
    """
    Drops tokens with frequency < min_count.
    The dropped words come back if later counts reach min_count.
    """
    return Counter({
        token: count
        for token, count in counts.items()
        if count >= min_count
    })
