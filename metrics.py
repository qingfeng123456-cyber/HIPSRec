import numpy as np


def dcg(scores):
    """Compute the Discounted Cumulative Gain."""
    # np.asfarray was removed in NumPy 2.0; this is its direct equivalent.
    scores = np.asarray(scores, dtype=float)
    return np.sum((2**scores - 1) / np.log2(np.arange(2, scores.size + 2)))

def ndcg_at_k(r, k):
    """Compute NDCG at rank k."""
    r = np.asarray(r, dtype=float)[:k]
    dcg_max = dcg(sorted(r, reverse=True))
    if not dcg_max:
        return 0.
    return dcg(r) / dcg_max
