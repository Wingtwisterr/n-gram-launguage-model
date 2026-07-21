"""
perplexity.py
Task 07: Compute perplexity of a sentence under an n-gram model.
"""

import math
from backend.ngram_model import estimate_probability


def calculate_perplexity(sentence: list,
                         ngram_counts: dict,
                         nplus1gram_counts: dict,
                         vocabulary_size: int,
                         n: int,
                         k: float = 1.0,
                         start_token: str = '<s>',
                         end_token: str = '<e>') -> float:
    """
    Compute perplexity of a sentence under an order-n language model.

    ngram_counts      = (n-1)-gram counts  [denominator / context]
    nplus1gram_counts =    n-gram counts   [numerator  / word+context]

    Perplexity = exp( -1/N * sum_t log P(w_t | context_t) )
    where N = number of predicted tokens (all words + end token).

    Notes:
    - Lower perplexity = better fit.
    - Perplexity naturally rises from unigram → higher n on unseen test data
      because higher-order models encounter more zero-count contexts.
      k-smoothing prevents zero probabilities but cannot eliminate this trend.
    """
    # Pad sentence identically to training
    padded = [start_token] * (n - 1) + sentence + [end_token]
    N = len(sentence) + 1  # tokens being predicted

    sum_log_prob = 0.0

    for i in range(n - 1, len(padded)):
        word = padded[i]
        context = tuple(padded[i - (n - 1): i])  # length (n-1); empty for unigram

        prob = estimate_probability(
            word, context, ngram_counts, nplus1gram_counts, vocabulary_size, k
        )

        if prob <= 0:
            prob = 1e-10  # safety net (should never happen with k>0)

        sum_log_prob += math.log(prob)

    return math.exp(-sum_log_prob / N)
