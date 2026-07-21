"""
ngram_model.py
Tasks 04-06: N-gram counts, probability estimation, count/probability matrices

Speed fix: for suggestions we only score words that actually appear after
the given context (from the counts dict), not all 57k vocab words.
k-smoothing still applies correctly to those candidates.
"""

from collections import defaultdict
import pandas as pd
import re

# Punctuation / symbols we never want to suggest
_PUNCT = re.compile(r'^[^\w]|^(\'s|\'t|\'re|\'ve|\'ll|\'d|\'m|n\'t|<unk>|<s>|<e>)$')

def _is_real_word(token: str) -> bool:
    """Return True only for tokens that make sense as autocomplete suggestions."""
    if not token:
        return False
    if _PUNCT.match(token):
        return False
    # Must contain at least one letter
    if not any(c.isalpha() for c in token):
        return False
    return True


# ─── Task 04: Count N-Grams ──────────────────────────────────────────────────

def count_ngrams(data: list, n: int,
                 start_token: str = '<s>', end_token: str = '<e>') -> dict:
    """
    Compute counts of all n-grams in the dataset.
    Each sentence is padded with (n-1) start tokens and 1 end token.
    Returns dict: tuple -> int
    """
    ngram_counts = defaultdict(int)
    for sentence in data:
        padded = [start_token] * (n - 1) + sentence + [end_token]
        for i in range(len(padded) - n + 1):
            ngram_counts[tuple(padded[i: i + n])] += 1
    return dict(ngram_counts)


# ─── Index: context → {word: count}  (built once, used at query time) ────────

def build_context_index(ngram_counts: dict) -> dict:
    """
    Pre-build a reverse index: context_tuple → {word: count}
    so we can instantly look up which words follow a given context.
    Only costs memory once at startup; makes each query O(candidates) not O(vocab).
    """
    index = defaultdict(dict)
    for ngram, count in ngram_counts.items():
        context = ngram[:-1]   # all but last token
        word    = ngram[-1]
        index[context][word] = count
    return dict(index)


# ─── Task 05: Probability Estimation ────────────────────────────────────────

def estimate_probability(word: str,
                         previous_ngram: tuple,
                         ngram_counts: dict,
                         nplus1gram_counts: dict,
                         vocabulary_size: int,
                         k: float = 1.0) -> float:
    """
    P(word | previous_ngram) with Laplace (k) smoothing.

    nplus1gram_counts : n-gram counts       → numerator
    ngram_counts      : (n-1)-gram counts   → denominator context
    For unigram (previous_ngram == ()): denominator = total token count.

    Formula: P = (C(context+word) + k) / (C(context) + k*V)
    """
    numerator = nplus1gram_counts.get(previous_ngram + (word,), 0) + k

    if len(previous_ngram) == 0:
        # Unigram: denominator = total tokens (cached on the dict object)
        total = getattr(nplus1gram_counts, '_total', None)
        if total is None:
            total = sum(nplus1gram_counts.values())
        denominator = total + k * vocabulary_size
    else:
        denominator = ngram_counts.get(previous_ngram, 0) + k * vocabulary_size

    return numerator / denominator


def estimate_probabilities(previous_ngram: tuple,
                           ngram_counts: dict,
                           nplus1gram_counts: dict,
                           vocabulary: set,
                           k: float = 1.0) -> dict:
    """
    Score ALL vocabulary words (used for perplexity / matrix tasks).
    For suggestion use get_top_candidates() instead — it's ~1000x faster.
    """
    vocabulary_size = len(vocabulary)
    return {
        word: estimate_probability(
            word, previous_ngram, ngram_counts, nplus1gram_counts, vocabulary_size, k
        )
        for word in vocabulary
    }


def get_top_candidates(previous_ngram: tuple,
                       context_index: dict,
                       ngram_counts: dict,
                       nplus1gram_counts: dict,
                       vocabulary_size: int,
                       k: float = 1.0,
                       start_with: str = None,
                       top_n: int = 10,
                       words_only: bool = True) -> list:
    """
    Fast candidate retrieval for autocomplete.

    Instead of scoring all 57k vocab words, we:
    1. Look up only words that actually follow this context (from index).
    2. Optionally filter to real words only (no punctuation).
    3. Apply k-smoothing to those candidates.
    4. Return top_n sorted by probability.

    Returns list of (word, probability) tuples.
    """
    # Words seen after this context in training data
    candidates = context_index.get(previous_ngram, {})

    # Filter to real words
    if words_only:
        candidates = {w: c for w, c in candidates.items() if _is_real_word(w)}

    # Filter by prefix
    if start_with:
        candidates = {w: c for w, c in candidates.items() if w.startswith(start_with)}

    if not candidates:
        return []

    # Get denominator once
    if len(previous_ngram) == 0:
        denom_base = sum(nplus1gram_counts.values())
    else:
        denom_base = ngram_counts.get(previous_ngram, 0)

    denominator = denom_base + k * vocabulary_size

    scored = [
        (word, (count + k) / denominator)
        for word, count in candidates.items()
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


# ─── Task 06: Count and Probability Matrices ────────────────────────────────

def make_count_matrix(nplus1gram_counts: dict, vocabulary: set) -> pd.DataFrame:
    previous_ngrams   = sorted(set(ng[:-1] for ng in nplus1gram_counts))
    vocabulary_sorted = sorted(vocabulary)
    matrix = {
        prev: {w: nplus1gram_counts.get(prev + (w,), 0) for w in vocabulary_sorted}
        for prev in previous_ngrams
    }
    return pd.DataFrame(matrix, index=vocabulary_sorted).T


def make_probability_matrix(nplus1gram_counts: dict,
                             ngram_counts: dict,
                             vocabulary: set,
                             k: float = 1.0) -> pd.DataFrame:
    previous_ngrams   = sorted(set(ng[:-1] for ng in nplus1gram_counts))
    vocabulary_sorted = sorted(vocabulary)
    vocabulary_size   = len(vocabulary)
    matrix = {
        prev: {
            w: estimate_probability(w, prev, ngram_counts, nplus1gram_counts, vocabulary_size, k)
            for w in vocabulary_sorted
        }
        for prev in previous_ngrams
    }
    return pd.DataFrame(matrix, index=vocabulary_sorted).T
