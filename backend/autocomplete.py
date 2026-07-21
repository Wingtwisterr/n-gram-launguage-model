"""
autocomplete.py
Task 08: Suggest next word(s) using n-gram models of varying lengths.

Uses pre-built context indexes for O(candidates) lookup instead of O(vocab).
"""

from backend.ngram_model import get_top_candidates


def suggest_a_word(previous_tokens: list,
                   ngram_counts: dict,
                   nplus1gram_counts: dict,
                   vocabulary: set,
                   k: float = 1.0,
                   start_with: str = None,
                   context_index: dict = None) -> tuple:
    """
    Suggest the single most probable next real word given previous_tokens.
    Returns (word, probability).
    """
    if nplus1gram_counts:
        n = len(next(iter(nplus1gram_counts)))
    else:
        n = 1

    context_len = n - 1
    if context_len == 0:
        previous_ngram = ()
    elif len(previous_tokens) >= context_len:
        previous_ngram = tuple(previous_tokens[-context_len:])
    else:
        pad = ['<s>'] * (context_len - len(previous_tokens))
        previous_ngram = tuple(pad + previous_tokens)

    vocab_size = len(vocabulary)

    if context_index is not None:
        # Fast path: only score words seen after this context
        candidates = get_top_candidates(
            previous_ngram, context_index,
            ngram_counts, nplus1gram_counts,
            vocab_size, k, start_with, top_n=1
        )
        if candidates:
            return candidates[0]
        return None, 0.0
    else:
        # Fallback: full vocab scan (slow, only used if index not provided)
        from backend.ngram_model import estimate_probabilities, _is_real_word
        probs = estimate_probabilities(previous_ngram, ngram_counts, nplus1gram_counts, vocabulary, k)
        probs = {w: p for w, p in probs.items() if _is_real_word(w)}
        if start_with:
            probs = {w: p for w, p in probs.items() if w.startswith(start_with)}
        if not probs:
            return None, 0.0
        word = max(probs, key=probs.get)
        return word, probs[word]


def get_suggestions(previous_tokens: list,
                    ngram_counts_list: list,
                    vocabulary: set,
                    k: float = 1.0,
                    start_with: str = None,
                    context_indexes: list = None) -> list:
    """
    Collect the best suggestion from each n-gram model (unigram → 6-gram).

    ngram_counts_list[i]  = (context_counts, word_counts) for order (i+1)
    context_indexes[i]    = pre-built index for word_counts[i]  (optional, for speed)

    Returns up to 6 unique suggestions sorted by probability descending.
    """
    seen = {}  # word → (prob, n)

    for i, (ctx_counts, word_counts) in enumerate(ngram_counts_list):
        n = i + 1
        idx = context_indexes[i] if context_indexes else None

        word, prob = suggest_a_word(
            previous_tokens, ctx_counts, word_counts, vocabulary, k, start_with, idx
        )
        if word is None:
            continue
        if word not in seen or prob > seen[word][0]:
            seen[word] = (prob, n)

    results = [
        {'n': n, 'word': word, 'probability': round(prob, 6)}
        for word, (prob, n) in seen.items()
    ]
    results.sort(key=lambda x: x['probability'], reverse=True)
    return results[:6]
